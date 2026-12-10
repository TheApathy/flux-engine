// SPDX-License-Identifier: AGPL-3.0-only

//! Converts `Qwen4-35B-A3B-FP8` routed MoE experts (`H=2048, I=512, E=256, L=40`)
//! into a compact **`3.25 bpw` FluxQuant-4 (`FQ4`, Nested `E8-24` @ `scale_group=16`)**
//! sidecar directory (`layer_00.fq4` .. `layer_39.fq4` + `fq4_manifest.json`).
//!
//! Usage:
//! ```bash
//! cargo run --release -p atlas-quant --example convert_qwen4_fq4 -- \
//!     --fp8-dir /home/flocka/models/Qwen4-35B-A3B-FP8 \
//!     --out /home/flocka/models/Qwen4-35B-A3B-FQ4-sidecar \
//!     --layers 0..40
//! ```
//!
//! At serving time, point `ATLAS_QWEN4_FQ4_MOE_DIR` to `--out` alongside the unmodified
//! `Qwen4-35B-A3B-NVFP4-Hybrid` checkpoint so `load_layers.rs` skips the `18.12 GB` NVFP4
//! routed experts and loads the `13.12 GB` `3.25 bpw` FQ4 routed experts directly (~5.0 GB
//! UMA RAM saved, 100% of dense/attention/GDN/shared/mHC/PLE/lm_head untouched).

#![deny(clippy::all)]

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use atlas_quant::e8_nvfp4::{E8Nvfp4Codebook, f32_to_ue4m3, global_e8_codebook, ue4m3_to_f32};
use atlas_quant::fluxquant4_zero_prune::{
    BlockHadamardGauge, HADAMARD_BLOCK_128, HadamardSignMode,
};
use atlas_quant::fp8::fp8_e4m3_to_f32;
use serde_json::{Value, json};

const HIDDEN: usize = 2048;
const INTER: usize = 512;
const NUM_EXPERTS: usize = 256;
const NUM_LAYERS: usize = 40;
const SCALE_GROUP: u32 = 16;
const FP8_BLOCK: usize = 128;

const FQ4_QWEN4_MAGIC: [u8; 4] = *b"FQ4Q";
const FQ4_QWEN4_VERSION: u32 = 1;
const FQ4_QWEN4_HEADER_BYTES: usize = 64;
const FQ4_FLAG_HAS_RES: u32 = 1 << 0;
const FQ4_FLAG_W13_Q_OUT: u32 = 1 << 1;
const FQ4_FLAG_W2_Q_OUT: u32 = 1 << 2;

const D4_OFFSETS: [i32; 16] = [-10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 11];

/// Theoretical optimal Stage-2 `C_241` residual scale ratio relative to Stage-1 `C_65536`.
const STAGE2_BETA_INIT: f32 = 0.25;

#[derive(Debug)]
struct CliArgs {
    fp8_dir: PathBuf,
    out_dir: PathBuf,
    layer_start: usize,
    layer_end: usize,
    threads: usize,
    skip_existing: bool,
}

fn parse_args() -> Result<CliArgs> {
    let mut fp8_dir = PathBuf::from("/home/flocka/models/Qwen4-35B-A3B-FP8");
    let mut out_dir = PathBuf::from("/home/flocka/models/Qwen4-35B-A3B-FQ4-sidecar");
    let mut layer_start = 0usize;
    let mut layer_end = NUM_LAYERS;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    let mut skip_existing = false;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--fp8-dir" => {
                fp8_dir = PathBuf::from(it.next().context("--fp8-dir requires a path")?);
            }
            "--out" => {
                out_dir = PathBuf::from(it.next().context("--out requires a path")?);
            }
            "--layers" => {
                let spec = it.next().context("--layers requires START..END")?;
                let (s, e) = spec
                    .split_once("..")
                    .context("--layers must be formatted as START..END (e.g. 0..40)")?;
                layer_start = s.parse().context("invalid --layers start")?;
                layer_end = e.parse().context("invalid --layers end")?;
            }
            "--layer" => {
                let l: usize = it
                    .next()
                    .context("--layer requires a layer index")?
                    .parse()
                    .context("invalid --layer index")?;
                layer_start = l;
                layer_end = l + 1;
            }
            "--threads" => {
                threads = it
                    .next()
                    .context("--threads requires a positive integer")?
                    .parse()
                    .context("invalid --threads value")?;
            }
            "--skip-existing" => {
                skip_existing = true;
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: convert_qwen4_fq4 [--fp8-dir PATH] [--out PATH] [--layers 0..40] [--layer L] [--threads N] [--skip-existing]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    ensure!(
        layer_start < layer_end && layer_end <= NUM_LAYERS,
        "invalid layer range {layer_start}..{layer_end} (expected within 0..{NUM_LAYERS})"
    );
    ensure!(threads > 0, "--threads must be >= 1");

    Ok(CliArgs {
        fp8_dir,
        out_dir,
        layer_start,
        layer_end,
        threads,
        skip_existing,
    })
}

#[cfg(target_os = "linux")]
fn drop_page_cache(file: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    // SAFETY: `file` is a valid open descriptor and `POSIX_FADV_DONTNEED = 4` only hints page cache eviction.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, 4);
    }
}

#[cfg(not(target_os = "linux"))]
fn drop_page_cache(_file: &File) {}

#[derive(Clone, Debug)]
struct TensorSliceInfo {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

struct SafetensorsShard {
    file: File,
    data_base: u64,
    tensors: HashMap<String, TensorSliceInfo>,
}

impl SafetensorsShard {
    fn open(path: &Path) -> Result<Self> {
        let mut file =
            File::open(path).with_context(|| format!("opening shard {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len =
            usize::try_from(u64::from_le_bytes(len_buf)).context("safetensors header overflow")?;
        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)?;
        let root: Value = serde_json::from_slice(&header_bytes)
            .with_context(|| format!("parsing safetensors header of {}", path.display()))?;
        let obj = root
            .as_object()
            .context("safetensors header is not a JSON object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().context("missing dtype")?.to_string();
            let shape = v["shape"]
                .as_array()
                .context("missing shape")?
                .iter()
                .map(|d| Ok(usize::try_from(d.as_u64().context("dim not u64")?)?))
                .collect::<Result<Vec<_>>>()?;
            let offs = v["data_offsets"]
                .as_array()
                .context("missing data_offsets")?;
            let start = offs[0].as_u64().context("start offset")?;
            let end = offs[1].as_u64().context("end offset")?;
            tensors.insert(
                k.clone(),
                TensorSliceInfo {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            file,
            data_base: 8 + header_len as u64,
            tensors,
        })
    }

    fn read_tensor_bytes(&mut self, key: &str) -> Result<(TensorSliceInfo, Vec<u8>)> {
        let info = self
            .tensors
            .get(key)
            .with_context(|| format!("missing tensor `{key}` in shard"))?
            .clone();
        let len = usize::try_from(info.end - info.start).context("tensor size overflow")?;
        let mut bytes = vec![0u8; len];
        self.file
            .seek(SeekFrom::Start(self.data_base + info.start))?;
        self.file.read_exact(&mut bytes)?;
        Ok((info, bytes))
    }
}

struct ShardCache {
    fp8_dir: PathBuf,
    weight_map: HashMap<String, String>,
    open_shards: HashMap<String, SafetensorsShard>,
}

impl ShardCache {
    fn open(fp8_dir: &Path) -> Result<Self> {
        let index_path = fp8_dir.join("model.safetensors.index.json");
        let text = fs::read_to_string(&index_path)
            .with_context(|| format!("reading {}", index_path.display()))?;
        let root: Value = serde_json::from_str(&text)?;
        let wm_obj = root["weight_map"]
            .as_object()
            .context("missing weight_map in model.safetensors.index.json")?;
        let mut weight_map = HashMap::with_capacity(wm_obj.len());
        for (k, v) in wm_obj {
            weight_map.insert(
                k.clone(),
                v.as_str()
                    .context("weight_map value not string")?
                    .to_string(),
            );
        }
        Ok(Self {
            fp8_dir: fp8_dir.to_path_buf(),
            weight_map,
            open_shards: HashMap::new(),
        })
    }

    fn read_tensor(&mut self, key: &str) -> Result<(TensorSliceInfo, Vec<u8>)> {
        let shard_name = self
            .weight_map
            .get(key)
            .with_context(|| format!("tensor `{key}` not found in weight_map"))?
            .clone();
        if !self.open_shards.contains_key(&shard_name) {
            let shard = SafetensorsShard::open(&self.fp8_dir.join(&shard_name))?;
            self.open_shards.insert(shard_name.clone(), shard);
        }
        let shard = self
            .open_shards
            .get_mut(&shard_name)
            .context("shard cache lookup failed")?;
        shard.read_tensor_bytes(key)
    }

    fn release_all(&mut self) {
        for (_, shard) in self.open_shards.drain() {
            drop_page_cache(&shard.file);
        }
    }
}

fn decode_scale_inv_f32(
    info: &TensorSliceInfo,
    bytes: &[u8],
    expected_elems: usize,
) -> Result<Vec<f32>> {
    match info.dtype.as_str() {
        "F32" => {
            ensure!(
                bytes.len() == expected_elems * 4,
                "F32 weight_scale_inv byte len mismatch: got {}, expected {}",
                bytes.len(),
                expected_elems * 4
            );
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "BF16" => {
            ensure!(
                bytes.len() == expected_elems * 2,
                "BF16 weight_scale_inv byte len mismatch: got {}, expected {}",
                bytes.len(),
                expected_elems * 2
            );
            Ok(bytes
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    f32::from_bits(u32::from(bits) << 16)
                })
                .collect())
        }
        other => bail!("unsupported weight_scale_inv dtype `{other}`"),
    }
}

struct RawFp8ExpertProj {
    fp8_weights: Vec<u8>,
    scale_inv: Vec<f32>,
}

fn load_layer_fp8_proj(
    cache: &mut ShardCache,
    layer_idx: usize,
    proj_name: &str,
    n_dim: usize,
    k_dim: usize,
) -> Result<Vec<RawFp8ExpertProj>> {
    let sb_n = n_dim / FP8_BLOCK;
    let sb_k = k_dim / FP8_BLOCK;
    let mut out = Vec::with_capacity(NUM_EXPERTS);
    for e in 0..NUM_EXPERTS {
        let w_key =
            format!("model.language_model.layers.{layer_idx}.mlp.experts.{e}.{proj_name}.weight");
        let s_key = format!(
            "model.language_model.layers.{layer_idx}.mlp.experts.{e}.{proj_name}.weight_scale_inv"
        );
        let (w_info, w_bytes) = cache.read_tensor(&w_key)?;
        ensure!(
            w_info.dtype == "F8_E4M3" && w_info.shape == [n_dim, k_dim],
            "unexpected weight tensor `{w_key}`: dtype={} shape={:?}",
            w_info.dtype,
            w_info.shape
        );
        let (s_info, s_bytes) = cache.read_tensor(&s_key)?;
        ensure!(
            s_info.shape == [sb_n, sb_k],
            "unexpected scale_inv tensor `{s_key}`: shape={:?}, expected [{sb_n}, {sb_k}]",
            s_info.shape
        );
        let scale_inv = decode_scale_inv_f32(&s_info, &s_bytes, sb_n * sb_k)?;
        out.push(RawFp8ExpertProj {
            fp8_weights: w_bytes,
            scale_inv,
        });
    }
    Ok(out)
}

fn build_fp8_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = fp8_e4m3_to_f32(i as u8);
    }
    lut
}

fn build_ue4m3_lut() -> [f32; 128] {
    let mut lut = [0.0f32; 128];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = ue4m3_to_f32(i as u8);
    }
    lut
}

fn dequantize_fp8_block128(
    fp8: &[u8],
    scale_inv: &[f32],
    n_dim: usize,
    k_dim: usize,
    fp8_lut: &[f32; 256],
) -> Vec<f32> {
    let sb_k = k_dim / FP8_BLOCK;
    let mut out = vec![0.0f32; n_dim * k_dim];
    for r in 0..n_dim {
        let br = r / FP8_BLOCK;
        let row_src = &fp8[r * k_dim..(r + 1) * k_dim];
        let row_dst = &mut out[r * k_dim..(r + 1) * k_dim];
        for bc in 0..sb_k {
            let s = scale_inv[br * sb_k + bc];
            let c0 = bc * FP8_BLOCK;
            let src_blk = &row_src[c0..c0 + FP8_BLOCK];
            let dst_blk = &mut row_dst[c0..c0 + FP8_BLOCK];
            for (d, &b) in dst_blk.iter_mut().zip(src_blk.iter()) {
                *d = fp8_lut[usize::from(b)] * s;
            }
        }
    }
    out
}

#[inline]
fn d4_nib_to_ue4m3(nib: u8, r_base: u8) -> u8 {
    let b = i32::from(r_base) + D4_OFFSETS[usize::from(nib & 0x0F)];
    b.clamp(1, 0x7E) as u8
}

/// Exact nearest `C_241` Shell-1 lattice vector (`0` + 112 `D_8` + 128 `D_8 + 1/2`),
/// bit-for-bit bijective with `init_c241_res_smem` in `fq4_gauge_moe.cu` and
/// `encode_c241_dev` in `fq4_dsv41_gpu_encode.cu`.
#[inline]
fn encode_c241(r: &[f32; 8]) -> (u8, [f32; 8]) {
    let mut best_score = 0.0f32;
    let mut best_code = 0u8;
    let mut out_u = [0.0f32; 8];

    // 1. Exact optimum over 112 `D_8` Shell-1 vectors `(±1, ±1, 0^6)` (`||u||^2 = 2`).
    let mut i0 = 0usize;
    let mut i1 = 1usize;
    let mut a0 = r[0].abs();
    let mut a1 = r[1].abs();
    if a1 > a0 {
        std::mem::swap(&mut i0, &mut i1);
        std::mem::swap(&mut a0, &mut a1);
    }
    for (k, &val) in r.iter().enumerate().skip(2) {
        let ak = val.abs();
        if ak > a0 {
            i1 = i0;
            a1 = a0;
            i0 = k;
            a0 = ak;
        } else if ak > a1 {
            i1 = k;
            a1 = ak;
        }
    }
    let sc_d8 = a0 + a1 - 1.0;
    if sc_d8 > best_score {
        best_score = sc_d8;
        let (a, b) = if i0 < i1 { (i0, i1) } else { (i1, i0) };
        let pair_idx = ((a * (15 - a)) >> 1) + (b - a - 1);
        let si = usize::from(r[a] < 0.0);
        let sj = usize::from(r[b] < 0.0);
        best_code = (1 + ((pair_idx << 2) | si | (sj << 1))) as u8;
        out_u[a] = if si != 0 { -1.0 } else { 1.0 };
        out_u[b] = if sj != 0 { -1.0 } else { 1.0 };
    }

    // 2. Exact optimum over 128 `D_8 + 1/2` Shell-1 vectors `(±0.5)^8` with even negative count.
    let mut sum_abs = 0.0f32;
    let mut neg_cnt = 0u32;
    let mut min_idx = 0usize;
    let mut min_abs = f32::MAX;
    for (k, &val) in r.iter().enumerate() {
        let ak = val.abs();
        sum_abs += ak;
        if val < 0.0 {
            neg_cnt += 1;
        }
        if ak < min_abs {
            min_abs = ak;
            min_idx = k;
        }
    }
    let dot_half = 0.5 * sum_abs - if (neg_cnt & 1) != 0 { min_abs } else { 0.0 };
    let sc_half = dot_half - 1.0;
    if sc_half > best_score {
        let mut m = 0u8;
        for (k, (slot, &val)) in out_u.iter_mut().zip(r.iter()).enumerate() {
            let mut is_neg = val < 0.0;
            if (neg_cnt & 1) != 0 && k == min_idx {
                is_neg = !is_neg;
            }
            *slot = if is_neg { -0.5 } else { 0.5 };
            if k < 7 && is_neg {
                m |= 1u8 << k;
            }
        }
        best_code = 113 + m;
    }

    (best_code, out_u)
}

fn decode_c241(code: u8) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    if (1..=112).contains(&code) {
        let idx = usize::from(code - 1);
        let p = idx >> 2;
        let si = idx & 1;
        let sj = (idx >> 1) & 1;
        let mut i = 0usize;
        let mut rem = p;
        while rem >= (7 - i) {
            rem -= 7 - i;
            i += 1;
        }
        let j = i + 1 + rem;
        out[i] = if si != 0 { -1.0 } else { 1.0 };
        out[j] = if sj != 0 { -1.0 } else { 1.0 };
    } else if (113..=240).contains(&code) {
        let m = code - 113;
        let mask8 = u32::from(m) | ((m.count_ones() & 1) << 7);
        for (b, slot) in out.iter_mut().enumerate() {
            *slot = if ((mask8 >> b) & 1) != 0 { -0.5 } else { 0.5 };
        }
    }
    out
}

fn words_per_expert_g16_res(n: usize, k: usize) -> usize {
    let padded_n = (n + 15) & !15;
    let n_tiles = padded_n / 16;
    let k_steps = k / 64;
    let d4_groups = k_steps.div_ceil(4);
    n_tiles * (k_steps * 64 + d4_groups * 32 + k_steps * 32)
}

fn swizzle_e8_24_g16(
    codes: &[u16],
    d4: &[u8],
    res: &[u8],
    n: usize,
    k: usize,
    zero_code: u16,
) -> Vec<u32> {
    let padded_n = (n + 15) & !15;
    let n_tiles = padded_n / 16;
    let k_steps = k / 64;
    let d4_groups = k_steps.div_ceil(4);
    let e8_cols = k / 8;
    let n_g16 = k / 16;

    let codes_words = n_tiles * k_steps * 64;
    let d4_words = n_tiles * d4_groups * 32;
    let res_words = n_tiles * k_steps * 32;
    let mut out = vec![0u32; codes_words + d4_words + res_words];

    for nt in 0..n_tiles {
        let tile_codes_base = nt * k_steps * 64;
        let tile_d4_base = codes_words + nt * d4_groups * 32;
        let tile_res_base = codes_words + d4_words + nt * k_steps * 32;
        for lane in 0..32usize {
            let group_id = lane >> 2;
            let tid = lane & 3;
            let r0 = nt * 16 + group_id;
            let r1 = r0 + 8;

            for ks in 0..k_steps {
                let c_idx0 = ks * 8 + tid;
                let c_idx1 = ks * 8 + 4 + tid;
                let c0_0 = if r0 < n {
                    codes[r0 * e8_cols + c_idx0]
                } else {
                    zero_code
                };
                let c1_0 = if r0 < n {
                    codes[r0 * e8_cols + c_idx1]
                } else {
                    zero_code
                };
                let c0_1 = if r1 < n {
                    codes[r1 * e8_cols + c_idx0]
                } else {
                    zero_code
                };
                let c1_1 = if r1 < n {
                    codes[r1 * e8_cols + c_idx1]
                } else {
                    zero_code
                };
                let u2_off = tile_codes_base + ((ks << 5) + lane) * 2;
                out[u2_off] = u32::from(c0_0) | (u32::from(c1_0) << 16);
                out[u2_off + 1] = u32::from(c0_1) | (u32::from(c1_1) << 16);

                let rb0_0 = if r0 < n {
                    u32::from(res[r0 * e8_cols + c_idx0])
                } else {
                    0
                };
                let rb1_0 = if r0 < n {
                    u32::from(res[r0 * e8_cols + c_idx1])
                } else {
                    0
                };
                let rb0_1 = if r1 < n {
                    u32::from(res[r1 * e8_cols + c_idx0])
                } else {
                    0
                };
                let rb1_1 = if r1 < n {
                    u32::from(res[r1 * e8_cols + c_idx1])
                } else {
                    0
                };
                out[tile_res_base + (ks << 5) + lane] =
                    rb0_0 | (rb1_0 << 8) | (rb0_1 << 16) | (rb1_1 << 24);
            }

            for kq in 0..d4_groups {
                let ks = kq * 4 + tid;
                let mut nib4_0 = 0x8888u32;
                let mut nib4_1 = 0x8888u32;
                if ks < k_steps {
                    let g_base = ks * 4;
                    if r0 < n {
                        let drow = &d4[r0 * n_g16 + g_base..r0 * n_g16 + g_base + 4];
                        nib4_0 = u32::from(drow[0] & 0x0F)
                            | (u32::from(drow[1] & 0x0F) << 4)
                            | (u32::from(drow[2] & 0x0F) << 8)
                            | (u32::from(drow[3] & 0x0F) << 12);
                    }
                    if r1 < n {
                        let drow = &d4[r1 * n_g16 + g_base..r1 * n_g16 + g_base + 4];
                        nib4_1 = u32::from(drow[0] & 0x0F)
                            | (u32::from(drow[1] & 0x0F) << 4)
                            | (u32::from(drow[2] & 0x0F) << 8)
                            | (u32::from(drow[3] & 0x0F) << 12);
                    }
                }
                out[tile_d4_base + (kq << 5) + lane] = nib4_0 | (nib4_1 << 16);
            }
        }
    }

    out
}

/// Decodes a swizzled expert matrix back to rotated f32 for exact swizzle verification.
#[allow(clippy::too_many_arguments)]
fn decode_swizzled_e8_24_g16(
    words: &[u32],
    row_bases: &[u8],
    delta_scale2: f32,
    res_beta: f32,
    n: usize,
    k: usize,
    cb: &E8Nvfp4Codebook,
    ue4m3_lut: &[f32; 128],
) -> Vec<f32> {
    let padded_n = (n + 15) & !15;
    let n_tiles = padded_n / 16;
    let k_steps = k / 64;
    let d4_groups = k_steps.div_ceil(4);
    let codes_words = n_tiles * k_steps * 64;
    let d4_words = n_tiles * d4_groups * 32;
    let mut out = vec![0.0f32; n * k];

    for nt in 0..n_tiles {
        let tile_codes_base = nt * k_steps * 64;
        let tile_d4_base = codes_words + nt * d4_groups * 32;
        let tile_res_base = codes_words + d4_words + nt * k_steps * 32;
        for lane in 0..32usize {
            let group_id = lane >> 2;
            let tid = lane & 3;
            let r0 = nt * 16 + group_id;
            let r1 = r0 + 8;

            for ks in 0..k_steps {
                let kq = ks >> 2;
                let ks_local = ks & 3;
                // Lane `(group_id << 2) | ks_local` holds the 4 d4 nibbles for this `ks`.
                let d4_lane = (group_id << 2) | ks_local;
                let raw_d4 = words[tile_d4_base + (kq << 5) + d4_lane];
                let nib4_0 = raw_d4 & 0xFFFF;
                let nib4_1 = raw_d4 >> 16;

                let u2_off = tile_codes_base + ((ks << 5) + lane) * 2;
                let w_x = words[u2_off];
                let w_y = words[u2_off + 1];
                let rp = words[tile_res_base + (ks << 5) + lane];

                let c_idx0 = ks * 8 + tid;
                let c_idx1 = ks * 8 + 4 + tid;

                let write_pair =
                    |row: usize, nib4: u32, c0: u16, c1: u16, rb0: u8, rb1: u8, dst: &mut [f32]| {
                        if row >= n {
                            return;
                        }
                        let rb = row_bases[row];
                        let g0 = tid >> 1;
                        let g1 = 2 + (tid >> 1);
                        let n0 = ((nib4 >> (g0 * 4)) & 0xF) as u8;
                        let n1 = ((nib4 >> (g1 * 4)) & 0xF) as u8;
                        let s0 = delta_scale2 * ue4m3_lut[usize::from(d4_nib_to_ue4m3(n0, rb))];
                        let s1 = delta_scale2 * ue4m3_lut[usize::from(d4_nib_to_ue4m3(n1, rb))];
                        let q0 = cb.decode_to_f32x8(c0);
                        let u0 = decode_c241(rb0);
                        let q1 = cb.decode_to_f32x8(c1);
                        let u1 = decode_c241(rb1);
                        let col0 = c_idx0 * 8;
                        let col1 = c_idx1 * 8;
                        for j in 0..8 {
                            dst[row * k + col0 + j] = s0 * (q0[j] + res_beta * u0[j]);
                            dst[row * k + col1 + j] = s1 * (q1[j] + res_beta * u1[j]);
                        }
                    };

                write_pair(
                    r0,
                    nib4_0,
                    (w_x & 0xFFFF) as u16,
                    (w_x >> 16) as u16,
                    (rp & 0xFF) as u8,
                    ((rp >> 8) & 0xFF) as u8,
                    &mut out,
                );
                write_pair(
                    r1,
                    nib4_1,
                    (w_y & 0xFFFF) as u16,
                    (w_y >> 16) as u16,
                    ((rp >> 16) & 0xFF) as u8,
                    (rp >> 24) as u8,
                    &mut out,
                );
            }
        }
    }
    out
}

struct EncodedExpert {
    delta_scale2: f32,
    res_beta: f32,
    row_bases: Vec<u8>,
    swizzled: Vec<u32>,
    norm_w2: f64,
    err2: f64,
}

fn encode_expert_e8_24_g16(
    w_rot: &[f32],
    n: usize,
    k: usize,
    cb: &E8Nvfp4Codebook,
    zero_code: u16,
    ue4m3_lut: &[f32; 128],
) -> EncodedExpert {
    let padded_n = (n + 15) & !15;
    let n_g16 = k / 16;
    let e8_cols = k / 8;

    let mut amax = 0.0f32;
    for &v in w_rot {
        amax = amax.max(v.abs());
    }
    let alpha_init = (amax / (112.0 * 2.8)).max(1e-30);
    let inv_alpha_28 = 1.0 / (alpha_init * 2.8);

    let mut row_bases = vec![0x38u8; padded_n];
    let mut codes = vec![zero_code; n * e8_cols];
    let mut d4 = vec![8u8; n * n_g16];
    let mut res = vec![0u8; n * e8_cols];
    let mut group_ideal = vec![0u8; n_g16];

    let mut s_ww = 0.0f64;
    let mut s_aa = 0.0f64;
    let mut s_ab = 0.0f64;
    let mut s_bb = 0.0f64;
    let mut s_wa = 0.0f64;
    let mut s_wb = 0.0f64;

    for r in 0..n {
        let row = &w_rot[r * k..(r + 1) * k];
        for (g, ideal_slot) in group_ideal.iter_mut().enumerate() {
            let grp = &row[g * 16..(g + 1) * 16];
            let mut g_max = 0.0f32;
            for &v in grp {
                g_max = g_max.max(v.abs());
            }
            *ideal_slot = f32_to_ue4m3(g_max * inv_alpha_28).clamp(1, 0x7E);
        }
        // Pick row modal base via median of group ideal UE4M3 bytes so >99% of groups
        // fall inside the unit-step `-6..+4` delta window.
        let mut sorted = group_ideal.clone();
        sorted.sort_unstable();
        let r_base = sorted[n_g16 / 2];
        row_bases[r] = r_base;

        for g in 0..n_g16 {
            let grp = &row[g * 16..(g + 1) * 16];
            let w0: [f32; 8] = [
                grp[0], grp[1], grp[2], grp[3], grp[4], grp[5], grp[6], grp[7],
            ];
            let w1: [f32; 8] = [
                grp[8], grp[9], grp[10], grp[11], grp[12], grp[13], grp[14], grp[15],
            ];

            let target_b = i32::from(group_ideal[g]);
            let mut center_nib = 8usize;
            let mut best_dist = i32::MAX;
            for nib in 0..16usize {
                let b = i32::from(d4_nib_to_ue4m3(nib as u8, r_base));
                let dist = (b - target_b).abs();
                if dist < best_dist {
                    best_dist = dist;
                    center_nib = nib;
                }
            }

            let lo_nib = center_nib.saturating_sub(1);
            let hi_nib = (center_nib + 1).min(15);

            let mut best_nib = center_nib as u8;
            let mut best_mse = f32::INFINITY;
            let mut best_c0 = zero_code;
            let mut best_c1 = zero_code;
            let mut best_q0 = [0.0f32; 8];
            let mut best_q1 = [0.0f32; 8];
            let mut best_ue = d4_nib_to_ue4m3(best_nib, r_base);

            for nib in lo_nib..=hi_nib {
                let ue = d4_nib_to_ue4m3(nib as u8, r_base);
                let s_g = alpha_init * ue4m3_lut[usize::from(ue)];
                let inv_s = 1.0 / s_g.max(1e-30);
                let x0 = [
                    w0[0] * inv_s,
                    w0[1] * inv_s,
                    w0[2] * inv_s,
                    w0[3] * inv_s,
                    w0[4] * inv_s,
                    w0[5] * inv_s,
                    w0[6] * inv_s,
                    w0[7] * inv_s,
                ];
                let x1 = [
                    w1[0] * inv_s,
                    w1[1] * inv_s,
                    w1[2] * inv_s,
                    w1[3] * inv_s,
                    w1[4] * inv_s,
                    w1[5] * inv_s,
                    w1[6] * inv_s,
                    w1[7] * inv_s,
                ];
                let (c0, q0) = cb.encode_conway_sloane_exact(&x0);
                let (c1, q1) = cb.encode_conway_sloane_exact(&x1);
                let mut mse = 0.0f32;
                for j in 0..8 {
                    let e0 = w0[j] - s_g * q0[j];
                    let e1 = w1[j] - s_g * q1[j];
                    mse += e0 * e0 + e1 * e1;
                }
                if mse < best_mse {
                    best_mse = mse;
                    best_nib = nib as u8;
                    best_c0 = c0;
                    best_c1 = c1;
                    best_q0 = q0;
                    best_q1 = q1;
                    best_ue = ue;
                }
            }

            let sc_u = ue4m3_lut[usize::from(best_ue)];
            let s_g = alpha_init * sc_u;
            let inv_res_s = 1.0 / (s_g * STAGE2_BETA_INIT).max(1e-30);
            let mut r0 = [0.0f32; 8];
            let mut r1 = [0.0f32; 8];
            for j in 0..8 {
                r0[j] = (w0[j] - s_g * best_q0[j]) * inv_res_s;
                r1[j] = (w1[j] - s_g * best_q1[j]) * inv_res_s;
            }
            let (rb0, u0) = encode_c241(&r0);
            let (rb1, u1) = encode_c241(&r1);

            d4[r * n_g16 + g] = best_nib;
            let e8_off = r * e8_cols + g * 2;
            codes[e8_off] = best_c0;
            codes[e8_off + 1] = best_c1;
            res[e8_off] = rb0;
            res[e8_off + 1] = rb1;

            let sc_d = f64::from(sc_u);
            for j in 0..8 {
                let wv0 = f64::from(w0[j]);
                let a0 = sc_d * f64::from(best_q0[j]);
                let b0 = sc_d * f64::from(u0[j]);
                s_ww += wv0 * wv0;
                s_aa += a0 * a0;
                s_ab += a0 * b0;
                s_bb += b0 * b0;
                s_wa += wv0 * a0;
                s_wb += wv0 * b0;

                let wv1 = f64::from(w1[j]);
                let a1 = sc_d * f64::from(best_q1[j]);
                let b1 = sc_d * f64::from(u1[j]);
                s_ww += wv1 * wv1;
                s_aa += a1 * a1;
                s_ab += a1 * b1;
                s_bb += b1 * b1;
                s_wa += wv1 * a1;
                s_wb += wv1 * b1;
            }
        }
    }

    // Closed-form 2x2 joint least-squares optimum for `(delta_scale2, res_beta)`.
    let det = s_aa * s_bb - s_ab * s_ab;
    let (c1, c2) = if det > 1e-24 && s_aa > 1e-24 {
        let c1 = (s_bb * s_wa - s_ab * s_wb) / det;
        let c2 = (s_aa * s_wb - s_ab * s_wa) / det;
        if c1.is_finite() && c1 > 0.0 && c2.is_finite() {
            (c1, c2)
        } else {
            let c1_fb = (s_wa / s_aa).max(1e-30);
            (c1_fb, 0.0)
        }
    } else if s_aa > 1e-24 {
        ((s_wa / s_aa).max(1e-30), 0.0)
    } else {
        (f64::from(alpha_init), 0.0)
    };
    let delta_scale2 = c1 as f32;
    let res_beta = (c2 / c1) as f32;
    let err2 = (s_ww - (c1 * s_wa + c2 * s_wb)).max(0.0);

    let swizzled = swizzle_e8_24_g16(&codes, &d4, &res, n, k, zero_code);
    EncodedExpert {
        delta_scale2,
        res_beta,
        row_bases,
        swizzled,
        norm_w2: s_ww,
        err2,
    }
}

struct EncodedProj {
    delta_scale2: Vec<f32>,
    res_beta: Vec<f32>,
    row_bases: Vec<u8>,
    swizzled: Vec<u32>,
    words_per_expert: usize,
    sqnr_db: f64,
}

#[allow(clippy::too_many_arguments)]
fn encode_projection_parallel(
    raw_experts: &[RawFp8ExpertProj],
    n_dim: usize,
    k_dim: usize,
    q_in: &BlockHadamardGauge,
    q_out: &BlockHadamardGauge,
    cb: &E8Nvfp4Codebook,
    zero_code: u16,
    fp8_lut: &[f32; 256],
    ue4m3_lut: &[f32; 128],
    threads: usize,
    verify_swizzle_e0: bool,
) -> Result<EncodedProj> {
    let words_per_e = words_per_expert_g16_res(n_dim, k_dim);
    let padded_n = (n_dim + 15) & !15;
    let num_e = raw_experts.len();
    let chunk_size = num_e.div_ceil(threads);

    let mut per_chunk: Vec<Result<Vec<(usize, EncodedExpert)>>> = Vec::new();
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        for chunk_idx in 0..threads {
            let start = chunk_idx * chunk_size;
            if start >= num_e {
                break;
            }
            let end = (start + chunk_size).min(num_e);
            handles.push(scope.spawn(move || -> Result<Vec<(usize, EncodedExpert)>> {
                let mut local = Vec::with_capacity(end - start);
                for (offset, raw) in raw_experts[start..end].iter().enumerate() {
                    let e = start + offset;
                    let w_f32 = dequantize_fp8_block128(
                        &raw.fp8_weights,
                        &raw.scale_inv,
                        n_dim,
                        k_dim,
                        fp8_lut,
                    );
                    let w_in = q_in.apply_rows_f32(&w_f32, n_dim)?;
                    let w_rot = q_out.apply_cols_f32(&w_in, k_dim)?;
                    let enc = encode_expert_e8_24_g16(&w_rot, n_dim, k_dim, cb, zero_code, ue4m3_lut);
                    if verify_swizzle_e0 && e == 0 {
                        let dec = decode_swizzled_e8_24_g16(
                            &enc.swizzled,
                            &enc.row_bases,
                            enc.delta_scale2,
                            enc.res_beta,
                            n_dim,
                            k_dim,
                            cb,
                            ue4m3_lut,
                        );
                        let mut dec_err2 = 0.0f64;
                        for (&a, &b) in w_rot.iter().zip(dec.iter()) {
                            let d = f64::from(a) - f64::from(b);
                            dec_err2 += d * d;
                        }
                        let ana_sqnr = 10.0 * (enc.norm_w2 / enc.err2.max(1e-30)).log10();
                        let dec_sqnr = 10.0 * (enc.norm_w2 / dec_err2.max(1e-30)).log10();
                        ensure!(
                            (ana_sqnr - dec_sqnr).abs() < 1e-3,
                            "swizzle self-check mismatch on expert 0: analytical={ana_sqnr:.4} dB vs decoded={dec_sqnr:.4} dB"
                        );
                    }
                    local.push((e, enc));
                }
                Ok(local)
            }));
        }
        for h in handles {
            let joined = h
                .join()
                .map_err(|_| anyhow::anyhow!("worker thread panicked during FQ4 encode"))?;
            per_chunk.push(joined);
        }
        Ok(())
    })?;

    let mut delta_scale2 = vec![0.0f32; num_e];
    let mut res_beta = vec![0.0f32; num_e];
    let mut row_bases = vec![0u8; num_e * padded_n];
    let mut swizzled = vec![0u32; num_e * words_per_e];
    let mut sum_w2 = 0.0f64;
    let mut sum_err2 = 0.0f64;

    for chunk_res in per_chunk {
        for (e, enc) in chunk_res? {
            delta_scale2[e] = enc.delta_scale2;
            res_beta[e] = enc.res_beta;
            row_bases[e * padded_n..(e + 1) * padded_n].copy_from_slice(&enc.row_bases);
            swizzled[e * words_per_e..(e + 1) * words_per_e].copy_from_slice(&enc.swizzled);
            sum_w2 += enc.norm_w2;
            sum_err2 += enc.err2;
        }
    }

    let sqnr_db = 10.0 * (sum_w2 / sum_err2.max(1e-30)).log10();
    Ok(EncodedProj {
        delta_scale2,
        res_beta,
        row_bases,
        swizzled,
        words_per_expert: words_per_e,
        sqnr_db,
    })
}

fn layer_seed(layer_idx: usize, salt: u64) -> u64 {
    0x5157_454E_3446_5134u64
        ^ ((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ salt.wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

fn write_u32_slice(w: &mut BufWriter<File>, data: &[u32]) -> Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn write_f32_slice(w: &mut BufWriter<File>, data: &[f32]) -> Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn write_proj_section(w: &mut BufWriter<File>, proj: &EncodedProj) -> Result<()> {
    write_f32_slice(w, &proj.delta_scale2)?;
    write_f32_slice(w, &proj.res_beta)?;
    w.write_all(&proj.row_bases)?;
    write_u32_slice(w, &proj.swizzled)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_layer_file(
    path: &Path,
    layer_idx: usize,
    w13_q_in_signs: &[u32],
    w1_q_out_signs: &[u32],
    w3_q_out_signs: &[u32],
    w2_q_in_signs: &[u32],
    w2_q_out_signs: &[u32],
    p_w1: &EncodedProj,
    p_w3: &EncodedProj,
    p_w2: &EncodedProj,
) -> Result<usize> {
    let mut header = [0u8; FQ4_QWEN4_HEADER_BYTES];
    header[0..4].copy_from_slice(&FQ4_QWEN4_MAGIC);
    let flags = FQ4_FLAG_HAS_RES | FQ4_FLAG_W13_Q_OUT | FQ4_FLAG_W2_Q_OUT;
    let fields = [
        FQ4_QWEN4_VERSION,
        layer_idx as u32,
        NUM_EXPERTS as u32,
        HIDDEN as u32,
        INTER as u32,
        SCALE_GROUP,
        flags,
        p_w1.words_per_expert as u32,
        p_w3.words_per_expert as u32,
        p_w2.words_per_expert as u32,
        w13_q_in_signs.len() as u32,
        w1_q_out_signs.len() as u32,
        w2_q_in_signs.len() as u32,
        w2_q_out_signs.len() as u32,
        0u32,
    ];
    for (idx, val) in fields.into_iter().enumerate() {
        let off = 4 + idx * 4;
        header[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    let tmp_path = path.with_extension("fq4.tmp");
    let file = File::create(&tmp_path)
        .with_context(|| format!("creating temporary sidecar {}", tmp_path.display()))?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
    writer.write_all(&header)?;
    write_u32_slice(&mut writer, w13_q_in_signs)?;
    write_u32_slice(&mut writer, w1_q_out_signs)?;
    write_u32_slice(&mut writer, w3_q_out_signs)?;
    write_u32_slice(&mut writer, w2_q_in_signs)?;
    write_u32_slice(&mut writer, w2_q_out_signs)?;
    write_proj_section(&mut writer, p_w1)?;
    write_proj_section(&mut writer, p_w3)?;
    write_proj_section(&mut writer, p_w2)?;
    writer.flush()?;
    let inner = writer.into_inner()?;
    let total_bytes = usize::try_from(inner.metadata()?.len())?;
    drop_page_cache(&inner);
    drop(inner);
    fs::rename(&tmp_path, path)?;
    Ok(total_bytes)
}

fn expected_layer_file_bytes() -> usize {
    let w13_words = words_per_expert_g16_res(INTER, HIDDEN);
    let w2_words = words_per_expert_g16_res(HIDDEN, INTER);
    let sign_bytes = (HIDDEN / 32 + 2 * (INTER / 32) + INTER / 32 + HIDDEN / 32) * 4;
    let w13_proj = NUM_EXPERTS * (4 + 4 + INTER + w13_words * 4);
    let w2_proj = NUM_EXPERTS * (4 + 4 + HIDDEN + w2_words * 4);
    FQ4_QWEN4_HEADER_BYTES + sign_bytes + 2 * w13_proj + w2_proj
}

fn main() -> Result<()> {
    let args = parse_args()?;
    fs::create_dir_all(&args.out_dir)
        .with_context(|| format!("creating output directory {}", args.out_dir.display()))?;

    let t_total = Instant::now();
    let cb = global_e8_codebook();
    let zero_code = cb
        .lookup_packed_word(0)
        .context("E8 codebook missing all-zero codeword")?;
    let fp8_lut = build_fp8_lut();
    let ue4m3_lut = build_ue4m3_lut();
    let mut cache = ShardCache::open(&args.fp8_dir)?;
    let expected_bytes = expected_layer_file_bytes();

    eprintln!(
        "Qwen4-35B-A3B FluxQuant-4 (3.25 bpw E8-24 @ sg=16) converter\n  fp8_dir: {}\n  out_dir: {}\n  layers:  {}..{}\n  threads: {}\n  target:  {:.2} MiB/layer ({:.2} GB across 40 layers)",
        args.fp8_dir.display(),
        args.out_dir.display(),
        args.layer_start,
        args.layer_end,
        args.threads,
        expected_bytes as f64 / (1024.0 * 1024.0),
        (expected_bytes as f64 * NUM_LAYERS as f64) / 1e9,
    );

    let mut layer_reports: BTreeMap<String, Value> = BTreeMap::new();
    let mut total_written_bytes = 0usize;
    let mut verified_once = false;

    for layer_idx in args.layer_start..args.layer_end {
        let out_path = args.out_dir.join(format!("layer_{layer_idx:02}.fq4"));
        if args.skip_existing
            && let Ok(meta) = fs::metadata(&out_path)
            && meta.len() as usize == expected_bytes
        {
            eprintln!("Layer {layer_idx:02}: skipped (already present, {expected_bytes} B)");
            total_written_bytes += expected_bytes;
            continue;
        }

        let t_layer = Instant::now();
        let raw_w1 = load_layer_fp8_proj(&mut cache, layer_idx, "gate_proj", INTER, HIDDEN)?;
        let raw_w3 = load_layer_fp8_proj(&mut cache, layer_idx, "up_proj", INTER, HIDDEN)?;
        let raw_w2 = load_layer_fp8_proj(&mut cache, layer_idx, "down_proj", HIDDEN, INTER)?;
        cache.release_all();

        let q_in_w13 = BlockHadamardGauge::try_new(
            HIDDEN,
            HADAMARD_BLOCK_128,
            HadamardSignMode::DeterministicRademacher,
            layer_seed(layer_idx, 1),
        )?;
        let q_out_w1 = BlockHadamardGauge::try_new(
            INTER,
            HADAMARD_BLOCK_128,
            HadamardSignMode::DeterministicRademacher,
            layer_seed(layer_idx, 2),
        )?;
        let q_out_w3 = BlockHadamardGauge::try_new(
            INTER,
            HADAMARD_BLOCK_128,
            HadamardSignMode::DeterministicRademacher,
            layer_seed(layer_idx, 3),
        )?;
        let q_in_w2 = BlockHadamardGauge::try_new(
            INTER,
            HADAMARD_BLOCK_128,
            HadamardSignMode::DeterministicRademacher,
            layer_seed(layer_idx, 4),
        )?;
        let q_out_w2 = BlockHadamardGauge::try_new(
            HIDDEN,
            HADAMARD_BLOCK_128,
            HadamardSignMode::DeterministicRademacher,
            layer_seed(layer_idx, 5),
        )?;

        let verify_now = !verified_once;
        let p_w1 = encode_projection_parallel(
            &raw_w1,
            INTER,
            HIDDEN,
            &q_in_w13,
            &q_out_w1,
            cb,
            zero_code,
            &fp8_lut,
            &ue4m3_lut,
            args.threads,
            verify_now,
        )?;
        let p_w3 = encode_projection_parallel(
            &raw_w3,
            INTER,
            HIDDEN,
            &q_in_w13,
            &q_out_w3,
            cb,
            zero_code,
            &fp8_lut,
            &ue4m3_lut,
            args.threads,
            verify_now,
        )?;
        let p_w2 = encode_projection_parallel(
            &raw_w2,
            HIDDEN,
            INTER,
            &q_in_w2,
            &q_out_w2,
            cb,
            zero_code,
            &fp8_lut,
            &ue4m3_lut,
            args.threads,
            verify_now,
        )?;
        verified_once = true;

        let written = write_layer_file(
            &out_path,
            layer_idx,
            &q_in_w13.signs_bitmask_u32(),
            &q_out_w1.signs_bitmask_u32(),
            &q_out_w3.signs_bitmask_u32(),
            &q_in_w2.signs_bitmask_u32(),
            &q_out_w2.signs_bitmask_u32(),
            &p_w1,
            &p_w3,
            &p_w2,
        )?;
        ensure!(
            written == expected_bytes,
            "layer {layer_idx} wrote {written} B, expected {expected_bytes} B"
        );
        total_written_bytes += written;

        let secs = t_layer.elapsed().as_secs_f64();
        let weights_per_layer = (3 * NUM_EXPERTS * INTER * HIDDEN) as f64;
        let mwps = weights_per_layer / (secs * 1e6);
        eprintln!(
            "Layer {layer_idx:02}: w1={:.2} dB  w3={:.2} dB  w2={:.2} dB | {:.2} MiB | {:.2}s ({:.1}M w/s)",
            p_w1.sqnr_db,
            p_w3.sqnr_db,
            p_w2.sqnr_db,
            written as f64 / (1024.0 * 1024.0),
            secs,
            mwps,
        );
        layer_reports.insert(
            format!("{layer_idx:02}"),
            json!({
                "file": format!("layer_{layer_idx:02}.fq4"),
                "bytes": written,
                "w1_sqnr_db": p_w1.sqnr_db,
                "w3_sqnr_db": p_w3.sqnr_db,
                "w2_sqnr_db": p_w2.sqnr_db,
                "elapsed_secs": secs,
            }),
        );
    }

    let manifest = json!({
        "format": "qwen4-35b-a3b-fq4-e8f16-res",
        "version": FQ4_QWEN4_VERSION,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INTER,
        "num_experts": NUM_EXPERTS,
        "num_layers": NUM_LAYERS,
        "scale_group": SCALE_GROUP,
        "has_res": true,
        "bpw": 3.25,
        "source_fp8_dir": args.fp8_dir.display().to_string(),
        "total_bytes": total_written_bytes,
        "elapsed_secs": t_total.elapsed().as_secs_f64(),
        "layers": layer_reports,
    });
    let manifest_path = args.out_dir.join("fq4_manifest.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;

    eprintln!(
        "Done in {:.1}s: wrote {:.2} GB to {} (set ATLAS_QWEN4_FQ4_MOE_DIR={})",
        t_total.elapsed().as_secs_f64(),
        total_written_bytes as f64 / 1e9,
        args.out_dir.display(),
        args.out_dir.display(),
    );
    Ok(())
}
