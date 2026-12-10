// SPDX-License-Identifier: AGPL-3.0-only

//! GPU-Accelerated Zero-Pruning (`288/288` experts = `0%` pruning) Matrix-Gauge `DFloat4`
//! (`fq4_dfloat4_moe_sm121`) + Lossless BF16/F32 Spine Converter for `GLM-5.3-Flash` (`320B`)
//! on 1x NVIDIA DGX Spark (`119.7 GiB` UMA).
//!
//! Streams upstream `zai-org/GLM-5.3-Flash` (`62` shards, `328.33 GB` `[128, 128]` block-scaled
//! `F8_E4M3` + `BF16` + `F32`) in shard-locality order so every shard is downloaded at most once,
//! immediately dropping Linux page cache (`POSIX_FADV_DONTNEED`) so GB10 unified memory stays clean.
//!
//! Outputs into `/home/flocka/models/GLM-5.3-Flash-FQ4/`:
//!   1. `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`
//!   2. `spine/spine-global.safetensors` + `spine/spine-layer-{00..44}.safetensors` (`~17.8 GB`
//!      exact BF16/F32 non-routed-expert KDA + DSA + mHC + Dense FFN + SharedExperts + Routers)
//!   3. `fq4-k288/manifest.json` + `fq4-k288/layers/layer-{03..44}.safetensors` (`42` MoE layers,
//!      `288/288` routed experts, 4096-byte page-aligned `[w1 | w3 | w2]` `DFloat4` bundles).

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use atlas_quant::dfloat4::{
    DFLOAT4_E2M1_LUT_LEN, DFLOAT4_PAIR_SYMBOLS, DFLOAT4_SCALE_LUT_LEN, DFLOAT4_SCALE_SYMBOLS,
    DFloat4Codebook, DFloat4Tensor, NvFp4Tensor, collect_dfloat4_frequencies,
};
use atlas_quant::e8_nvfp4::global_e8_codebook;
use atlas_quant::fluxquant4_zero_prune::{
    BlockHadamardGauge, HADAMARD_BLOCK_128, HadamardSignMode,
};
use serde_json::{Value, json};

const NUM_LAYERS: usize = 45;
const FIRST_MOE_LAYER: usize = 3;
const NUM_EXPERTS: usize = 288;
const HIDDEN: usize = 4096;
const INTER: usize = 2048;
const DF4_MAX_TILE_WORDS_KERNEL: u16 = 3168;
const PAGE_ALIGN_WORDS: usize = 1024; // 1024 * 4B = 4096B NVMe page alignment

// SAFETY: Matches `fq4_gpu_encode_dfloat4_fp8_blk128` and `fq4_gpu_pack_dfloat4_batch` C ABI.
unsafe extern "C" {
    fn fq4_gpu_encode_dfloat4_fp8_blk128(
        h_w_fp8: *const u8,
        h_scale_inv: *const f32,
        h_q_in_signs: *const u32,
        h_q_out_signs: *const u32,
        h_out_packed_e2m1: *mut u8,
        h_out_scales_ue4m3: *mut u8,
        h_tensor_scales: *mut f32,
        h_stats_out: *mut f64,
        e: u32,
        n: u32,
        k: u32,
        k_div: f32,
        lam_rel: f32,
        vp_blend: f32,
    ) -> i32;

    fn fq4_gpu_pack_dfloat4_batch(
        h_packed_e2m1: *const u8,
        h_scales_ue4m3: *const u8,
        h_e2m1_lsb: *const u16,
        h_e2m1_len: *const u8,
        h_sc_lsb: *const u16,
        h_sc_len: *const u8,
        h_row_bases: *mut u8,
        h_tile_headers: *mut u8,
        h_tile_words: *mut u32,
        b_e: u32,
        n: u32,
        k: u32,
        tile_k: u32,
    ) -> i32;

    fn fq4_gpu_encode_e8f16_fp8_blk128(
        h_w_fp8: *const u8,
        h_scale_inv: *const f32,
        h_q_in_signs: *const u32,
        h_q_out_signs: *const u32,
        h_hash_keys: *const u32,
        h_hash_codes: *const u16,
        h_u_packed_f16: *const u16,
        h_hdiag_f32: *const f32,
        h_hess_blk_f32: *const f32,
        h_out_swizzled: *mut u32,
        h_out_row_bases: *mut u8,
        h_tensor_scales: *mut f32,
        h_eora_l_fp8: *mut u8,
        h_eora_l_scales: *mut f32,
        h_eora_r_fp8: *mut u8,
        h_eora_r_scales: *mut f32,
        h_stats_out: *mut f64,
        zero_code: u16,
        e: u32,
        n: u32,
        k: u32,
        r: u32,
        seed: u64,
    ) -> i32;

    fn fq4_gpu_build_w13_rot_hessian(
        h_x_bf16: *const u16,
        h_qin_signs: *const u32,
        h_out_hess_blks: *mut f32,
        t_cal: u32,
        k: u32,
    ) -> i32;

    fn fq4_gpu_build_w2_rot_hessian(
        h_x_bf16: *const u16,
        h_w1_fp8: *const u8,
        h_w1_sinv: *const f32,
        h_w3_fp8: *const u8,
        h_w3_sinv: *const f32,
        h_w2_qin_signs: *const u32,
        h_out_hess_blks: *mut f32,
        t_cal: u32,
        e: u32,
        i_dim: u32,
        k: u32,
    ) -> i32;

    fn fq4_gpu_score_hessian_norms_fp8_blk128(
        h_w_fp8: *const u8,
        h_scale_inv: *const f32,
        h_q_in_signs: *const u32,
        h_q_out_signs: *const u32,
        h_hess_blks: *const f32,
        h_out_expert_hw2: *mut f64,
        e: u32,
        n: u32,
        k: u32,
    ) -> i32;

    fn fq4_gpu_encode_e8_nested_fp8_blk128(
        h_w_fp8: *const u8,
        h_scale_inv: *const f32,
        h_q_in_signs: *const u32,
        h_q_out_signs: *const u32,
        h_hash_keys: *const u32,
        h_hash_codes: *const u16,
        h_ldlq_u_f16: *const u16,
        h_ldlq_hdiag: *const f32,
        h_hess_blks: *const f32,
        h_expert_res_mask: *const u8,
        h_out_swizzled: *mut u32,
        h_out_row_bases: *mut u8,
        h_tensor_scales: *mut f32,
        h_res_betas: *mut f32,
        h_stats_out: *mut f64,
        zero_code: u16,
        e: u32,
        n: u32,
        k: u32,
        enable_res: u32,
    ) -> i32;

    fn fq4_gpu_build_w13_full_hessian(
        h_x_bf16: *const u16,
        h_qin_signs: *const u32,
        h_out_hfull: *mut f32,
        t_cal: u32,
        k: u32,
    ) -> i32;

    fn fq4_gpu_build_w2_full_hessian(
        h_x_bf16: *const u16,
        h_w1_fp8: *const u8,
        h_w1_sinv: *const f32,
        h_w3_fp8: *const u8,
        h_w3_sinv: *const f32,
        h_w2_qin_signs: *const u32,
        h_out_hfull: *mut f32,
        t_cal: u32,
        e: u32,
        i_dim: u32,
        k: u32,
    ) -> i32;

    fn fq4_gpu_factor_full_hessian(
        h_hfull: *const f32,
        h_out_u: *mut f32,
        h_out_d: *mut f32,
        k: u32,
        rel_damp: f64,
    ) -> i32;

    fn fq4_gpu_encode_e8_nested_full_ldlq_fp8_blk128(
        h_w_fp8: *const u8,
        h_scale_inv: *const f32,
        h_q_in_signs: *const u32,
        h_q_out_signs: *const u32,
        h_hash_keys: *const u32,
        h_hash_codes: *const u16,
        h_full_u_f32: *const f32,
        h_full_hdiag: *const f32,
        h_full_hess: *const f32,
        h_expert_res_mask: *const u8,
        h_out_swizzled: *mut u32,
        h_out_row_bases: *mut u8,
        h_tensor_scales: *mut f32,
        h_res_betas: *mut f32,
        h_stats_out: *mut f64,
        zero_code: u16,
        e: u32,
        n: u32,
        k: u32,
        enable_res: u32,
    ) -> i32;
}

#[cfg(target_os = "linux")]
fn drop_file_page_cache(file: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    // SAFETY: `file` is a valid open file descriptor; `POSIX_FADV_DONTNEED = 4` drops clean
    // page-cache pages so GB10 unified memory is preserved for GPU allocations.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, 4);
    }
}

#[cfg(not(target_os = "linux"))]
fn drop_file_page_cache(_file: &File) {}

#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn f32_to_bf16_bits_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return 0x7FC0; // canonical quiet NaN
    }
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[inline]
fn f32_to_f16_bits_rne(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let frac = b & 0x007F_FFFF;
    if exp == 255 {
        return sign | if frac != 0 { 0x7E00 } else { 0x7C00 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7C00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let half_bit = 1u32 << (shift - 1);
        let odd_bit = (m >> shift) & 1;
        let rounded = (m + half_bit - 1 + odd_bit) >> shift;
        return sign | (rounded as u16);
    }
    let half_bit = 0x1000u32;
    let odd_bit = (frac >> 13) & 1;
    let mut m = (frac + half_bit - 1 + odd_bit) >> 13;
    let mut e = h_exp as u16;
    if m >= 0x0400 {
        m = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
    }
    sign | (e << 10) | (m as u16)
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

fn dequant_fp8_blk128_to_bf16_bytes(
    fp8: &[u8],
    scale_inv_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    ensure!(
        fp8.len() == rows * cols,
        "FP8 matrix byte len {} != {}x{}",
        fp8.len(),
        rows,
        cols
    );
    let r_blks = rows.div_ceil(128);
    let c_blks = cols.div_ceil(128);
    ensure!(
        scale_inv_bytes.len() == r_blks * c_blks * 4,
        "FP8 scale_inv byte len {} != {}x{}x4",
        scale_inv_bytes.len(),
        r_blks,
        c_blks
    );
    let scales: Vec<f32> = scale_inv_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut lut = [0.0f32; 256];
    for (b, slot) in lut.iter_mut().enumerate() {
        *slot = decode_fp8_e4m3fn(b as u8);
    }

    let mut out = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        let rb = r >> 7;
        let fp8_row = &fp8[r * cols..(r + 1) * cols];
        let out_row = &mut out[r * cols * 2..(r + 1) * cols * 2];
        for cb in 0..c_blks {
            let sc = scales[rb * c_blks + cb];
            let c_start = cb * 128;
            let c_end = (c_start + 128).min(cols);
            for c in c_start..c_end {
                let bits = f32_to_bf16_bits_rne(lut[usize::from(fp8_row[c])] * sc);
                let dst = (c * 2)..(c * 2 + 2);
                out_row[dst].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    Ok(out)
}

fn bf16_bytes_to_f32_bytes(src: &[u8]) -> Result<Vec<u8>> {
    ensure!(src.len().is_multiple_of(2), "unaligned BF16 buffer");
    let mut out = Vec::with_capacity(src.len() * 2);
    for c in src.chunks_exact(2) {
        let v = bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn canonical_lsb_codes(code_lens: &[u8]) -> (Vec<u16>, Vec<u8>) {
    let mut active: Vec<(u8, usize)> = code_lens
        .iter()
        .enumerate()
        .filter_map(|(sym, &len)| (len > 0).then_some((len, sym)))
        .collect();
    let mut lsb = vec![0u16; code_lens.len()];
    let lens = code_lens.to_vec();
    if active.len() <= 1 {
        return (lsb, lens);
    }
    active.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut msb_code: u32 = 0;
    let mut prev_len: u8 = 0;
    for (len, sym) in active {
        msb_code <<= len - prev_len;
        lsb[sym] = (msb_code as u16).reverse_bits() >> (16 - len);
        msb_code += 1;
        prev_len = len;
    }
    (lsb, lens)
}

#[derive(Debug, Clone)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    offsets: (u64, u64),
}

struct ShardReader {
    file: File,
    data_base: u64,
    tensors: HashMap<String, TensorInfo>,
}

impl ShardReader {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut lb = [0u8; 8];
        file.read_exact(&mut lb)?;
        let hlen = u64::from_le_bytes(lb) as usize;
        let mut hb = vec![0u8; hlen];
        file.read_exact(&mut hb)?;
        let root: Value = serde_json::from_slice(&hb)?;
        let obj = root.as_object().context("safetensors header not object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().context("dtype")?.to_string();
            let shape = v["shape"]
                .as_array()
                .context("shape")?
                .iter()
                .map(|x| x.as_u64().map(|u| u as usize).context("dim"))
                .collect::<Result<Vec<_>>>()?;
            let offs = v["data_offsets"].as_array().context("offsets")?;
            tensors.insert(
                k.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    offsets: (
                        offs[0].as_u64().context("s")?,
                        offs[1].as_u64().context("e")?,
                    ),
                },
            );
        }
        Ok(Self {
            file,
            data_base: 8 + hlen as u64,
            tensors,
        })
    }

    fn read_tensor(&mut self, name: &str) -> Result<(TensorInfo, Vec<u8>)> {
        let info = self
            .tensors
            .get(name)
            .cloned()
            .with_context(|| format!("missing tensor {name}"))?;
        let len = (info.offsets.1 - info.offsets.0) as usize;
        let mut buf = vec![0u8; len];
        self.file
            .seek(SeekFrom::Start(self.data_base + info.offsets.0))?;
        self.file.read_exact(&mut buf)?;
        Ok((info, buf))
    }

    fn read_into(&mut self, name: &str, dst: &mut [u8]) -> Result<()> {
        let info = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let len = (info.offsets.1 - info.offsets.0) as usize;
        ensure!(
            len == dst.len(),
            "{name}: len {len} != expected {}",
            dst.len()
        );
        self.file
            .seek(SeekFrom::Start(self.data_base + info.offsets.0))?;
        self.file.read_exact(dst)?;
        Ok(())
    }
}

struct MultiShardSet {
    readers: HashMap<String, ShardReader>,
    weight_map: HashMap<String, String>,
}

impl MultiShardSet {
    fn open(
        shard_paths: &HashMap<String, PathBuf>,
        weight_map: &HashMap<String, String>,
    ) -> Result<Self> {
        let mut readers = HashMap::with_capacity(shard_paths.len());
        for (sname, spath) in shard_paths {
            readers.insert(sname.clone(), ShardReader::open(spath)?);
        }
        Ok(Self {
            readers,
            weight_map: weight_map.clone(),
        })
    }

    fn read_tensor(&mut self, key: &str) -> Result<(TensorInfo, Vec<u8>)> {
        let sname = self
            .weight_map
            .get(key)
            .with_context(|| format!("key {key} not in model.safetensors.index.json"))?;
        let rdr = self
            .readers
            .get_mut(sname)
            .with_context(|| format!("shard {sname} not opened for {key}"))?;
        rdr.read_tensor(key)
    }

    fn read_into(&mut self, key: &str, dst: &mut [u8]) -> Result<()> {
        let sname = self
            .weight_map
            .get(key)
            .with_context(|| format!("key {key} not in model.safetensors.index.json"))?;
        let rdr = self
            .readers
            .get_mut(sname)
            .with_context(|| format!("shard {sname} not opened for {key}"))?;
        rdr.read_into(key, dst)
    }

    fn drop_page_caches(&self) {
        for rdr in self.readers.values() {
            drop_file_page_cache(&rdr.file);
        }
    }
}

struct StEntry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_safetensors_with_format(
    path: &Path,
    entries: &[StEntry],
    page_align_bundles: bool,
    format_tag: &str,
) -> Result<u64> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut cursor: usize = 0;
    let mut offsets = Vec::with_capacity(entries.len());
    for e in entries {
        let align = if page_align_bundles && e.name == "expert_bundles_u32" {
            4096
        } else {
            16
        };
        cursor = cursor.next_multiple_of(align);
        let s = cursor;
        let end = s + e.bytes.len();
        offsets.push((s, end));
        cursor = end.next_multiple_of(16);
    }

    let mut header_map = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("format".to_string(), Value::String(format_tag.to_string()));
    header_map.insert("__metadata__".to_string(), Value::Object(meta));
    for (e, &(s, end)) in entries.iter().zip(offsets.iter()) {
        let mut t = serde_json::Map::new();
        t.insert("dtype".to_string(), Value::String(e.dtype.to_string()));
        t.insert(
            "shape".to_string(),
            Value::Array(e.shape.iter().map(|&d| Value::from(d)).collect()),
        );
        t.insert("data_offsets".to_string(), json!([s, end]));
        header_map.insert(e.name.clone(), Value::Object(t));
    }
    let mut hbytes = serde_json::to_vec(&Value::Object(header_map))?;
    let total_prefix = 8 + hbytes.len();
    let prefix_align = if page_align_bundles { 4096 } else { 64 };
    let pad = total_prefix.next_multiple_of(prefix_align) - total_prefix;
    hbytes.resize(hbytes.len() + pad, b' ');

    let tmp_path = path.with_extension("safetensors.tmp");
    let file = File::create(&tmp_path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    w.write_all(&(hbytes.len() as u64).to_le_bytes())?;
    w.write_all(&hbytes)?;

    let mut written: usize = 0;
    for (e, &(s, _)) in entries.iter().zip(offsets.iter()) {
        if s > written {
            w.write_all(&vec![0u8; s - written])?;
            written = s;
        }
        w.write_all(&e.bytes)?;
        written += e.bytes.len();
        let post = written.next_multiple_of(16);
        if post > written {
            w.write_all(&vec![0u8; post - written])?;
            written = post;
        }
    }
    w.flush()?;
    let inner = w
        .into_inner()
        .map_err(|e| anyhow::anyhow!("flush writer: {e}"))?;
    drop_file_page_cache(&inner);
    drop(inner);
    fs::rename(&tmp_path, path)?;
    Ok(fs::metadata(path)?.len())
}

fn write_safetensors(path: &Path, entries: &[StEntry], page_align_bundles: bool) -> Result<u64> {
    write_safetensors_with_format(path, entries, page_align_bundles, "glm53-fq4-df4-k288")
}

fn fetch_single_remote_tensor(shard_name: &str, tensor_key: &str) -> Result<Vec<u8>> {
    let py = format!(
        r#"
import json, struct, sys, time, urllib.request
url = "https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/{shard_name}"
key = {tensor_key:?}
def open_retry(u, rng):
    for a in range(10):
        try:
            rq = urllib.request.Request(u, headers={{"Range": rng, "User-Agent": "flux-engine/1.3"}})
            with urllib.request.urlopen(rq, timeout=45) as r:
                return r.read(), r.geturl()
        except Exception:
            if a == 9: raise
            time.sleep(2.0 * (a + 1))
raw8, final_url = open_retry(url, "bytes=0-7")
hlen = struct.unpack("<Q", raw8)[0]
hraw, _ = open_retry(final_url, f"bytes=8-{{8 + hlen - 1}}")
hdr = json.loads(hraw)
s, e = hdr[key]["data_offsets"]
base = 8 + hlen
data, _ = open_retry(final_url, f"bytes={{base + s}}-{{base + e - 1}}")
sys.stdout.buffer.write(data)
"#
    );
    let out = Command::new("python3").arg("-c").arg(&py).output()?;
    ensure!(
        out.status.success(),
        "failed remote range read of {tensor_key} from {shard_name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(out.stdout)
}

fn download_glm53_shard(shard_name: &str, cache_dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(cache_dir)?;
    let out_path = cache_dir.join(shard_name);
    if out_path.is_file() && fs::metadata(&out_path)?.len() > 100_000_000 {
        return Ok(out_path);
    }
    let py = format!(
        r#"
import concurrent.futures, os, time, urllib.request
url = "https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/{shard_name}"
out_path = {out_path:?}
tmp_path = out_path + ".part"
for outer in range(8):
    try:
        req0 = urllib.request.Request(url, headers={{"Range": "bytes=0-0", "User-Agent": "flux-engine/1.3"}})
        with urllib.request.urlopen(req0, timeout=30) as r:
            total = int(r.headers["Content-Range"].split("/")[-1])
            final_url = r.geturl()
        break
    except Exception:
        if outer == 7: raise
        time.sleep(3.0 * (outer + 1))
with open(tmp_path, "wb") as f:
    f.truncate(total)
chunk = 16 * 1024 * 1024
ranges = [(s, min(s + chunk - 1, total - 1)) for s in range(0, total, chunk)]
def fw(rng):
    s, e = rng
    for att in range(15):
        try:
            rq = urllib.request.Request(final_url, headers={{"Range": f"bytes={{s}}-{{e}}", "User-Agent": "flux-engine/1.3"}})
            data = urllib.request.urlopen(rq, timeout=60).read()
            if len(data) != e - s + 1: raise RuntimeError("short")
            fd = os.open(tmp_path, os.O_WRONLY)
            try:
                os.pwrite(fd, data, s)
            finally:
                os.close(fd)
            return
        except Exception:
            if att == 14: raise
            time.sleep(min(2.0 * (att + 1), 15.0))
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    list(ex.map(fw, ranges))
fd = os.open(tmp_path, os.O_RDONLY)
try:
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
finally:
    os.close(fd)
os.replace(tmp_path, out_path)
"#
    );
    let status = Command::new("python3").arg("-c").arg(&py).status()?;
    ensure!(status.success(), "failed downloading {shard_name}");
    Ok(out_path)
}

fn build_layer_spine(layer: usize, set: &mut MultiShardSet, out_path: &Path) -> Result<u64> {
    let root = format!("model.language_model.layers.{layer}");
    let mut entries = Vec::with_capacity(32);

    let read_bf16_as_f32 =
        |set: &mut MultiShardSet, key: &str, expected: &[usize]| -> Result<StEntry> {
            let (info, raw) = set.read_tensor(key)?;
            ensure!(
                info.shape == expected,
                "{key} shape {:?} != {expected:?}",
                info.shape
            );
            let bytes = match info.dtype.as_str() {
                "BF16" => bf16_bytes_to_f32_bytes(&raw)?,
                "F32" => raw,
                other => bail!("{key}: unexpected dtype {other}"),
            };
            Ok(StEntry {
                name: key.to_string(),
                dtype: "F32",
                shape: expected.to_vec(),
                bytes,
            })
        };

    let read_exact_bf16 =
        |set: &mut MultiShardSet, key: &str, expected: &[usize]| -> Result<StEntry> {
            let (info, raw) = set.read_tensor(key)?;
            ensure!(
                info.dtype == "BF16" && info.shape == expected,
                "{key}: got {} {:?}, expected BF16 {expected:?}",
                info.dtype,
                info.shape
            );
            Ok(StEntry {
                name: key.to_string(),
                dtype: "BF16",
                shape: expected.to_vec(),
                bytes: raw,
            })
        };

    let read_fp8_as_bf16 =
        |set: &mut MultiShardSet, key: &str, rows: usize, cols: usize| -> Result<StEntry> {
            let (info, fp8) = set.read_tensor(key)?;
            ensure!(
                info.dtype == "F8_E4M3" && info.shape == [rows, cols],
                "{key}: got {} {:?}, expected F8_E4M3 [{rows}, {cols}]",
                info.dtype,
                info.shape
            );
            let sc_key = format!("{key}_scale_inv");
            let (sinfo, sbytes) = set.read_tensor(&sc_key)?;
            ensure!(
                sinfo.dtype == "F32" && sinfo.shape == [rows / 128, cols / 128],
                "{sc_key}: got {} {:?}",
                sinfo.dtype,
                sinfo.shape
            );
            let bf16_bytes = dequant_fp8_blk128_to_bf16_bytes(&fp8, &sbytes, rows, cols)?;
            Ok(StEntry {
                name: key.to_string(),
                dtype: "BF16",
                shape: vec![rows, cols],
                bytes: bf16_bytes,
            })
        };

    entries.push(read_bf16_as_f32(
        set,
        &format!("{root}.input_layernorm.weight"),
        &[4096],
    )?);
    entries.push(read_bf16_as_f32(
        set,
        &format!("{root}.post_attention_layernorm.weight"),
        &[4096],
    )?);

    for branch in ["attn", "ffn"] {
        entries.push(read_bf16_as_f32(
            set,
            &format!("{root}.hc_{branch}_base"),
            &[24],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{root}.hc_{branch}_fn"),
            &[24, 16_384],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{root}.hc_{branch}_scale"),
            &[3],
        )?);
    }

    let attn = format!("{root}.self_attn");
    if layer % 4 == 3 {
        // DSA sparse-attention layer
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{attn}.q_a_proj.weight"),
            1536,
            4096,
        )?);
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{attn}.q_b_proj.weight"),
            16_384,
            1536,
        )?);
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{attn}.kv_a_proj_with_mqa.weight"),
            512,
            4096,
        )?);
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{attn}.o_proj.weight"),
            4096,
            16_384,
        )?);
        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.indexer.wq_b.weight"),
            &[4096, 1536],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{attn}.q_a_layernorm.weight"),
            &[1536],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{attn}.kv_a_layernorm.weight"),
            &[512],
        )?);
        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.kv_b_proj.weight"),
            &[32_768, 512],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{attn}.indexer.weights_proj.weight"),
            &[32, 4096],
        )?);
        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.indexer.wk.weight"),
            &[128, 4096],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{attn}.indexer.k_norm.weight"),
            &[128],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{attn}.indexer.k_norm.bias"),
            &[128],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{attn}.indexer.index_kpool_compress_ape"),
            &[4, 128],
        )?);
        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.indexer.index_kpool_compress_gate"),
            &[128, 4096],
        )?);
    } else {
        // KDA gated-delta-net linear-attention layer: fuse [q_proj; k_proj; v_proj] and [q_conv1d; k_conv1d; v_conv1d]
        let q_w = read_exact_bf16(set, &format!("{attn}.q_proj.weight"), &[8192, 4096])?;
        let k_w = read_exact_bf16(set, &format!("{attn}.k_proj.weight"), &[8192, 4096])?;
        let v_w = read_exact_bf16(set, &format!("{attn}.v_proj.weight"), &[8192, 4096])?;
        let mut qkv_bytes = Vec::with_capacity(q_w.bytes.len() * 3);
        qkv_bytes.extend_from_slice(&q_w.bytes);
        qkv_bytes.extend_from_slice(&k_w.bytes);
        qkv_bytes.extend_from_slice(&v_w.bytes);
        entries.push(StEntry {
            name: format!("{attn}.qkv_proj.weight"),
            dtype: "BF16",
            shape: vec![24_576, 4096],
            bytes: qkv_bytes,
        });

        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.o_proj.weight"),
            &[4096, 8192],
        )?);

        // Fold `A_log` -> `-exp(A_log)` once so runtime binds zero-copy F32!
        let a_raw = read_bf16_as_f32(set, &format!("{attn}.A_log"), &[64])?;
        let mut a_folded = Vec::with_capacity(64 * 4);
        for c in a_raw.bytes.chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            a_folded.extend_from_slice(&(-v.exp()).to_le_bytes());
        }
        entries.push(StEntry {
            name: format!("{attn}.A_log_folded"),
            dtype: "F32",
            shape: vec![64],
            bytes: a_folded,
        });

        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.b_proj.weight"),
            &[64, 4096],
        )?);

        let qc = read_bf16_as_f32(set, &format!("{attn}.q_conv1d.weight"), &[8192, 1, 4])?;
        let kc = read_bf16_as_f32(set, &format!("{attn}.k_conv1d.weight"), &[8192, 1, 4])?;
        let vc = read_bf16_as_f32(set, &format!("{attn}.v_conv1d.weight"), &[8192, 1, 4])?;
        let mut conv_bytes = Vec::with_capacity(qc.bytes.len() * 3);
        conv_bytes.extend_from_slice(&qc.bytes);
        conv_bytes.extend_from_slice(&kc.bytes);
        conv_bytes.extend_from_slice(&vc.bytes);
        entries.push(StEntry {
            name: format!("{attn}.conv1d.weight"),
            dtype: "F32",
            shape: vec![24_576, 1, 4],
            bytes: conv_bytes,
        });

        entries.push(read_bf16_as_f32(set, &format!("{attn}.dt_bias"), &[8192])?);
        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.f_a_proj.weight"),
            &[128, 4096],
        )?);
        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.f_b_proj.weight"),
            &[8192, 128],
        )?);
        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.g_a_proj.weight"),
            &[128, 4096],
        )?);
        entries.push(read_exact_bf16(
            set,
            &format!("{attn}.g_b_proj.weight"),
            &[8192, 128],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{attn}.o_norm.weight"),
            &[128],
        )?);
    }

    let mlp = format!("{root}.mlp");
    if layer < FIRST_MOE_LAYER {
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{mlp}.gate_proj.weight"),
            12_288,
            4096,
        )?);
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{mlp}.up_proj.weight"),
            12_288,
            4096,
        )?);
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{mlp}.down_proj.weight"),
            4096,
            12_288,
        )?);
    } else {
        entries.push(read_bf16_as_f32(
            set,
            &format!("{mlp}.gate.weight"),
            &[288, 4096],
        )?);
        entries.push(read_bf16_as_f32(
            set,
            &format!("{mlp}.gate.e_score_correction_bias"),
            &[288],
        )?);
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{mlp}.shared_experts.gate_proj.weight"),
            2048,
            4096,
        )?);
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{mlp}.shared_experts.up_proj.weight"),
            2048,
            4096,
        )?);
        entries.push(read_fp8_as_bf16(
            set,
            &format!("{mlp}.shared_experts.down_proj.weight"),
            4096,
            2048,
        )?);
    }

    write_safetensors(out_path, &entries, false)
}

struct EncodedProjDf4 {
    e2m1_lut: Vec<u16>,
    scale_lut: Vec<u16>,
    expert_delta_scale2: Vec<f32>,
    expert_row_bases: Vec<u8>,
    expert_tile_headers_raw: Vec<u8>,
    per_expert_streams: Vec<Vec<u32>>,
    q_in_signs: Vec<u32>,
    q_out_signs: Vec<u32>,
    n: usize,
    n_tiles: usize,
    k_tiles: usize,
    sqnr_db: f64,
    meta_bytes: usize,
    stream_bytes: usize,
}

struct RawMoeLayerFp8 {
    w1_fp8: Vec<u8>,
    w1_sinv: Vec<f32>,
    w3_fp8: Vec<u8>,
    w3_sinv: Vec<f32>,
    w2_fp8: Vec<u8>,
    w2_sinv: Vec<f32>,
}

fn load_layer_routed_fp8(set: &mut MultiShardSet, layer: usize) -> Result<RawMoeLayerFp8> {
    let w13_b = INTER * HIDDEN;
    let s13_f = (INTER / 128) * (HIDDEN / 128);
    let w2_b = HIDDEN * INTER;
    let s2_f = (HIDDEN / 128) * (INTER / 128);

    let mut w1_fp8 = vec![0u8; NUM_EXPERTS * w13_b];
    let mut w1_sinv = vec![0.0f32; NUM_EXPERTS * s13_f];
    let mut w3_fp8 = vec![0u8; NUM_EXPERTS * w13_b];
    let mut w3_sinv = vec![0.0f32; NUM_EXPERTS * s13_f];
    let mut w2_fp8 = vec![0u8; NUM_EXPERTS * w2_b];
    let mut w2_sinv = vec![0.0f32; NUM_EXPERTS * s2_f];

    let mut sb13 = vec![0u8; s13_f * 4];
    let mut sb2 = vec![0u8; s2_f * 4];

    for e in 0..NUM_EXPERTS {
        let pfx = format!("model.language_model.layers.{layer}.mlp.experts.{e}");
        set.read_into(
            &format!("{pfx}.gate_proj.weight"),
            &mut w1_fp8[e * w13_b..(e + 1) * w13_b],
        )?;
        set.read_into(&format!("{pfx}.gate_proj.weight_scale_inv"), &mut sb13)?;
        for (i, c) in sb13.chunks_exact(4).enumerate() {
            w1_sinv[e * s13_f + i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }

        set.read_into(
            &format!("{pfx}.up_proj.weight"),
            &mut w3_fp8[e * w13_b..(e + 1) * w13_b],
        )?;
        set.read_into(&format!("{pfx}.up_proj.weight_scale_inv"), &mut sb13)?;
        for (i, c) in sb13.chunks_exact(4).enumerate() {
            w3_sinv[e * s13_f + i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }

        set.read_into(
            &format!("{pfx}.down_proj.weight"),
            &mut w2_fp8[e * w2_b..(e + 1) * w2_b],
        )?;
        set.read_into(&format!("{pfx}.down_proj.weight_scale_inv"), &mut sb2)?;
        for (i, c) in sb2.chunks_exact(4).enumerate() {
            w2_sinv[e * s2_f + i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    }
    Ok(RawMoeLayerFp8 {
        w1_fp8,
        w1_sinv,
        w3_fp8,
        w3_sinv,
        w2_fp8,
        w2_sinv,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_projection_dfloat4_gpu(
    w_fp8: &[u8],
    s_inv: &[f32],
    n: usize,
    k: usize,
    tile_k: usize,
    k_div: f32,
    lam_rel: f32,
    vp_blend: f32,
    qin_seed: u64,
    qout_seed: u64,
) -> Result<EncodedProjDf4> {
    let q_in = BlockHadamardGauge::try_new(
        k,
        HADAMARD_BLOCK_128,
        HadamardSignMode::DeterministicRademacher,
        qin_seed,
    )?;
    let q_out = BlockHadamardGauge::try_new(
        n,
        HADAMARD_BLOCK_128,
        HadamardSignMode::DeterministicRademacher,
        qout_seed,
    )?;
    let q_in_signs = q_in.signs_bitmask_u32();
    let q_out_signs = q_out.signs_bitmask_u32();

    let w_b = n * (k / 2);
    let sc16_b = n * (k / 16);
    let mut all_packed = vec![0u8; NUM_EXPERTS * w_b];
    let mut all_scales = vec![0u8; NUM_EXPERTS * sc16_b];
    let mut tensor_scales = vec![0.0f32; NUM_EXPERTS];
    let mut stats = [0.0f64; 2];

    // SAFETY: All host slices match `[NUM_EXPERTS, n, k]` and sign-word lengths.
    let rc = unsafe {
        fq4_gpu_encode_dfloat4_fp8_blk128(
            w_fp8.as_ptr(),
            s_inv.as_ptr(),
            q_in_signs.as_ptr(),
            q_out_signs.as_ptr(),
            all_packed.as_mut_ptr(),
            all_scales.as_mut_ptr(),
            tensor_scales.as_mut_ptr(),
            stats.as_mut_ptr(),
            NUM_EXPERTS as u32,
            n as u32,
            k as u32,
            k_div,
            lam_rel,
            vp_blend,
        )
    };
    ensure!(
        rc == 0,
        "fq4_gpu_encode_dfloat4_fp8_blk128 failed with rc={rc}"
    );
    let sqnr_db = if stats[1] > 1e-30 {
        10.0 * (stats[0] / stats[1]).log10()
    } else {
        99.0
    };

    // Fast 16-expert strided frequency estimation (+1 Laplace smoothing so all 225+256 symbols active!)
    let mut e2m1_freq = [1u64; DFLOAT4_PAIR_SYMBOLS];
    let mut scale_freq = [1u64; DFLOAT4_SCALE_SYMBOLS];
    {
        let stride = 18usize;
        let sample_indices: Vec<usize> = (0..NUM_EXPERTS).step_by(stride).collect();
        let partial: Vec<([u64; DFLOAT4_PAIR_SYMBOLS], [u64; DFLOAT4_SCALE_SYMBOLS])> =
            thread::scope(|s| -> Result<Vec<_>> {
                let mut handles = Vec::with_capacity(sample_indices.len());
                for &e in &sample_indices {
                    let op = &all_packed[e * w_b..(e + 1) * w_b];
                    let os = &all_scales[e * sc16_b..(e + 1) * sc16_b];
                    let ts = tensor_scales[e];
                    handles.push(s.spawn(move || -> Result<_> {
                        let mut pf = [0u64; DFLOAT4_PAIR_SYMBOLS];
                        let mut sf = [0u64; DFLOAT4_SCALE_SYMBOLS];
                        let nv = NvFp4Tensor::try_new(n, k, op.to_vec(), os.to_vec(), ts)?;
                        let _ = collect_dfloat4_frequencies(&nv, tile_k, &mut pf, &mut sf)?;
                        Ok((pf, sf))
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(h.join().expect("hist worker panicked")?);
                }
                Ok(out)
            })?;
        for (pf, sf) in &partial {
            for i in 0..DFLOAT4_PAIR_SYMBOLS {
                e2m1_freq[i] += pf[i] * (stride as u64);
            }
            for i in 0..DFLOAT4_SCALE_SYMBOLS {
                scale_freq[i] += sf[i] * (stride as u64);
            }
        }
    }

    let codebook = DFloat4Codebook::from_frequencies(&e2m1_freq, &scale_freq);
    let e2m1_lut = codebook.build_e2m1_sram_lut()?.to_vec();
    let scale_lut = codebook.build_scale_sram_lut()?.to_vec();
    let (e2m1_lsb, e2m1_len) = canonical_lsb_codes(codebook.e2m1_code_lens());
    let (sc_lsb, sc_len) = canonical_lsb_codes(codebook.scale_code_lens());

    let n_tiles = n / 16;
    let k_tiles = k.div_ceil(tile_k);
    let tiles_per_e = n_tiles * k_tiles;
    let hdr_bytes_per_e = tiles_per_e * 72;

    let mut expert_row_bases = vec![0u8; NUM_EXPERTS * n];
    let mut expert_tile_headers_raw = vec![0u8; NUM_EXPERTS * hdr_bytes_per_e];
    let mut per_expert_streams: Vec<Vec<u32>> = Vec::with_capacity(NUM_EXPERTS);
    let mut stream_bytes = 0usize;

    const PACK_B_E: usize = 32;
    let max_words_per_tile = usize::from(DF4_MAX_TILE_WORDS_KERNEL);
    let mut batch_words = vec![0u32; PACK_B_E * tiles_per_e * max_words_per_tile];

    for e0 in (0..NUM_EXPERTS).step_by(PACK_B_E) {
        let cur = (NUM_EXPERTS - e0).min(PACK_B_E);
        // SAFETY: All host slices are sized for `cur` experts and `tiles_per_e` tiles.
        let prc = unsafe {
            fq4_gpu_pack_dfloat4_batch(
                all_packed[e0 * w_b..(e0 + cur) * w_b].as_ptr(),
                all_scales[e0 * sc16_b..(e0 + cur) * sc16_b].as_ptr(),
                e2m1_lsb.as_ptr(),
                e2m1_len.as_ptr(),
                sc_lsb.as_ptr(),
                sc_len.as_ptr(),
                expert_row_bases[e0 * n..(e0 + cur) * n].as_mut_ptr(),
                expert_tile_headers_raw[e0 * hdr_bytes_per_e..(e0 + cur) * hdr_bytes_per_e]
                    .as_mut_ptr(),
                batch_words.as_mut_ptr(),
                cur as u32,
                n as u32,
                k as u32,
                tile_k as u32,
            )
        };
        ensure!(prc == 0, "fq4_gpu_pack_dfloat4_batch failed with rc={prc}");

        for bi in 0..cur {
            let e = e0 + bi;
            let hdr_slice =
                &mut expert_tile_headers_raw[e * hdr_bytes_per_e..(e + 1) * hdr_bytes_per_e];
            let mut total_words = 4usize;
            for ti in 0..tiles_per_e {
                let ho = ti * 72;
                let wc = u16::from_le_bytes([hdr_slice[ho + 4], hdr_slice[ho + 5]]);
                ensure!(
                    wc.saturating_add(2) <= DF4_MAX_TILE_WORDS_KERNEL,
                    "expert {e} tile {ti} word_count={wc} + 2 exceeds DF4_MAX_TILE_WORDS ({DF4_MAX_TILE_WORDS_KERNEL})"
                );
                total_words += usize::from(wc);
            }
            let mut stream = Vec::with_capacity(total_words);
            for ti in 0..tiles_per_e {
                let ho = ti * 72;
                let w_off = u32::try_from(stream.len()).context("word_offset u32 overflow")?;
                hdr_slice[ho..ho + 4].copy_from_slice(&w_off.to_le_bytes());
                let wc = usize::from(u16::from_le_bytes([hdr_slice[ho + 4], hdr_slice[ho + 5]]));
                let src_base = (bi * tiles_per_e + ti) * max_words_per_tile;
                stream.extend_from_slice(&batch_words[src_base..src_base + wc]);
            }

            if e == 0 {
                let nv0 = NvFp4Tensor::try_new(
                    n,
                    k,
                    all_packed[0..w_b].to_vec(),
                    all_scales[0..sc16_b].to_vec(),
                    tensor_scales[0],
                )?;
                let cpu0 = DFloat4Tensor::encode_with_codebook(&nv0, codebook.clone(), tile_k)?;
                ensure!(
                    &expert_row_bases[0..n] == cpu0.row_bases(),
                    "GPU vs CPU DFloat4 row_bases mismatch on expert 0"
                );
                ensure!(
                    stream.as_slice() == &cpu0.bitstream_u32()[..stream.len()],
                    "GPU vs CPU DFloat4 bitstream_u32 mismatch on expert 0"
                );
            }

            stream.extend_from_slice(&[0, 0, 0, 0]);
            stream_bytes += stream.len() * 4;
            per_expert_streams.push(stream);
        }
    }

    let meta_bytes = DFLOAT4_E2M1_LUT_LEN * 2
        + DFLOAT4_SCALE_LUT_LEN * 2
        + NUM_EXPERTS * 4
        + expert_row_bases.len()
        + expert_tile_headers_raw.len()
        + q_in_signs.len() * 4
        + q_out_signs.len() * 4;

    Ok(EncodedProjDf4 {
        e2m1_lut,
        scale_lut,
        expert_delta_scale2: tensor_scales,
        expert_row_bases,
        expert_tile_headers_raw,
        per_expert_streams,
        q_in_signs,
        q_out_signs,
        n,
        n_tiles,
        k_tiles,
        sqnr_db,
        meta_bytes,
        stream_bytes,
    })
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 2);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}
fn u32_bytes(v: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}
fn u64_bytes(v: &[u64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 8);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn append_proj_meta_entries(
    entries: &mut Vec<StEntry>,
    pfx: &str,
    p: &EncodedProjDf4,
    tile_k: usize,
) {
    let mut push = |suffix: &str, dtype: &'static str, shape: Vec<usize>, bytes: Vec<u8>| {
        entries.push(StEntry {
            name: format!("{pfx}.{suffix}"),
            dtype,
            shape,
            bytes,
        });
    };
    push(
        "e2m1_lut",
        "U16",
        vec![DFLOAT4_E2M1_LUT_LEN],
        u16_bytes(&p.e2m1_lut),
    );
    push(
        "scale_lut",
        "U16",
        vec![DFLOAT4_SCALE_LUT_LEN],
        u16_bytes(&p.scale_lut),
    );
    push(
        "expert_delta_scale2",
        "F32",
        vec![NUM_EXPERTS],
        f32_bytes(&p.expert_delta_scale2),
    );
    push(
        "expert_row_bases",
        "U8",
        vec![NUM_EXPERTS, p.n],
        p.expert_row_bases.clone(),
    );
    push(
        "expert_tile_headers",
        "U8",
        vec![NUM_EXPERTS, p.n_tiles * p.k_tiles, 72],
        p.expert_tile_headers_raw.clone(),
    );
    push(
        "q_in_signs_u32",
        "U32",
        vec![p.q_in_signs.len()],
        u32_bytes(&p.q_in_signs),
    );
    push(
        "q_out_signs_u32",
        "U32",
        vec![p.q_out_signs.len()],
        u32_bytes(&p.q_out_signs),
    );
    push("tile_k", "U32", vec![1], u32_bytes(&[tile_k as u32]));
}

fn encode_and_write_moe_layer(
    layer: usize,
    raw: RawMoeLayerFp8,
    out_shard: &Path,
    tile_k: usize,
    k_div: f32,
    lam_rel: f32,
    vp_blend: f32,
) -> Result<(f64, u64, f64, f64, f64)> {
    let shared_qin_seed = 0x5149_4E5F_474C_4D35 ^ ((layer as u64).wrapping_mul(0x9E37_79B9));
    let p_w1 = encode_projection_dfloat4_gpu(
        &raw.w1_fp8,
        &raw.w1_sinv,
        INTER,
        HIDDEN,
        tile_k,
        k_div,
        lam_rel,
        vp_blend,
        shared_qin_seed,
        shared_qin_seed ^ 0xA55A_5AA5_1111_1111,
    )?;
    let p_w3 = encode_projection_dfloat4_gpu(
        &raw.w3_fp8,
        &raw.w3_sinv,
        INTER,
        HIDDEN,
        tile_k,
        k_div,
        lam_rel,
        vp_blend,
        shared_qin_seed,
        shared_qin_seed ^ 0xA55A_5AA5_3333_3333,
    )?;
    let w2_qin_seed = 0x5732_5F47_4C4D_3533 ^ ((layer as u64).wrapping_mul(0xBF58_476D));
    let p_w2 = encode_projection_dfloat4_gpu(
        &raw.w2_fp8,
        &raw.w2_sinv,
        HIDDEN,
        INTER,
        tile_k,
        k_div,
        lam_rel,
        vp_blend,
        w2_qin_seed,
        w2_qin_seed ^ 0xA55A_5AA5_2222_2222,
    )?;
    drop(raw);

    let mut bundle_word_offsets = Vec::with_capacity(NUM_EXPERTS);
    let mut bundle_word_lens = Vec::with_capacity(NUM_EXPERTS);
    let mut w3_word_offs = Vec::with_capacity(NUM_EXPERTS);
    let mut w2_word_offs = Vec::with_capacity(NUM_EXPERTS);
    let est_words =
        (p_w1.stream_bytes + p_w3.stream_bytes + p_w2.stream_bytes) / 4 + NUM_EXPERTS * 1024;
    let mut expert_bundles_u32: Vec<u32> = Vec::with_capacity(est_words);

    for e in 0..NUM_EXPERTS {
        let base_w = expert_bundles_u32.len();
        bundle_word_offsets.push(base_w as u64);
        expert_bundles_u32.extend_from_slice(&p_w1.per_expert_streams[e]);
        let w3_off = (expert_bundles_u32.len() - base_w) as u32;
        expert_bundles_u32.extend_from_slice(&p_w3.per_expert_streams[e]);
        let w2_off = (expert_bundles_u32.len() - base_w) as u32;
        expert_bundles_u32.extend_from_slice(&p_w2.per_expert_streams[e]);

        let aligned_len = (expert_bundles_u32.len() - base_w).next_multiple_of(PAGE_ALIGN_WORDS);
        expert_bundles_u32.resize(base_w + aligned_len, 0u32);
        bundle_word_lens.push(aligned_len as u32);
        w3_word_offs.push(w3_off);
        w2_word_offs.push(w2_off);
    }

    let layer_bytes =
        p_w1.meta_bytes + p_w3.meta_bytes + p_w2.meta_bytes + expert_bundles_u32.len() * 4;
    let bpw = (layer_bytes as f64 * 8.0) / ((NUM_EXPERTS * 3 * INTER * HIDDEN) as f64);

    let mut entries = Vec::with_capacity(29);
    append_proj_meta_entries(&mut entries, "w1", &p_w1, tile_k);
    append_proj_meta_entries(&mut entries, "w3", &p_w3, tile_k);
    append_proj_meta_entries(&mut entries, "w2", &p_w2, tile_k);
    entries.push(StEntry {
        name: "expert_bundle_word_offsets".to_string(),
        dtype: "U64",
        shape: vec![NUM_EXPERTS],
        bytes: u64_bytes(&bundle_word_offsets),
    });
    entries.push(StEntry {
        name: "expert_bundle_word_lens".to_string(),
        dtype: "U32",
        shape: vec![NUM_EXPERTS],
        bytes: u32_bytes(&bundle_word_lens),
    });
    entries.push(StEntry {
        name: "expert_w3_word_offs".to_string(),
        dtype: "U32",
        shape: vec![NUM_EXPERTS],
        bytes: u32_bytes(&w3_word_offs),
    });
    entries.push(StEntry {
        name: "expert_w2_word_offs".to_string(),
        dtype: "U32",
        shape: vec![NUM_EXPERTS],
        bytes: u32_bytes(&w2_word_offs),
    });
    entries.push(StEntry {
        name: "expert_bundles_u32".to_string(),
        dtype: "U32",
        shape: vec![expert_bundles_u32.len()],
        bytes: u32_bytes(&expert_bundles_u32),
    });

    let shard_bytes = write_safetensors(out_shard, &entries, true)?;
    Ok((bpw, shard_bytes, p_w1.sqnr_db, p_w3.sqnr_db, p_w2.sqnr_db))
}

struct RotatedLdlqFactors {
    u_packed_f16: Vec<u16>,
    hdiag: Vec<f32>,
    hess_blk: Vec<f32>,
}

fn factor_rot_hessian_blocks(hess_blk: Vec<f32>, k: usize, rel_damp: f64) -> RotatedLdlqFactors {
    let n_blks = k / 128;
    assert_eq!(hess_blk.len(), n_blks * 128 * 128);
    let mut hdiag = vec![0.0f32; k];
    let mut u_packed_f16 = vec![0u16; n_blks * 8256];
    let mut a = vec![0.0f64; 128 * 128];
    let mut u = vec![0.0f64; 128 * 128];
    let mut d = [0.0f64; 128];

    for b in 0..n_blks {
        let hb = &hess_blk[b * 128 * 128..(b + 1) * 128 * 128];
        let mut tr = 0.0f64;
        for i in 0..128 {
            for j in 0..128 {
                let sym = 0.5 * (f64::from(hb[i * 128 + j]) + f64::from(hb[j * 128 + i]));
                a[i * 128 + j] = sym;
            }
            let diag_i = a[i * 128 + i].max(0.0);
            a[i * 128 + i] = diag_i;
            tr += diag_i;
        }
        let damp = (rel_damp * (tr / 128.0)).max(1e-8);
        for i in 0..128 {
            a[i * 128 + i] += damp;
        }
        u.fill(0.0);
        for j in (0..128).rev() {
            let mut dj = a[j * 128 + j];
            for m in (j + 1)..128 {
                let ujm = u[j * 128 + m];
                dj -= ujm * ujm * d[m];
            }
            d[j] = dj.max(1e-12);
            // Exact LDLQ Schur-complement diagonal `D_j` for exact `(U^T e)^T D (U^T e)` search.
            hdiag[b * 128 + j] = d[j] as f32;
            u[j * 128 + j] = 1.0;
            for i in 0..j {
                let mut s = a[i * 128 + j];
                for m in (j + 1)..128 {
                    s -= u[i * 128 + m] * u[j * 128 + m] * d[m];
                }
                u[i * 128 + j] = s / d[j];
            }
        }
        let up = &mut u_packed_f16[b * 8256..(b + 1) * 8256];
        for r_u in 0..128 {
            for c_u in r_u..128 {
                let idx = ((r_u * (255 - r_u)) >> 1) + c_u;
                up[idx] = f32_to_f16_bits_rne(u[r_u * 128 + c_u] as f32);
            }
        }
    }

    RotatedLdlqFactors {
        u_packed_f16,
        hdiag,
        hess_blk,
    }
}

struct EncodedProjE8F16 {
    expert_delta_scale2: Vec<f32>,
    expert_res_beta: Option<Vec<f32>>,
    expert_res_mask: Option<Vec<u8>>,
    expert_row_bases: Vec<u8>,
    swizzled_words: Vec<u32>,
    base_words_per_expert: usize,
    words_per_expert: usize,
    q_in_signs: Vec<u32>,
    q_out_signs: Vec<u32>,
    eora_rank: usize,
    eora_l_fp8: Vec<u8>,
    eora_l_scales: Vec<f32>,
    eora_r_fp8: Vec<u8>,
    eora_r_scales: Vec<f32>,
    scale_group: u32,
    n: usize,
    k: usize,
    w_sqnr_db: f64,
    h_sqnr_db: f64,
    meta_bytes: usize,
}

struct FullLdlqFactors {
    u_full: Vec<f32>,
    hdiag: Vec<f32>,
    hess_full: Vec<f32>,
    hess_blk128: Vec<f32>,
}

fn build_full_ldlq_factors(
    hess_full: Vec<f32>,
    k: usize,
    rel_damp: f64,
) -> Result<FullLdlqFactors> {
    let n_blks = k / 128;
    ensure!(hess_full.len() == k * k, "hess_full len != {k}*{k}");
    let mut u_full = vec![0.0f32; k * k];
    let mut hdiag = vec![0.0f32; k];
    // SAFETY: Buffers match `[k, k]` and `[k]`.
    let rc = unsafe {
        fq4_gpu_factor_full_hessian(
            hess_full.as_ptr(),
            u_full.as_mut_ptr(),
            hdiag.as_mut_ptr(),
            k as u32,
            rel_damp,
        )
    };
    ensure!(rc == 0, "fq4_gpu_factor_full_hessian(k={k}) rc={rc}");
    let mut hess_blk128 = vec![0.0f32; n_blks * 128 * 128];
    for b in 0..n_blks {
        for r in 0..128 {
            let src_off = (b * 128 + r) * k + b * 128;
            let dst_off = b * 128 * 128 + r * 128;
            hess_blk128[dst_off..dst_off + 128].copy_from_slice(&hess_full[src_off..src_off + 128]);
        }
    }
    Ok(FullLdlqFactors {
        u_full,
        hdiag,
        hess_full,
        hess_blk128,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_projection_e8f16_gpu(
    w_fp8: &[u8],
    s_inv: &[f32],
    n: usize,
    k: usize,
    q_in_signs: Vec<u32>,
    q_out_signs: Vec<u32>,
    ldlq: Option<&RotatedLdlqFactors>,
    full_ldlq: Option<&FullLdlqFactors>,
    eora_rank: usize,
    scale_group: u32,
    expert_res_mask: Option<Vec<u8>>,
    layer_seed: u64,
) -> Result<EncodedProjE8F16> {
    let enable_res = expert_res_mask
        .as_ref()
        .is_some_and(|m| m.iter().any(|&v| v != 0));
    ensure!(
        eora_rank <= 32,
        "E8-16 EoRA rank {eora_rank} exceeds MAX_EORA_RANK=32"
    );
    ensure!(
        scale_group == 16 || scale_group == 64,
        "E8 scale_group must be 16 or 64 (got {scale_group})"
    );
    ensure!(
        !enable_res || scale_group == 64,
        "Nested E8-24 residual encoding requires scale_group=64"
    );
    if let Some(ref mask) = expert_res_mask {
        ensure!(
            mask.len() == NUM_EXPERTS,
            "expert_res_mask len {} != {NUM_EXPERTS}",
            mask.len()
        );
    }
    let cb = global_e8_codebook();
    let zero_code = cb
        .lookup_packed_word(0)
        .context("origin missing from C_65536 E8 codebook")?;

    let n_tiles = n / 16;
    let k_steps = k / 64;
    let d4_groups = if scale_group == 64 {
        k_steps.div_ceil(16)
    } else {
        k_steps.div_ceil(4)
    };
    let base_words_per_expert = n_tiles * (k_steps * 64 + d4_groups * 32);
    let res_words = if enable_res {
        n_tiles * k_steps * 32
    } else {
        0
    };
    let words_per_expert = base_words_per_expert + res_words;
    ensure!(
        base_words_per_expert.is_multiple_of(PAGE_ALIGN_WORDS)
            && words_per_expert.is_multiple_of(PAGE_ALIGN_WORDS),
        "E8 words ({base_words_per_expert}, {words_per_expert}) are not 4096B page-aligned"
    );

    let mut swizzled_words = vec![0u32; NUM_EXPERTS * words_per_expert];
    let mut expert_row_bases = vec![0u8; NUM_EXPERTS * n];
    let mut expert_delta_scale2 = vec![0.0f32; NUM_EXPERTS];
    let mut res_betas = if enable_res {
        vec![0.0f32; NUM_EXPERTS]
    } else {
        Vec::new()
    };
    let mut eora_l_fp8 = vec![
        0u8;
        if eora_rank > 0 {
            NUM_EXPERTS * n * eora_rank
        } else {
            0
        }
    ];
    let mut eora_l_scales = vec![0.0f32; if eora_rank > 0 { NUM_EXPERTS * n } else { 0 }];
    let mut eora_r_fp8 = vec![
        0u8;
        if eora_rank > 0 {
            NUM_EXPERTS * eora_rank * k
        } else {
            0
        }
    ];
    let mut eora_r_scales = vec![
        0.0f32;
        if eora_rank > 0 {
            NUM_EXPERTS * eora_rank
        } else {
            0
        }
    ];
    let mut stats = [0.0f64; 4];

    let (u_ptr, hd_ptr, hb_ptr) = match ldlq {
        Some(f) => (
            f.u_packed_f16.as_ptr(),
            f.hdiag.as_ptr(),
            f.hess_blk.as_ptr(),
        ),
        None => (std::ptr::null(), std::ptr::null(), std::ptr::null()),
    };

    if scale_group == 64 {
        let mask_ptr = expert_res_mask
            .as_ref()
            .map_or(std::ptr::null(), |m| m.as_ptr());
        if let Some(full) = full_ldlq {
            // SAFETY: Host buffers match `[NUM_EXPERTS, n, k]`, `[k, k]` full U/H, `[k]` diag, and `[131072]` hash LUT.
            let rc = unsafe {
                fq4_gpu_encode_e8_nested_full_ldlq_fp8_blk128(
                    w_fp8.as_ptr(),
                    s_inv.as_ptr(),
                    q_in_signs.as_ptr(),
                    q_out_signs.as_ptr(),
                    cb.hash_keys_table().as_ptr(),
                    cb.hash_codes_table().as_ptr(),
                    full.u_full.as_ptr(),
                    full.hdiag.as_ptr(),
                    full.hess_full.as_ptr(),
                    mask_ptr,
                    swizzled_words.as_mut_ptr(),
                    expert_row_bases.as_mut_ptr(),
                    expert_delta_scale2.as_mut_ptr(),
                    if enable_res {
                        res_betas.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    },
                    stats.as_mut_ptr(),
                    zero_code,
                    NUM_EXPERTS as u32,
                    n as u32,
                    k as u32,
                    u32::from(enable_res),
                )
            };
            ensure!(
                rc == 0,
                "fq4_gpu_encode_e8_nested_full_ldlq_fp8_blk128 failed with rc={rc}"
            );
        } else {
            // SAFETY: All host buffers match `[NUM_EXPERTS, n, k]`, `[131072]` hash LUT, optional `[k/128]` LDLQ tables, `[NUM_EXPERTS]` mask, and `words_per_expert`.
            let rc = unsafe {
                fq4_gpu_encode_e8_nested_fp8_blk128(
                    w_fp8.as_ptr(),
                    s_inv.as_ptr(),
                    q_in_signs.as_ptr(),
                    q_out_signs.as_ptr(),
                    cb.hash_keys_table().as_ptr(),
                    cb.hash_codes_table().as_ptr(),
                    u_ptr,
                    hd_ptr,
                    hb_ptr,
                    mask_ptr,
                    swizzled_words.as_mut_ptr(),
                    expert_row_bases.as_mut_ptr(),
                    expert_delta_scale2.as_mut_ptr(),
                    if enable_res {
                        res_betas.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    },
                    stats.as_mut_ptr(),
                    zero_code,
                    NUM_EXPERTS as u32,
                    n as u32,
                    k as u32,
                    u32::from(enable_res),
                )
            };
            ensure!(
                rc == 0,
                "fq4_gpu_encode_e8_nested_fp8_blk128 failed with rc={rc}"
            );
        }
    } else {
        // SAFETY: All host buffers match `[NUM_EXPERTS, n, k]`, `[131072]` hash LUT, optional `[k/128]` LDLQ tables, and optional `eora_rank` buffers.
        let rc = unsafe {
            fq4_gpu_encode_e8f16_fp8_blk128(
                w_fp8.as_ptr(),
                s_inv.as_ptr(),
                q_in_signs.as_ptr(),
                q_out_signs.as_ptr(),
                cb.hash_keys_table().as_ptr(),
                cb.hash_codes_table().as_ptr(),
                u_ptr,
                hd_ptr,
                hb_ptr,
                swizzled_words.as_mut_ptr(),
                expert_row_bases.as_mut_ptr(),
                expert_delta_scale2.as_mut_ptr(),
                if eora_rank > 0 {
                    eora_l_fp8.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if eora_rank > 0 {
                    eora_l_scales.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if eora_rank > 0 {
                    eora_r_fp8.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if eora_rank > 0 {
                    eora_r_scales.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                stats.as_mut_ptr(),
                zero_code,
                NUM_EXPERTS as u32,
                n as u32,
                k as u32,
                eora_rank as u32,
                layer_seed,
            )
        };
        ensure!(
            rc == 0,
            "fq4_gpu_encode_e8f16_fp8_blk128 failed with rc={rc}"
        );
    }

    let w_sqnr_db = if stats[1] > 1e-30 {
        10.0 * (stats[0] / stats[1]).log10()
    } else {
        99.0
    };
    let h_sqnr_db = if stats[3] > 1e-30 {
        10.0 * (stats[2] / stats[3]).log10()
    } else {
        w_sqnr_db
    };
    let eora_bytes =
        eora_l_fp8.len() + eora_l_scales.len() * 4 + eora_r_fp8.len() + eora_r_scales.len() * 4;
    let res_meta_bytes = if enable_res { NUM_EXPERTS * 4 } else { 0 };
    let meta_bytes = NUM_EXPERTS * 4
        + res_meta_bytes
        + expert_row_bases.len()
        + q_in_signs.len() * 4
        + q_out_signs.len() * 4
        + eora_bytes;

    Ok(EncodedProjE8F16 {
        expert_delta_scale2,
        expert_res_beta: if enable_res { Some(res_betas) } else { None },
        expert_res_mask,
        expert_row_bases,
        swizzled_words,
        base_words_per_expert,
        words_per_expert,
        q_in_signs,
        q_out_signs,
        eora_rank: if scale_group == 64 { 0 } else { eora_rank },
        eora_l_fp8,
        eora_l_scales,
        eora_r_fp8,
        eora_r_scales,
        scale_group,
        n,
        k,
        w_sqnr_db,
        h_sqnr_db,
        meta_bytes,
    })
}

fn append_proj_meta_entries_e8f16(
    entries: &mut Vec<StEntry>,
    pfx: &str,
    p: &EncodedProjE8F16,
    tile_k: usize,
) {
    let mut push = |suffix: &str, dtype: &'static str, shape: Vec<usize>, bytes: Vec<u8>| {
        entries.push(StEntry {
            name: format!("{pfx}.{suffix}"),
            dtype,
            shape,
            bytes,
        });
    };
    push(
        "expert_delta_scale2",
        "F32",
        vec![NUM_EXPERTS],
        f32_bytes(&p.expert_delta_scale2),
    );
    push(
        "expert_row_bases",
        "U8",
        vec![NUM_EXPERTS, p.n],
        p.expert_row_bases.clone(),
    );
    push(
        "q_in_signs_u32",
        "U32",
        vec![p.q_in_signs.len()],
        u32_bytes(&p.q_in_signs),
    );
    push(
        "q_out_signs_u32",
        "U32",
        vec![p.q_out_signs.len()],
        u32_bytes(&p.q_out_signs),
    );
    push("tile_k", "U32", vec![1], u32_bytes(&[tile_k as u32]));
    if p.scale_group != 16 {
        push("scale_group", "U32", vec![1], u32_bytes(&[p.scale_group]));
    }
    if let Some(ref betas) = p.expert_res_beta {
        push(
            "expert_res_beta",
            "F32",
            vec![NUM_EXPERTS],
            f32_bytes(betas),
        );
    }
    if p.eora_rank > 0 {
        push(
            "eora_l_fp8",
            "U8",
            vec![NUM_EXPERTS, p.n, p.eora_rank],
            p.eora_l_fp8.clone(),
        );
        push(
            "eora_l_scales",
            "F32",
            vec![NUM_EXPERTS, p.n],
            f32_bytes(&p.eora_l_scales),
        );
        push(
            "eora_r_fp8",
            "U8",
            vec![NUM_EXPERTS, p.eora_rank, p.k],
            p.eora_r_fp8.clone(),
        );
        push(
            "eora_r_scales",
            "F32",
            vec![NUM_EXPERTS, p.eora_rank],
            f32_bytes(&p.eora_r_scales),
        );
    }
}

fn load_layer_cal_acts_bf16(imatrix_dir: &Path, layer: usize) -> Result<Vec<u16>> {
    let path = imatrix_dir.join(format!("layer-{layer:02}.bf16"));
    let file = File::open(&path)
        .with_context(|| format!("opening calibration activations {}", path.display()))?;
    let byte_len = usize::try_from(file.metadata()?.len())?;
    ensure!(
        byte_len > 0 && byte_len.is_multiple_of(HIDDEN * 2),
        "{}: byte_len {byte_len} is not a positive multiple of {}B",
        path.display(),
        HIDDEN * 2
    );
    let mut raw = vec![0u8; byte_len];
    let mut rdr = &file;
    rdr.read_exact(&mut raw)?;
    drop_file_page_cache(&file);
    Ok(raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

/// Cross-layer per-expert `w2-E8-24` allocation schedule totaling `4,320` experts (`15.0` full
/// layer-equivalents = `77.41 GiB` routed pack = `2.185 bpw`), giving every MoE layer
/// top-sensitivity `Nested E8-24` coverage while weighting boundary KDA layers highest and DSA
/// layers lowest (funded by the `+2.48 GiB` arena metadata slab + hybrid DFlash2 + MXFP8 lm_head).
/// Upgraded cross-layer `(w13_nested_count, w2_nested_count)` schedule (`+588 MiB` over v1 =
/// `77.98 GiB` total pack, `2.200 bpw`, 100% UMA-resident with pure `MXFP8` spine + Hybrid `DFlash2`):
///   - Extreme boundary `[3,4,5,42,43,44]`: `288/288` `w2-E8-24` (`100%` `w2` coverage, `+192 MiB`)
///   - Near-boundary KDA `[6,8,40,41]`: `192/288` `w2-E8-24`
///   - Interior DSA `[7,11,15,19,23,27,31,35,39]`: `84/288` `w2-E8-24` (`2.1x` vs v1's `40/288`, `+396 MiB`)
///   - Interior KDA (other 23 layers): `72/288` `w2-E8-24`
fn adaptive_v2_nested_counts(layer: usize) -> (usize, usize) {
    const EXTREME_BOUNDARY: [usize; 6] = [3, 4, 5, 42, 43, 44];
    const NEAR_BOUNDARY_KDA: [usize; 4] = [6, 8, 40, 41];
    const INTERIOR_DSA: [usize; 9] = [7, 11, 15, 19, 23, 27, 31, 35, 39];
    if EXTREME_BOUNDARY.contains(&layer) {
        (0, 288)
    } else if NEAR_BOUNDARY_KDA.contains(&layer) {
        (0, 192)
    } else if INTERIOR_DSA.contains(&layer) {
        (0, 84)
    } else {
        (0, 72)
    }
}

fn adaptive_w2_nested_count(layer: usize) -> usize {
    const EXTREME_BOUNDARY: [usize; 6] = [3, 4, 5, 42, 43, 44];
    const NEAR_BOUNDARY_KDA: [usize; 4] = [6, 8, 40, 41];
    const INTERIOR_DSA: [usize; 9] = [7, 11, 15, 19, 23, 27, 31, 35, 39];
    if EXTREME_BOUNDARY.contains(&layer) {
        256
    } else if NEAR_BOUNDARY_KDA.contains(&layer) {
        192
    } else if INTERIOR_DSA.contains(&layer) {
        40
    } else {
        72
    }
}

/// Evaluate GLM-5.3's sigmoid+bias top-8 router on calibration activations to obtain empirical
/// selection frequencies per expert (`sum == 8.0`).
fn compute_router_expert_frequencies(
    spine_path: &Path,
    layer: usize,
    cal_bf16: &[u16],
) -> Result<Vec<f64>> {
    let mut rdr = ShardReader::open(spine_path)?;
    let gate_key = format!("model.language_model.layers.{layer}.mlp.gate.weight");
    let bias_key = format!("model.language_model.layers.{layer}.mlp.gate.e_score_correction_bias");
    let (_, gate_raw) = rdr.read_tensor(&gate_key)?;
    let (_, bias_raw) = rdr.read_tensor(&bias_key)?;
    drop_file_page_cache(&rdr.file);

    ensure!(
        gate_raw.len() == NUM_EXPERTS * HIDDEN * 4,
        "{gate_key}: unexpected byte len {}",
        gate_raw.len()
    );
    ensure!(
        bias_raw.len() == NUM_EXPERTS * 4,
        "{bias_key}: unexpected byte len {}",
        bias_raw.len()
    );
    let gate: Vec<f32> = gate_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let bias: Vec<f32> = bias_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let total_tokens = cal_bf16.len() / HIDDEN;
    let stride = (total_tokens / 4096).max(1);
    let mut counts = vec![0u64; NUM_EXPERTS];
    let mut x_f32 = vec![0.0f32; HIDDEN];
    let mut scores = [(0.0f32, 0usize); NUM_EXPERTS];
    let mut sampled = 0u64;

    for t in (0..total_tokens).step_by(stride) {
        let row = &cal_bf16[t * HIDDEN..(t + 1) * HIDDEN];
        for (dst, &bits) in x_f32.iter_mut().zip(row.iter()) {
            *dst = bf16_bits_to_f32(bits);
        }
        for e in 0..NUM_EXPERTS {
            let w_row = &gate[e * HIDDEN..(e + 1) * HIDDEN];
            let mut dot = 0.0f32;
            for (&xv, &wv) in x_f32.iter().zip(w_row.iter()) {
                dot += xv * wv;
            }
            let sig = 1.0f32 / (1.0f32 + (-dot).exp());
            scores[e] = (sig + bias[e], e);
        }
        scores.select_nth_unstable_by(7, |a, b| b.0.total_cmp(&a.0));
        for &(_, eid) in &scores[..8] {
            counts[eid] += 1;
        }
        sampled += 1;
    }

    let denom = sampled.max(1) as f64;
    Ok(counts.into_iter().map(|c| c as f64 / denom).collect())
}

#[allow(clippy::too_many_arguments)]
fn encode_and_write_moe_layer_e8f16(
    layer: usize,
    raw: RawMoeLayerFp8,
    spine_path: &Path,
    out_shard: &Path,
    tile_k: usize,
    imatrix_dir: Option<&Path>,
    eora_rank: usize,
    scale_group: u32,
    w13_nested_count: usize,
    w2_nested_count: usize,
    use_full_ldlq: bool,
    full_ldlq_damp: f64,
    router_chat_dir: Option<&Path>,
    reuse_w13_dir: Option<&Path>,
) -> Result<(f64, u64, f64, f64, f64, f64, f64, f64)> {
    let shared_qin_seed = 0x5149_4E5F_474C_4D35 ^ ((layer as u64).wrapping_mul(0x9E37_79B9));
    let w2_qin_seed = 0x5732_5F47_4C4D_3533 ^ ((layer as u64).wrapping_mul(0xBF58_476D));

    let w13_qin = BlockHadamardGauge::try_new(
        HIDDEN,
        HADAMARD_BLOCK_128,
        HadamardSignMode::DeterministicRademacher,
        shared_qin_seed,
    )?
    .signs_bitmask_u32();
    let w1_qout = BlockHadamardGauge::try_new(
        INTER,
        HADAMARD_BLOCK_128,
        HadamardSignMode::DeterministicRademacher,
        shared_qin_seed ^ 0xA55A_5AA5_1111_1111,
    )?
    .signs_bitmask_u32();
    let w3_qout = BlockHadamardGauge::try_new(
        INTER,
        HADAMARD_BLOCK_128,
        HadamardSignMode::DeterministicRademacher,
        shared_qin_seed ^ 0xA55A_5AA5_3333_3333,
    )?
    .signs_bitmask_u32();
    let w2_qin = BlockHadamardGauge::try_new(
        INTER,
        HADAMARD_BLOCK_128,
        HadamardSignMode::DeterministicRademacher,
        w2_qin_seed,
    )?
    .signs_bitmask_u32();
    let w2_qout = BlockHadamardGauge::try_new(
        HIDDEN,
        HADAMARD_BLOCK_128,
        HadamardSignMode::DeterministicRademacher,
        w2_qin_seed ^ 0xA55A_5AA5_2222_2222,
    )?
    .signs_bitmask_u32();

    let mut cal_bf16_opt: Option<Vec<u16>> = None;
    let mut w13_full_opt: Option<FullLdlqFactors> = None;
    let mut w2_full_opt: Option<FullLdlqFactors> = None;
    let (w13_ldlq, w2_ldlq) = if let Some(idir) = imatrix_dir {
        let cal_bf16 = load_layer_cal_acts_bf16(idir, layer)?;
        let t_cal = (cal_bf16.len() / HIDDEN) as u32;
        if use_full_ldlq {
            if reuse_w13_dir.is_none() {
                let mut h13_full = vec![0.0f32; HIDDEN * HIDDEN];
                // SAFETY: `cal_bf16` has `t_cal * HIDDEN` u16 elements, `w13_qin` has `HIDDEN / 32` u32 words, and `h13_full` has `HIDDEN * HIDDEN` f32s.
                let rc13 = unsafe {
                    fq4_gpu_build_w13_full_hessian(
                        cal_bf16.as_ptr(),
                        w13_qin.as_ptr(),
                        h13_full.as_mut_ptr(),
                        t_cal,
                        HIDDEN as u32,
                    )
                };
                ensure!(rc13 == 0, "fq4_gpu_build_w13_full_hessian rc={rc13}");
                w13_full_opt = Some(build_full_ldlq_factors(h13_full, HIDDEN, full_ldlq_damp)?);
            }

            let mut h2_full = vec![0.0f32; INTER * INTER];
            // SAFETY: `raw.w1_fp8`/`w3_fp8` match `[NUM_EXPERTS, INTER, HIDDEN]` and `h2_full` has `INTER * INTER` f32s.
            let rc2 = unsafe {
                fq4_gpu_build_w2_full_hessian(
                    cal_bf16.as_ptr(),
                    raw.w1_fp8.as_ptr(),
                    raw.w1_sinv.as_ptr(),
                    raw.w3_fp8.as_ptr(),
                    raw.w3_sinv.as_ptr(),
                    w2_qin.as_ptr(),
                    h2_full.as_mut_ptr(),
                    t_cal,
                    NUM_EXPERTS as u32,
                    INTER as u32,
                    HIDDEN as u32,
                )
            };
            ensure!(rc2 == 0, "fq4_gpu_build_w2_full_hessian rc={rc2}");
            cal_bf16_opt = Some(cal_bf16);
            w2_full_opt = Some(build_full_ldlq_factors(h2_full, INTER, full_ldlq_damp)?);
            (None, None)
        } else {
            let mut h13 = vec![0.0f32; (HIDDEN / 128) * 128 * 128];
            // SAFETY: `cal_bf16` has `t_cal * HIDDEN` u16 elements, `w13_qin` has `HIDDEN / 32` u32 words,
            // and `h13` has `(HIDDEN / 128) * 128 * 128` f32 elements.
            let rc13 = unsafe {
                fq4_gpu_build_w13_rot_hessian(
                    cal_bf16.as_ptr(),
                    w13_qin.as_ptr(),
                    h13.as_mut_ptr(),
                    t_cal,
                    HIDDEN as u32,
                )
            };
            ensure!(rc13 == 0, "fq4_gpu_build_w13_rot_hessian rc={rc13}");

            let mut h2 = vec![0.0f32; (INTER / 128) * 128 * 128];
            // SAFETY: `raw.w1_fp8`/`w3_fp8` have `[NUM_EXPERTS, INTER, HIDDEN]` bytes and scale_inv buffers match `[NUM_EXPERTS, INTER/128, HIDDEN/128]`.
            let rc2 = unsafe {
                fq4_gpu_build_w2_rot_hessian(
                    cal_bf16.as_ptr(),
                    raw.w1_fp8.as_ptr(),
                    raw.w1_sinv.as_ptr(),
                    raw.w3_fp8.as_ptr(),
                    raw.w3_sinv.as_ptr(),
                    w2_qin.as_ptr(),
                    h2.as_mut_ptr(),
                    t_cal,
                    NUM_EXPERTS as u32,
                    INTER as u32,
                    HIDDEN as u32,
                )
            };
            ensure!(rc2 == 0, "fq4_gpu_build_w2_rot_hessian rc={rc2}");
            cal_bf16_opt = Some(cal_bf16);

            (
                Some(factor_rot_hessian_blocks(h13, HIDDEN, 0.015)),
                Some(factor_rot_hessian_blocks(h2, INTER, 0.015)),
            )
        }
    } else {
        (None, None)
    };

    let freqs = if (w13_nested_count > 0 && w13_nested_count < NUM_EXPERTS)
        || (w2_nested_count > 0 && w2_nested_count < NUM_EXPERTS)
    {
        let mut f_main = if let Some(ref cal_bf16) = cal_bf16_opt {
            compute_router_expert_frequencies(spine_path, layer, cal_bf16)?
        } else {
            vec![8.0 / NUM_EXPERTS as f64; NUM_EXPERTS]
        };
        if let Some(chat_dir) = router_chat_dir {
            let chat_bf16 = load_layer_cal_acts_bf16(chat_dir, layer)?;
            let f_chat = compute_router_expert_frequencies(spine_path, layer, &chat_bf16)?;
            for (dst, &fc) in f_main.iter_mut().zip(f_chat.iter()) {
                *dst = 0.65 * fc + 0.35 * (*dst);
            }
        }
        f_main
    } else {
        Vec::new()
    };
    let mean_freq = if freqs.is_empty() {
        1.0
    } else {
        (freqs.iter().sum::<f64>() / NUM_EXPERTS as f64).max(1e-9)
    };

    let w13_res_mask = if w13_nested_count == 0 {
        None
    } else if w13_nested_count >= NUM_EXPERTS {
        Some(vec![1u8; NUM_EXPERTS])
    } else {
        let mut expert_hw1 = vec![1.0f64; NUM_EXPERTS];
        let mut expert_hw3 = vec![1.0f64; NUM_EXPERTS];
        let h13_blk_ref = w13_ldlq
            .as_ref()
            .map(|f| f.hess_blk.as_slice())
            .or_else(|| w13_full_opt.as_ref().map(|f| f.hess_blk128.as_slice()));
        if let Some(hb) = h13_blk_ref {
            // SAFETY: Buffers match `[NUM_EXPERTS, INTER, HIDDEN]` and `[HIDDEN/128, 128, 128]`.
            let rc1 = unsafe {
                fq4_gpu_score_hessian_norms_fp8_blk128(
                    raw.w1_fp8.as_ptr(),
                    raw.w1_sinv.as_ptr(),
                    w13_qin.as_ptr(),
                    w1_qout.as_ptr(),
                    hb.as_ptr(),
                    expert_hw1.as_mut_ptr(),
                    NUM_EXPERTS as u32,
                    INTER as u32,
                    HIDDEN as u32,
                )
            };
            ensure!(
                rc1 == 0,
                "fq4_gpu_score_hessian_norms_fp8_blk128(w1) rc={rc1}"
            );
            // SAFETY: Buffers match `[NUM_EXPERTS, INTER, HIDDEN]` and `[HIDDEN/128, 128, 128]`.
            let rc3 = unsafe {
                fq4_gpu_score_hessian_norms_fp8_blk128(
                    raw.w3_fp8.as_ptr(),
                    raw.w3_sinv.as_ptr(),
                    w13_qin.as_ptr(),
                    w3_qout.as_ptr(),
                    hb.as_ptr(),
                    expert_hw3.as_mut_ptr(),
                    NUM_EXPERTS as u32,
                    INTER as u32,
                    HIDDEN as u32,
                )
            };
            ensure!(
                rc3 == 0,
                "fq4_gpu_score_hessian_norms_fp8_blk128(w3) rc={rc3}"
            );
        }
        let mut ranked: Vec<(f64, usize)> = (0..NUM_EXPERTS)
            .map(|e| {
                let traffic = 0.25 + 0.75 * (freqs[e] / mean_freq).powf(0.65);
                (traffic * (expert_hw1[e] + expert_hw3[e]), e)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut mask = vec![0u8; NUM_EXPERTS];
        for &(_, eid) in &ranked[..w13_nested_count] {
            mask[eid] = 1;
        }
        Some(mask)
    };

    let w2_res_mask = if w2_nested_count == 0 {
        None
    } else if w2_nested_count >= NUM_EXPERTS {
        Some(vec![1u8; NUM_EXPERTS])
    } else {
        let mut expert_hw2 = vec![1.0f64; NUM_EXPERTS];
        let h2_blk_ref = w2_ldlq
            .as_ref()
            .map(|f| f.hess_blk.as_slice())
            .or_else(|| w2_full_opt.as_ref().map(|f| f.hess_blk128.as_slice()));
        if let Some(hb) = h2_blk_ref {
            // SAFETY: Buffers match `[NUM_EXPERTS, HIDDEN, INTER]` and `[INTER/128, 128, 128]`.
            let rc = unsafe {
                fq4_gpu_score_hessian_norms_fp8_blk128(
                    raw.w2_fp8.as_ptr(),
                    raw.w2_sinv.as_ptr(),
                    w2_qin.as_ptr(),
                    w2_qout.as_ptr(),
                    hb.as_ptr(),
                    expert_hw2.as_mut_ptr(),
                    NUM_EXPERTS as u32,
                    HIDDEN as u32,
                    INTER as u32,
                )
            };
            ensure!(rc == 0, "fq4_gpu_score_hessian_norms_fp8_blk128 rc={rc}");
        }
        let mut ranked: Vec<(f64, usize)> = (0..NUM_EXPERTS)
            .map(|e| {
                // Blend router traffic with a 0.25 floor so rarely-used experts with high Hessian
                // weight energy are also protected against tail degradation.
                let traffic = 0.25 + 0.75 * (freqs[e] / mean_freq).powf(0.65);
                (traffic * expert_hw2[e], e)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut mask = vec![0u8; NUM_EXPERTS];
        for &(_, eid) in &ranked[..w2_nested_count] {
            mask[eid] = 1;
        }
        Some(mask)
    };
    drop(cal_bf16_opt);

    let seed_base = 0x4538_4631_3600_0000u64 ^ ((layer as u64) << 16);
    let (p_w1, p_w3) = if let Some(reuse_dir) = reuse_w13_dir {
        ensure!(
            w13_nested_count == 0,
            "--reuse-w13-dir requires w13_nested_count == 0"
        );
        let src_path = reuse_dir.join(format!("layer-{layer:02}.safetensors"));
        let mut rdr = ShardReader::open(&src_path)?;
        let load_reused = |r: &mut ShardReader,
                           pfx: &str,
                           qin: Vec<u32>,
                           qout: Vec<u32>,
                           swiz: Vec<u32>,
                           base_w: usize|
         -> Result<EncodedProjE8F16> {
            let (_, s2_b) = r.read_tensor(&format!("{pfx}.expert_delta_scale2"))?;
            let (_, rb_b) = r.read_tensor(&format!("{pfx}.expert_row_bases"))?;
            let (_, qi_b) = r.read_tensor(&format!("{pfx}.q_in_signs_u32"))?;
            let (_, qo_b) = r.read_tensor(&format!("{pfx}.q_out_signs_u32"))?;
            ensure!(
                qi_b == u32_bytes(&qin) && qo_b == u32_bytes(&qout),
                "reused {pfx} signs mismatch"
            );
            let s2: Vec<f32> = s2_b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let meta_bytes = NUM_EXPERTS * 4 + rb_b.len() + qin.len() * 4 + qout.len() * 4;
            Ok(EncodedProjE8F16 {
                expert_delta_scale2: s2,
                expert_res_beta: None,
                expert_res_mask: None,
                expert_row_bases: rb_b,
                swizzled_words: swiz,
                base_words_per_expert: base_w,
                words_per_expert: base_w,
                q_in_signs: qin,
                q_out_signs: qout,
                eora_rank: 0,
                eora_l_fp8: Vec::new(),
                eora_l_scales: Vec::new(),
                eora_r_fp8: Vec::new(),
                eora_r_scales: Vec::new(),
                scale_group,
                n: INTER,
                k: HIDDEN,
                w_sqnr_db: 10.27,
                h_sqnr_db: 13.80,
                meta_bytes,
            })
        };
        let (_, offs_b) = rdr.read_tensor("expert_bundle_word_offsets")?;
        let (_, w3o_b) = rdr.read_tensor("expert_w3_word_offs")?;
        let (_, w2o_b) = rdr.read_tensor("expert_w2_word_offs")?;
        let (_, bun_b) = rdr.read_tensor("expert_bundles_u32")?;
        let offs: Vec<u64> = offs_b
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let w3o: Vec<u32> = w3o_b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let w2o: Vec<u32> = w2o_b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let bun: Vec<u32> = bun_b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let base_w = w3o[0] as usize;
        let mut sw1 = Vec::with_capacity(NUM_EXPERTS * base_w);
        let mut sw3 = Vec::with_capacity(NUM_EXPERTS * base_w);
        for e in 0..NUM_EXPERTS {
            let b0 = offs[e] as usize;
            let o3 = w3o[e] as usize;
            let o2 = w2o[e] as usize;
            ensure!(
                o3 == base_w && o2 - o3 == base_w,
                "reused w13 base_w mismatch"
            );
            sw1.extend_from_slice(&bun[b0..b0 + o3]);
            sw3.extend_from_slice(&bun[b0 + o3..b0 + o2]);
        }
        let pw1 = load_reused(&mut rdr, "w1", w13_qin.clone(), w1_qout, sw1, base_w)?;
        let pw3 = load_reused(&mut rdr, "w3", w13_qin, w3_qout, sw3, base_w)?;
        drop_file_page_cache(&rdr.file);
        (pw1, pw3)
    } else {
        let pw1 = encode_projection_e8f16_gpu(
            &raw.w1_fp8,
            &raw.w1_sinv,
            INTER,
            HIDDEN,
            w13_qin.clone(),
            w1_qout,
            w13_ldlq.as_ref(),
            w13_full_opt.as_ref(),
            eora_rank,
            scale_group,
            w13_res_mask.clone(),
            seed_base ^ 1,
        )?;
        let pw3 = encode_projection_e8f16_gpu(
            &raw.w3_fp8,
            &raw.w3_sinv,
            INTER,
            HIDDEN,
            w13_qin,
            w3_qout,
            w13_ldlq.as_ref(),
            w13_full_opt.as_ref(),
            eora_rank,
            scale_group,
            w13_res_mask,
            seed_base ^ 3,
        )?;
        (pw1, pw3)
    };
    let p_w2 = encode_projection_e8f16_gpu(
        &raw.w2_fp8,
        &raw.w2_sinv,
        HIDDEN,
        INTER,
        w2_qin,
        w2_qout,
        w2_ldlq.as_ref(),
        w2_full_opt.as_ref(),
        eora_rank,
        scale_group,
        w2_res_mask,
        seed_base ^ 2,
    )?;
    drop(raw);

    let w1_stride_words = p_w1.words_per_expert;
    let w1_base_words = p_w1.base_words_per_expert;
    let w3_stride_words = p_w3.words_per_expert;
    let w3_base_words = p_w3.base_words_per_expert;
    let w2_stride_words = p_w2.words_per_expert;
    let w2_base_words = p_w2.base_words_per_expert;

    let mut bundle_word_offsets = Vec::with_capacity(NUM_EXPERTS);
    let mut bundle_word_lens = Vec::with_capacity(NUM_EXPERTS);
    let mut w3_word_offs = Vec::with_capacity(NUM_EXPERTS);
    let mut w2_word_offs = Vec::with_capacity(NUM_EXPERTS);
    let mut expert_bundles_u32 = Vec::with_capacity(
        NUM_EXPERTS * (w1_base_words + w3_base_words + w2_base_words)
            + w13_nested_count
                * ((w1_stride_words - w1_base_words) + (w3_stride_words - w3_base_words))
            + w2_nested_count * (w2_stride_words - w2_base_words),
    );

    for e in 0..NUM_EXPERTS {
        let base_w = expert_bundles_u32.len();
        bundle_word_offsets.push(base_w as u64);
        let has_w1_res = p_w1.expert_res_mask.as_ref().is_some_and(|m| m[e] != 0);
        let w1_len_e = if has_w1_res {
            w1_stride_words
        } else {
            w1_base_words
        };
        expert_bundles_u32.extend_from_slice(
            &p_w1.swizzled_words[e * w1_stride_words..e * w1_stride_words + w1_len_e],
        );
        let w3_off = (expert_bundles_u32.len() - base_w) as u32;
        let has_w3_res = p_w3.expert_res_mask.as_ref().is_some_and(|m| m[e] != 0);
        let w3_len_e = if has_w3_res {
            w3_stride_words
        } else {
            w3_base_words
        };
        expert_bundles_u32.extend_from_slice(
            &p_w3.swizzled_words[e * w3_stride_words..e * w3_stride_words + w3_len_e],
        );
        let w2_off = (expert_bundles_u32.len() - base_w) as u32;
        let has_w2_res = p_w2.expert_res_mask.as_ref().is_some_and(|m| m[e] != 0);
        let w2_len_e = if has_w2_res {
            w2_stride_words
        } else {
            w2_base_words
        };
        expert_bundles_u32.extend_from_slice(
            &p_w2.swizzled_words[e * w2_stride_words..e * w2_stride_words + w2_len_e],
        );
        let exp_len = expert_bundles_u32.len() - base_w;
        ensure!(
            exp_len.is_multiple_of(PAGE_ALIGN_WORDS),
            "E8-16 expert {e} len={exp_len} not 4096B-aligned"
        );
        bundle_word_lens.push(exp_len as u32);
        w3_word_offs.push(w3_off);
        w2_word_offs.push(w2_off);
    }

    let layer_bytes =
        p_w1.meta_bytes + p_w3.meta_bytes + p_w2.meta_bytes + expert_bundles_u32.len() * 4;
    let bpw = (layer_bytes as f64 * 8.0) / ((NUM_EXPERTS * 3 * INTER * HIDDEN) as f64);

    let mut entries = Vec::with_capacity(20);
    append_proj_meta_entries_e8f16(&mut entries, "w1", &p_w1, tile_k);
    append_proj_meta_entries_e8f16(&mut entries, "w3", &p_w3, tile_k);
    append_proj_meta_entries_e8f16(&mut entries, "w2", &p_w2, tile_k);
    entries.push(StEntry {
        name: "expert_bundle_word_offsets".to_string(),
        dtype: "U64",
        shape: vec![NUM_EXPERTS],
        bytes: u64_bytes(&bundle_word_offsets),
    });
    entries.push(StEntry {
        name: "expert_bundle_word_lens".to_string(),
        dtype: "U32",
        shape: vec![NUM_EXPERTS],
        bytes: u32_bytes(&bundle_word_lens),
    });
    entries.push(StEntry {
        name: "expert_w3_word_offs".to_string(),
        dtype: "U32",
        shape: vec![NUM_EXPERTS],
        bytes: u32_bytes(&w3_word_offs),
    });
    entries.push(StEntry {
        name: "expert_w2_word_offs".to_string(),
        dtype: "U32",
        shape: vec![NUM_EXPERTS],
        bytes: u32_bytes(&w2_word_offs),
    });
    entries.push(StEntry {
        name: "expert_bundles_u32".to_string(),
        dtype: "U32",
        shape: vec![expert_bundles_u32.len()],
        bytes: u32_bytes(&expert_bundles_u32),
    });

    let shard_bytes =
        write_safetensors_with_format(out_shard, &entries, true, "glm53-fq4-e8f16-k288")?;
    Ok((
        bpw,
        shard_bytes,
        p_w1.w_sqnr_db,
        p_w3.w_sqnr_db,
        p_w2.w_sqnr_db,
        p_w1.h_sqnr_db,
        p_w3.h_sqnr_db,
        p_w2.h_sqnr_db,
    ))
}

fn parse_layers_arg(spec: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for tok in spec.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((a, b)) = tok.split_once("..") {
            let s: usize = a.parse()?;
            let e: usize = b.parse()?;
            ensure!(s < e && e <= NUM_LAYERS, "invalid layer range {tok}");
            out.extend(s..e);
        } else {
            let l: usize = tok.parse()?;
            ensure!(l < NUM_LAYERS, "layer {l} >= {NUM_LAYERS}");
            out.push(l);
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let mut meta_dir = PathBuf::from("/home/flocka/models/GLM-5.3-Flash-meta");
    let mut out_root = PathBuf::from("/home/flocka/models/GLM-5.3-Flash-FQ4");
    let mut cache_dir = PathBuf::from("/tmp/glm53_shard_cache");
    let mut layers = (0..NUM_LAYERS).collect::<Vec<_>>();
    let mut tile_k = 1024usize;
    let mut k_div = 0.88f32;
    let mut lam_rel = 0.045f32;
    let mut vp_blend = 0.75f32;
    let mut keep_cache = false;
    let mut skip_global_spine = false;
    let mut use_e8f16 = false;
    let mut overwrite_moe = false;
    let mut imatrix_dir: Option<PathBuf> = None;
    let mut eora_rank: usize = 0;
    let mut scale_group: u32 = 16;
    let mut w2_nested_layers: BTreeSet<usize> = BTreeSet::new();
    let mut w2_adaptive_experts = false;
    let mut w2_adaptive_v2 = false;
    let mut w2_fixed_expert_k: Option<usize> = None;
    let mut w13_fixed_expert_k: Option<usize> = None;
    let mut use_full_ldlq = false;
    let mut full_ldlq_damp = 0.75f64;
    let mut router_chat_dir: Option<PathBuf> = None;
    let mut reuse_w13_dir: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--meta-dir" => meta_dir = PathBuf::from(args.next().context("--meta-dir")?),
            "--out-dir" => out_root = PathBuf::from(args.next().context("--out-dir")?),
            "--cache-dir" => cache_dir = PathBuf::from(args.next().context("--cache-dir")?),
            "--layers" => layers = parse_layers_arg(&args.next().context("--layers")?)?,
            "--tile-k" => tile_k = args.next().context("--tile-k")?.parse()?,
            "--k-div" => k_div = args.next().context("--k-div")?.parse()?,
            "--lam-rel" => lam_rel = args.next().context("--lam-rel")?.parse()?,
            "--vp-blend" => vp_blend = args.next().context("--vp-blend")?.parse()?,
            "--keep-cache" => keep_cache = true,
            "--skip-global-spine" => skip_global_spine = true,
            "--e8f16" => use_e8f16 = true,
            "--e8-g64" => {
                use_e8f16 = true;
                scale_group = 64;
            }
            "--w2-nested-layers" => {
                use_e8f16 = true;
                scale_group = 64;
                let ls = parse_layers_arg(&args.next().context("--w2-nested-layers")?)?;
                w2_nested_layers.extend(ls);
            }
            "--w2-adaptive-experts" => {
                use_e8f16 = true;
                scale_group = 64;
                w2_adaptive_experts = true;
            }
            "--w2-adaptive-v2" => {
                use_e8f16 = true;
                scale_group = 64;
                w2_adaptive_v2 = true;
            }
            "--w13-expert-k" => {
                use_e8f16 = true;
                scale_group = 64;
                let k: usize = args.next().context("--w13-expert-k")?.parse()?;
                ensure!(k <= NUM_EXPERTS, "--w13-expert-k {k} > {NUM_EXPERTS}");
                w13_fixed_expert_k = Some(k);
            }
            "--w2-expert-k" => {
                use_e8f16 = true;
                scale_group = 64;
                let k: usize = args.next().context("--w2-expert-k")?.parse()?;
                ensure!(k <= NUM_EXPERTS, "--w2-expert-k {k} > {NUM_EXPERTS}");
                w2_fixed_expert_k = Some(k);
            }
            "--overwrite-moe" => overwrite_moe = true,
            "--eora-rank" => eora_rank = args.next().context("--eora-rank")?.parse()?,
            "--imatrix-dir" => {
                imatrix_dir = Some(PathBuf::from(args.next().context("--imatrix-dir")?))
            }
            "--full-ldlq" => {
                use_e8f16 = true;
                scale_group = 64;
                use_full_ldlq = true;
            }
            "--full-ldlq-damp" => {
                full_ldlq_damp = args.next().context("--full-ldlq-damp")?.parse()?;
            }
            "--router-chat-dir" => {
                router_chat_dir = Some(PathBuf::from(args.next().context("--router-chat-dir")?));
            }
            "--reuse-w13-dir" => {
                reuse_w13_dir = Some(PathBuf::from(args.next().context("--reuse-w13-dir")?));
            }
            other => bail!("unknown argument `{other}`"),
        }
    }
    ensure!(
        eora_rank <= 32,
        "--eora-rank must be <= 32 (got {eora_rank})"
    );

    fs::create_dir_all(&out_root)?;
    let spine_dir = out_root.join("spine");
    let fq4_dir = out_root.join("fq4-k288");
    let fq4_layers_dir = fq4_dir.join("layers");
    fs::create_dir_all(&spine_dir)?;
    fs::create_dir_all(&fq4_layers_dir)?;
    fs::create_dir_all(&cache_dir)?;

    // Copy config + tokenizer files into `out_root`
    for fname in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ] {
        let src = meta_dir.join(fname);
        let dst = out_root.join(fname);
        if src.is_file() && !dst.is_file() {
            fs::copy(&src, &dst)?;
        }
    }

    // Parse `model.safetensors.index.json`
    let idx_val: Value =
        serde_json::from_slice(&fs::read(meta_dir.join("model.safetensors.index.json"))?)?;
    let wm_obj = idx_val["weight_map"].as_object().context("weight_map")?;
    let mut weight_map = HashMap::with_capacity(wm_obj.len());
    let mut layer_shards: Vec<BTreeSet<String>> = vec![BTreeSet::new(); NUM_LAYERS];
    for (k, v) in wm_obj {
        let s = v.as_str().context("shard str")?.to_string();
        if let Some(rest) = k.strip_prefix("model.language_model.layers.")
            && let Some((l_str, _)) = rest.split_once('.')
            && let Ok(l) = l_str.parse::<usize>()
            && l < NUM_LAYERS
        {
            layer_shards[l].insert(s.clone());
        }
        weight_map.insert(k.clone(), s);
    }

    // 1. Global Spine (`embed_tokens.weight`, `lm_head.weight`, `norm.weight`)
    let global_spine_path = spine_dir.join("spine-global.safetensors");
    if !skip_global_spine && !global_spine_path.is_file() {
        println!("[Global Spine] Downloading model-00001-of-00062.safetensors + norm.weight...");
        let s1_path = download_glm53_shard("model-00001-of-00062.safetensors", &cache_dir)?;
        let mut r1 = ShardReader::open(&s1_path)?;
        let (_, emb_bytes) = r1.read_tensor("model.language_model.embed_tokens.weight")?;
        let (_, lm_bytes) = r1.read_tensor("lm_head.weight")?;
        drop_file_page_cache(&r1.file);
        drop(r1);
        if !keep_cache {
            let _ = fs::remove_file(&s1_path);
        }

        let norm_shard = weight_map
            .get("model.language_model.norm.weight")
            .context("norm.weight missing")?;
        let norm_bf16 = fetch_single_remote_tensor(norm_shard, "model.language_model.norm.weight")?;
        let norm_f32 = bf16_bytes_to_f32_bytes(&norm_bf16)?;

        let entries = vec![
            StEntry {
                name: "model.language_model.embed_tokens.weight".to_string(),
                dtype: "BF16",
                shape: vec![154_880, 4096],
                bytes: emb_bytes,
            },
            StEntry {
                name: "lm_head.weight".to_string(),
                dtype: "BF16",
                shape: vec![154_880, 4096],
                bytes: lm_bytes,
            },
            StEntry {
                name: "model.language_model.norm.weight".to_string(),
                dtype: "F32",
                shape: vec![4096],
                bytes: norm_f32,
            },
        ];
        let g_bytes = write_safetensors(&global_spine_path, &entries, false)?;
        println!(
            "[Global Spine DONE] Wrote {} ({:.3} GB)",
            global_spine_path.display(),
            g_bytes as f64 / 1e9
        );
    }

    // 2. Determine pending layers and sort by first shard name so boundary shards are reused once!
    let mut pending: Vec<usize> = layers
        .into_iter()
        .filter(|&l| {
            let spine_ok = spine_dir
                .join(format!("spine-layer-{l:02}.safetensors"))
                .is_file();
            let moe_ok = l < FIRST_MOE_LAYER
                || (!overwrite_moe
                    && fq4_layers_dir
                        .join(format!("layer-{l:02}.safetensors"))
                        .is_file());
            !(spine_ok && moe_ok)
        })
        .collect();
    pending.sort_by_key(|&l| layer_shards[l].iter().next().cloned().unwrap_or_default());

    println!(
        "=== GLM-5.3-Flash (`320B`, `288/288` Experts = `0%` Pruning) Spine + {} Converter ===",
        if use_e8f16 {
            "Gosset E8-16 Block-LDLQ"
        } else {
            "DFloat4"
        }
    );
    println!("Output root    : {}", out_root.display());
    if let Some(ref idir) = imatrix_dir {
        println!("Imatrix acts   : {}", idir.display());
    }
    println!("Pending layers : {} {:?}", pending.len(), pending);

    if !pending.is_empty() {
        // Compute last step index that needs each shard so we delete each shard at the exact step
        // its last consumer finishes!
        let mut shard_last_step: HashMap<String, usize> = HashMap::new();
        for (step_idx, &l) in pending.iter().enumerate() {
            for s in &layer_shards[l] {
                shard_last_step.insert(s.clone(), step_idx);
            }
        }

        let (tx, rx) = mpsc::sync_channel::<Result<(usize, usize, HashMap<String, PathBuf>)>>(1);
        let pending_dl = pending.clone();
        let lshards_dl = layer_shards.clone();
        let cache_dl = cache_dir.clone();
        let dl_handle = thread::spawn(move || {
            for (step_idx, l) in pending_dl.into_iter().enumerate() {
                let mut map = HashMap::new();
                let mut err = None;
                for s in &lshards_dl[l] {
                    match download_glm53_shard(s, &cache_dl) {
                        Ok(p) => {
                            map.insert(s.clone(), p);
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                let msg = match err {
                    Some(e) => Err(e),
                    None => Ok((step_idx, l, map)),
                };
                let stop = msg.is_err();
                if tx.send(msg).is_err() || stop {
                    break;
                }
            }
        });

        let t_global = Instant::now();
        for _ in 0..pending.len() {
            let (step_idx, layer, shard_paths) = rx.recv().context("downloader closed")??;
            let t_step = Instant::now();
            let mut set = MultiShardSet::open(&shard_paths, &weight_map)?;

            let spine_path = spine_dir.join(format!("spine-layer-{layer:02}.safetensors"));
            let spine_bytes = if spine_path.is_file() {
                fs::metadata(&spine_path)?.len()
            } else {
                build_layer_spine(layer, &mut set, &spine_path)?
            };

            if layer >= FIRST_MOE_LAYER {
                let moe_out = fq4_layers_dir.join(format!("layer-{layer:02}.safetensors"));
                if overwrite_moe || !moe_out.is_file() {
                    let raw = load_layer_routed_fp8(&mut set, layer)?;
                    set.drop_page_caches();
                    drop(set);

                    if use_e8f16 {
                        let (default_w13, default_w2) = if w2_adaptive_v2 {
                            adaptive_v2_nested_counts(layer)
                        } else if w2_adaptive_experts {
                            (0, adaptive_w2_nested_count(layer))
                        } else {
                            (0, 0)
                        };
                        let w13_nested_count = w13_fixed_expert_k.unwrap_or(default_w13);
                        let w2_nested_count = if w2_nested_layers.contains(&layer) {
                            NUM_EXPERTS
                        } else if let Some(k) = w2_fixed_expert_k {
                            k
                        } else {
                            default_w2
                        };
                        let (bpw, moe_bytes, w1, w3, w2, h1, h3, h2) =
                            encode_and_write_moe_layer_e8f16(
                                layer,
                                raw,
                                &spine_path,
                                &moe_out,
                                tile_k,
                                imatrix_dir.as_deref(),
                                eora_rank,
                                scale_group,
                                w13_nested_count,
                                w2_nested_count,
                                use_full_ldlq,
                                full_ldlq_damp,
                                router_chat_dir.as_deref(),
                                reuse_w13_dir.as_deref(),
                            )?;
                        println!(
                            "[Layer {layer:02} E8-g{scale_group}{}{} DONE in {:.1}s] spine={:.2} GB | moe={:.3} GB (bpw={bpw:.4}, 42L={:.2} GiB) | W-SQNR=({w1:.2},{w3:.2},{w2:.2}) dB | H-SQNR=({h1:.2},{h3:.2},{h2:.2}) dB",
                            if w13_nested_count > 0 {
                                format!("+w13-E8-24({w13_nested_count}/{NUM_EXPERTS})")
                            } else {
                                String::new()
                            },
                            if w2_nested_count == NUM_EXPERTS {
                                "+w2-E8-24(all)".to_string()
                            } else if w2_nested_count > 0 {
                                format!("+w2-E8-24({w2_nested_count}/{NUM_EXPERTS})")
                            } else {
                                String::new()
                            },
                            t_step.elapsed().as_secs_f64(),
                            spine_bytes as f64 / 1e9,
                            moe_bytes as f64 / 1e9,
                            (moe_bytes as f64 * 42.0) / (1024.0 * 1024.0 * 1024.0),
                        );
                    } else {
                        let (bpw, moe_bytes, sq1, sq3, sq2) = encode_and_write_moe_layer(
                            layer, raw, &moe_out, tile_k, k_div, lam_rel, vp_blend,
                        )?;
                        println!(
                            "[Layer {layer:02} DONE in {:.1}s] spine={:.2} GB | moe={:.3} GB (bpw={bpw:.4}, 42L proj={:.2} GB) | SQNR w1={sq1:.2} dB, w3={sq3:.2} dB, w2={sq2:.2} dB",
                            t_step.elapsed().as_secs_f64(),
                            spine_bytes as f64 / 1e9,
                            moe_bytes as f64 / 1e9,
                            (moe_bytes as f64 * 42.0) / 1e9,
                        );
                    }
                } else {
                    set.drop_page_caches();
                    drop(set);
                }
            } else {
                set.drop_page_caches();
                drop(set);
                println!(
                    "[Layer {layer:02} (Dense) DONE in {:.1}s] spine={:.3} GB",
                    t_step.elapsed().as_secs_f64(),
                    spine_bytes as f64 / 1e9
                );
            }

            if !keep_cache {
                for (sname, spath) in &shard_paths {
                    if shard_last_step.get(sname).copied() == Some(step_idx) {
                        let _ = fs::remove_file(spath);
                    }
                }
            }
        }
        dl_handle.join().expect("downloader thread panicked");
        println!(
            "=== Finished {} layers in {:.1}s ===",
            pending.len(),
            t_global.elapsed().as_secs_f64()
        );
    }

    // Write / refresh `fq4-k288/manifest.json` (matches `Fq4ExpertArena` schema!)
    let mut present = Vec::new();
    let mut shards_json = Vec::new();
    let mut total_moe_bytes = 0u64;
    for l in FIRST_MOE_LAYER..NUM_LAYERS {
        let rel = format!("layers/layer-{l:02}.safetensors");
        let p = fq4_dir.join(&rel);
        if let Ok(m) = fs::metadata(&p) {
            present.push(l);
            total_moe_bytes += m.len();
            shards_json.push(json!({
                "layer": l,
                "file": rel,
                "file_bytes": m.len(),
            }));
        }
    }
    let (fmt_id, kern_id) = if use_e8f16 {
        ("glm53-fq4-e8f16-k288", "fq4_e8f16_moe_sm121")
    } else {
        ("glm53-fq4-df4-k288", "fq4_dfloat4_moe_sm121")
    };
    let manifest = json!({
        "format": fmt_id,
        "kernel": kern_id,
        "imatrix_ldlq": imatrix_dir.is_some(),
        "model": "GLM-5.3-Flash",
        "experts_per_layer": NUM_EXPERTS,
        "num_experts": NUM_EXPERTS,
        "pruned_experts": 0,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INTER,
        "first_moe_layer": FIRST_MOE_LAYER,
        "num_hidden_layers": NUM_LAYERS,
        "tile_k": tile_k,
        "k_div": k_div,
        "lam_rel": lam_rel,
        "vp_blend": vp_blend,
        "page_alignment_bytes": 4096,
        "layers_present": present.len(),
        "layer_ids": present,
        "total_pack_bytes": total_moe_bytes,
        "total_moe_bytes": total_moe_bytes,
        "shards": shards_json,
    });
    fs::write(
        fq4_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    Ok(())
}
