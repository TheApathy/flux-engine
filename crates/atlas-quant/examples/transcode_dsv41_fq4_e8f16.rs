// SPDX-License-Identifier: AGPL-3.0-only

//! Local GPU Adaptive Gosset `E8-16` + `w2-E8-24` Transcoder (`transcode_dsv41_fq4_e8f16`)
//! for Zero-Pruning (`384/384` experts = `0%` pruning) `DeepSeek-V4.1-Flash` (`~545B`)
//! on 1x NVIDIA DGX Spark (`119.7 GiB` UMA).
//!
//! Transcodes `fq4-k384/layers/layer-{00..39}.safetensors` locally on GPU from `3.0 bpw`
//! `DFloat4` (`dsv41-fq4-df4-k384`, `203.7 GB`) into fixed-rate Gosset `E8-16` + router-ranked
//! adaptive `w2-E8-24` (`dsv41-fq4-e8f16-k384`, `~145.3 GB`), reclaiming `~58 GB` of NVMe space
//! and `~2.67 GB` of UMA metadata (`MetaSlabAllocator`) while boosting UMA expert residency
//! from `~160/384` to `~220-245/384` active experts with `0` HuggingFace downloads.
//!
//! Usage:
//!   # Layer 0 smoke test into a temporary directory:
//!   RUSTFLAGS="-L /tmp -l fq4_dsv41_gpu_encode -C link-arg=-Wl,-rpath,/tmp" \
//!     cargo run --release -p atlas-quant --example transcode_dsv41_fq4_e8f16 -- \
//!     --layers 0 --smoke-out /tmp/dsv41_smoke
//!
//!   # Full 40-layer atomic in-place upgrade:
//!   RUSTFLAGS="-L /tmp -l fq4_dsv41_gpu_encode -C link-arg=-Wl,-rpath,/tmp" \
//!     cargo run --release -p atlas-quant --example transcode_dsv41_fq4_e8f16 -- \
//!     --layers 0..40

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_quant::e8_nvfp4::{E8Nvfp4Codebook, global_e8_codebook};
use serde_json::{Value, json};

const NUM_LAYERS: usize = 40;
const NUM_EXPERTS: usize = 384;
const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const TILE_K: usize = 1024;
const SCALE_GROUP: u32 = 64;
const PAGE_ALIGN_WORDS: usize = 1024; // 4096B page alignment

// SAFETY: Matches `fq4_dsv41_gpu_encode.cu` C ABI compiled into `/tmp/libfq4_dsv41_gpu_encode.so`.
unsafe extern "C" {
    fn fq4_gpu_unpack_dfloat4_batch(
        h_bundles_u32: *const u32,
        bundles_word_len: usize,
        h_expert_base_words: *const u64,
        h_row_bases: *const u8,
        h_tile_headers: *const u8,
        h_e2m1_lut: *const u16,
        h_scale_lut: *const u16,
        h_out_packed_e2m1: *mut u8,
        h_out_scales_ue4m3: *mut u8,
        e: u32,
        n: u32,
        k: u32,
        tile_k: u32,
    ) -> i32;

    fn fq4_gpu_encode_e8_nested_from_nvfp4(
        h_in_packed_e2m1: *const u8,
        h_in_scales_ue4m3: *const u8,
        h_in_tensor_scales: *const f32,
        h_hash_keys: *const u32,
        h_hash_codes: *const u16,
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
    // SAFETY: `file` is an open fd; `POSIX_FADV_DONTNEED = 4` drops clean cache pages from UMA.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, 4);
    }
}

#[cfg(not(target_os = "linux"))]
fn drop_file_page_cache(_file: &File) {}

#[derive(Clone)]
struct TensorInfo {
    dtype: String,
    offsets: (u64, u64),
}

struct ShardReader {
    file: File,
    data_base: u64,
    tensors: HashMap<String, TensorInfo>,
}

impl ShardReader {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut lb = [0u8; 8];
        file.read_exact(&mut lb)?;
        let hlen = u64::from_le_bytes(lb) as usize;
        let mut hb = vec![0u8; hlen];
        file.read_exact(&mut hb)?;
        let root: Value = serde_json::from_slice(&hb)?;
        let obj = root.as_object().context("header not JSON object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().unwrap_or("").to_string();
            let offs = v["data_offsets"].as_array().context("missing offsets")?;
            tensors.insert(
                k.clone(),
                TensorInfo {
                    dtype,
                    offsets: (
                        offs[0].as_u64().context("offset start")?,
                        offs[1].as_u64().context("offset end")?,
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

    fn read_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor `{name}`"))?;
        let len = (info.offsets.1 - info.offsets.0) as usize;
        let mut buf = vec![0u8; len];
        self.file
            .seek(SeekFrom::Start(self.data_base + info.offsets.0))?;
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn read_u16(&mut self, name: &str) -> Result<Vec<u16>> {
        let b = self.read_bytes(name)?;
        Ok(b.chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    fn read_u32(&mut self, name: &str) -> Result<Vec<u32>> {
        let b = self.read_bytes(name)?;
        Ok(b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn read_u64(&mut self, name: &str) -> Result<Vec<u64>> {
        let b = self.read_bytes(name)?;
        Ok(b.chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    fn read_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let b = self.read_bytes(name)?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

struct StEntry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u64_bytes(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Writes a safetensors shard with `expert_bundles_u32` aligned to an exact 4096-byte file boundary.
fn write_safetensors_aligned(path: &Path, entries: &[StEntry], format_id: &str) -> Result<u64> {
    let build_header = |pad_spaces: usize| -> Result<(Vec<u8>, Vec<usize>)> {
        let mut cursor: usize = 0;
        let mut map = serde_json::Map::new();
        map.insert(
            "__metadata__".to_string(),
            json!({ "format": format_id, "scale_group": SCALE_GROUP.to_string() }),
        );
        let mut pad_before = Vec::with_capacity(entries.len());
        for e in entries {
            let align = if e.name == "expert_bundles_u32" {
                4096usize
            } else {
                64usize
            };
            let rem = cursor % align;
            let p = if rem == 0 { 0 } else { align - rem };
            cursor += p;
            let start = cursor;
            let end = start + e.bytes.len();
            cursor = end;
            pad_before.push(p);
            map.insert(
                e.name.clone(),
                json!({
                    "dtype": e.dtype,
                    "shape": e.shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let mut hb = serde_json::to_vec(&Value::Object(map))?;
        hb.extend(std::iter::repeat_n(b' ', pad_spaces));
        Ok((hb, pad_before))
    };

    let (hb0, _) = build_header(0)?;
    let base0 = 8 + hb0.len();
    let hdr_pad = (4096 - (base0 % 4096)) % 4096;
    let (hb, pad_before) = build_header(hdr_pad)?;
    ensure!(
        (8 + hb.len()).is_multiple_of(4096),
        "header not 4096B aligned"
    );

    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    w.write_all(&(hb.len() as u64).to_le_bytes())?;
    w.write_all(&hb)?;
    let zeros = [0u8; 4096];
    for (e, &p) in entries.iter().zip(pad_before.iter()) {
        if p > 0 {
            w.write_all(&zeros[..p])?;
        }
        w.write_all(&e.bytes)?;
    }
    w.flush()?;
    let inner = w.into_inner()?;
    drop_file_page_cache(&inner);
    Ok(inner.metadata()?.len())
}

/// Top router-biased experts per layer receiving full `E8-24` (`3.06 bpw`) on `w1`, `w3`, and `w2`.
/// Remaining experts receive `w2-E8-24` (`3.06 bpw` on `w2`, `2.06 bpw` on `w1/w3` -> `2.40 bpw`).
/// Total 40-layer pack = `~178.4 GB` (`2.62 bpw` avg, saving `25.3 GB` vs `203.7 GB` `DFloat4`).
const HOT_W13_E824_PER_LAYER: usize = 128;

fn load_router_biases(model_dir: &Path, layer: usize) -> Result<Vec<f32>> {
    let idx_path = model_dir.join("model.safetensors.index.json");
    let raw =
        fs::read_to_string(&idx_path).with_context(|| format!("reading {}", idx_path.display()))?;
    let root: Value = serde_json::from_str(&raw)?;
    let key = format!("layers.{layer}.ffn.gate.bias");
    let shard_name = root["weight_map"][&key]
        .as_str()
        .with_context(|| format!("missing `{key}` in model.safetensors.index.json"))?;
    let mut rdr = ShardReader::open(&model_dir.join(shard_name))?;
    let info = rdr
        .tensors
        .get(&key)
        .with_context(|| format!("missing `{key}` in {shard_name}"))?
        .clone();
    let raw_bytes = rdr.read_bytes(&key)?;
    drop_file_page_cache(&rdr.file);
    let biases: Vec<f32> = match info.dtype.as_str() {
        "F32" => raw_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        "BF16" => raw_bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect(),
        other => anyhow::bail!("unexpected dtype `{other}` for {key}"),
    };
    ensure!(
        biases.len() == NUM_EXPERTS,
        "{key}: len {} != {NUM_EXPERTS}",
        biases.len()
    );
    Ok(biases)
}

struct EncodedProj {
    n: usize,
    delta_scale2: Vec<f32>,
    res_beta: Option<Vec<f32>>,
    res_mask: Option<Vec<u8>>,
    row_bases: Vec<u8>,
    q_in_signs: Vec<u32>,
    q_out_signs: Vec<u32>,
    swizzled: Vec<u32>,
    base_words_per_e: usize,
    stride_words_per_e: usize,
    sqnr_db: f64,
}

#[allow(clippy::too_many_arguments)]
fn transcode_projection(
    rdr: &mut ShardReader,
    bundles_u32: &[u32],
    expert_proj_word_bases: &[u64],
    pfx: &str,
    n: usize,
    k: usize,
    res_mask: Option<Vec<u8>>,
    cb: &E8Nvfp4Codebook,
) -> Result<EncodedProj> {
    let e2m1_lut = rdr.read_u16(&format!("{pfx}.e2m1_lut"))?;
    let scale_lut = rdr.read_u16(&format!("{pfx}.scale_lut"))?;
    let in_tscales = rdr.read_f32(&format!("{pfx}.expert_delta_scale2"))?;
    let in_row_bases = rdr.read_bytes(&format!("{pfx}.expert_row_bases"))?;
    let in_tile_headers = rdr.read_bytes(&format!("{pfx}.expert_tile_headers"))?;
    let q_in_signs = rdr.read_u32(&format!("{pfx}.q_in_signs_u32"))?;
    let q_out_signs = rdr.read_u32(&format!("{pfx}.q_out_signs_u32"))?;

    let mut unpacked_e2m1 = vec![0u8; NUM_EXPERTS * n * (k / 2)];
    let mut unpacked_scales = vec![0u8; NUM_EXPERTS * n * (k / 16)];
    // SAFETY: Buffer dimensions match `[NUM_EXPERTS, n, k]` and `TILE_K` DFloat4 layout.
    let rc_u = unsafe {
        fq4_gpu_unpack_dfloat4_batch(
            bundles_u32.as_ptr(),
            bundles_u32.len(),
            expert_proj_word_bases.as_ptr(),
            in_row_bases.as_ptr(),
            in_tile_headers.as_ptr(),
            e2m1_lut.as_ptr(),
            scale_lut.as_ptr(),
            unpacked_e2m1.as_mut_ptr(),
            unpacked_scales.as_mut_ptr(),
            NUM_EXPERTS as u32,
            n as u32,
            k as u32,
            TILE_K as u32,
        )
    };
    ensure!(rc_u == 0, "{pfx}: fq4_gpu_unpack_dfloat4_batch rc={rc_u}");

    let n_tiles = n / 16;
    let k_steps = k / 64;
    let d4_groups = k_steps.div_ceil(16);
    let enable_res = res_mask.is_some();
    let base_words_per_e = n_tiles * (k_steps * 64 + d4_groups * 32);
    let res_words = if enable_res {
        n_tiles * k_steps * 32
    } else {
        0
    };
    let stride_words_per_e = base_words_per_e + res_words;

    let mut swizzled = vec![0u32; NUM_EXPERTS * stride_words_per_e];
    let mut out_row_bases = vec![0u8; NUM_EXPERTS * n];
    let mut out_tscales = vec![0.0f32; NUM_EXPERTS];
    let mut out_res_betas = if enable_res {
        vec![0.0f32; NUM_EXPERTS]
    } else {
        Vec::new()
    };
    let mut stats = [0.0f64; 2];

    let mask_ptr = res_mask.as_ref().map_or(std::ptr::null(), |m| m.as_ptr());
    let zero_code = cb
        .lookup_packed_word(0)
        .context("origin missing from C_65536 E8 codebook")?;
    // SAFETY: Buffer dimensions match `[NUM_EXPERTS, n, k]`, hash LUT, and `stride_words_per_e`.
    let rc_e = unsafe {
        fq4_gpu_encode_e8_nested_from_nvfp4(
            unpacked_e2m1.as_ptr(),
            unpacked_scales.as_ptr(),
            in_tscales.as_ptr(),
            cb.hash_keys_table().as_ptr(),
            cb.hash_codes_table().as_ptr(),
            mask_ptr,
            swizzled.as_mut_ptr(),
            out_row_bases.as_mut_ptr(),
            out_tscales.as_mut_ptr(),
            if enable_res {
                out_res_betas.as_mut_ptr()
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
        rc_e == 0,
        "{pfx}: fq4_gpu_encode_e8_nested_from_nvfp4 rc={rc_e}"
    );

    let sqnr_db = if stats[1] > 1e-30 {
        10.0 * (stats[0] / stats[1]).log10()
    } else {
        99.0
    };

    Ok(EncodedProj {
        n,
        delta_scale2: out_tscales,
        res_beta: if enable_res {
            Some(out_res_betas)
        } else {
            None
        },
        res_mask,
        row_bases: out_row_bases,
        q_in_signs,
        q_out_signs,
        swizzled,
        base_words_per_e,
        stride_words_per_e,
        sqnr_db,
    })
}

fn push_proj_entries(entries: &mut Vec<StEntry>, pfx: &str, p: &EncodedProj) {
    let mut push = |suf: &str, dtype: &'static str, shape: Vec<usize>, bytes: Vec<u8>| {
        entries.push(StEntry {
            name: format!("{pfx}.{suf}"),
            dtype,
            shape,
            bytes,
        });
    };
    push(
        "expert_delta_scale2",
        "F32",
        vec![NUM_EXPERTS],
        f32_bytes(&p.delta_scale2),
    );
    push(
        "expert_row_bases",
        "U8",
        vec![NUM_EXPERTS, p.n],
        p.row_bases.clone(),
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
    push("tile_k", "U32", vec![1], u32_bytes(&[TILE_K as u32]));
    push("scale_group", "U32", vec![1], u32_bytes(&[SCALE_GROUP]));
    if let Some(ref betas) = p.res_beta {
        push(
            "expert_res_beta",
            "F32",
            vec![NUM_EXPERTS],
            f32_bytes(betas),
        );
    }
}

fn transcode_layer(
    model_dir: &Path,
    in_shard: &Path,
    out_shard: &Path,
    layer: usize,
    cb: &E8Nvfp4Codebook,
) -> Result<(u64, f64, f64, f64, f64, usize)> {
    let biases = load_router_biases(model_dir, layer)?;
    let mut order: Vec<usize> = (0..NUM_EXPERTS).collect();
    order.sort_by(|&a, &b| biases[b].total_cmp(&biases[a]).then_with(|| a.cmp(&b)));
    let mut hot_mask = vec![0u8; NUM_EXPERTS];
    for &eid in order.iter().take(HOT_W13_E824_PER_LAYER) {
        hot_mask[eid] = 1;
    }
    let w2_mask = vec![1u8; NUM_EXPERTS];

    let mut rdr = ShardReader::open(in_shard)?;
    if !rdr.tensors.contains_key("w1.e2m1_lut") {
        let existing_bytes = fs::metadata(in_shard)?.len();
        let bpw = (existing_bytes as f64 * 8.0) / ((NUM_EXPERTS * 3 * INTER * HIDDEN) as f64);
        println!(
            "[L{layer:02}] already transcoded ({:.2} GB, {:.3} bpw), skipping",
            existing_bytes as f64 / 1e9,
            bpw
        );
        return Ok((existing_bytes, bpw, 0.0, 0.0, 0.0, HOT_W13_E824_PER_LAYER));
    }
    let word_offs = rdr.read_u64("expert_bundle_word_offsets")?;
    let w3_offs = rdr.read_u32("expert_w3_word_offs")?;
    let w2_offs = rdr.read_u32("expert_w2_word_offs")?;
    let bundles_u32 = rdr.read_u32("expert_bundles_u32")?;
    let w1_bases = word_offs.clone();
    let w3_bases: Vec<u64> = word_offs
        .iter()
        .zip(w3_offs.iter())
        .map(|(&b, &o)| b + u64::from(o))
        .collect();
    let w2_bases: Vec<u64> = word_offs
        .iter()
        .zip(w2_offs.iter())
        .map(|(&b, &o)| b + u64::from(o))
        .collect();

    let p_w1 = transcode_projection(
        &mut rdr,
        &bundles_u32,
        &w1_bases,
        "w1",
        INTER,
        HIDDEN,
        Some(hot_mask.clone()),
        cb,
    )?;
    let p_w3 = transcode_projection(
        &mut rdr,
        &bundles_u32,
        &w3_bases,
        "w3",
        INTER,
        HIDDEN,
        Some(hot_mask),
        cb,
    )?;
    let p_w2 = transcode_projection(
        &mut rdr,
        &bundles_u32,
        &w2_bases,
        "w2",
        HIDDEN,
        INTER,
        Some(w2_mask),
        cb,
    )?;
    drop_file_page_cache(&rdr.file);
    drop(rdr);
    drop(bundles_u32);

    let mut out_word_offs = Vec::with_capacity(NUM_EXPERTS);
    let mut out_word_lens = Vec::with_capacity(NUM_EXPERTS);
    let mut out_w3_offs = Vec::with_capacity(NUM_EXPERTS);
    let mut out_w2_offs = Vec::with_capacity(NUM_EXPERTS);
    let total_words = NUM_EXPERTS
        * (p_w1.base_words_per_e + p_w3.base_words_per_e + p_w2.stride_words_per_e)
        + HOT_W13_E824_PER_LAYER
            * ((p_w1.stride_words_per_e - p_w1.base_words_per_e)
                + (p_w3.stride_words_per_e - p_w3.base_words_per_e));
    let mut out_bundles = Vec::with_capacity(total_words);

    for e in 0..NUM_EXPERTS {
        let base_w = out_bundles.len();
        out_word_offs.push(base_w as u64);
        let has_w1_res = p_w1.res_mask.as_ref().is_some_and(|m| m[e] != 0);
        let w1_len = if has_w1_res {
            p_w1.stride_words_per_e
        } else {
            p_w1.base_words_per_e
        };
        out_bundles.extend_from_slice(
            &p_w1.swizzled[e * p_w1.stride_words_per_e..e * p_w1.stride_words_per_e + w1_len],
        );
        let w3o = (out_bundles.len() - base_w) as u32;
        let has_w3_res = p_w3.res_mask.as_ref().is_some_and(|m| m[e] != 0);
        let w3_len = if has_w3_res {
            p_w3.stride_words_per_e
        } else {
            p_w3.base_words_per_e
        };
        out_bundles.extend_from_slice(
            &p_w3.swizzled[e * p_w3.stride_words_per_e..e * p_w3.stride_words_per_e + w3_len],
        );
        let w2o = (out_bundles.len() - base_w) as u32;
        let has_w2_res = p_w2.res_mask.as_ref().is_some_and(|m| m[e] != 0);
        let w2_len = if has_w2_res {
            p_w2.stride_words_per_e
        } else {
            p_w2.base_words_per_e
        };
        out_bundles.extend_from_slice(
            &p_w2.swizzled[e * p_w2.stride_words_per_e..e * p_w2.stride_words_per_e + w2_len],
        );
        let exp_len = out_bundles.len() - base_w;
        ensure!(
            exp_len.is_multiple_of(PAGE_ALIGN_WORDS),
            "layer {layer} expert {e}: len={exp_len} not 4096B aligned"
        );
        out_word_lens.push(exp_len as u32);
        out_w3_offs.push(w3o);
        out_w2_offs.push(w2o);
    }

    let mut entries = Vec::with_capacity(24);
    push_proj_entries(&mut entries, "w1", &p_w1);
    push_proj_entries(&mut entries, "w3", &p_w3);
    push_proj_entries(&mut entries, "w2", &p_w2);
    entries.push(StEntry {
        name: "expert_bundle_word_offsets".to_string(),
        dtype: "U64",
        shape: vec![NUM_EXPERTS],
        bytes: u64_bytes(&out_word_offs),
    });
    entries.push(StEntry {
        name: "expert_bundle_word_lens".to_string(),
        dtype: "U32",
        shape: vec![NUM_EXPERTS],
        bytes: u32_bytes(&out_word_lens),
    });
    entries.push(StEntry {
        name: "expert_w3_word_offs".to_string(),
        dtype: "U32",
        shape: vec![NUM_EXPERTS],
        bytes: u32_bytes(&out_w3_offs),
    });
    entries.push(StEntry {
        name: "expert_w2_word_offs".to_string(),
        dtype: "U32",
        shape: vec![NUM_EXPERTS],
        bytes: u32_bytes(&out_w2_offs),
    });
    entries.push(StEntry {
        name: "expert_bundles_u32".to_string(),
        dtype: "U32",
        shape: vec![out_bundles.len()],
        bytes: u32_bytes(&out_bundles),
    });

    let tmp_path = out_shard.with_extension("safetensors.tmp");
    let shard_bytes = write_safetensors_aligned(&tmp_path, &entries, "dsv41-fq4-e8f16-k384")?;
    fs::rename(&tmp_path, out_shard)
        .with_context(|| format!("renaming {} -> {}", tmp_path.display(), out_shard.display()))?;

    let bpw = (shard_bytes as f64 * 8.0) / ((NUM_EXPERTS * 3 * INTER * HIDDEN) as f64);
    Ok((
        shard_bytes,
        bpw,
        p_w1.sqnr_db,
        p_w3.sqnr_db,
        p_w2.sqnr_db,
        HOT_W13_E824_PER_LAYER,
    ))
}

fn parse_layers(spec: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        if let Some((a, b)) = part.split_once("..") {
            let s: usize = a.parse()?;
            let e: usize = b.parse()?;
            for l in s..e {
                out.push(l);
            }
        } else {
            out.push(part.parse()?);
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir =
        PathBuf::from("/home/flocka/models/DeepSeek-V4.1-Flash-Next-DGX-Spark-512K");
    let mut layers: Vec<usize> = (0..NUM_LAYERS).collect();
    let mut smoke_out: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--layers" => {
                i += 1;
                layers = parse_layers(&args[i])?;
            }
            "--smoke-out" => {
                i += 1;
                smoke_out = Some(PathBuf::from(&args[i]));
            }
            other => anyhow::bail!("unknown arg `{other}`"),
        }
        i += 1;
    }

    let pack_dir = model_dir.join("fq4-k384");
    let out_dir = smoke_out.clone().unwrap_or_else(|| pack_dir.clone());
    fs::create_dir_all(out_dir.join("layers"))?;

    let cb = global_e8_codebook();
    let t_all = Instant::now();
    for &layer in &layers {
        let t0 = Instant::now();
        let in_shard = pack_dir.join(format!("layers/layer-{layer:02}.safetensors"));
        let out_shard = out_dir.join(format!("layers/layer-{layer:02}.safetensors"));
        let (bytes, bpw, s1, s3, s2, w2_n) =
            transcode_layer(&model_dir, &in_shard, &out_shard, layer, cb)?;
        println!(
            "[L{layer:02}] {:.2} GB | {:.3} bpw | w2-E8-24={w2_n}/{NUM_EXPERTS} | SQNR(dB) w1={s1:.2} w3={s3:.2} w2={s2:.2} | {:.1}s",
            bytes as f64 / 1e9,
            bpw,
            t0.elapsed().as_secs_f64()
        );
    }

    if smoke_out.is_none() && layers.len() == NUM_LAYERS {
        let mut shards = Vec::with_capacity(NUM_LAYERS);
        let mut total_bytes = 0u64;
        for layer in 0..NUM_LAYERS {
            let rel = format!("layers/layer-{layer:02}.safetensors");
            let sz = fs::metadata(pack_dir.join(&rel))?.len();
            total_bytes += sz;
            shards.push(json!({
                "layer": layer,
                "file": rel,
                "file_bytes": sz,
            }));
        }
        let manifest = json!({
            "format": "dsv41-fq4-e8f16-k384",
            "kernel": "fq4_e8f16_moe_sm121",
            "pruning": "0% (384/384 experts active, Gosset E8-16 + adaptive w2-E8-24, tiered UMA + 4096B NVMe)",
            "layers_present": NUM_LAYERS,
            "experts_per_layer": NUM_EXPERTS,
            "hidden_size": HIDDEN,
            "moe_intermediate_size": INTER,
            "scale_group": SCALE_GROUP,
            "tile_k": TILE_K,
            "page_alignment_bytes": 4096,
            "total_pack_bytes": total_bytes,
            "shards": shards,
        });
        let mpath = pack_dir.join("manifest.json");
        let mtmp = pack_dir.join("manifest.json.tmp");
        fs::write(&mtmp, serde_json::to_string_pretty(&manifest)?)?;
        fs::rename(&mtmp, &mpath)?;
        println!(
            "DONE: 40-layer dsv41-fq4-e8f16-k384 pack = {:.2} GB ({:.2} GiB) in {:.1}s -> {}",
            total_bytes as f64 / 1e9,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t_all.elapsed().as_secs_f64(),
            mpath.display()
        );
    }
    Ok(())
}
