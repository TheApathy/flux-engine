// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-threaded `dsv41-fq15-k384` Converter for `DeepSeek-V4.1-Flash-1214` (`~545B`, `384` experts).
//!
//! Converts upstream `MXFP4` safetensors shards (`model-{00003..00042}-of-00048.safetensors`)
//! into a `0%`-pruning, `100%`-UMA single-DGX-Spark pack (`93.6 GiB` total across 40 layers):
//!   - Top `256` experts/layer (by `layers.{l}.ffn.gate.bias`): `1.6875 bpw` Base-3 Hadamard-128 ternary
//!   - Cold `128` experts/layer: `1.0625 bpw` 1-bit Hadamard-128 sign
//!
//! Usage:
//!   cargo run --release -p atlas-quant --example convert_dsv41_fq15_k384 -- \
//!     --shard /path/to/model-00003-of-00048.safetensors --layer 0 --out-dir /tmp/fq15_smoke

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use atlas_quant::fq15_ternary::{
    FQ15_DEFAULT_TERNARY_THRESH, Fq15Base3Tensor, Fq15Sign1bTensor, dsv41_single_spark_budget,
};
use serde_json::{Value, json};

const NUM_EXPERTS: usize = 384;
const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const DEFAULT_BASE3: usize = 192;

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

struct TensorMeta {
    dtype: String,
    shape: Vec<u64>,
    start: u64,
    end: u64,
}

fn read_safetensors_header(file: &mut File) -> Result<(u64, HashMap<String, TensorMeta>)> {
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let mut hdr_raw = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr_raw)?;
    let parsed: Value = serde_json::from_slice(&hdr_raw).context("parsing safetensors header")?;
    let obj = parsed
        .as_object()
        .context("safetensors header not an object")?;
    let mut map = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(Value::as_str)
            .context("missing dtype")?
            .to_owned();
        let shape = v
            .get("shape")
            .and_then(Value::as_array)
            .context("missing shape")?
            .iter()
            .map(|x| x.as_u64().context("bad shape dim"))
            .collect::<Result<Vec<_>>>()?;
        let offs = v
            .get("data_offsets")
            .and_then(Value::as_array)
            .context("missing data_offsets")?;
        let start = offs[0].as_u64().context("bad start offset")?;
        let end = offs[1].as_u64().context("bad end offset")?;
        map.insert(
            k.clone(),
            TensorMeta {
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok((8 + hdr_len, map))
}

fn write_stripped_dense_shard(
    src: &mut File,
    data_base: u64,
    index: &HashMap<String, TensorMeta>,
    out_path: &PathBuf,
) -> Result<u64> {
    let mut keys: Vec<&String> = index.keys().filter(|k| !k.contains(".experts.")).collect();
    keys.sort();

    let mut hdr = serde_json::Map::new();
    let mut offset = 0u64;
    let mut blobs = Vec::with_capacity(keys.len());
    for k in &keys {
        let meta = &index[*k];
        let raw = read_tensor_bytes(src, data_base, meta)?;
        let len = raw.len() as u64;
        hdr.insert(
            (*k).clone(),
            json!({
                "dtype": meta.dtype,
                "shape": meta.shape,
                "data_offsets": [offset, offset + len],
            }),
        );
        offset += len;
        blobs.push(raw);
    }
    let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr))?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut out = BufWriter::new(File::create(out_path)?);
    out.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    out.write_all(&hdr_bytes)?;
    for b in &blobs {
        out.write_all(b)?;
    }
    out.flush()?;
    Ok(8 + hdr_bytes.len() as u64 + offset)
}

fn read_tensor_bytes(file: &mut File, base: u64, meta: &TensorMeta) -> Result<Vec<u8>> {
    let len = (meta.end - meta.start) as usize;
    let mut buf = vec![0u8; len];
    file.seek(SeekFrom::Start(base + meta.start))?;
    file.read_exact(&mut buf)?;
    Ok(buf)
}

fn dequant_mxfp4(w_packed: &[u8], s_e8m0: &[u8], n: usize, k: usize) -> Vec<f32> {
    let half_k = k / 2;
    let groups = k / 32;
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        let wr = &w_packed[r * half_k..(r + 1) * half_k];
        let sr = &s_e8m0[r * groups..(r + 1) * groups];
        let dst = &mut out[r * k..(r + 1) * k];
        for g in 0..groups {
            let scale = f32::from_bits(u32::from(sr[g]) << 23);
            let wb = &wr[g * 16..(g + 1) * 16];
            let d = &mut dst[g * 32..(g + 1) * 32];
            for j in 0..16 {
                let b = wb[j];
                d[2 * j] = E2M1_LUT[usize::from(b & 0x0F)] * scale;
                d[2 * j + 1] = E2M1_LUT[usize::from(b >> 4)] * scale;
            }
        }
    }
    out
}

struct PackedExpert {
    eid: usize,
    is_base3: bool,
    payload: Vec<u8>,
}

fn serialize_base3(t: &Fq15Base3Tensor, dst: &mut Vec<u8>) {
    dst.extend_from_slice(&t.packed);
    dst.extend_from_slice(&t.block_scales);
    for &s in &t.row_scales {
        dst.extend_from_slice(&s.to_le_bytes());
    }
}

fn serialize_sign1b(t: &Fq15Sign1bTensor, dst: &mut Vec<u8>) {
    dst.extend_from_slice(&t.packed);
    dst.extend_from_slice(&t.block_scales);
    for &s in &t.row_scales {
        dst.extend_from_slice(&s.to_le_bytes());
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut shard_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut strip_dense_out: Option<PathBuf> = None;
    let mut layer: usize = 0;
    let mut max_experts: usize = NUM_EXPERTS;
    let mut n_base3: usize = DEFAULT_BASE3;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--shard" => {
                i += 1;
                shard_path = Some(PathBuf::from(args.get(i).context("--shard requires path")?));
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(
                    args.get(i).context("--out-dir requires path")?,
                ));
            }
            "--strip-dense-out" => {
                i += 1;
                strip_dense_out = Some(PathBuf::from(
                    args.get(i).context("--strip-dense-out requires path")?,
                ));
            }
            "--layer" => {
                i += 1;
                layer = args.get(i).context("--layer requires value")?.parse()?;
            }
            "--max-experts" => {
                i += 1;
                max_experts = args
                    .get(i)
                    .context("--max-experts requires value")?
                    .parse()?;
            }
            "--base3-experts" => {
                i += 1;
                n_base3 = args
                    .get(i)
                    .context("--base3-experts requires value")?
                    .parse()?;
            }
            other => bail!("unknown argument: {other}"),
        }
        i += 1;
    }

    let n_sign1b = NUM_EXPERTS
        .checked_sub(n_base3)
        .context("--base3-experts exceeds 384")?;
    let shard_path = shard_path.context("--shard is required")?;
    let out_dir = out_dir.context("--out-dir is required")?;
    fs::create_dir_all(&out_dir)?;

    let budget = dsv41_single_spark_budget(40, NUM_EXPERTS, n_base3, n_sign1b, HIDDEN, INTER)?;
    println!(
        "=== dsv41-fq15-k384 Converter (Layer {layer}, {max_experts}/{NUM_EXPERTS} experts) ==="
    );
    println!(
        "  40-layer 100%-UMA budget ({n_base3} Base-3 + {n_sign1b} Sign-1b): {:.2} GiB ({:.4} bpw avg, 0% pruning)",
        budget.total_gib, budget.avg_bpw
    );

    let t0 = Instant::now();
    let mut f = File::open(&shard_path)
        .with_context(|| format!("opening shard {}", shard_path.display()))?;
    let (data_base, index) = read_safetensors_header(&mut f)?;

    if let Some(ref dense_path) = strip_dense_out {
        let dbytes = write_stripped_dense_shard(&mut f, data_base, &index, dense_path)?;
        println!(
            "  Wrote stripped dense shard {} ({:.1} MiB)",
            dense_path.display(),
            (dbytes as f64) / (1024.0 * 1024.0)
        );
    }

    // Rank experts by `layers.{layer}.ffn.gate.bias` descending
    let bias_key = format!("layers.{layer}.ffn.gate.bias");
    let bias_raw = read_tensor_bytes(
        &mut f,
        data_base,
        index
            .get(&bias_key)
            .with_context(|| format!("missing {bias_key}"))?,
    )?;
    ensure!(bias_raw.len() == NUM_EXPERTS * 4, "unexpected bias length");
    let biases: Vec<f32> = bias_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut order: Vec<usize> = (0..NUM_EXPERTS).collect();
    order.sort_by(|&a, &b| biases[b].total_cmp(&biases[a]).then_with(|| a.cmp(&b)));
    let mut is_base3_map = vec![false; NUM_EXPERTS];
    for &eid in order.iter().take(n_base3) {
        is_base3_map[eid] = true;
    }

    // Pre-read raw MXFP4 bytes for requested experts, then encode in parallel across 16 CPU threads
    let mut raw_experts = Vec::with_capacity(max_experts);
    for eid in 0..max_experts {
        let mut mats = Vec::with_capacity(3);
        for mat in ["w1", "w3", "w2"] {
            let wk = format!("layers.{layer}.ffn.experts.{eid}.{mat}.weight");
            let sk = format!("layers.{layer}.ffn.experts.{eid}.{mat}.scale");
            let wb = read_tensor_bytes(&mut f, data_base, index.get(&wk).context("missing w")?)?;
            let sb = read_tensor_bytes(&mut f, data_base, index.get(&sk).context("missing s")?)?;
            mats.push((wb, sb));
        }
        raw_experts.push((eid, is_base3_map[eid], mats));
    }
    let read_s = t0.elapsed().as_secs_f64();

    let n_threads = 16usize;
    let chunk_sz = raw_experts.len().div_ceil(n_threads).max(1);
    let mut packed_experts: Vec<PackedExpert> = thread::scope(|s| -> Result<Vec<PackedExpert>> {
        let mut handles = Vec::new();
        for chunk in raw_experts.chunks(chunk_sz) {
            handles.push(s.spawn(move || -> Result<Vec<PackedExpert>> {
                let mut local = Vec::with_capacity(chunk.len());
                for (eid, is_base3, mats) in chunk {
                    let mut payload = Vec::with_capacity(8 * 1024 * 1024);
                    let shapes = [(INTER, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)];
                    for (idx, &(n, k)) in shapes.iter().enumerate() {
                        let w = dequant_mxfp4(&mats[idx].0, &mats[idx].1, n, k);
                        if *is_base3 {
                            let enc =
                                Fq15Base3Tensor::encode(&w, n, k, FQ15_DEFAULT_TERNARY_THRESH)?;
                            serialize_base3(&enc, &mut payload);
                        } else {
                            let enc = Fq15Sign1bTensor::encode(&w, n, k)?;
                            serialize_sign1b(&enc, &mut payload);
                        }
                    }
                    local.push(PackedExpert {
                        eid: *eid,
                        is_base3: *is_base3,
                        payload,
                    });
                }
                Ok(local)
            }));
        }
        let mut all = Vec::with_capacity(max_experts);
        for h in handles {
            all.extend(h.join().expect("encoder thread panicked")?);
        }
        Ok(all)
    })?;
    packed_experts.sort_by_key(|e| e.eid);

    let out_file = out_dir.join(format!("layer-{layer:02}.fq15"));
    let mut writer = BufWriter::new(File::create(&out_file)?);
    let mut total_bytes = 0u64;
    let mut base3_cnt = 0usize;
    let mut sign1b_cnt = 0usize;
    for pe in &packed_experts {
        writer.write_all(&pe.payload)?;
        total_bytes += pe.payload.len() as u64;
        if pe.is_base3 {
            base3_cnt += 1;
        } else {
            sign1b_cnt += 1;
        }
    }
    writer.flush()?;

    let manifest = json!({
        "format": "dsv41-fq15-k384",
        "kernel_base3": "fq15_base3_gemv_sm121",
        "kernel_sign1b": "fq15_sign1b_gemv_sm121",
        "pruning": "0% (384/384 experts, 100%-UMA single-Spark)",
        "layer": layer,
        "experts_packed": max_experts,
        "base3_experts": base3_cnt,
        "sign1b_experts": sign1b_cnt,
        "layer_bytes": total_bytes,
        "projected_40l_gib": budget.total_gib,
        "projected_avg_bpw": budget.avg_bpw,
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    let elapsed = t0.elapsed().as_secs_f64();
    let params = (max_experts as f64) * 3.0 * (HIDDEN as f64) * (INTER as f64);
    let actual_bpw = (total_bytes as f64 * 8.0) / params;
    println!(
        "DONE Layer {layer}: {max_experts} experts ({base3_cnt} Base-3 + {sign1b_cnt} Sign-1b) -> {:.2} GiB ({actual_bpw:.4} bpw) in {elapsed:.1}s (read {read_s:.1}s)",
        (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(())
}
