// SPDX-License-Identifier: AGPL-3.0-only

//! GPU-Accelerated Zero-Pruning (`384/384` experts = `0%` pruning) Matrix-Gauge `DFloat4`
//! (`fq4_dfloat4_moe_sm121`) Converter for `DeepSeek-V4.1-Flash` (`~545B`) on 1x DGX Spark.
//!
//! Produces `dsv41-fq4-df4-k384` layer shards with:
//!   - `100%` UMA-resident compact metadata (`e2m1_lut`, `scale_lut`, `expert_delta_scale2`,
//!     `expert_row_bases`, `expert_tile_headers`, `q_in_signs_u32`, `q_out_signs_u32`), and
//!   - 4096-byte page-aligned expert-major contiguous `[w1 | w3 | w2]` `DFloat4` bitstream bundles
//!     for zero-page-cache `pread` + `POSIX_FADV_DONTNEED` tiered UMA + NVMe serving.
//!
//! Usage:
//!   # Single-layer smoke conversion & verification (Layer 0):
//!   RUSTFLAGS="-L /tmp -l fq4_dsv41_gpu_encode -C link-arg=-Wl,-rpath,/tmp" \
//!     cargo run --release -p atlas-quant --example convert_dsv41_fq4_k384 -- --layers 0 --keep-cache
//!
//!   # Full 40-layer pipelined download + GPU conversion:
//!   RUSTFLAGS="-L /tmp -l fq4_dsv41_gpu_encode -C link-arg=-Wl,-rpath,/tmp" \
//!     cargo run --release -p atlas-quant --example convert_dsv41_fq4_k384 -- --layers 0..40

use std::collections::HashMap;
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
use atlas_quant::fluxquant4_zero_prune::{
    BlockHadamardGauge, HADAMARD_BLOCK_128, HadamardSignMode,
};
use serde_json::{Value, json};

const NUM_EXPERTS: usize = 384;
const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const DF4_MAX_TILE_WORDS_KERNEL: u16 = 3168;
const PAGE_ALIGN_WORDS: usize = 1024; // 1024 * 4B = 4096B exact NVMe page alignment!

// SAFETY: Matches `fq4_gpu_encode_dfloat4_mxfp4` and `fq4_gpu_pack_dfloat4_batch` C ABI.
unsafe extern "C" {
    fn fq4_gpu_encode_dfloat4_mxfp4(
        h_w_packed: *const u8,
        h_s_ue8m0: *const u8,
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
        let obj = root.as_object().context("header not object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let offs = v["data_offsets"].as_array().context("offsets")?;
            tensors.insert(
                k.clone(),
                TensorInfo {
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

struct RawLayerMxfp4 {
    w1_p: Vec<u8>,
    s1_p: Vec<u8>,
    w3_p: Vec<u8>,
    s3_p: Vec<u8>,
    w2_p: Vec<u8>,
    s2_p: Vec<u8>,
}

fn load_layer_mxfp4(shard_path: &Path, layer: usize) -> Result<RawLayerMxfp4> {
    let mut rdr = ShardReader::open(shard_path)?;
    let w13_b = INTER * (HIDDEN / 2);
    let s13_b = INTER * (HIDDEN / 32);
    let w2_b = HIDDEN * (INTER / 2);
    let s2_b = HIDDEN * (INTER / 32);

    let mut w1_p = vec![0u8; NUM_EXPERTS * w13_b];
    let mut s1_p = vec![0u8; NUM_EXPERTS * s13_b];
    let mut w3_p = vec![0u8; NUM_EXPERTS * w13_b];
    let mut s3_p = vec![0u8; NUM_EXPERTS * s13_b];
    let mut w2_p = vec![0u8; NUM_EXPERTS * w2_b];
    let mut s2_p = vec![0u8; NUM_EXPERTS * s2_b];

    for e in 0..NUM_EXPERTS {
        let pfx = format!("layers.{layer}.ffn.experts.{e}");
        rdr.read_into(
            &format!("{pfx}.w1.weight"),
            &mut w1_p[e * w13_b..(e + 1) * w13_b],
        )?;
        rdr.read_into(
            &format!("{pfx}.w1.scale"),
            &mut s1_p[e * s13_b..(e + 1) * s13_b],
        )?;
        rdr.read_into(
            &format!("{pfx}.w3.weight"),
            &mut w3_p[e * w13_b..(e + 1) * w13_b],
        )?;
        rdr.read_into(
            &format!("{pfx}.w3.scale"),
            &mut s3_p[e * s13_b..(e + 1) * s13_b],
        )?;
        rdr.read_into(
            &format!("{pfx}.w2.weight"),
            &mut w2_p[e * w2_b..(e + 1) * w2_b],
        )?;
        rdr.read_into(
            &format!("{pfx}.w2.scale"),
            &mut s2_p[e * s2_b..(e + 1) * s2_b],
        )?;
    }
    Ok(RawLayerMxfp4 {
        w1_p,
        s1_p,
        w3_p,
        s3_p,
        w2_p,
        s2_p,
    })
}

struct EncodedDf4Proj {
    n: usize,
    k: usize,
    e2m1_lut: [u16; DFLOAT4_E2M1_LUT_LEN],
    scale_lut: [u16; DFLOAT4_SCALE_LUT_LEN],
    delta_scale2: Vec<f32>,
    row_bases: Vec<u8>,
    tile_headers_bytes: Vec<u8>,
    per_expert_streams: Vec<Vec<u32>>,
    q_in_signs: Vec<u32>,
    q_out_signs: Vec<u32>,
    sqnr_db: f64,
    meta_bytes: usize,
    stream_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn encode_projection_dfloat4_gpu(
    w_packed: &[u8],
    s_ue8m0: &[u8],
    n: usize,
    k: usize,
    tile_k: usize,
    k_div: f32,
    lam_rel: f32,
    vp_blend: f32,
    q_in_seed: u64,
    q_out_seed: u64,
) -> Result<EncodedDf4Proj> {
    let q_in = BlockHadamardGauge::try_new(
        k,
        HADAMARD_BLOCK_128,
        HadamardSignMode::DeterministicRademacher,
        q_in_seed,
    )?;
    let q_out = BlockHadamardGauge::try_new(
        n,
        HADAMARD_BLOCK_128,
        HadamardSignMode::DeterministicRademacher,
        q_out_seed,
    )?;
    let q_in_signs = q_in.signs_bitmask_u32();
    let q_out_signs = q_out.signs_bitmask_u32();

    let packed_per_e = n * (k / 2);
    let scales_per_e = n * (k / 16);
    let mut out_packed = vec![0u8; NUM_EXPERTS * packed_per_e];
    let mut out_scales = vec![0u8; NUM_EXPERTS * scales_per_e];
    let mut tensor_scales = vec![0.0f32; NUM_EXPERTS];
    let mut stats = [0.0f64; 2];

    // SAFETY: All host slices match the exact `[E, N, K]` element counts required by FFI.
    let rc = unsafe {
        fq4_gpu_encode_dfloat4_mxfp4(
            w_packed.as_ptr(),
            s_ue8m0.as_ptr(),
            q_in_signs.as_ptr(),
            q_out_signs.as_ptr(),
            out_packed.as_mut_ptr(),
            out_scales.as_mut_ptr(),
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
    ensure!(rc == 0, "fq4_gpu_encode_dfloat4_mxfp4 failed with {rc}");

    let sqnr_db = if stats[1] > 1e-30 {
        10.0 * (stats[0] / stats[1]).log10()
    } else {
        99.0
    };

    // Fast 16-expert strided frequency estimation (+1 Laplace smoothing so all 225+256 symbols active!)
    let mut global_pf = [1u64; DFLOAT4_PAIR_SYMBOLS];
    let mut global_sf = [1u64; DFLOAT4_SCALE_SYMBOLS];
    {
        let stride = 24usize;
        let sample_indices: Vec<usize> = (0..NUM_EXPERTS).step_by(stride).collect();
        let partial_hists: Vec<([u64; DFLOAT4_PAIR_SYMBOLS], [u64; DFLOAT4_SCALE_SYMBOLS])> =
            thread::scope(|s| -> Result<Vec<_>> {
                let mut handles = Vec::with_capacity(sample_indices.len());
                for &e_idx in &sample_indices {
                    let op = &out_packed[e_idx * packed_per_e..(e_idx + 1) * packed_per_e];
                    let os = &out_scales[e_idx * scales_per_e..(e_idx + 1) * scales_per_e];
                    let ts = tensor_scales[e_idx];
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
        for (pf, sf) in &partial_hists {
            for i in 0..DFLOAT4_PAIR_SYMBOLS {
                global_pf[i] += pf[i] * (stride as u64);
            }
            for i in 0..DFLOAT4_SCALE_SYMBOLS {
                global_sf[i] += sf[i] * (stride as u64);
            }
        }
    }

    let df4_cb = DFloat4Codebook::from_frequencies(&global_pf, &global_sf);
    let e2m1_lut = df4_cb.build_e2m1_sram_lut()?;
    let scale_lut = df4_cb.build_scale_sram_lut()?;
    let (e2m1_lsb, e2m1_len) = canonical_lsb_codes(df4_cb.e2m1_code_lens());
    let (sc_lsb, sc_len) = canonical_lsb_codes(df4_cb.scale_code_lens());

    // GPU Warp-Tile DFloat4 Bitstream Packing (`276,480` parallel GPU warps across batches of 32 experts!)
    let tiles_per_e = (n / 16) * k.div_ceil(tile_k);
    let max_words_per_tile = usize::from(DF4_MAX_TILE_WORDS_KERNEL);
    let batch_e = 32usize;

    let mut row_bases = vec![0u8; NUM_EXPERTS * n];
    let mut tile_headers_bytes = vec![0u8; NUM_EXPERTS * tiles_per_e * 72];
    let mut per_expert_streams = Vec::with_capacity(NUM_EXPERTS);
    let mut stream_bytes = 0usize;

    let mut batch_tile_words = vec![0u32; batch_e * tiles_per_e * max_words_per_tile];

    for e0 in (0..NUM_EXPERTS).step_by(batch_e) {
        let cur = (NUM_EXPERTS - e0).min(batch_e);
        // SAFETY: All pointers & sizes match `[cur, n, k]` batch contracts.
        let rc_pack = unsafe {
            fq4_gpu_pack_dfloat4_batch(
                out_packed[e0 * packed_per_e..].as_ptr(),
                out_scales[e0 * scales_per_e..].as_ptr(),
                e2m1_lsb.as_ptr(),
                e2m1_len.as_ptr(),
                sc_lsb.as_ptr(),
                sc_len.as_ptr(),
                row_bases[e0 * n..].as_mut_ptr(),
                tile_headers_bytes[e0 * tiles_per_e * 72..].as_mut_ptr(),
                batch_tile_words.as_mut_ptr(),
                cur as u32,
                n as u32,
                k as u32,
                tile_k as u32,
            )
        };
        ensure!(rc_pack == 0, "fq4_gpu_pack_dfloat4_batch failed: {rc_pack}");

        for local_e in 0..cur {
            let e_idx = e0 + local_e;
            let hdr_base = e_idx * tiles_per_e * 72;
            let mut exp_words: Vec<u32> = Vec::with_capacity(tiles_per_e * 1100);
            for t_idx in 0..tiles_per_e {
                let h_off = hdr_base + t_idx * 72;
                let w_off = u32::try_from(exp_words.len()).context("word_offset u32 overflow")?;
                tile_headers_bytes[h_off..h_off + 4].copy_from_slice(&w_off.to_le_bytes());
                let w_cnt = u16::from_le_bytes([
                    tile_headers_bytes[h_off + 4],
                    tile_headers_bytes[h_off + 5],
                ]);
                ensure!(
                    w_cnt.saturating_add(2) <= DF4_MAX_TILE_WORDS_KERNEL,
                    "DFloat4 tile word_count={w_cnt} + 2 exceeds smem cap {DF4_MAX_TILE_WORDS_KERNEL}"
                );
                let src_base = (local_e * tiles_per_e + t_idx) * max_words_per_tile;
                exp_words
                    .extend_from_slice(&batch_tile_words[src_base..src_base + usize::from(w_cnt)]);
            }

            // Bit-exact verification gate on Expert 0 of every projection against CPU DFloat4Tensor!
            if e_idx == 0 {
                let nv0 = NvFp4Tensor::try_new(
                    n,
                    k,
                    out_packed[0..packed_per_e].to_vec(),
                    out_scales[0..scales_per_e].to_vec(),
                    tensor_scales[0],
                )?;
                let cpu_df0 = DFloat4Tensor::encode_with_codebook(&nv0, df4_cb.clone(), tile_k)?;
                ensure!(
                    &row_bases[0..n] == cpu_df0.row_bases(),
                    "GPU vs CPU DFloat4 row_bases mismatch on expert 0!"
                );
                // CPU DFloat4Tensor appends 2 zero tail words at the end of `bitstream_u32`
                ensure!(
                    exp_words.as_slice() == &cpu_df0.bitstream_u32()[..exp_words.len()],
                    "GPU vs CPU DFloat4 bitstream_u32 mismatch on expert 0!"
                );
            }

            exp_words.extend_from_slice(&[0, 0, 0, 0]);
            stream_bytes += exp_words.len() * 4;
            per_expert_streams.push(exp_words);
        }
    }

    let meta_bytes = e2m1_lut.len() * 2
        + scale_lut.len() * 2
        + tensor_scales.len() * 4
        + row_bases.len()
        + tile_headers_bytes.len()
        + (q_in_signs.len() + q_out_signs.len()) * 4;

    Ok(EncodedDf4Proj {
        n,
        k,
        e2m1_lut,
        scale_lut,
        delta_scale2: tensor_scales,
        row_bases,
        tile_headers_bytes,
        per_expert_streams,
        q_in_signs,
        q_out_signs,
        sqnr_db,
        meta_bytes,
        stream_bytes,
    })
}

struct StEntry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn u16_bytes(s: &[u16]) -> Vec<u8> {
    let mut b = Vec::with_capacity(s.len() * 2);
    for &x in s {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn u32_bytes(s: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(s.len() * 4);
    for &x in s {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn u64_bytes(s: &[u64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(s.len() * 8);
    for &x in s {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn f32_bytes(s: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(s.len() * 4);
    for &x in s {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn append_proj_meta_entries(
    entries: &mut Vec<StEntry>,
    pfx: &str,
    p: &EncodedDf4Proj,
    tile_k: usize,
) {
    let tiles_per_e = (p.n / 16) * p.k.div_ceil(tile_k);
    entries.push(StEntry {
        name: format!("{pfx}.e2m1_lut"),
        dtype: "U16",
        shape: vec![DFLOAT4_E2M1_LUT_LEN],
        bytes: u16_bytes(&p.e2m1_lut),
    });
    entries.push(StEntry {
        name: format!("{pfx}.scale_lut"),
        dtype: "U16",
        shape: vec![DFLOAT4_SCALE_LUT_LEN],
        bytes: u16_bytes(&p.scale_lut),
    });
    entries.push(StEntry {
        name: format!("{pfx}.expert_delta_scale2"),
        dtype: "F32",
        shape: vec![NUM_EXPERTS],
        bytes: f32_bytes(&p.delta_scale2),
    });
    entries.push(StEntry {
        name: format!("{pfx}.expert_row_bases"),
        dtype: "U8",
        shape: vec![NUM_EXPERTS, p.n],
        bytes: p.row_bases.clone(),
    });
    entries.push(StEntry {
        name: format!("{pfx}.expert_tile_headers"),
        dtype: "U8",
        shape: vec![NUM_EXPERTS, tiles_per_e, 72],
        bytes: p.tile_headers_bytes.clone(),
    });
    entries.push(StEntry {
        name: format!("{pfx}.q_in_signs_u32"),
        dtype: "U32",
        shape: vec![p.q_in_signs.len()],
        bytes: u32_bytes(&p.q_in_signs),
    });
    entries.push(StEntry {
        name: format!("{pfx}.q_out_signs_u32"),
        dtype: "U32",
        shape: vec![p.q_out_signs.len()],
        bytes: u32_bytes(&p.q_out_signs),
    });
}

/// Writes a safetensors file whose data payload start (`8 + header_len`) is padded to an exact
/// 4096-byte page boundary so 4096-byte-aligned tensors sit on exact physical NVMe pages!
fn write_page_aligned_safetensors(path: &Path, entries: &[StEntry], meta: Value) -> Result<u64> {
    let tmp_path = path.with_extension("safetensors.tmp");
    let mut header_map = serde_json::Map::new();
    header_map.insert("__metadata__".to_string(), meta);
    let mut offset = 0usize;
    for e in entries {
        // Align `expert_bundles_u32` tensor start inside payload to 4096 bytes!
        if e.name == "expert_bundles_u32" {
            offset = offset.next_multiple_of(4096);
        }
        let end = offset + e.bytes.len();
        header_map.insert(
            e.name.clone(),
            json!({
                "dtype": e.dtype,
                "shape": e.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end.next_multiple_of(16);
    }
    let mut hdr_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    // Pad `(8 + hdr_bytes.len())` to an exact 4096-byte multiple with spaces (valid JSON!)
    while !(8 + hdr_bytes.len()).is_multiple_of(4096) {
        hdr_bytes.push(b' ');
    }

    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, File::create(&tmp_path)?);
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    w.write_all(&hdr_bytes)?;
    let mut written = 0usize;
    for e in entries {
        let target_align = if e.name == "expert_bundles_u32" {
            4096
        } else {
            16
        };
        let pre_pad = written.next_multiple_of(target_align) - written;
        if pre_pad > 0 {
            w.write_all(&vec![0u8; pre_pad])?;
            written += pre_pad;
        }
        w.write_all(&e.bytes)?;
        written += e.bytes.len();
        let post_pad = written.next_multiple_of(16) - written;
        if post_pad > 0 {
            w.write_all(&vec![0u8; post_pad])?;
            written += post_pad;
        }
    }
    w.flush()?;
    drop(w);
    fs::rename(&tmp_path, path)?;
    Ok(fs::metadata(path)?.len())
}

fn download_upstream_shard(layer: usize, cache_dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(cache_dir)?;
    let shard_idx = layer + 3;
    let fname = format!("model-{shard_idx:05}-of-00048.safetensors");
    let out_path = cache_dir.join(&fname);
    if out_path.is_file() && fs::metadata(&out_path)?.len() > 7_000_000_000 {
        return Ok(out_path);
    }
    let py = format!(
        r#"
import concurrent.futures, os, time, urllib.request
url = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/{fname}"
out_path = {out_path:?}
tmp_path = out_path + ".part"
for outer in range(6):
    try:
        req0 = urllib.request.Request(url, headers={{"Range": "bytes=0-0", "User-Agent": "flux-engine/1.3"}})
        with urllib.request.urlopen(req0, timeout=30) as r:
            total = int(r.headers["Content-Range"].split("/")[-1])
            final_url = r.geturl()
        break
    except Exception:
        if outer == 5: raise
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
            try: os.pwrite(fd, data, s)
            finally: os.close(fd)
            return
        except Exception:
            if att == 14: raise
            time.sleep(min(2.0 * (att + 1), 15.0))
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    list(ex.map(fw, ranges))
os.replace(tmp_path, out_path)
"#
    );
    let status = Command::new("python3").arg("-c").arg(&py).status()?;
    ensure!(status.success(), "failed downloading {fname}");
    Ok(out_path)
}

fn parse_layers_arg(spec: &str) -> Result<Vec<usize>> {
    if let Some((a, b)) = spec.split_once("..") {
        let start: usize = a.parse()?;
        let end: usize = b.parse()?;
        Ok((start..end).collect())
    } else {
        spec.split(',')
            .map(|s| Ok(s.trim().parse::<usize>()?))
            .collect()
    }
}

fn main() -> Result<()> {
    let mut layers = vec![0usize];
    let mut k_div = 0.88f32;
    let mut lam_rel = 0.045f32;
    let mut vp_blend = 0.75f32;
    let mut tile_k = 1024usize;
    let mut keep_cache = false;
    let mut out_dir =
        PathBuf::from("/home/flocka/models/DeepSeek-V4.1-Flash-Next-DGX-Spark-512K/fq4-k384");
    let cache_dir = PathBuf::from("/tmp/dsv41_shard_cache");

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--layers" => {
                i += 1;
                layers = parse_layers_arg(&args[i])?;
            }
            "--k-div" => {
                i += 1;
                k_div = args[i].parse()?;
            }
            "--lambda" => {
                i += 1;
                lam_rel = args[i].parse()?;
            }
            "--vp-blend" => {
                i += 1;
                vp_blend = args[i].parse()?;
            }
            "--tile-k" => {
                i += 1;
                tile_k = args[i].parse()?;
            }
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(&args[i]);
            }
            "--keep-cache" => {
                keep_cache = true;
            }
            other => bail!("unknown flag: {other}"),
        }
        i += 1;
    }

    let layers_out_dir = out_dir.join("layers");
    fs::create_dir_all(&layers_out_dir)?;

    println!(
        "=== FluxQuant-4 Zero-Pruning (`384/384` Experts) DeepSeek-V4.1-Flash `DFloat4` GPU Converter ==="
    );
    println!(
        "Layers: {:?} | k_div={k_div} | lam={lam_rel} | vp_blend={vp_blend} | tile_k={tile_k} | out={}",
        layers,
        out_dir.display()
    );

    let pending: Vec<usize> = layers
        .iter()
        .copied()
        .filter(|&l| {
            !layers_out_dir
                .join(format!("layer-{l:02}.safetensors"))
                .is_file()
        })
        .collect();

    if pending.is_empty() {
        println!(
            "All requested layers already exist in {}!",
            layers_out_dir.display()
        );
        return Ok(());
    }

    let (tx, rx) = mpsc::sync_channel::<Result<(usize, PathBuf)>>(2);
    let cache_clone = cache_dir.clone();
    let pending_clone = pending.clone();
    let dl_handle = thread::spawn(move || {
        for l in pending_clone {
            let res = download_upstream_shard(l, &cache_clone).map(|p| (l, p));
            let is_err = res.is_err();
            if tx.send(res).is_err() || is_err {
                break;
            }
        }
    });

    let t_global = Instant::now();
    for _ in 0..pending.len() {
        let (layer, shard_path) = rx.recv().context("downloader channel closed")??;
        let t_layer = Instant::now();
        println!(
            "\n[Layer {layer:02}/39] Loading raw MXFP4 shard {}...",
            shard_path.display()
        );
        let raw = load_layer_mxfp4(&shard_path, layer)?;
        let load_s = t_layer.elapsed().as_secs_f64();

        let t_enc = Instant::now();
        let shared_qin_seed = 0x5149_4E5F_4453_5634 ^ ((layer as u64).wrapping_mul(0x9E37_79B9));
        let p_w1 = encode_projection_dfloat4_gpu(
            &raw.w1_p,
            &raw.s1_p,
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
            &raw.w3_p,
            &raw.s3_p,
            INTER,
            HIDDEN,
            tile_k,
            k_div,
            lam_rel,
            vp_blend,
            shared_qin_seed, // Exact same Q_in seed as w1 so runtime rotates `x` ONCE!
            shared_qin_seed ^ 0xA55A_5AA5_3333_3333,
        )?;
        let w2_qin_seed = 0x5732_5F44_5356_3431 ^ ((layer as u64).wrapping_mul(0xBF58_476D));
        let p_w2 = encode_projection_dfloat4_gpu(
            &raw.w2_p,
            &raw.s2_p,
            HIDDEN,
            INTER,
            tile_k,
            k_div,
            lam_rel,
            vp_blend,
            w2_qin_seed,
            w2_qin_seed ^ 0xA55A_5AA5_2222_2222,
        )?;
        let enc_s = t_enc.elapsed().as_secs_f64();

        drop(raw);
        if !keep_cache {
            let _ = fs::remove_file(&shard_path);
        }

        // Pack 4096-byte page-aligned expert-major contiguous `[w1 | w3 | w2]` bundles!
        let mut bundle_word_offsets = Vec::with_capacity(NUM_EXPERTS);
        let mut bundle_word_lens = Vec::with_capacity(NUM_EXPERTS);
        let mut w3_word_offs = Vec::with_capacity(NUM_EXPERTS);
        let mut w2_word_offs = Vec::with_capacity(NUM_EXPERTS);
        let total_est_words =
            (p_w1.stream_bytes + p_w3.stream_bytes + p_w2.stream_bytes) / 4 + NUM_EXPERTS * 1024;
        let mut expert_bundles_u32: Vec<u32> = Vec::with_capacity(total_est_words);

        for e in 0..NUM_EXPERTS {
            debug_assert!(expert_bundles_u32.len().is_multiple_of(PAGE_ALIGN_WORDS));
            let base_w = expert_bundles_u32.len();
            bundle_word_offsets.push(base_w as u64);

            let s1 = &p_w1.per_expert_streams[e];
            let s3 = &p_w3.per_expert_streams[e];
            let s2 = &p_w2.per_expert_streams[e];

            expert_bundles_u32.extend_from_slice(s1);
            let w3_off = (expert_bundles_u32.len() - base_w) as u32;
            expert_bundles_u32.extend_from_slice(s3);
            let w2_off = (expert_bundles_u32.len() - base_w) as u32;
            expert_bundles_u32.extend_from_slice(s2);

            let unaligned_len = expert_bundles_u32.len() - base_w;
            let aligned_len = unaligned_len.next_multiple_of(PAGE_ALIGN_WORDS);
            expert_bundles_u32.resize(base_w + aligned_len, 0u32);

            bundle_word_lens.push(aligned_len as u32);
            w3_word_offs.push(w3_off);
            w2_word_offs.push(w2_off);
        }

        let layer_bytes =
            p_w1.meta_bytes + p_w3.meta_bytes + p_w2.meta_bytes + expert_bundles_u32.len() * 4;
        let weights_per_layer = (NUM_EXPERTS * 3 * INTER * HIDDEN) as f64;
        let bpw = (layer_bytes as f64 * 8.0) / weights_per_layer;
        let sqnr_w1 = p_w1.sqnr_db;
        let sqnr_w3 = p_w3.sqnr_db;
        let sqnr_w2 = p_w2.sqnr_db;

        let out_shard = layers_out_dir.join(format!("layer-{layer:02}.safetensors"));
        let mut entries = Vec::with_capacity(26);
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

        let meta = json!({
            "format": "dsv41-fq4-df4-k384",
            "layer": layer.to_string(),
            "experts": NUM_EXPERTS.to_string(),
            "tile_k": tile_k.to_string(),
            "bpw": format!("{bpw:.4}"),
            "sqnr_w1_db": format!("{sqnr_w1:.2}"),
            "sqnr_w3_db": format!("{sqnr_w3:.2}"),
            "sqnr_w2_db": format!("{sqnr_w2:.2}"),
        });
        let disk_bytes = write_page_aligned_safetensors(&out_shard, &entries, meta)?;

        println!(
            "[Layer {layer:02} DONE in {:.1}s (load {:.1}s, gpu+pack {:.1}s)] \
             bpw={bpw:.4} | shard={:.3} GB (40L proj={:.2} GB / {:.2} GiB) | SQNR w1={sqnr_w1:.2} dB, w3={sqnr_w3:.2} dB, w2={sqnr_w2:.2} dB",
            t_layer.elapsed().as_secs_f64(),
            load_s,
            enc_s,
            disk_bytes as f64 / 1e9,
            (disk_bytes as f64 * 40.0) / 1e9,
            (disk_bytes as f64 * 40.0) / (1024.0 * 1024.0 * 1024.0),
        );
    }

    dl_handle.join().expect("downloader thread panicked");

    let mut layer_files = Vec::new();
    let mut total_pack_bytes = 0u64;
    for l in 0..40usize {
        let p = layers_out_dir.join(format!("layer-{l:02}.safetensors"));
        if p.is_file() {
            let sz = fs::metadata(&p)?.len();
            total_pack_bytes += sz;
            layer_files.push(json!({
                "layer": l,
                "file": format!("layers/layer-{l:02}.safetensors"),
                "file_bytes": sz,
            }));
        }
    }
    let manifest = json!({
        "format": "dsv41-fq4-df4-k384",
        "pruning": "0% (384/384 experts active, tiered UMA + page-aligned NVMe DFloat4)",
        "layers_present": layer_files.len(),
        "experts_per_layer": NUM_EXPERTS,
        "clusters_per_layer": 0,
        "eora_rank": 0,
        "tile_k": tile_k,
        "total_pack_bytes": total_pack_bytes,
        "shards": layer_files,
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)? + "\n",
    )?;
    println!(
        "\nCompleted in {:.1}s! Manifest written to {} (layers_present={}, total={:.2} GB).",
        t_global.elapsed().as_secs_f64(),
        out_dir.join("manifest.json").display(),
        manifest["layers_present"],
        total_pack_bytes as f64 / 1e9,
    );
    Ok(())
}
