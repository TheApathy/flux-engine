// SPDX-License-Identifier: AGPL-3.0-only

//! Local GPU 2-Pass Pair-Huffman Rate-Distortion (`ECSQ`) Transcoder (`transcode_glm53_fq4_uma`)
//! for `100%-in-UMA` Zero-Pruning (`288/288` experts = `0%` pruning) `GLM-5.3-Flash` (`320B`)
//! on 1x NVIDIA DGX Spark (`119.7 GiB` UMA).
//!
//! Transcodes `/home/flocka/models/GLM-5.3-Flash-FQ4/fq4-k288/layers/layer-{03..44}.safetensors`
//! locally on GPU (`~1s/layer`, `0` HuggingFace downloads, `~2 GB` peak temporary disk) from
//! `3.000 bpw` (`107 GiB`) down to `--target-bpw` (default `2.20 bpw` = `~77.7 GiB` across all
//! `42 × 288 = 12,096` routed experts), preserving the exact `fq4_dfloat4_moe_sm121` binary ABI
//! so 100% of experts + `NVFP4` spine + `GLM-5.3-DFlash2` reside in UMA with `0` NVMe misses.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_quant::dfloat4::{
    DFLOAT4_E2M1_LUT_LEN, DFLOAT4_PAIR_SYMBOLS, DFLOAT4_SCALE_LUT_LEN, DFLOAT4_SCALE_SYMBOLS,
    DFloat4Codebook, DFloat4Tensor, NvFp4Tensor, collect_dfloat4_frequencies,
};
use serde_json::{Value, json};

const NUM_LAYERS: usize = 45;
const FIRST_MOE_LAYER: usize = 3;
const NUM_EXPERTS: usize = 288;
const HIDDEN: usize = 4096;
const INTER: usize = 2048;
const DF4_MAX_TILE_WORDS_KERNEL: u16 = 3168;
const PAGE_ALIGN_WORDS: usize = 1024; // 4096B page alignment

// SAFETY: Matches `fq4_dsv41_gpu_encode.cu` C ABI compiled into `/tmp/libfq4_glm53_rdo_encode.so`.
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

    fn fq4_gpu_rdo_transcode_dfloat4(
        h_in_packed_e2m1: *const u8,
        h_in_scales_ue4m3: *const u8,
        h_in_tensor_scales: *const f32,
        h_pair_bits: *const f32,
        h_sc_bits: *const f32,
        h_out_packed_e2m1: *mut u8,
        h_out_scales_ue4m3: *mut u8,
        h_out_tensor_scales: *mut f32,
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

#[derive(Clone)]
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
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut lb = [0u8; 8];
        file.read_exact(&mut lb)?;
        let hlen = usize::try_from(u64::from_le_bytes(lb))?;
        let mut hb = vec![0u8; hlen];
        file.read_exact(&mut hb)?;
        let root: Value = serde_json::from_slice(&hb)?;
        let obj = root.as_object().context("safetensors header")?;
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

    fn read_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let len = usize::try_from(info.offsets.1 - info.offsets.0)?;
        let mut buf = vec![0u8; len];
        self.file
            .seek(SeekFrom::Start(self.data_base + info.offsets.0))?;
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn read_u16_vec(&mut self, name: &str) -> Result<Vec<u16>> {
        Ok(self
            .read_bytes(name)?
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    fn read_u32_vec(&mut self, name: &str) -> Result<Vec<u32>> {
        Ok(self
            .read_bytes(name)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn read_u64_vec(&mut self, name: &str) -> Result<Vec<u64>> {
        Ok(self
            .read_bytes(name)?
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    fn read_f32_vec(&mut self, name: &str) -> Result<Vec<f32>> {
        Ok(self
            .read_bytes(name)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

struct UnpackedProj {
    packed_e2m1: Vec<u8>,
    scales_ue4m3: Vec<u8>,
    tensor_scales: Vec<f32>,
    init_pair_bits: [f32; DFLOAT4_PAIR_SYMBOLS],
    init_sc_bits: [f32; DFLOAT4_SCALE_SYMBOLS],
    q_in_signs: Vec<u32>,
    q_out_signs: Vec<u32>,
    n: usize,
    k: usize,
    tile_k: usize,
}

struct LoadedLayerUnpacked {
    w1: UnpackedProj,
    w3: UnpackedProj,
    w2: UnpackedProj,
}

fn extract_init_bits_from_sram_luts(
    e2m1_lut: &[u16],
    scale_lut: &[u16],
) -> ([f32; DFLOAT4_PAIR_SYMBOLS], [f32; DFLOAT4_SCALE_SYMBOLS]) {
    let mut pbits = [11.0f32; DFLOAT4_PAIR_SYMBOLS];
    for &entry in e2m1_lut {
        let len = (entry >> 8) as u8;
        let raw = (entry & 0xFF) as u8;
        let lo = raw & 0x0F;
        let hi = (raw >> 4) & 0x0F;
        let lo_s = if lo > 8 { lo - 1 } else { lo };
        let hi_s = if hi > 8 { hi - 1 } else { hi };
        let sym = usize::from(lo_s) + 15 * usize::from(hi_s);
        if sym < DFLOAT4_PAIR_SYMBOLS && len > 0 {
            pbits[sym] = f32::from(len);
        }
    }
    let mut sbits = [10.0f32; DFLOAT4_SCALE_SYMBOLS];
    for &entry in scale_lut {
        let len = (entry >> 8) as u8;
        let ds = usize::from(entry & 0xFF);
        if len > 0 {
            sbits[ds] = f32::from(len);
        }
    }
    (pbits, sbits)
}

fn unpack_projection_gpu(
    rdr: &mut ShardReader,
    pfx: &str,
    bundles_u32: &[u32],
    expert_base_words: &[u64],
    n: usize,
    k: usize,
) -> Result<UnpackedProj> {
    let e2m1_lut = rdr.read_u16_vec(&format!("{pfx}.e2m1_lut"))?;
    let scale_lut = rdr.read_u16_vec(&format!("{pfx}.scale_lut"))?;
    let tensor_scales = rdr.read_f32_vec(&format!("{pfx}.expert_delta_scale2"))?;
    let row_bases = rdr.read_bytes(&format!("{pfx}.expert_row_bases"))?;
    let tile_headers = rdr.read_bytes(&format!("{pfx}.expert_tile_headers"))?;
    let q_in_signs = rdr.read_u32_vec(&format!("{pfx}.q_in_signs_u32"))?;
    let q_out_signs = rdr.read_u32_vec(&format!("{pfx}.q_out_signs_u32"))?;
    let tile_k_v = rdr.read_u32_vec(&format!("{pfx}.tile_k"))?;
    let tile_k = tile_k_v[0] as usize;

    let mut packed_e2m1 = vec![0u8; NUM_EXPERTS * n * (k / 2)];
    let mut scales_ue4m3 = vec![0u8; NUM_EXPERTS * n * (k / 16)];

    // SAFETY: All host slices match `[NUM_EXPERTS, n, k]` and `bundles_u32.len()`.
    let rc = unsafe {
        fq4_gpu_unpack_dfloat4_batch(
            bundles_u32.as_ptr(),
            bundles_u32.len(),
            expert_base_words.as_ptr(),
            row_bases.as_ptr(),
            tile_headers.as_ptr(),
            e2m1_lut.as_ptr(),
            scale_lut.as_ptr(),
            packed_e2m1.as_mut_ptr(),
            scales_ue4m3.as_mut_ptr(),
            NUM_EXPERTS as u32,
            n as u32,
            k as u32,
            tile_k as u32,
        )
    };
    ensure!(
        rc == 0,
        "fq4_gpu_unpack_dfloat4_batch({pfx}) failed: rc={rc}"
    );

    let (init_pair_bits, init_sc_bits) = extract_init_bits_from_sram_luts(&e2m1_lut, &scale_lut);
    Ok(UnpackedProj {
        packed_e2m1,
        scales_ue4m3,
        tensor_scales,
        init_pair_bits,
        init_sc_bits,
        q_in_signs,
        q_out_signs,
        n,
        k,
        tile_k,
    })
}

fn load_layer_unpacked(path: &Path) -> Result<LoadedLayerUnpacked> {
    let mut rdr = ShardReader::open(path)?;
    let bundle_offs = rdr.read_u64_vec("expert_bundle_word_offsets")?;
    let w3_offs = rdr.read_u32_vec("expert_w3_word_offs")?;
    let w2_offs = rdr.read_u32_vec("expert_w2_word_offs")?;
    let bundles_u32 = rdr.read_u32_vec("expert_bundles_u32")?;

    let w1_bases = bundle_offs.clone();
    let w3_bases: Vec<u64> = bundle_offs
        .iter()
        .zip(w3_offs.iter())
        .map(|(&b, &o)| b + u64::from(o))
        .collect();
    let w2_bases: Vec<u64> = bundle_offs
        .iter()
        .zip(w2_offs.iter())
        .map(|(&b, &o)| b + u64::from(o))
        .collect();

    let w1 = unpack_projection_gpu(&mut rdr, "w1", &bundles_u32, &w1_bases, INTER, HIDDEN)?;
    let w3 = unpack_projection_gpu(&mut rdr, "w3", &bundles_u32, &w3_bases, INTER, HIDDEN)?;
    let w2 = unpack_projection_gpu(&mut rdr, "w2", &bundles_u32, &w2_bases, HIDDEN, INTER)?;
    drop_file_page_cache(&rdr.file);
    Ok(LoadedLayerUnpacked { w1, w3, w2 })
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

fn estimate_codebook_from_sample(
    all_packed: &[u8],
    all_scales: &[u8],
    tensor_scales: &[f32],
    n: usize,
    k: usize,
    tile_k: usize,
) -> Result<DFloat4Codebook> {
    let w_b = n * (k / 2);
    let sc16_b = n * (k / 16);
    let mut e2m1_freq = [1u64; DFLOAT4_PAIR_SYMBOLS];
    let mut scale_freq = [1u64; DFLOAT4_SCALE_SYMBOLS];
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
    Ok(DFloat4Codebook::from_frequencies(&e2m1_freq, &scale_freq))
}

fn transcode_projection_two_pass(
    src: &UnpackedProj,
    k_div: f32,
    lam_rel: f32,
    vp_blend: f32,
    verify_cpu_expert0: bool,
) -> Result<EncodedProjDf4> {
    let n = src.n;
    let k = src.k;
    let tile_k = src.tile_k;
    let w_b = n * (k / 2);
    let sc16_b = n * (k / 16);

    let mut all_packed = vec![0u8; NUM_EXPERTS * w_b];
    let mut all_scales = vec![0u8; NUM_EXPERTS * sc16_b];
    let mut tensor_scales = vec![0.0f32; NUM_EXPERTS];
    let mut stats = [0.0f64; 2];

    let mut pbits = src.init_pair_bits;
    let mut sbits = src.init_sc_bits;
    let mut codebook = DFloat4Codebook::from_frequencies(
        &[1u64; DFLOAT4_PAIR_SYMBOLS],
        &[1u64; DFLOAT4_SCALE_SYMBOLS],
    );

    // 2-Pass Pair-Huffman EM RDO: Pass 1 updates the exact Huffman code lengths for `lam_rel`;
    // Pass 2 re-optimizes every nibble pair and block scale against the updated Huffman lengths!
    for _pass in 0..2 {
        // SAFETY: All host buffers match `[NUM_EXPERTS, n, k]` and 225/256 bit tables.
        let rc = unsafe {
            fq4_gpu_rdo_transcode_dfloat4(
                src.packed_e2m1.as_ptr(),
                src.scales_ue4m3.as_ptr(),
                src.tensor_scales.as_ptr(),
                pbits.as_ptr(),
                sbits.as_ptr(),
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
        ensure!(rc == 0, "fq4_gpu_rdo_transcode_dfloat4 failed: rc={rc}");
        codebook =
            estimate_codebook_from_sample(&all_packed, &all_scales, &tensor_scales, n, k, tile_k)?;
        for (i, &len) in codebook.e2m1_code_lens().iter().enumerate() {
            pbits[i] = f32::from(len.max(1));
        }
        for (i, &len) in codebook.scale_code_lens().iter().enumerate() {
            sbits[i] = f32::from(len.max(1));
        }
    }

    let sqnr_db = if stats[1] > 1e-30 {
        10.0 * (stats[0] / stats[1]).log10()
    } else {
        99.0
    };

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
        ensure!(prc == 0, "fq4_gpu_pack_dfloat4_batch failed: rc={prc}");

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
                    "expert {e} tile {ti} word_count={wc} + 2 > {DF4_MAX_TILE_WORDS_KERNEL}"
                );
                total_words += usize::from(wc);
            }
            let mut stream = Vec::with_capacity(total_words);
            for ti in 0..tiles_per_e {
                let ho = ti * 72;
                let w_off = u32::try_from(stream.len())?;
                hdr_slice[ho..ho + 4].copy_from_slice(&w_off.to_le_bytes());
                let wc = usize::from(u16::from_le_bytes([hdr_slice[ho + 4], hdr_slice[ho + 5]]));
                let src_base = (bi * tiles_per_e + ti) * max_words_per_tile;
                stream.extend_from_slice(&batch_words[src_base..src_base + wc]);
            }
            if verify_cpu_expert0 && e == 0 {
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
                    "Expert-0 row_bases CPU/GPU mismatch"
                );
                ensure!(
                    stream.as_slice() == &cpu0.bitstream_u32()[..stream.len()],
                    "Expert-0 bitstream_u32 CPU/GPU mismatch"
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
        + src.q_in_signs.len() * 4
        + src.q_out_signs.len() * 4;

    Ok(EncodedProjDf4 {
        e2m1_lut,
        scale_lut,
        expert_delta_scale2: tensor_scales,
        expert_row_bases,
        expert_tile_headers_raw,
        per_expert_streams,
        q_in_signs: src.q_in_signs.clone(),
        q_out_signs: src.q_out_signs.clone(),
        n,
        n_tiles,
        k_tiles,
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

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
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

fn write_safetensors_atomic(path: &Path, entries: &[StEntry]) -> Result<u64> {
    let mut cursor: usize = 0;
    let mut offsets = Vec::with_capacity(entries.len());
    for e in entries {
        let align = if e.name == "expert_bundles_u32" {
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
    meta.insert(
        "format".to_string(),
        Value::String("glm53-fq4-df4-k288".to_string()),
    );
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
    let pad = total_prefix.next_multiple_of(4096) - total_prefix;
    hbytes.resize(hbytes.len() + pad, b' ');

    let tmp_path = path.with_extension("safetensors.uma_tmp");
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
        .map_err(|e| anyhow::anyhow!("flushing {}: {}", tmp_path.display(), e.error()))?;
    drop_file_page_cache(&inner);
    drop(inner);
    fs::rename(&tmp_path, path)?;
    Ok((8 + hbytes.len() + written) as u64)
}

fn calibrate_rdo_pareto(w1: &UnpackedProj, target_bpw: f64, vp_blend: f32) -> Result<(f32, f32)> {
    let weights_per_proj = (NUM_EXPERTS * INTER * HIDDEN) as f64;
    // Sweep smooth Gish-Pierce step sizes `k_div` (without `sb_orig` cliff) and small `lam_rel`!
    let mut best: Option<(f32, f32, f64, f64)> = None;
    for &(k_div, lam) in &[
        (0.56f32, 0.020f32),
        (0.52, 0.025),
        (0.48, 0.025),
        (0.45, 0.025),
        (0.42, 0.030),
        (0.48, 0.045),
        (0.52, 0.055),
        (0.45, 0.050),
    ] {
        let enc = transcode_projection_two_pass(w1, k_div, lam, vp_blend, false)?;
        let est_bpw = ((enc.meta_bytes + enc.stream_bytes) as f64 * 8.0) / weights_per_proj + 0.008;
        println!(
            "  [Pareto k_div={k_div:.2}, lam={lam:.3}] -> bpw={est_bpw:.4} (42L={:.2} GiB), SQNR(vs 3.0bpw)={:.2} dB",
            (est_bpw * (42.0 * 3.0 * weights_per_proj) / 8.0) / (1024.0 * 1024.0 * 1024.0),
            enc.sqnr_db
        );
        if est_bpw <= target_bpw + 0.035 && best.as_ref().is_none_or(|b| enc.sqnr_db > b.3) {
            best = Some((k_div, lam, est_bpw, enc.sqnr_db));
        }
    }
    let (kd, lm, bpw, sq) = best.context("no Pareto point satisfied target_bpw")?;
    println!(
        "  ==> Selected Pareto winner: k_div={kd:.3}, lam_rel={lm:.4} (bpw={bpw:.4}, SQNR={sq:.2} dB)"
    );
    Ok((kd, lm))
}

fn main() -> Result<()> {
    let mut model_dir = PathBuf::from("/home/flocka/models/GLM-5.3-Flash-FQ4");
    let mut target_bpw = 2.04f64; // ~72.3 GiB across 42 MoE layers -> 100% resident inside 91 GiB MemAvailable!
    let mut k_div_override: Option<f32> = None;
    let mut lam_override: Option<f32> = None;
    let mut vp_blend = 0.65f32;
    let mut dry_run = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => model_dir = PathBuf::from(args.next().context("--model-dir")?),
            "--target-bpw" => target_bpw = args.next().context("--target-bpw")?.parse()?,
            "--k-div" => k_div_override = Some(args.next().context("--k-div")?.parse()?),
            "--lam-rel" => lam_override = Some(args.next().context("--lam-rel")?.parse()?),
            "--vp-blend" => vp_blend = args.next().context("--vp-blend")?.parse()?,
            "--dry-run" => dry_run = true,
            other => anyhow::bail!("unknown arg `{other}`"),
        }
    }

    let fq4_dir = model_dir.join("fq4-k288");
    let layers_dir = fq4_dir.join("layers");
    let l3_path = layers_dir.join("layer-03.safetensors");
    ensure!(l3_path.is_file(), "missing {}", l3_path.display());

    println!(
        "=== GLM-5.3-Flash (`320B`, `288/288` Experts) Local GPU 100%-in-UMA RDO-DFloat4 Transcoder ==="
    );
    println!(
        "Target bitrate : {target_bpw:.3} bpw (~{:.2} GiB across 42 MoE layers) | dry_run={dry_run}",
        (target_bpw * (42.0 * (NUM_EXPERTS * 3 * INTER * HIDDEN) as f64) / 8.0)
            / (1024.0 * 1024.0 * 1024.0)
    );

    let l3_unpacked = load_layer_unpacked(&l3_path)?;
    let (k_div, lam_rel) = match (k_div_override, lam_override) {
        (Some(kd), Some(lm)) => (kd, lm),
        _ => calibrate_rdo_pareto(&l3_unpacked.w1, target_bpw, vp_blend)?,
    };
    println!("Selected k_div = {k_div:.4}, lam_rel = {lam_rel:.5}");

    if dry_run {
        let t0 = Instant::now();
        let p1 = transcode_projection_two_pass(&l3_unpacked.w1, k_div, lam_rel, vp_blend, true)?;
        let p3 = transcode_projection_two_pass(&l3_unpacked.w3, k_div, lam_rel, vp_blend, false)?;
        let p2 = transcode_projection_two_pass(&l3_unpacked.w2, k_div, lam_rel, vp_blend, false)?;
        let bytes = p1.meta_bytes
            + p3.meta_bytes
            + p2.meta_bytes
            + p1.stream_bytes
            + p3.stream_bytes
            + p2.stream_bytes;
        let bpw = (bytes as f64 * 8.0) / ((NUM_EXPERTS * 3 * INTER * HIDDEN) as f64);
        println!(
            "[Dry-Run Layer 03 DONE in {:.2}s] bpw={bpw:.4} (42L={:.2} GiB) | SQNR(vs 3.0bpw) w1={:.2} dB, w3={:.2} dB, w2={:.2} dB",
            t0.elapsed().as_secs_f64(),
            (bytes as f64 * 42.0) / (1024.0 * 1024.0 * 1024.0),
            p1.sqnr_db,
            p3.sqnr_db,
            p2.sqnr_db
        );
        return Ok(());
    }
    drop(l3_unpacked);

    let t_all = Instant::now();
    let mut total_moe_bytes = 0u64;
    let mut shards_json = Vec::new();
    let mut present = Vec::new();

    for layer in FIRST_MOE_LAYER..NUM_LAYERS {
        let t0 = Instant::now();
        let shard_path = layers_dir.join(format!("layer-{layer:02}.safetensors"));
        let unpacked = load_layer_unpacked(&shard_path)?;
        let tile_k = unpacked.w1.tile_k;
        let p_w1 = transcode_projection_two_pass(
            &unpacked.w1,
            k_div,
            lam_rel,
            vp_blend,
            layer == FIRST_MOE_LAYER,
        )?;
        let p_w3 = transcode_projection_two_pass(&unpacked.w3, k_div, lam_rel, vp_blend, false)?;
        let p_w2 = transcode_projection_two_pass(&unpacked.w2, k_div, lam_rel, vp_blend, false)?;
        drop(unpacked);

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

            let aligned_len =
                (expert_bundles_u32.len() - base_w).next_multiple_of(PAGE_ALIGN_WORDS);
            expert_bundles_u32.resize(base_w + aligned_len, 0u32);
            bundle_word_lens.push(aligned_len as u32);
            w3_word_offs.push(w3_off);
            w2_word_offs.push(w2_off);
        }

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

        let file_bytes = write_safetensors_atomic(&shard_path, &entries)?;
        let bpw = (file_bytes as f64 * 8.0) / ((NUM_EXPERTS * 3 * INTER * HIDDEN) as f64);
        total_moe_bytes += file_bytes;
        present.push(layer);
        shards_json.push(json!({
            "layer": layer,
            "file": format!("layers/layer-{layer:02}.safetensors"),
            "file_bytes": file_bytes,
        }));
        println!(
            "[Layer {layer:02} DONE in {:.2}s] shard={:.3} GiB (bpw={bpw:.4}, 42L proj={:.2} GiB) | SQNR(vs 3.0bpw) w1={:.2}, w3={:.2}, w2={:.2} dB",
            t0.elapsed().as_secs_f64(),
            file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            (file_bytes as f64 * 42.0) / (1024.0 * 1024.0 * 1024.0),
            p_w1.sqnr_db,
            p_w3.sqnr_db,
            p_w2.sqnr_db
        );
    }

    let manifest = json!({
        "format": "glm53-fq4-df4-k288",
        "kernel": "fq4_dfloat4_moe_sm121",
        "model": "GLM-5.3-Flash",
        "experts_per_layer": NUM_EXPERTS,
        "num_experts": NUM_EXPERTS,
        "pruned_experts": 0,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INTER,
        "first_moe_layer": FIRST_MOE_LAYER,
        "num_hidden_layers": NUM_LAYERS,
        "tile_k": 1024,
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
    println!(
        "=== Completed 42-layer 100%-in-UMA transcode in {:.1}s! Total MoE pack = {:.2} GiB ({:.2} GB) ===",
        t_all.elapsed().as_secs_f64(),
        total_moe_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_moe_bytes as f64 / 1e9,
    );
    Ok(())
}
