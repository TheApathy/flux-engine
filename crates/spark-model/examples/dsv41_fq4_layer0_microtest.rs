// SPDX-License-Identifier: AGPL-3.0-only

//! Live GB10 GPU Parity & Latency Microtest for `Fq4ExpertArena` + `Fq4RoutedMoe` (`fq4_gauge_moe`).
//!
//! Exercises the exact production `Fq4ExpertArena::load` and `Fq4RoutedMoe::forward` paths on real
//! converted Layer 0 (`384/384` experts) + real DeepSeek-V4.1-Flash Layer 0 router weights,
//! verifying numerical parity between:
//!   1. `Decode` (`t = 1`, `M = 1`, zero host syncs)
//!   2. `DSpark Verify` (`t = 6`, `M = 1`, zero host syncs)
//!   3. `Grouped Prefill` (`t = 6` and `t = 37`, `M = 16` Tensor Core slots)

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::symlink;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_core::config::parse_config;
use half::bf16;
use serde_json::{Value, json};
use spark_model::weight_loader::deepseek_v41::device_allocs::SharedGpu;
use spark_model::weight_loader::deepseek_v41::fq4_arena::Fq4ExpertArena;
use spark_model::weight_loader::deepseek_v41::fq4_moe::Fq4RoutedMoe;
use spark_model::weight_loader::deepseek_v41::fwd::V41RoutedMoe;
use spark_model::weight_loader::deepseek_v41::moe_forward::RouterF32;
use spark_model::weight_loader::deepseek_v41::ops::{Dsv41Kernels, Ops, set_decode_pass};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const EXPERTS: usize = 384;

fn read_safetensors_tensor(shard_path: &Path, key: &str) -> Result<Vec<u8>> {
    let mut f = File::open(shard_path)?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb)?;
    let hlen = u64::from_le_bytes(lb) as usize;
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb)?;
    let hdr: Value = serde_json::from_slice(&hb)?;
    let offs = hdr[key]["data_offsets"]
        .as_array()
        .with_context(|| format!("missing {key}"))?;
    let s = offs[0].as_u64().context("s")?;
    let e = offs[1].as_u64().context("e")?;
    let mut out = vec![0u8; (e - s) as usize];
    f.seek(SeekFrom::Start(8 + hlen as u64 + s))?;
    f.read_exact(&mut out)?;
    Ok(out)
}

fn load_layer0_router(model_dir: &Path, gpu: &dyn GpuBackend) -> Result<RouterF32> {
    let idx_raw = fs::read(model_dir.join("model.safetensors.index.json"))?;
    let idx: Value = serde_json::from_slice(&idx_raw)?;
    let wm = idx["weight_map"].as_object().context("weight_map")?;
    let rd = |k: &str| -> Result<Vec<u8>> {
        let shard = wm
            .get(k)
            .and_then(Value::as_str)
            .with_context(|| format!("missing index key {k}"))?;
        read_safetensors_tensor(&model_dir.join(shard), k)
    };
    let gw_bytes = rd("layers.0.ffn.gate.weight")?;
    let b_bytes = rd("layers.0.ffn.gate.bias")?;
    let bvl_bytes = rd("layers.0.ffn.gate.bias_vl")?;

    let gw_u16: Vec<u16> = gw_bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let bias: Vec<f32> = b_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let bias_vl: Vec<f32> = bvl_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    RouterF32::from_host(&gw_u16, bias, bias_vl, HIDDEN, gpu)
}

fn download_bf16_f32(gpu: &dyn GpuBackend, ptr: DevicePtr, elems: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; elems * 2];
    gpu.copy_d2h(ptr, &mut raw)?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect())
}

fn cosine_and_sqnr(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut err = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let d = xf - yf;
        err += d * d;
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    let sqnr = if err > 1e-30 {
        10.0 * (na / err).log10()
    } else {
        99.0
    };
    (cos, sqnr)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = Path::new("/home/flocka/models/DeepSeek-V4.1-Flash-Next-DGX-Spark-512K");
    let mut l0_shard = model_dir.join("fq4-k384/layers/layer-00.safetensors");
    let mut fmt_id = "dsv41-fq4-df4-k384".to_string();
    let mut dump_path: Option<String> = None;
    let mut ai = 1;
    while ai < args.len() {
        match args[ai].as_str() {
            "--shard" => {
                ai += 1;
                l0_shard = Path::new(&args[ai]).to_path_buf();
            }
            "--format" => {
                ai += 1;
                fmt_id = args[ai].clone();
            }
            "--dump" => {
                ai += 1;
                dump_path = Some(args[ai].clone());
            }
            other => anyhow::bail!("unknown arg {other}"),
        }
        ai += 1;
    }
    ensure!(l0_shard.is_file(), "missing {}", l0_shard.display());

    // Build 1-layer symlinked test pack in /tmp/dsv41_fq4_l0_microtest
    let tmp_pack = Path::new("/tmp/dsv41_fq4_l0_microtest");
    let _ = fs::remove_dir_all(tmp_pack);
    fs::create_dir_all(tmp_pack.join("layers"))?;
    symlink(&l0_shard, tmp_pack.join("layers/layer-00.safetensors"))?;
    let sz = fs::metadata(&l0_shard)?.len();
    let manifest = json!({
        "format": fmt_id,
        "layers_present": 1,
        "experts_per_layer": EXPERTS,
        "clusters_per_layer": 0,
        "eora_rank": 0,
        "tile_k": 1024,
        "total_pack_bytes": sz,
        "shards": [{
            "layer": 0,
            "file": "layers/layer-00.safetensors",
            "file_bytes": sz
        }]
    });
    fs::write(
        tmp_pack.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    let backend = Arc::new(AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules())?);
    let shared: SharedGpu = backend;
    let gpu: &dyn GpuBackend = shared.as_ref();
    let stream = gpu.default_stream();
    let fwd_kernels = Dsv41Kernels::load(gpu)?;

    let router0 = load_layer0_router(model_dir, gpu)?;
    let r_biases = vec![(0usize, router0.bias.clone())];
    let arena = Arc::new(Fq4ExpertArena::load(tmp_pack, 1, Some(&r_biases), &shared)?);

    let raw_cfg = fs::read_to_string(model_dir.join("config.json"))?;
    let mut cfg = parse_config(&raw_cfg)?;
    cfg.num_hidden_layers = 1;
    let moe = Fq4RoutedMoe::new(shared.clone(), &cfg, arena, vec![(0, router0)], 10.0, 1.5)?;

    // Deterministic RMSNorm-scale test activations `[37, 5120]` BF16
    let t_big = 37usize;
    let mut host_y_u16 = Vec::with_capacity(t_big * HIDDEN);
    let mut state = 0xD541_2026_1207_0001u64;
    for _ in 0..(t_big * HIDDEN) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((state >> 32) as i32 as f32) / (i32::MAX as f32);
        host_y_u16.push(bf16::from_f32(u * 0.85).to_bits());
    }
    let y_bytes: Vec<u8> = host_y_u16.iter().flat_map(|x| x.to_le_bytes()).collect();
    let d_y = gpu.alloc(y_bytes.len())?;
    gpu.copy_h2d(&y_bytes, d_y)?;

    let d_out_dec1 = gpu.alloc(HIDDEN * 2)?;
    let d_out_dec6 = gpu.alloc(6 * HIDDEN * 2)?;
    let d_out_pre6 = gpu.alloc(6 * HIDDEN * 2)?;
    let d_out_pre37 = gpu.alloc(t_big * HIDDEN * 2)?;

    let ops = Ops {
        gpu,
        k: &fwd_kernels,
        stream,
    };

    // 1. T=1 Decode (`M=1`, zero host syncs)
    set_decode_pass(true);
    moe.begin_pass(&[101])?;
    moe.forward(&ops, 0, d_y, d_out_dec1, 1)?;
    gpu.synchronize(stream)?;

    // Benchmark T=1 Decode latency (`50` iterations)
    let t_bench = Instant::now();
    for _ in 0..50 {
        moe.forward(&ops, 0, d_y, d_out_dec1, 1)?;
    }
    gpu.synchronize(stream)?;
    let dec1_us = (t_bench.elapsed().as_secs_f64() * 1e6) / 50.0;

    // 2. T=6 DSpark-Verify Decode (`M=1`, zero host syncs)
    let ids6 = [101u32, 102, 103, 104, 105, 106];
    moe.begin_pass(&ids6)?;
    moe.forward(&ops, 0, d_y, d_out_dec6, 6)?;
    gpu.synchronize(stream)?;

    // 3. T=6 Grouped Prefill (`M=16` Tensor Core slots)
    set_decode_pass(false);
    moe.begin_pass(&ids6)?;
    moe.forward(&ops, 0, d_y, d_out_pre6, 6)?;
    gpu.synchronize(stream)?;

    // 4. T=37 Multi-Tile Grouped Prefill (`M=16` Tensor Core slots)
    let ids37: Vec<u32> = (0..t_big as u32).map(|i| 101 + i).collect();
    moe.begin_pass(&ids37)?;
    moe.forward(&ops, 0, d_y, d_out_pre37, t_big)?;
    gpu.synchronize(stream)?;

    let v_dec1 = download_bf16_f32(gpu, d_out_dec1, HIDDEN)?;
    if let Some(ref dp) = dump_path {
        let raw: Vec<u8> = v_dec1.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(dp, raw)?;
    }
    let v_dec6 = download_bf16_f32(gpu, d_out_dec6, 6 * HIDDEN)?;
    let v_pre6 = download_bf16_f32(gpu, d_out_pre6, 6 * HIDDEN)?;
    let v_pre37 = download_bf16_f32(gpu, d_out_pre37, t_big * HIDDEN)?;

    ensure!(
        v_dec6.iter().all(|x| x.is_finite()) && v_pre37.iter().all(|x| x.is_finite()),
        "NaN/Inf detected in Fq4RoutedMoe output!"
    );
    let norm1: f64 = v_dec1.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    ensure!(norm1 > 1e-6, "trivial zero output norm={norm1}");
    let dec1_f32_bytes: Vec<u8> = v_dec1.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::write("/tmp/l0_y_fq4_row0.f32", &dec1_f32_bytes)?;
    println!("  T=1 norm2={norm1:.4} | first8={:?}", &v_dec1[..8]);

    let (cos_1_vs_6, sqnr_1_vs_6) = cosine_and_sqnr(&v_dec1, &v_dec6[..HIDDEN]);
    let (cos_dec_vs_pre6, sqnr_dec_vs_pre6) = cosine_and_sqnr(&v_dec6, &v_pre6);
    let (cos_dec_vs_pre37, sqnr_dec_vs_pre37) = cosine_and_sqnr(&v_dec6, &v_pre37[..6 * HIDDEN]);

    println!("=== DeepSeek-V4.1 `fq4_gauge_moe` Live GB10 Layer-0 Gate ===");
    println!(
        "  T=1 vs T=6 Decode row-0 parity      : cos={cos_1_vs_6:.7} | SQNR={sqnr_1_vs_6:.2} dB"
    );
    println!(
        "  T=6 Decode (M=1) vs Prefill (M=16)  : cos={cos_dec_vs_pre6:.7} | SQNR={sqnr_dec_vs_pre6:.2} dB"
    );
    println!(
        "  T=6 Decode vs T=37 Grouped Prefill  : cos={cos_dec_vs_pre37:.7} | SQNR={sqnr_dec_vs_pre37:.2} dB"
    );
    for tok in 0..6 {
        let s = tok * HIDDEN;
        let e = s + HIDDEN;
        let (cd, sd) = cosine_and_sqnr(&v_dec6[s..e], &v_pre37[s..e]);
        let (cp, sp) = cosine_and_sqnr(&v_pre6[s..e], &v_pre37[s..e]);
        println!(
            "    row {tok}: dec6_vs_pre37 cos={cd:.6} ({sd:.2} dB) | pre6_vs_pre37 cos={cp:.6} ({sp:.2} dB)"
        );
    }
    println!(
        "  T=1 Layer-0 Routed MoE Latency      : {dec1_us:.1} us/layer (40L MoE = {:.2} ms/tok!)",
        (dec1_us * 40.0) / 1000.0
    );

    ensure!(cos_1_vs_6 > 0.999999, "T=1 vs T=6 decode row-0 mismatch!");
    ensure!(
        cos_dec_vs_pre6 > 0.9995,
        "Decode vs Grouped Prefill cosine too low: {cos_dec_vs_pre6}"
    );
    ensure!(
        cos_dec_vs_pre37 > 0.9995,
        "Decode vs T=37 Grouped Prefill cosine too low: {cos_dec_vs_pre37}"
    );

    let _ = fs::remove_dir_all(tmp_pack);
    let _ = HashMap::<u8, u8>::new();
    let _ = INTER;
    println!("PASS: fq4_gauge_moe Layer-0 Decode & Grouped-Prefill GPU Gate PASSED!");
    Ok(())
}
