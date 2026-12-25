// SPDX-License-Identifier: AGPL-3.0-only
//! Gate for the routed MoE over DeepSeek's PUBLISHED experts (`native_moe.rs`,
//! `native_fp4_moe.cu`), on the checkpoint's own shards, against an independent f64 host reference:
//!
//! - routing: sqrt(softplus(y @ gate^T)) + bias, top-6 (ties -> lower id), weights normalised x
//!   route_scale. Picks must match EXACTLY;
//! - experts: FP4 e2m1 (low nibble = even k) x 2^(s-127) per 32 k, h rounded to bf16, f64 down +
//!   sum, bf16 out: rel_l2 PRE-REGISTERED <= 1e-3 for the decode kernels (T <= 8) and for the
//!   prefill kernels on the same rows inside a larger chunk;
//! - batches: the same rows inside a larger decode pass must come out BIT-IDENTICAL;
//! - residency: a chunk computed with every expert missing and again with them in memory must be
//!   BIT-IDENTICAL, as must repeated decode passes.
//!
//! The reference reads the shards through its own header parse, not `native_index`. Two CONTROLS
//! applied to the reference must FAIL (rel_l2 > 1e-2): nibble order swapped, and each group read
//! with its neighbour's scale. Input rows are synthetic (a shared direction plus noise), which
//! spreads the routing over more experts than text does: timings printed here are a worst case.
//!
//! ```text
//! FLUX_DSV41_MODEL_DIR=<checkpoint> cargo run -p spark-model --release \
//!   --example dsv41_native_moe_gate --features cuda,gpu-examples
//! ```

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_core::config::parse_config;
use spark_model::weight_loader::deepseek_v41::device_allocs::SharedGpu;
use spark_model::weight_loader::deepseek_v41::fwd::V41RoutedMoe;
use spark_model::weight_loader::deepseek_v41::moe_forward::RouterF32;
use spark_model::weight_loader::deepseek_v41::native_arena::NativeExpertArena;
use spark_model::weight_loader::deepseek_v41::native_moe::NativeRoutedMoe;
use spark_model::weight_loader::deepseek_v41::ops::{Dsv41Kernels, Ops, set_decode_pass};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{SafetensorsLoader, WeightLoader};

const D: usize = 5120;
const INTER: usize = 2304;
const EXPERTS: usize = 384;
const TOP_K: usize = 6;
const LIMIT: f32 = 10.0;
const ROUTE_SCALE: f32 = 1.5;
const TOL: f64 = 1e-3;
const CONTROL_FLOOR: f64 = 1e-2;
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[derive(Clone, Copy, PartialEq)]
enum Ctl {
    None,
    SwapNibbles,
    NeighbourScale,
}

fn bf(b: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(b) << 16))
}

fn to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// The checkpoint's tensors by name, read with plain file I/O.
struct Shards {
    dir: PathBuf,
    map: serde_json::Value,
    headers: HashMap<String, (u64, serde_json::Value)>,
}

impl Shards {
    fn open(dir: &Path) -> Result<Self> {
        let raw = std::fs::read(dir.join("model.safetensors.index.json"))?;
        Ok(Self {
            dir: dir.to_owned(),
            map: serde_json::from_slice(&raw)?,
            headers: HashMap::new(),
        })
    }

    fn read(&mut self, name: &str) -> Result<Vec<u8>> {
        let shard = self.map["weight_map"][name]
            .as_str()
            .with_context(|| format!("{name} is not in the index"))?
            .to_owned();
        let mut f = std::fs::File::open(self.dir.join(&shard))?;
        if !self.headers.contains_key(&shard) {
            let mut n = [0u8; 8];
            f.read_exact(&mut n)?;
            let n = u64::from_le_bytes(n);
            let mut h = vec![0u8; n as usize];
            f.read_exact(&mut h)?;
            self.headers
                .insert(shard.clone(), (8 + n, serde_json::from_slice(&h)?));
        }
        let (base, table) = &self.headers[&shard];
        let at = |i: usize| table[name]["data_offsets"][i].as_u64().context("offsets");
        let (a, b) = (at(0)?, at(1)?);
        f.seek(SeekFrom::Start(base + a))?;
        let mut out = vec![0u8; (b - a) as usize];
        f.read_exact(&mut out)?;
        Ok(out)
    }
}

/// `[n, k]` weights of one FP4 matrix; e2m1 x 2^s is exact in f32.
fn dequant(packed: &[u8], sc: &[u8], k: usize, ctl: Ctl) -> Vec<f32> {
    let g = k / 32;
    let mut out = Vec::with_capacity(packed.len() * 2);
    for (row, s) in packed.chunks_exact(k / 2).zip(sc.chunks_exact(g)) {
        for kk in 0..k {
            let byte = row[kk / 2];
            let low = (kk % 2 == 0) != (ctl == Ctl::SwapNibbles);
            let nib = if low { byte & 0xf } else { byte >> 4 };
            let grp = if ctl == Ctl::NeighbourScale {
                (kk / 32 + 1) % g
            } else {
                kk / 32
            };
            out.push(E2M1[usize::from(nib)] * 2f32.powi(i32::from(s[grp]) - 127));
        }
    }
    out
}

fn dot(w: &[f32], x: &[f64]) -> f64 {
    w.iter().zip(x).map(|(&a, &b)| f64::from(a) * b).sum()
}

/// One pick's contribution to a token's output.
fn expert(parts: &[Vec<u8>; 6], x: &[f64], weight: f64, ctl: Ctl) -> Vec<f64> {
    let [w1, s1, w3, s3, w2, s2] = parts;
    let (w1, w3) = (dequant(w1, s1, D, ctl), dequant(w3, s3, D, ctl));
    let w2 = dequant(w2, s2, INTER, ctl);
    let h: Vec<f64> = w1
        .chunks_exact(D)
        .zip(w3.chunks_exact(D))
        .map(|(g, u)| {
            let g = (dot(g, x) as f32).min(LIMIT);
            let u = (dot(u, x) as f32).clamp(-LIMIT, LIMIT);
            bf(to_bf16(g * (1.0 / (1.0 + (-g).exp())) * u * weight as f32))
        })
        .collect();
    w2.chunks_exact(INTER).map(|row| dot(row, &h)).collect()
}

struct Router {
    gate: Vec<f64>,
    bias: Vec<f64>,
}

impl Router {
    fn route(&self, x: &[f64]) -> Vec<(usize, f64)> {
        let score: Vec<f64> = self
            .gate
            .chunks_exact(D)
            .map(|g| {
                let l: f64 = g.iter().zip(x).map(|(a, b)| a * b).sum();
                (if l > 20.0 { l } else { l.exp().ln_1p() }).sqrt()
            })
            .collect();
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|&a, &c| {
            (score[c] + self.bias[c])
                .total_cmp(&(score[a] + self.bias[a]))
                .then(a.cmp(&c))
        });
        order.truncate(TOP_K);
        let sum: f64 = order.iter().map(|&e| score[e]).sum();
        order
            .into_iter()
            .map(|e| (e, score[e] / (sum + 1e-20) * f64::from(ROUTE_SCALE)))
            .collect()
    }
}

/// Reference output of `rows`, and the picks.
fn reference(
    shards: &mut Shards,
    layer: usize,
    r: &Router,
    rows: &[u16],
    ctl: Ctl,
) -> Result<(Vec<f64>, usize)> {
    let mut jobs = Vec::new();
    for (t, row) in rows.chunks_exact(D).enumerate() {
        let x: Arc<Vec<f64>> = Arc::new(row.iter().map(|&v| bf(v)).collect());
        for (e, w) in r.route(&x) {
            let p = format!("layers.{layer}.ffn.experts.{e}");
            let mut part = |s: &str| shards.read(&format!("{p}.{s}"));
            let parts = [
                part("w1.weight")?,
                part("w1.scale")?,
                part("w3.weight")?,
                part("w3.scale")?,
                part("w2.weight")?,
                part("w2.scale")?,
            ];
            jobs.push((t, e, w, x.clone(), parts));
        }
    }
    let mut out = vec![0.0; rows.len()];
    for some in jobs.chunks(16) {
        let done: Vec<Vec<f64>> = std::thread::scope(|s| {
            let run: Vec<_> = some
                .iter()
                .map(|(_, _, w, x, parts)| s.spawn(move || expert(parts, x, *w, ctl)))
                .collect();
            run.into_iter()
                .map(|h| h.join().map_err(|_| anyhow::anyhow!("reference thread")))
                .collect::<Result<_>>()
        })?;
        for ((t, ..), part) in some.iter().zip(done) {
            for (o, v) in out[t * D..][..D].iter_mut().zip(part) {
                *o += v;
            }
        }
    }
    let mut experts: Vec<usize> = jobs.iter().map(|j| j.1).collect();
    experts.sort_unstable();
    experts.dedup();
    let out = out.iter().map(|&v| bf(to_bf16(v as f32))).collect();
    Ok((out, experts.len()))
}

fn rel_l2(got: &[u16], want: &[f64]) -> f64 {
    let (num, den) = got.iter().zip(want).fold((0.0, 0.0), |(n, d), (&g, &w)| {
        (n + (bf(g) - w).powi(2), d + w * w)
    });
    (num / den).sqrt()
}

/// Reproducible standard normals (splitmix64 + Box-Muller).
struct Noise(u64);
impl Noise {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.unit().max(1e-300), self.unit());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

struct Bench<'a> {
    gpu: &'a AtlasCudaBackend,
    ops: Ops<'a>,
    moe: NativeRoutedMoe,
    y: DevicePtr,
    out: DevicePtr,
}

impl Bench<'_> {
    /// One pass over `rows`, its output and milliseconds.
    fn run(&self, layer: usize, rows: &[u16], decode: bool) -> Result<(Vec<u16>, f64)> {
        let t = rows.len() / D;
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.gpu.copy_h2d(&bytes, self.y)?;
        self.gpu.synchronize(self.ops.stream)?;
        set_decode_pass(decode);
        self.moe.begin_pass(&vec![1000u32; t])?;
        let start = Instant::now();
        self.moe.forward(&self.ops, layer, self.y, self.out, t)?;
        self.gpu.synchronize(self.ops.stream)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let mut raw = vec![0u8; t * D * 2];
        self.gpu.copy_d2h(self.out, &mut raw)?;
        let got = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok((got, ms))
    }
}

fn main() -> Result<()> {
    let dir = PathBuf::from(
        std::env::var("FLUX_DSV41_MODEL_DIR")
            .context("set FLUX_DSV41_MODEL_DIR to the published DeepSeek-V4.1 checkpoint")?,
    );
    let slots: usize = match std::env::var("FLUX_DSV41_GATE_SLOTS") {
        Ok(v) => v.parse().context("FLUX_DSV41_GATE_SLOTS")?,
        Err(_) => 1024,
    };
    let max_t = 8192;
    let gpu = Arc::new(AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules())?);
    let shared: SharedGpu = gpu.clone();
    let config = parse_config(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let layers = config.num_hidden_layers;
    let mut loader = SafetensorsLoader::new();
    loader.extra_skip = Some(Arc::new(|n: &str| {
        !(n.starts_with("layers.") && n.contains(".ffn.gate."))
    }));
    let store = loader.load(&dir, gpu.as_ref(), 0)?;
    let routers = (0..layers)
        .map(|l| RouterF32::load_bf16_only(&store, l, D, gpu.as_ref()))
        .collect::<Result<Vec<_>>>()?;
    let moe = NativeRoutedMoe::with_arena(
        shared.clone(),
        &config,
        &routers,
        LIMIT,
        ROUTE_SCALE,
        max_t,
        || NativeExpertArena::with_slots(&dir, layers, gpu.as_ref(), slots, 12 << 30),
    )?;
    let kernels = Dsv41Kernels::load(gpu.as_ref())?;
    let bench = Bench {
        gpu: gpu.as_ref(),
        ops: Ops {
            gpu: gpu.as_ref(),
            k: &kernels,
            stream: gpu.default_stream(),
        },
        moe,
        y: gpu.alloc(max_t * D * 2)?,
        out: gpu.alloc(max_t * D * 2)?,
    };

    let mut noise = Noise(1214);
    let shared_dir: Vec<f64> = (0..D).map(|_| noise.normal()).collect();
    let rows: Vec<u16> = (0..max_t)
        .flat_map(|_| {
            shared_dir
                .iter()
                .map(|s| to_bf16((0.7 * s + 0.7 * noise.normal()) as f32))
                .collect::<Vec<_>>()
        })
        .collect();

    let mut shards = Shards::open(&dir)?;
    let mut failures = 0;
    let mut check = |what: String, ok: bool| {
        println!("{} {what}", if ok { "ok  " } else { "FAIL" });
        failures += usize::from(!ok);
    };
    for layer in [0, 20, 39] {
        let le = |raw: Vec<u8>| -> Vec<f64> {
            raw.chunks_exact(2)
                .map(|c| bf(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        };
        let router = Router {
            gate: le(shards.read(&format!("layers.{layer}.ffn.gate.weight"))?),
            bias: routers[layer].bias.iter().map(|&b| f64::from(b)).collect(),
        };
        let (mut eight, mut eight_out) = (Vec::new(), Vec::new());
        for (from, t) in [(0, 1), (1, 3), (0, 8)] {
            let xs = &rows[from * D..][..t * D];
            let (want, experts) = reference(&mut shards, layer, &router, xs, Ctl::None)?;
            let (got, cold) = bench.run(layer, xs, true)?;
            let rel = rel_l2(&got, &want);
            check(
                format!(
                    "layer {layer} decode T={t}: rel_l2 {rel:.2e}, {experts} experts, {cold:.1} ms first"
                ),
                rel <= TOL,
            );
            let (again, warm) = bench.run(layer, xs, true)?;
            check(
                format!("layer {layer} decode T={t}: repeat identical, {warm:.2} ms in memory"),
                again == got,
            );
            if t == 8 {
                (eight, eight_out) = (want, got);
            }
        }
        for t in [24, 80] {
            let (got, cold) = bench.run(layer, &rows[..t * D], true)?;
            check(
                format!("layer {layer} decode T={t}: first 8 rows as in T=8, {cold:.1} ms first"),
                got[..8 * D] == eight_out,
            );
            let (again, warm) = bench.run(layer, &rows[..t * D], true)?;
            check(
                format!("layer {layer} decode T={t}: repeat identical, {warm:.2} ms in memory"),
                again == got,
            );
        }
        if layer == 0 {
            for (name, ctl) in [
                ("nibbles swapped", Ctl::SwapNibbles),
                ("neighbour's scale", Ctl::NeighbourScale),
            ] {
                let (want, _) = reference(&mut shards, layer, &router, &rows[..D], ctl)?;
                let (got, _) = bench.run(layer, &rows[..D], true)?;
                let rel = rel_l2(&got, &want);
                check(
                    format!("control, {name}: rel_l2 {rel:.2e} must exceed {CONTROL_FLOOR:.0e}"),
                    rel > CONTROL_FLOOR,
                );
            }
        }
        for t in [100, 2048, 8192] {
            let (cold_out, cold) = bench.run(layer, &rows[..t * D], false)?;
            let rel = rel_l2(&cold_out[..8 * D], &eight);
            check(
                format!(
                    "layer {layer} prefill T={t}: first 8 rows rel_l2 {rel:.2e}, {cold:.0} ms first"
                ),
                rel <= TOL,
            );
            let (warm_out, warm) = bench.run(layer, &rows[..t * D], false)?;
            check(
                format!("layer {layer} prefill T={t}: identical from memory, {warm:.1} ms"),
                warm_out == cold_out,
            );
        }
    }
    gpu.free(bench.y)?;
    gpu.free(bench.out)?;
    ensure!(failures == 0, "FAIL: {failures} check(s)");
    println!(
        "PASS: the published experts match the f64 reference (rel_l2 <= {TOL:.0e}); output does not depend on residency; both controls fired"
    );
    Ok(())
}
