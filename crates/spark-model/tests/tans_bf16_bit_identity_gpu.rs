// SPDX-License-Identifier: AGPL-3.0-only

//! Bit-identity checks for the lossless tANS-BF16 decode kernels on a real GPU.
//!
//! Required, byte for byte:
//!  1. `dequant` returns the source weights;
//!  2. the base GEMV (BF16 and FP32 output) equals a host reference computed from
//!     the SOURCE weights in the kernel's own 32-lane order, so a shared decoding
//!     bug cannot hide;
//!  3. `mtile4` and both halves of `dual` equal the base GEMV, and a batch equals
//!     the same rows run one at a time;
//!  4. the fused SiLU kernel equals `moe_silu_mul` followed by the base GEMV.
//!
//! `dense_gemv_bf16` on uncompressed weights is only REPORTED: it sums over 64
//! lanes instead of 32, so its last bit may differ although the weights are equal.
//!
//! Rounding to BF16 hides almost every accumulation-order bug, so half of the
//! cases use inputs that cancel: their outputs are rounding residue. The host-only
//! tests prove that the inputs reach every decode path and notice a wrong order.

#![cfg(all(feature = "cuda", target_os = "linux"))]

use atlas_quant::tans_bf16::TansBf16Matrix;
use spark_model::layers::ops;
use spark_model::weight_map::DenseWeight;
use spark_model::weight_map::tans_lossless::{DenseFfnWeightsTansBf16, TansBf16GpuWeight};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

const LANES: usize = 32;
const TILE_K: usize = 2048;
const KERNEL_SRC: &str = include_str!("../../../kernels/gb10/common/tans_bf16_gemv.cu");
/// Path of a PTX file to test instead of the built-in `tans_bf16_gemv` module,
/// used to confirm that deliberately broken kernels fail.
const REPLACEMENT_PTX_ENV: &str = "TANS_BIT_IDENTITY_PTX";
const CANARY: [u8; 64] = [0xA5; 64];
/// Batch sizes: every `M % 4`, with none, one and two full groups of four before it.
const ROWS: std::ops::RangeInclusive<usize> = 1..=9;

/// `[N, K]`: whole tiles, `N % 4 != 0`, `K` tails, and several K tiles.
/// `(7, 4000)` has a K tail in a tile that is long enough to bypass staging.
const SHAPES: [(usize, usize); 7] = [
    (8, 2048),
    (5, 32),
    (7, 2080),
    (7, 4000),
    (13, 4576),
    (6, 14_336),
    (66, 1056),
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Roughly normal, unit variance (sum of 12 uniforms).
    fn normal(&mut self) -> f32 {
        (0..12)
            .map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32)
            .sum::<f32>()
            - 6.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Weights {
    /// Trained-weight-like: short tiles, staged in shared memory.
    Normal,
    /// 64 equally likely exponents: long tiles, read from global memory.
    Wide,
    /// Row tiles alternate between the two within one launch.
    Mixed,
    /// One exponent only, so every symbol costs zero bits.
    OneExponent,
    /// Tile lengths sweep slowly across the staging limit.
    AtStageLimit,
}

/// Fill the second half with the first, moved by one lane (8 elements) so that
/// equal products meet in the final sum and not already inside one lane.
fn repeat_shifted(row: &mut [u16], sign: u16) {
    let half = row.len() / 2;
    let (head, tail) = row.split_at_mut(half);
    for (i, t) in tail.iter_mut().enumerate() {
        *t = head[(i + 8) % half] ^ sign;
    }
}

struct Case {
    n: usize,
    k: usize,
    kind: Weights,
    cancel: bool,
    seed: u64,
}

impl std::fmt::Display for Case {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cancel = if self.cancel { " cancelling" } else { "" };
        write!(f, "[{},{}] {:?}{cancel}", self.n, self.k, self.kind)
    }
}

impl Case {
    /// Gate, up and down weights.
    fn weights(&self) -> [Vec<u16>; 3] {
        let mut rng = Rng(self.seed);
        std::array::from_fn(|_| {
            let mut w = weights(&mut rng, self.kind, self.n, self.k);
            if self.cancel {
                for row in w.chunks_exact_mut(self.k) {
                    repeat_shifted(row, 0x8000);
                }
            }
            w
        })
    }

    fn activations(&self, rng: &mut Rng, m: usize) -> Vec<u16> {
        let mut x = activations(rng, m * self.k);
        if self.cancel {
            for row in x.chunks_exact_mut(self.k) {
                repeat_shifted(row, 0);
            }
        }
        x
    }
}

fn cases() -> Vec<Case> {
    let mut specs = Vec::new();
    for (n, k) in SHAPES {
        for kind in [Weights::Normal, Weights::Wide, Weights::Mixed] {
            specs.push((n, k, kind, false));
            if k > LANES {
                specs.push((n, k, kind, true)); // K = 32 would cancel to exactly zero
            }
        }
    }
    specs.push((7, 4000, Weights::OneExponent, false));
    specs.push((1024, 2048, Weights::AtStageLimit, true));
    specs
        .into_iter()
        .zip(1u64..)
        .map(|((n, k, kind, cancel), i)| Case {
            n,
            k,
            kind,
            cancel,
            seed: i.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        })
        .collect()
}

/// `GEMV_STAGE_WORDS`, read from the kernel so that it cannot go stale here.
fn stage_words() -> u64 {
    let (_, rest) = KERNEL_SRC
        .split_once("constexpr uint32_t GEMV_STAGE_WORDS = ")
        .expect("GEMV_STAGE_WORDS in tans_bf16_gemv.cu");
    rest.split_once("u;").unwrap().0.parse().unwrap()
}

/// 32-bit words `stage_tile_to_smem_align` copies for a tile. `exp_blob` itself
/// is 16-byte aligned, so the offsets carry the alignment.
fn tile_words(start: u64, end: u64) -> u64 {
    ((end & !3) + 8 - (start & !3)) / 4
}

fn to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

fn to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|b| b.to_le_bytes()).collect()
}

fn activations(rng: &mut Rng, len: usize) -> Vec<u16> {
    (0..len)
        .map(|i| {
            if i % 61 == 7 {
                0
            } else {
                to_bf16(rng.normal() * 1.7)
            }
        })
        .collect()
}

fn weights(rng: &mut Rng, kind: Weights, n: usize, k: usize) -> Vec<u16> {
    (0..n * k)
        .map(|i| {
            let wide = match kind {
                Weights::Normal => false,
                Weights::Wide => true,
                Weights::Mixed => (i / k / 4) % 2 == 1,
                Weights::OneExponent => false,
                // From 20% to 50% wide weights over the row tiles.
                Weights::AtStageLimit => {
                    let share = 0.2 + 0.3 * (i / k / 4) as f64 / (n as f64 / 4.0);
                    ((rng.next() >> 40) as f64) < share * f64::from(1u32 << 24)
                }
            };
            let one = kind == Weights::OneExponent;
            if i % 97 == 11 && !one {
                0
            } else if wide || one {
                let r = rng.next() >> 20;
                let exp = if one { 120 } else { 96 + (r & 63) as u16 };
                (((r >> 6) as u16 & 0x80) << 8) | (exp << 7) | ((r >> 16) as u16 & 0x7F)
            } else {
                to_bf16(rng.normal() * 0.02)
            }
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Order {
    Kernel,
    /// Wrong on purpose: shuffle distances 1, 2, 4, 8, 16.
    ReversedShuffle,
    /// Wrong on purpose: one sum per K tile, added up at the end.
    SumPerTile,
}

/// `W * x` in the kernel's order: 8 consecutive elements per lane and 256-wide
/// step, then one element per lane, then the xor-shuffle sum as seen by lane 0.
fn host_gemv(w: &[u16], x: &[u16], k: usize, order: Order) -> Vec<f32> {
    let shuffle = |v: [f32; LANES]| {
        let mut distances = [16, 8, 4, 2, 1];
        if order == Order::ReversedShuffle {
            distances.reverse();
        }
        distances.iter().fold(v, |v, off| {
            std::array::from_fn(|lane| v[lane] + v[lane ^ off])
        })[0]
    };
    w.chunks_exact(k)
        .map(|row| {
            let mut acc = [0.0_f32; LANES];
            let mut tiles = 0.0_f32;
            for (row, x) in row.chunks(TILE_K).zip(x.chunks(TILE_K)) {
                let full = row.len() / 256 * 256;
                for (off, (&w, &x)) in row.iter().zip(x).enumerate() {
                    let lane = if off < full {
                        off % 256 / 8
                    } else {
                        (off - full) % LANES
                    };
                    acc[lane] = to_f32(x).mul_add(to_f32(w), acc[lane]);
                }
                if order == Order::SumPerTile {
                    tiles += shuffle(std::mem::replace(&mut acc, [0.0; LANES]));
                }
            }
            if order == Order::SumPerTile {
                tiles
            } else {
                shuffle(acc)
            }
        })
        .collect()
}

struct Harness {
    gpu: AtlasCudaBackend,
    stream: u64,
    base: KernelHandle,
    fp32out: KernelHandle,
    mtile4: KernelHandle,
    dual: KernelHandle,
    fused: KernelHandle,
    dequant: KernelHandle,
    silu_mul: KernelHandle,
    dense: KernelHandle,
}

impl Harness {
    fn new() -> Self {
        let ptx = atlas_kernels::ptx_for_model("qwen3.8-27b").expect("qwen3.8-27b PTX target");
        let mut modules = ptx.modules.clone();
        if let Some(path) = std::env::var_os(REPLACEMENT_PTX_ENV) {
            println!("TESTING REPLACEMENT PTX {}", path.display());
            let ptx: &'static str = std::fs::read_to_string(path).unwrap().leak();
            let module = modules.iter_mut().find(|m| m.0 == "tans_bf16_gemv");
            module.expect("tans_bf16_gemv module").1 = ptx;
        }
        let gpu = AtlasCudaBackend::new(0, &modules).unwrap();
        let k = |module: &str, name: &str| gpu.kernel(module, name).unwrap();
        Self {
            stream: gpu.default_stream(),
            base: k("tans_bf16_gemv", "tans_bf16_gemv_bf16"),
            fp32out: k("tans_bf16_gemv", "tans_bf16_gemv_fp32out"),
            mtile4: k("tans_bf16_gemv", "tans_bf16_gemv_bf16_mtile4"),
            dual: k("tans_bf16_gemv", "tans_bf16_gemv_dual_bf16"),
            fused: k("tans_bf16_gemv", "tans_bf16_gemv_silu_input_bf16"),
            dequant: k("tans_bf16_gemv", "tans_bf16_dequant_bf16"),
            silu_mul: k("moe_silu_mul", "moe_silu_mul"),
            dense: k("gemv", "dense_gemv_bf16"),
            gpu,
        }
    }

    fn upload(&self, v: &[u16]) -> DevicePtr {
        let ptr = self.gpu.alloc(v.len() * 2).unwrap();
        self.gpu.copy_h2d(&bytes(v), ptr).unwrap();
        ptr
    }

    /// Run `launch` into a fresh buffer of `len` bytes with a canary on both
    /// sides, and return the bytes.
    fn run_bytes(&self, len: usize, launch: impl FnOnce(DevicePtr)) -> Vec<u8> {
        let pad = CANARY.len();
        let buffer = self.gpu.alloc(len + 2 * pad).unwrap();
        let mut host = vec![CANARY[0]; len + 2 * pad];
        self.gpu.copy_h2d(&host, buffer).unwrap();
        launch(buffer.offset(pad));
        self.gpu.synchronize(self.stream).unwrap();
        self.gpu.copy_d2h(buffer, &mut host).unwrap();
        self.gpu.free(buffer).unwrap();
        assert_eq!(host[..pad], CANARY, "write before the output");
        assert_eq!(host[pad + len..], CANARY, "write past the output");
        host[pad..pad + len].to_vec()
    }

    fn run(&self, len: usize, launch: impl FnOnce(DevicePtr)) -> Vec<u16> {
        self.run_bytes(len * 2, launch)
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect()
    }

    fn dequant(&self, w: &TansBf16GpuWeight) -> Vec<u16> {
        self.run(w.n * w.k, |out| {
            w.dequant_bf16(&self.gpu, self.dequant, out, self.stream)
                .unwrap();
        })
    }

    fn fp32(&self, w: &TansBf16GpuWeight, x: DevicePtr, m: usize) -> Vec<f32> {
        self.run_bytes(m * w.n * 4, |out| {
            w.gemv_fp32out_batched(&self.gpu, self.fp32out, x, out, m, self.stream)
                .unwrap();
        })
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
    }

    fn base(&self, w: &TansBf16GpuWeight, x: DevicePtr, m: usize) -> Vec<u16> {
        self.run(m * w.n, |out| {
            w.gemv_bf16_batched(&self.gpu, self.base, x, out, m, self.stream)
                .unwrap();
        })
    }
}

fn assert_same(what: &str, got: &[u16], want: &[u16]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let bad = got.iter().zip(want).filter(|(g, w)| g != w).count();
    if let Some(i) = got.iter().zip(want).position(|(g, w)| g != w) {
        panic!(
            "{what}: {bad} of {} values differ, first at {i}: got {:#06x} ({}), want {:#06x} ({})",
            got.len(),
            got[i],
            to_f32(got[i]),
            want[i],
            to_f32(want[i])
        );
    }
}

/// Distance in representable BF16 values.
fn ulps(a: u16, b: u16) -> u32 {
    let ordered = |v: u16| {
        let magnitude = i32::from(v & 0x7FFF);
        if v & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    ordered(a).abs_diff(ordered(b))
}

/// The host reference must react to a one-bit weight change, or check 2 is empty.
#[test]
fn the_host_reference_notices_a_single_changed_weight_bit() {
    let (n, k) = (5, 2336);
    let w = weights(&mut Rng(0x51D5), Weights::Normal, n, k);
    let x = vec![to_bf16(1.0); k];
    let want = host_gemv(&w, &x, k, Order::Kernel);
    for i in [0, 255, 2047, 2048, 2304, k - 1] {
        let mut changed = w.clone();
        changed[2 * k + i] ^= 0x0400; // an exponent bit
        let got = host_gemv(&changed, &x, k, Order::Kernel);
        assert_ne!(got[2], want[2], "element {i} does not reach the sum");
        assert_eq!((got[1], got[3]), (want[1], want[3]));
    }
}

/// Cancelling inputs must expose a wrong order in the BF16 result itself.
#[test]
fn cancelling_inputs_expose_a_wrong_accumulation_order() {
    for case in cases().iter().filter(|c| c.cancel) {
        let [w, _, _] = case.weights();
        let x = case.activations(&mut Rng(7), *ROWS.end());
        let bf16 = |order| -> Vec<u16> {
            x.chunks_exact(case.k)
                .flat_map(|row| host_gemv(&w, row, case.k, order))
                .map(to_bf16)
                .collect()
        };
        let want = bf16(Order::Kernel);
        for (order, visible) in [
            (Order::ReversedShuffle, true),
            (Order::SumPerTile, case.k > TILE_K),
        ] {
            let wrong = bf16(order)
                .iter()
                .zip(&want)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(wrong > 0, visible, "{case}: {wrong} outputs differ");
        }
    }
}

/// Every combination of decode path, K tail and row-tile height must occur, and
/// tiles must sit exactly on both sides of the staging limit.
#[test]
fn the_cases_reach_every_decode_path() {
    let limit = stage_words();
    let mut seen = std::collections::BTreeSet::new();
    let mut words_seen = std::collections::BTreeSet::new();
    for case in cases() {
        let k_tiles = case.k.div_ceil(TILE_K);
        for w in case.weights() {
            let matrix = TansBf16Matrix::compress_bf16_bits(&w, case.n, case.k).unwrap();
            for (i, t) in matrix.tile_offsets.windows(2).enumerate() {
                let words = tile_words(t[0], t[1]);
                let k_len = (case.k - i % k_tiles * TILE_K).min(TILE_K);
                let height = (case.n - i / k_tiles * 4).min(4);
                seen.insert((words <= limit, !k_len.is_multiple_of(256), height));
                words_seen.insert(words);
            }
        }
    }
    for staged in [true, false] {
        for tail in [true, false] {
            for height in [1, 2, 3, 4] {
                // One- and two-row tiles are too short to bypass staging unless
                // they are full width and wide; three and four always must.
                let required = staged || height >= 3;
                assert!(
                    !required || seen.contains(&(staged, tail, height)),
                    "not covered: staged={staged} tail={tail} height={height}"
                );
            }
        }
    }
    for words in [limit, limit + 1] {
        assert!(words_seen.contains(&words), "no tile of {words} words");
    }
}

#[test]
#[ignore = "needs an idle GB10 and the qwen3.8-27b kernel target"]
fn every_bf16_pattern_survives_the_gpu_round_trip() {
    let h = Harness::new();
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let w = TansBf16GpuWeight::from_bf16_host(&h.gpu, &all, 256, 256).unwrap();
    assert_same("dequant of all 65,536 patterns", &h.dequant(&w), &all);
    w.free(&h.gpu).unwrap();
}

#[test]
#[ignore = "needs an idle GB10 and the qwen3.8-27b kernel target"]
fn tans_bf16_decode_kernels_are_bit_identical_on_gpu() {
    let h = Harness::new();
    let mut raw = RawReport::default();
    for case in cases() {
        check_case(&h, &case, &mut raw);
    }
    println!(
        "REPORT ONLY, dense_gemv_bf16 on raw weights: {} of {} outputs differ, at most {} BF16 steps",
        raw.differ, raw.total, raw.max_steps
    );
}

#[derive(Default)]
struct RawReport {
    differ: usize,
    total: usize,
    max_steps: u32,
}

fn check_case(h: &Harness, case: &Case, raw: &mut RawReport) {
    let gpu = &h.gpu;
    let src = case.weights();
    let [gate_proj, up_proj, down_proj] = std::array::from_fn(|i| {
        TansBf16GpuWeight::from_bf16_host(gpu, &src[i], case.n, case.k).unwrap()
    });
    let ffn = DenseFfnWeightsTansBf16 {
        gate_proj,
        up_proj,
        down_proj,
    };
    for (w, want) in [&ffn.gate_proj, &ffn.up_proj, &ffn.down_proj]
        .iter()
        .zip(&src)
    {
        assert_same(&format!("dequant {case}"), &h.dequant(w), want);
    }
    let mut rng = Rng(case.seed ^ 0xAC71);
    for m in ROWS {
        let x_host = case.activations(&mut rng, m);
        let x = h.upload(&x_host);
        let u = h.upload(&case.activations(&mut rng, m));
        check_gemv(h, case, &ffn, &src, (&x_host, x), m);
        check_ffn(h, case, &ffn, x, u, m);
        if !case.cancel {
            report_raw(h, case, &src[0], x, &h.base(&ffn.gate_proj, x, m), raw);
        }
        gpu.free(x).unwrap();
        gpu.free(u).unwrap();
    }
    ffn.free(gpu).unwrap();
}

/// Checks 2 and 3 for one weight at a time.
fn check_gemv(
    h: &Harness,
    case: &Case,
    ffn: &DenseFfnWeightsTansBf16,
    src: &[Vec<u16>; 3],
    (x_host, x): (&[u16], DevicePtr),
    m: usize,
) {
    let (n, k) = (case.n, case.k);
    for (w, src) in [&ffn.gate_proj, &ffn.up_proj, &ffn.down_proj]
        .into_iter()
        .zip(src)
    {
        let host: Vec<f32> = x_host
            .chunks_exact(k)
            .flat_map(|row| host_gemv(src, row, k, Order::Kernel))
            .collect();
        let fp32 = h.fp32(w, x, m);
        let bad = fp32
            .iter()
            .zip(&host)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        if let Some(i) = bad {
            panic!(
                "fp32out vs host {case} rows={m}: first at {i}: {} vs {}",
                fp32[i], host[i]
            );
        }
        let host: Vec<u16> = host.into_iter().map(to_bf16).collect();
        let base = h.base(w, x, m);
        assert_same(&format!("base vs host {case} rows={m}"), &base, &host);
        let mtile = h.run(m * n, |out| {
            w.gemv_bf16_mtile4(&h.gpu, h.mtile4, x, out, m, h.stream)
                .unwrap();
        });
        assert_same(&format!("mtile4 vs base {case} rows={m}"), &mtile, &base);
        let singly: Vec<u16> = (0..m)
            .flat_map(|r| h.base(w, x.offset(r * k * 2), 1))
            .collect();
        assert_same(&format!("one row vs batch {case} rows={m}"), &singly, &base);
    }
}

/// Dual gate+up against the base kernel, and check 4.
fn check_ffn(
    h: &Harness,
    case: &Case,
    ffn: &DenseFfnWeightsTansBf16,
    x: DevicePtr,
    u: DevicePtr,
    m: usize,
) {
    let (gpu, s, len) = (&h.gpu, h.stream, m * case.n);
    let mut up_out = Vec::new();
    let gate_out = h.run(len, |gate| {
        up_out = h.run(len, |up| {
            ffn.gemv_dual_gate_up_bf16(gpu, h.dual, x, gate, up, m, s)
                .unwrap();
        });
    });
    let gate_base = h.base(&ffn.gate_proj, x, m);
    let up_base = h.base(&ffn.up_proj, x, m);
    assert_same(
        &format!("dual gate vs base {case} rows={m}"),
        &gate_out,
        &gate_base,
    );
    assert_same(
        &format!("dual up vs base {case} rows={m}"),
        &up_out,
        &up_base,
    );

    let elems = m * case.k;
    let act = h.run(elems, |out| {
        ops::silu_mul(gpu, h.silu_mul, x, u, out, u32::try_from(elems).unwrap(), s).unwrap();
    });
    let act = h.upload(&act);
    let split = h.base(&ffn.down_proj, act, m);
    let fused = h.run(len, |out| {
        ffn.down_proj
            .gemv_silu_input_bf16(gpu, h.fused, x, u, out, m, s)
            .unwrap();
    });
    assert_same(
        &format!("fused SiLU vs split {case} rows={m}"),
        &fused,
        &split,
    );
    gpu.free(act).unwrap();
}

/// Count how often the uncompressed kernel's result differs. Never fails.
fn report_raw(
    h: &Harness,
    case: &Case,
    src: &[u16],
    x: DevicePtr,
    base: &[u16],
    raw: &mut RawReport,
) {
    let (n, k) = (
        u32::try_from(case.n).unwrap(),
        u32::try_from(case.k).unwrap(),
    );
    let weight = DenseWeight {
        weight: h.upload(src),
    };
    for (r, base) in base.chunks_exact(case.n).enumerate() {
        let row = x.offset(r * case.k * 2);
        let dense = h.run(case.n, |out| {
            ops::dense_gemv(&h.gpu, h.dense, row, &weight, out, n, k, h.stream).unwrap();
        });
        for (&a, &b) in dense.iter().zip(base) {
            raw.total += 1;
            raw.differ += usize::from(a != b);
            raw.max_steps = raw.max_steps.max(ulps(a, b));
        }
    }
    h.gpu.free(weight.weight).unwrap();
}
