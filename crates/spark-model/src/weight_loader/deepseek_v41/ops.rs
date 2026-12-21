// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 forward primitives: typed launches of `cb3/dsv41_fwd.cu`, the FP8 dense
//! linear, and the two RoPE tables.
//!
//! Numerics follow the external Python reference with `DSV41_DENSE_FP4=off` — the CHECKPOINT's
//! numerics. An FP8 block-32 weight is dequantized to bf16 into a transient scratch and fed
//! to a bf16 cuBLASLt GEMM with fp32 accumulate: `F.linear(x.bf16(), w.dequant())`. (Re-quantizing
//! attention projections to FP4 at load is a lossy speed choice not reproduced here.)

use crate::layers::deepseek_v41_attn::fp8_gemm::{Fp8Gemm, fused_wins};
use anyhow::{Context, Result, ensure};
use spark_runtime::cublaslt::{
    GemmDtype, gemm_act_weight_t_typed_ex, gemm_act_weight_t_typed_pinned,
};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};
use spark_runtime::weights::{WeightDtype, WeightStore};

/// Opt-in wall-clock profiler (`ATLAS_DSV41_PROF=1`): each [`prof`] scope SYNCHRONIZES the
/// stream before and after, so the numbers are exclusive GPU+host wall time per scope and the
/// run is slower overall. Never read a profiled run's total as a throughput number.
pub mod profile {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};

    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("ATLAS_DSV41_PROF").as_deref() == Ok("1"))
    }

    pub(super) fn table() -> &'static Mutex<BTreeMap<String, (f64, u64)>> {
        static T: OnceLock<Mutex<BTreeMap<String, (f64, u64)>>> = OnceLock::new();
        T.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    /// Drain and format the accumulated table (seconds, calls), largest first.
    pub fn report() -> String {
        let mut t = table().lock().expect("prof poisoned");
        let mut rows: Vec<(String, (f64, u64))> = std::mem::take(&mut *t).into_iter().collect();
        rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        let top = |k: &str| !k.trim_start_matches("replay:").contains('/');
        let total: f64 = rows.iter().filter(|r| top(&r.0)).map(|r| r.1.0).sum();
        let mut out = format!(
            "{:<34} {:>9} {:>7} {:>6}\n",
            "scope (a/b = nested in a)", "ms", "calls", "%top"
        );
        for (k, (sec, n)) in rows {
            let pct = if !top(&k) {
                String::new()
            } else {
                format!("{:.1}", 100.0 * sec / total.max(1e-12))
            };
            out += &format!("{k:<34} {:>9.1} {n:>7} {pct:>6}\n", sec * 1e3);
        }
        out += &format!("{:<34} {:>9.1}\n", "TOTAL (top-level scopes)", total * 1e3);
        out
    }
}

/// Whether the pass now running is a DECODE-like pass (generated tokens: decode, and later the
/// speculative verify). The three decode-size paths (M = 1 / small-M fp8 GEMV, split hc_mixes,
/// the CB3 decode MoE) key on THIS, never on the row count: a 1-row or <= 8-row PREFILL chunk
/// (e.g. the tail of a 1025-token prompt) must run exactly the prefill kernels, or prefill stops
/// being chunk-invariant. Set by `V41Forward::pass` and cleared by the replay pass; callers that
/// drive the ops directly (microtests) set it themselves.
static DECODE_PASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_decode_pass(on: bool) {
    DECODE_PASS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn decode_pass() -> bool {
    DECODE_PASS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set for the SWA replay pass (layers 21-39 over the last <= 128 prompt rows). Replay rows are
/// only ever computed by replay passes, so a replay-only kernel choice keeps chunk invariance by
/// construction (like decode_pass).
static REPLAY_PASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_replay_pass(on: bool) {
    REPLAY_PASS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn replay_pass() -> bool {
    REPLAY_PASS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `ATLAS_DSV41_REPLAY_FUSED=1`: replay passes run their FP8 linears through the fused FP8 GEMM
/// (no bf16 dequant copy): at <= 128 rows the per-pass dequant of every dense weight dominates.
pub const REPLAY_FUSED_ENV: &str = "ATLAS_DSV41_REPLAY_FUSED";

fn replay_fused_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var(REPLAY_FUSED_ENV).as_deref() == Ok("1"))
}

fn fp8_fused_all() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var(FP8_FUSED_ENV).as_deref() == Ok("1"))
}

/// CUDA-graph decode: the device i32 holding the current pass's start (the position of its row
/// 0), or 0 = none. When set on a decode-kind pass, the attention computes its positions and the
/// window-ring slot on the DEVICE from it (`dsv41_decode_positions` / `dsv41_ring_write`) instead
/// of uploading host values, so a captured step replays correctly at any position.
static GRAPH_START: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn set_graph_start(ptr: Option<DevicePtr>) {
    GRAPH_START.store(ptr.map_or(0, |p| p.0), std::sync::atomic::Ordering::Relaxed);
}

/// The device start, if a graph-mode decode pass is running.
pub fn graph_start() -> Option<DevicePtr> {
    let v = GRAPH_START.load(std::sync::atomic::Ordering::Relaxed);
    (v != 0 && decode_pass()).then_some(DevicePtr(v))
}

/// The M every FP8 dense GEMM with M > MM_TILE is ISSUED at (rows past the real M are slack).
/// 0 = issue at the real M. Set once by the forward from its max chunk: a GEMM whose M changes
/// with chunking lets cuBLASLt pick a different algorithm per M, and the untiled FP8 path was
/// measured NOT chunk-invariant ([500,544] vs [512,512,20]: 72,443 of 21.4M h values differ at L00).
/// Issuing at one fixed M keeps one algorithm for every chunk.
static FP8_FIXED_M: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn set_fp8_fixed_m(m: usize) {
    FP8_FIXED_M.store(m, std::sync::atomic::Ordering::Relaxed);
}

pub fn fp8_fixed_m() -> usize {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("ATLAS_DSV41_FP8_FIXED_M").as_deref() == Ok("0")) {
        return 0;
    }
    FP8_FIXED_M.load(std::sync::atomic::Ordering::Relaxed)
}

/// How an FP8 dense GEMM with M > 16 is issued (`ATLAS_DSV41_FP8_POLICY`, default `pinned`).
///
/// Measured across multi-chunk prompt splits ([512,512,20] vs [500,544], 241 tapped tensors
/// incl. logits): pinned and fixedm are BYTE-IDENTICAL across chunkings; untiled is not.
/// pinned does no padding, so it is the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8Policy {
    /// One GEMM at the true M, cuBLASLt's per-M algorithm (NOT chunk-invariant, measured).
    Untiled,
    /// 16-row tiles (chunk-invariant, re-reads the weight per tile).
    RowTile,
    /// One GEMM padded to the forward's fixed M (one algorithm; slack rows).
    FixedM,
    /// One GEMM at the true M with ONE algorithm per shape, chosen at the fixed M.
    Pinned,
}

pub fn fp8_policy() -> Fp8Policy {
    static P: std::sync::OnceLock<Fp8Policy> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        if std::env::var("ATLAS_DSV41_FP8_ROWTILE").as_deref() == Ok("1") {
            return Fp8Policy::RowTile;
        }
        match std::env::var("ATLAS_DSV41_FP8_POLICY").as_deref() {
            Ok("untiled") => Fp8Policy::Untiled,
            Ok("rowtile") => Fp8Policy::RowTile,
            Ok("fixedm") => Fp8Policy::FixedM,
            _ => Fp8Policy::Pinned,
        }
    })
}

/// `ATLAS_DSV41_FP8_ROWTILE=1`: run FP8 dense GEMMs as 16-row tiles at every M (the
/// chunk-invariance control arm for the untiled M > 16 path).
pub fn fp8_force_rowtile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_FP8_ROWTILE").as_deref() == Ok("1"))
}

/// Time `f` under `name` when profiling is on (see [`profile`]); a plain call otherwise.
pub fn prof<R>(ops: &Ops, name: &str, f: impl FnOnce() -> Result<R>) -> Result<R> {
    // Synchronizing inside CUDA graph capture raises CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    // skip per-scope timing whenever graph mode is active.
    if !profile::enabled() || graph_start().is_some() {
        return f();
    }
    ops.gpu.synchronize(ops.stream)?;
    let t0 = std::time::Instant::now();
    let r = f()?;
    ops.gpu.synchronize(ops.stream)?;
    let dt = t0.elapsed().as_secs_f64();
    let mut t = profile::table().lock().expect("prof poisoned");
    // Replay-pass scopes are recorded separately ("replay:<scope>"), so the table shows the
    // 128-row SWA replay's share next to the encoder chunks'.
    let key = if replay_pass() {
        format!("replay:{name}")
    } else {
        name.to_string()
    };
    let e = t.entry(key).or_insert((0.0, 0));
    e.0 += dt;
    e.1 += 1;
    Ok(r)
}

/// Kernel module compiled from `kernels/gb10/deepseek-v4.1/cb3/dsv41_fwd.cu`.
pub const FWD_MODULE: &str = "dsv41_fwd";
const BLOCK: u32 = 256;
/// Row tile of every activation GEMM (matching the external Python reference's `MM_TILE`):
/// issuing each GEMM on fixed 16-row tiles keeps a row's result independent of how many rows
/// share the call. Without it chunking changes the model (re-chunking moved L20's replay-tail
/// top-k on 19/128 rows).
pub const MM_TILE: usize = 16;
/// Maximum combined token rows `C * (k + 1)` in a single batched multi-sequence DSpark verify pass
/// (`5 * MM_TILE = 80`, scaling `C = 1..=16`: `C = 4, k = 5 -> 24`, `C = 8, k = 5 -> 48`,
/// `C = 16, k = 4 -> 80`, matching `MTP_MAX_T = 80` for `C = 16, B = 5` batched drafting).
pub const BATCH_VERIFY_MAX_T: usize = 5 * MM_TILE;
/// Default reduction policy for DeepSeek-V4.1 attention and dense GEMMs: forbids split-K
/// (see `gemm_act_weight_t_typed_ex`) so K accumulation order stays chunk-invariant and does
/// not perturb indexer top-k. The prefill mHC mix projection (`hc_gemm`, `K=20480, N=24`)
/// intentionally opts into split-K (`false`) for SM occupancy.
const NO_SPLIT_K: bool = true;

/// Rows a buffer must hold for `t` logical rows to go through the tiled GEMMs: every tile is
/// issued at exactly MM_TILE rows, so the last tile reads and writes up to MM_TILE-1 slack rows.
pub fn tiled_rows(t: usize) -> usize {
    t.div_ceil(MM_TILE) * MM_TILE
}

/// Every kernel handle of `dsv41_fwd`, resolved once.
#[derive(Clone, Copy, Debug)]
pub struct Dsv41Kernels {
    pub dequant: KernelHandle,
    pub bf16_to_f32: KernelHandle,
    pub f32_to_bf16: KernelHandle,
    pub add_bf16: KernelHandle,
    pub embed: KernelHandle,
    pub hc_expand: KernelHandle,
    pub rmsnorm: KernelHandle,
    pub hc_mixes: KernelHandle,
    pub hc_pre: KernelHandle,
    pub hc_post: KernelHandle,
    pub swiglu: KernelHandle,
    pub rope_tail: KernelHandle,
    pub engram_rows_bf16: KernelHandle,
    pub engram_gate: KernelHandle,
    pub mul_bf16_to_f32: KernelHandle,
    /// `dsv41_hc_mean_bf16`: the DSpark seed (mean over the hc streams).
    pub hc_mean_bf16: KernelHandle,
    /// `dsv41_hc_mixes_v2`: `hc_mixes` with its 25 reductions in ONE tree (same pairings), for
    /// prefill passes; bit-identical. [`HC_MIX_V2_ENV`]`=1` only, until the end-to-end byte test.
    pub hc_mixes_v2: Option<KernelHandle>,
    /// `dsv41_hc_fused_v2` + `dsv41_hc_add_post`: the fused mHC stream passes for prefill,
    /// bit-identical to the separate kernels (verified by byte-equivalence and split tests).
    /// ON by default; [`HC_FUSED_ENV`]`=0` restores the separate kernels.
    pub hc_fused: Option<(KernelHandle, KernelHandle)>,
    /// Tensor-Core mHC prefill pair (`dsv41_hc_post_ssq`, `dsv41_hc_epilogue_pre_norm`) using one
    /// batched cuBLASLt GEMM for `h @ fn^T` instead of 8,192 redundant reads of `fn`.
    pub hc_gemm: Option<(KernelHandle, KernelHandle)>,
    /// `dsv41_hc_add_post_ssq`: fused FFN-end `add_bf16 + hc_post + next-layer rsqrt(mean(h^2)+eps)`,
    /// letting the next non-engram layer's `hc_gemm` skip `dsv41_hc_post_ssq(ya=null)`.
    pub hc_add_post_ssq: Option<KernelHandle>,
    /// `dsv41_decode::dsv41_fp8_gemv_m1`, used at M = 1 when [`DENSE_GEMV_ENV`] is on.
    pub fp8_gemv_m1: Option<KernelHandle>,
    /// `dsv41_fp8_gemv_m8`: the same GEMV for 2..=8 rows, each row bit-identical to the M = 1
    /// kernel (decode-kind passes only; see [`DENSE_GEMV_SMALL_M_ENV`]).
    pub fp8_gemv_m8: Option<KernelHandle>,
    /// The bit-identical split `hc_mixes` for decode-kind passes with `T <= MM_TILE`
    /// ([`HC_SPLIT_ENV`]): `(dot, finish)`.
    pub hc_split: Option<(KernelHandle, KernelHandle)>,
    /// CUDA-graph decode: positions / window positions / ring slot from one device `start`.
    pub decode_positions: KernelHandle,
    pub ring_write: KernelHandle,
    /// Fused FP8-weight GEMM (no bf16 dequant copy), loaded when either [`FP8_FUSED_ENV`]`=1`
    /// or [`REPLAY_FUSED_ENV`]`=1`. Dispatched on non-decode passes (at any `M`, with no
    /// `M > MM_TILE` guard) when [`FP8_FUSED_ENV`]`=1` on [`fused_wins`] shapes, or when
    /// [`REPLAY_FUSED_ENV`]`=1` on replay passes for any aligned (`N % 128 == 0`, `K % 32 == 0`)
    /// shape (provided `fp8_policy() == Fp8Policy::Pinned` and `!fp8_force_rowtile()`).
    pub fp8_fused: Option<Fp8Gemm>,
    /// Optional NVFP4 dense spine kernels (`fq15_ternary_moe::{dsv41_quant_fp8_to_nvfp4_sm121,
    /// dsv41_nvfp4_gemv_m1_sm121, dsv41_nvfp4_gemv_rows_sm121, dsv41_nvfp4_tc_m{8,16}_sm121,
    /// dsv41_nvfp4_shared_swiglu_{m1,tc_m8,tc_m16}_sm121, dsv41_dequant_nvfp4_to_bf16_sm121}`),
    /// loaded when [`NVFP4_SPINE_ENV`] is enabled.
    pub nvfp4_quant: Option<KernelHandle>,
    pub nvfp4_gemv_m1: Option<KernelHandle>,
    pub nvfp4_gemv_rows: Option<KernelHandle>,
    pub nvfp4_tc_m8: Option<KernelHandle>,
    pub nvfp4_tc_m16: Option<KernelHandle>,
    pub nvfp4_tc_m32: Option<KernelHandle>,
    pub nvfp4_tc_n32_m16: Option<KernelHandle>,
    pub nvfp4_tc_n32_m32: Option<KernelHandle>,
    pub nvfp4_tc_n32_m64: Option<KernelHandle>,
    pub nvfp4_shared_swiglu_m1: Option<KernelHandle>,
    pub nvfp4_shared_swiglu_tc_m8: Option<KernelHandle>,
    pub nvfp4_shared_swiglu_tc_m16: Option<KernelHandle>,
    pub nvfp4_shared_swiglu_tc_m32: Option<KernelHandle>,
    pub nvfp4_shared_swiglu_tc_n32_m16: Option<KernelHandle>,
    pub nvfp4_shared_swiglu_tc_n32_m32: Option<KernelHandle>,
    pub nvfp4_shared_swiglu_tc_n32_m64: Option<KernelHandle>,
    pub nvfp4_dequant: Option<KernelHandle>,
    /// Optional per-row FP8 LM-head / embed kernels (`ATLAS_DSV41_FP8_HEAD=1` / `ATLAS_DSV41_FP8_EMBED=1`).
    pub fp8_head_quant: Option<KernelHandle>,
    pub fp8_head_gemv_rows: Option<KernelHandle>,
    pub fp8_head_tc_m16: Option<KernelHandle>,
    pub fp8_head_tc_m32: Option<KernelHandle>,
    pub fp8_head_tc_n32_m16: Option<KernelHandle>,
    pub fp8_head_tc_n32_m32: Option<KernelHandle>,
    pub fp8_head_tc_n32_m64: Option<KernelHandle>,
    pub fp8_embed_gather: Option<KernelHandle>,
    /// `dsv41_bf16_to_mxfp8_128x4_strided`: on-the-fly BF16 -> OCP MXFP8 quantizer for SM120+
    /// `cublaslt::mxfp8_gemm_block_scaled` dense prefill GEMMs (`ATLAS_DSV41_PREFILL_MXFP8`).
    pub bf16_to_mxfp8_128x4: Option<KernelHandle>,
    /// `fq15_ternary_moe::dsv41_nvfp4_to_mxfp8_128x4_sm121`: direct NVFP4 -> OCP MXFP8
    /// converter skipping the intermediate BF16 dequant round-trip on NVFP4 spine weights.
    pub nvfp4_to_mxfp8_128x4: Option<KernelHandle>,
    /// Transient MXFP8 scratch `(ptr, bytes)` borrowed from `PassScratch` (owned & freed by `V41Forward`).
    pub mxfp8_scratch: Option<(DevicePtr, usize)>,
}

/// `ATLAS_DSV41_NVFP4_N32=0`: disable the high-reuse `N_CTA=32` SMEM-cached NVFP4 / FP8-head TC
/// kernels (default ON for `M >= 9`, `N >= 1536`) for A/B comparison against `N_CTA=8` split-K.
pub const NVFP4_N32_ENV: &str = "ATLAS_DSV41_NVFP4_N32";

fn nvfp4_n32_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var(NVFP4_N32_ENV).as_deref() != Ok("0"))
}

/// `ATLAS_DSV41_HC_MIX_V2=1`: non-decode `hc_mixes` run `dsv41_hc_mixes_v2`.
pub const HC_MIX_V2_ENV: &str = "ATLAS_DSV41_HC_MIX_V2";
/// `ATLAS_DSV41_HC_FUSED=0`: non-decode blocks run the separate mHC kernels instead of the two fused ones.
pub const HC_FUSED_ENV: &str = "ATLAS_DSV41_HC_FUSED";

/// `ATLAS_DSV41_FP8_FUSED=1`: prefill FP8 linears on the winning shapes skip the bf16 dequant.
pub const FP8_FUSED_ENV: &str = "ATLAS_DSV41_FP8_FUSED";
/// `ATLAS_DSV41_NVFP4_SPINE`: quantize dense FP8 spine projections to block-16 NVFP4
/// (`E2M1` + `u8` block scale + `f32` row scale) at load time on GPU:
/// - `1` / `all`: quantize `ffn.shared_experts`, `attn.{wq_a,wq_b,wkv,wo_a,wo_b}`, and `engram.wkv`.
/// - `attn_only` / `attn`: quantize only smooth Gaussian bulk `attn.{wq_b,wo_a,wo_b}`, keeping
///   `ffn.shared_experts`, `engram.wkv`, and `attn.{wq_a,wkv}` in native FP8.
/// - `shared_only` / `shared`: quantize only `ffn.shared_experts`, keeping all 40L attention in native FP8.
/// - unset / `0` / `off`: keep all dense spine projections in native FP8.
pub const NVFP4_SPINE_ENV: &str = "ATLAS_DSV41_NVFP4_SPINE";

/// Selective NVFP4 dense spine quantization mode (`ATLAS_DSV41_NVFP4_SPINE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4SpineMode {
    /// Keep all dense spine projections in native FP8.
    Off,
    /// Quantize only `ffn.shared_experts.{w1,w2,w3}` to NVFP4; keep all 40L attention in native FP8.
    SharedOnly,
    /// Quantize only smooth Gaussian bulk `attn.{wq_b,wo_a,wo_b}` to NVFP4; keep
    /// `ffn.shared_experts`, `engram.wkv`, and `attn.{wq_a,wkv}` in native FP8.
    AttnOnly,
    /// Quantize `ffn.shared_experts`, `attn.{wq_a,wq_b,wkv,wo_a,wo_b}`, and `engram.wkv` to NVFP4.
    All,
}

impl Nvfp4SpineMode {
    /// Parses an [`NVFP4_SPINE_ENV`] value into a [`Nvfp4SpineMode`].
    #[must_use]
    pub fn from_env_value(val: Option<&str>) -> Self {
        match val.map(str::trim) {
            Some("1" | "all" | "ALL") => Self::All,
            Some("attn_only" | "ATTN_ONLY" | "attn" | "ATTN") => Self::AttnOnly,
            Some("shared_only" | "SHARED_ONLY" | "shared" | "SHARED") => Self::SharedOnly,
            _ => Self::Off,
        }
    }
}

/// Active [`Nvfp4SpineMode`] from [`NVFP4_SPINE_ENV`].
#[must_use]
pub fn nvfp4_spine_mode() -> Nvfp4SpineMode {
    static MODE: std::sync::OnceLock<Nvfp4SpineMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        Nvfp4SpineMode::from_env_value(std::env::var(NVFP4_SPINE_ENV).ok().as_deref())
    })
}

/// Returns `true` when any NVFP4 dense spine mode ([`Nvfp4SpineMode::SharedOnly`],
/// [`Nvfp4SpineMode::AttnOnly`], or [`Nvfp4SpineMode::All`]) is active.
#[must_use]
pub fn nvfp4_spine_enabled() -> bool {
    nvfp4_spine_mode() != Nvfp4SpineMode::Off
}

/// `ATLAS_DSV41_FP8_HEAD=1`: quantize BF16 `head.weight` (`1.32 GiB`) per-row to `FP8_E4M3`
/// (`662 MiB`) on GPU at load time and reclaim BF16 `head.weight` (`-662 MiB` UMA, `~1.9x` faster).
pub const FP8_HEAD_ENV: &str = "ATLAS_DSV41_FP8_HEAD";

pub fn fp8_head_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var(FP8_HEAD_ENV).as_deref() == Ok("1"))
}

/// `ATLAS_DSV41_HC_GEMM`: use a single batched cuBLASLt BF16->FP32 GEMM for `mhc+norm`'s
/// `h[T, 4*D] @ fn[24, 4*D]^T` on large prefill chunks (`t >= 256`). Default ON (`!= "0"`).
pub fn hc_gemm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_HC_GEMM").as_deref() != Ok("0"))
}

/// `ATLAS_DSV41_PREFILL_MXFP8`: use Blackwell SM120+ `cublaslt::mxfp8_gemm_block_scaled`
/// (OCP FP8 E4M3 + block-32 UE8M0) for large (`m >= 256`) dense prefill GEMMs (`wq_a`, `wq_b`,
/// `wkv`, grouped `wo_a`, `wo_b`, `shared`, `engram.wkv`). Default ON (`!= "0"`).
pub fn prefill_mxfp8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_PREFILL_MXFP8").as_deref() != Ok("0"))
}

/// `ATLAS_DSV41_FP8_EMBED=1`: quantize BF16 `embed.weight` (`1.26 GiB`) per-row to `FP8_E4M3`
/// (`631 MiB`) on GPU at load time, cache the single `IMAGE_SENTINEL_ID` BF16 row for vision
/// splicing, and reclaim BF16 `embed.weight` (`-631 MiB` UMA, `0.000 ms`, `0.0000` KL).
pub const FP8_EMBED_ENV: &str = "ATLAS_DSV41_FP8_EMBED";

pub fn fp8_embed_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var(FP8_EMBED_ENV).as_deref() == Ok("1"))
}

/// Per-row `FP8_E4M3` LM head / embed table shadow (`ATLAS_DSV41_FP8_HEAD=1` / `ATLAS_DSV41_FP8_EMBED=1`).
#[derive(Clone, Copy, Debug)]
pub struct Fp8HeadWeight {
    pub fp8: DevicePtr,
    pub rscale: DevicePtr,
    pub vocab: usize,
    pub hidden: usize,
}

/// ON by default (`ATLAS_DSV41_HC_SPLIT=0` turns it off): on decode-kind passes of <= 16 rows, `hc_mixes` runs as 25 x T blocks + an epilogue instead of one
/// block per token. Bit-identical by construction (same per-thread order, same tree).
pub const HC_SPLIT_ENV: &str = "ATLAS_DSV41_HC_SPLIT";
/// Bytes of the split hc_mixes' partials: 25 floats (24 mixes + the sum of squares) per token row.
pub const HC_RAW_BYTES: usize = BATCH_VERIFY_MAX_T * 25 * 4;

/// Module compiled from `kernels/gb10/deepseek-v4.1/cb3/dsv41_decode.cu`.
pub const DECODE_DENSE_MODULE: &str = "dsv41_decode";
/// ON by default (`ATLAS_DSV41_DENSE_GEMV=0` turns it off): every M = 1 FP8 linear runs as
/// a direct fp8 GEMV instead of dequant-to-bf16 + a 16-row GEMM.
pub const DENSE_GEMV_ENV: &str = "ATLAS_DSV41_DENSE_GEMV";
/// FP8 linears with 2..=8 rows of a DECODE-kind pass (the DSpark verify) take the small-M GEMV,
/// whose rows are bit-identical to the M = 1 GEMV -- which is what makes a verify row equal to
/// plain decode. ON by default (`ATLAS_DSV41_DENSE_GEMV_SMALL_M=0` turns it off); prefill never
/// takes it (the dispatch keys on `decode_pass()`).
pub const DENSE_GEMV_SMALL_M_ENV: &str = "ATLAS_DSV41_DENSE_GEMV_SMALL_M";
/// Largest row count the small-M GEMV serves.
pub const GEMV_MAX_M: usize = 8;
const GEMV_WARPS: u32 = 8;

#[derive(Clone, Copy)]
struct KernelLoadFlags {
    hc_fused: bool,
    hc_fused_v3: bool,
    hc_mixes_v2: bool,
    dense_gemv: bool,
    dense_gemv_small_m: bool,
    hc_split: bool,
    fp8_fused: bool,
    nvfp4_spine: bool,
    fp8_head: bool,
    fp8_embed: bool,
}

impl KernelLoadFlags {
    fn from_env() -> Self {
        let dense_gemv = std::env::var(DENSE_GEMV_ENV).as_deref() != Ok("0");
        Self {
            hc_fused: std::env::var(HC_FUSED_ENV).as_deref() != Ok("0"),
            hc_fused_v3: std::env::var("ATLAS_DSV41_HC_FUSED_V3").as_deref() == Ok("1"),
            hc_mixes_v2: std::env::var(HC_MIX_V2_ENV).as_deref() == Ok("1"),
            dense_gemv,
            dense_gemv_small_m: dense_gemv
                && std::env::var(DENSE_GEMV_SMALL_M_ENV).as_deref() != Ok("0"),
            hc_split: std::env::var(HC_SPLIT_ENV).as_deref() != Ok("0"),
            fp8_fused: fp8_fused_all() || replay_fused_enabled(),
            nvfp4_spine: nvfp4_spine_enabled(),
            fp8_head: fp8_head_enabled(),
            fp8_embed: fp8_embed_enabled(),
        }
    }
}

impl Dsv41Kernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        Self::load_with_flags(gpu, KernelLoadFlags::from_env())
    }

    fn load_with_flags(gpu: &dyn GpuBackend, flags: KernelLoadFlags) -> Result<Self> {
        let k2 = |name: &str| {
            gpu.kernel(DECODE_DENSE_MODULE, name).with_context(|| {
                format!("{DECODE_DENSE_MODULE}::{name} is not in the compiled PTX")
            })
        };
        let k = |name: &str| {
            gpu.kernel(FWD_MODULE, name).with_context(|| {
                format!(
                    "{FWD_MODULE}::{name} is not in the compiled PTX. It is built only for the \
                     (gb10, deepseek-v4.1, cb3) target; a NEW .cu file may also need \
                     `touch crates/atlas-kernels/build.rs` before cargo notices it."
                )
            })
        };
        Ok(Self {
            dequant: k("dsv41_dequant_fp8_ue8m0")?,
            bf16_to_f32: k("dsv41_bf16_to_f32")?,
            f32_to_bf16: k("dsv41_f32_to_bf16")?,
            add_bf16: k("dsv41_add_bf16")?,
            embed: k("dsv41_embed")?,
            hc_expand: k("dsv41_hc_expand")?,
            rmsnorm: k("dsv41_rmsnorm")?,
            hc_mixes: k("dsv41_hc_mixes")?,
            hc_pre: k("dsv41_hc_pre")?,
            hc_post: k("dsv41_hc_post")?,
            swiglu: k("dsv41_swiglu")?,
            rope_tail: k("dsv41_rope_tail")?,
            engram_rows_bf16: k("dsv41_engram_rows_bf16")?,
            engram_gate: k("dsv41_engram_gate")?,
            mul_bf16_to_f32: k("dsv41_mul_bf16_to_f32")?,
            hc_mean_bf16: k("dsv41_hc_mean_bf16")?,
            hc_fused: if flags.hc_fused {
                // ATLAS_DSV41_HC_FUSED_V3=1: the h row held in shared memory (D <= 5120).
                Some((
                    k(if flags.hc_fused_v3 {
                        "dsv41_hc_fused_v3"
                    } else {
                        "dsv41_hc_fused_v2"
                    })?,
                    k("dsv41_hc_add_post")?,
                ))
            } else {
                None
            },
            hc_gemm: if hc_gemm_enabled() {
                match (
                    gpu.kernel(FWD_MODULE, "dsv41_hc_post_ssq"),
                    gpu.kernel(FWD_MODULE, "dsv41_hc_epilogue_pre_norm"),
                ) {
                    (Ok(post_ssq), Ok(epi_norm)) => Some((post_ssq, epi_norm)),
                    _ => None,
                }
            } else {
                None
            },
            hc_add_post_ssq: if hc_gemm_enabled() {
                gpu.kernel(FWD_MODULE, "dsv41_hc_add_post_ssq").ok()
            } else {
                None
            },
            hc_mixes_v2: if flags.hc_mixes_v2 {
                Some(k("dsv41_hc_mixes_v2")?)
            } else {
                None
            },
            fp8_gemv_m1: if flags.dense_gemv {
                Some(gpu.kernel(DECODE_DENSE_MODULE, "dsv41_fp8_gemv_m1").with_context(|| {
                    format!("{DECODE_DENSE_MODULE}::dsv41_fp8_gemv_m1 is not in the PTX (set {DENSE_GEMV_ENV}=0 to disable)")
                })?)
            } else {
                None
            },
            fp8_gemv_m8: if flags.dense_gemv_small_m {
                Some(k2("dsv41_fp8_gemv_m8")?)
            } else {
                None
            },
            decode_positions: k2("dsv41_decode_positions")?,
            ring_write: k2("dsv41_ring_write")?,
            hc_split: if flags.hc_split {
                // No allocation here: this table is Copy and has no owner to free a buffer.
                // The partials live in the caller's scratch (`PassScratch::hc_raw`).
                Some((k2("dsv41_hc_mix_dot")?, k2("dsv41_hc_mix_finish")?))
            } else {
                None
            },
            fp8_fused: if flags.fp8_fused {
                Some(Fp8Gemm::load(gpu)?)
            } else {
                None
            },
            nvfp4_quant: if flags.nvfp4_spine {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_quant_fp8_to_nvfp4_sm121")
                        .context("fq15_ternary_moe::dsv41_quant_fp8_to_nvfp4_sm121 not in PTX")?,
                )
            } else {
                None
            },
            nvfp4_gemv_m1: if flags.nvfp4_spine {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_gemv_m1_sm121")
                        .context("fq15_ternary_moe::dsv41_nvfp4_gemv_m1_sm121 not in PTX")?,
                )
            } else {
                None
            },
            nvfp4_gemv_rows: if flags.nvfp4_spine {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_gemv_rows_sm121")
                        .context("fq15_ternary_moe::dsv41_nvfp4_gemv_rows_sm121 not in PTX")?,
                )
            } else {
                None
            },
            nvfp4_tc_m8: if flags.nvfp4_spine {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_tc_m8_sm121")
                        .context("fq15_ternary_moe::dsv41_nvfp4_tc_m8_sm121 not in PTX")?,
                )
            } else {
                None
            },
            nvfp4_tc_m16: if flags.nvfp4_spine {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_tc_m16_sm121")
                        .context("fq15_ternary_moe::dsv41_nvfp4_tc_m16_sm121 not in PTX")?,
                )
            } else {
                None
            },
            nvfp4_tc_m32: if flags.nvfp4_spine {
                gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_tc_m32_sm121")
                    .ok()
            } else {
                None
            },
            nvfp4_tc_n32_m16: if flags.nvfp4_spine {
                gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_tc_n32_m16_sm121")
                    .ok()
            } else {
                None
            },
            nvfp4_tc_n32_m32: if flags.nvfp4_spine {
                gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_tc_n32_m32_sm121")
                    .ok()
            } else {
                None
            },
            nvfp4_tc_n32_m64: if flags.nvfp4_spine {
                gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_tc_n32_m64_sm121")
                    .ok()
            } else {
                None
            },
            nvfp4_shared_swiglu_m1: if flags.nvfp4_spine {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_shared_swiglu_m1_sm121")
                        .context(
                            "fq15_ternary_moe::dsv41_nvfp4_shared_swiglu_m1_sm121 not in PTX",
                        )?,
                )
            } else {
                None
            },
            nvfp4_shared_swiglu_tc_m8: if flags.nvfp4_spine {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_shared_swiglu_tc_m8_sm121")
                        .context(
                            "fq15_ternary_moe::dsv41_nvfp4_shared_swiglu_tc_m8_sm121 not in PTX",
                        )?,
                )
            } else {
                None
            },
            nvfp4_shared_swiglu_tc_m16: if flags.nvfp4_spine {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_shared_swiglu_tc_m16_sm121")
                        .context(
                            "fq15_ternary_moe::dsv41_nvfp4_shared_swiglu_tc_m16_sm121 not in PTX",
                        )?,
                )
            } else {
                None
            },
            nvfp4_shared_swiglu_tc_m32: if flags.nvfp4_spine {
                gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_shared_swiglu_tc_m32_sm121")
                    .ok()
            } else {
                None
            },
            nvfp4_shared_swiglu_tc_n32_m16: if flags.nvfp4_spine {
                gpu.kernel(
                    "fq15_ternary_moe",
                    "dsv41_nvfp4_shared_swiglu_tc_n32_m16_sm121",
                )
                .ok()
            } else {
                None
            },
            nvfp4_shared_swiglu_tc_n32_m32: if flags.nvfp4_spine {
                gpu.kernel(
                    "fq15_ternary_moe",
                    "dsv41_nvfp4_shared_swiglu_tc_n32_m32_sm121",
                )
                .ok()
            } else {
                None
            },
            nvfp4_shared_swiglu_tc_n32_m64: if flags.nvfp4_spine {
                gpu.kernel(
                    "fq15_ternary_moe",
                    "dsv41_nvfp4_shared_swiglu_tc_n32_m64_sm121",
                )
                .ok()
            } else {
                None
            },
            nvfp4_dequant: if flags.nvfp4_spine {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_dequant_nvfp4_to_bf16_sm121")
                        .context(
                            "fq15_ternary_moe::dsv41_dequant_nvfp4_to_bf16_sm121 not in PTX",
                        )?,
                )
            } else {
                None
            },
            fp8_head_quant: if flags.fp8_head || flags.fp8_embed {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_quant_bf16_to_fp8_row_sm121")
                        .context(
                            "fq15_ternary_moe::dsv41_quant_bf16_to_fp8_row_sm121 not in PTX",
                        )?,
                )
            } else {
                None
            },
            fp8_head_gemv_rows: if flags.fp8_head {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_fp8_head_gemv_rows_sm121")
                        .context("fq15_ternary_moe::dsv41_fp8_head_gemv_rows_sm121 not in PTX")?,
                )
            } else {
                None
            },
            fp8_head_tc_m16: if flags.fp8_head {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_fp8_head_tc_m16_sm121")
                        .context("fq15_ternary_moe::dsv41_fp8_head_tc_m16_sm121 not in PTX")?,
                )
            } else {
                None
            },
            fp8_head_tc_m32: if flags.fp8_head {
                gpu.kernel("fq15_ternary_moe", "dsv41_fp8_head_tc_m32_sm121")
                    .ok()
            } else {
                None
            },
            fp8_head_tc_n32_m16: if flags.fp8_head {
                gpu.kernel("fq15_ternary_moe", "dsv41_fp8_head_tc_n32_m16_sm121")
                    .ok()
            } else {
                None
            },
            fp8_head_tc_n32_m32: if flags.fp8_head {
                gpu.kernel("fq15_ternary_moe", "dsv41_fp8_head_tc_n32_m32_sm121")
                    .ok()
            } else {
                None
            },
            fp8_head_tc_n32_m64: if flags.fp8_head {
                gpu.kernel("fq15_ternary_moe", "dsv41_fp8_head_tc_n32_m64_sm121")
                    .ok()
            } else {
                None
            },
            fp8_embed_gather: if flags.fp8_embed {
                Some(
                    gpu.kernel("fq15_ternary_moe", "dsv41_embed_fp8_gather_sm121")
                        .context("fq15_ternary_moe::dsv41_embed_fp8_gather_sm121 not in PTX")?,
                )
            } else {
                None
            },
            bf16_to_mxfp8_128x4: if prefill_mxfp8_enabled() {
                gpu.kernel(FWD_MODULE, "dsv41_bf16_to_mxfp8_128x4_strided")
                    .ok()
            } else {
                None
            },
            nvfp4_to_mxfp8_128x4: if flags.nvfp4_spine && prefill_mxfp8_enabled() {
                gpu.kernel("fq15_ternary_moe", "dsv41_nvfp4_to_mxfp8_128x4_sm121")
                    .ok()
            } else {
                None
            },
            mxfp8_scratch: None,
        })
    }
}

fn grid_1d(n: usize) -> Result<u32> {
    u32::try_from(n.div_ceil(BLOCK as usize)).context("1-D grid overflow")
}

/// Launchers. Every extent is explicit; nothing is inferred from a pointer.
pub struct Ops<'a> {
    pub gpu: &'a dyn GpuBackend,
    pub k: &'a Dsv41Kernels,
    pub stream: u64,
}

impl Ops<'_> {
    fn l(&self, kernel: KernelHandle) -> KernelLaunch<'_> {
        KernelLaunch::new(self.gpu, kernel).block([BLOCK, 1, 1])
    }

    pub fn bf16_to_f32(&self, x: DevicePtr, y: DevicePtr, n: usize) -> Result<()> {
        self.l(self.k.bf16_to_f32)
            .grid([grid_1d(n)?, 1, 1])
            .arg_ptr(x)
            .arg_ptr(y)
            .arg_u64(n as u64)
            .launch(self.stream)
    }

    pub fn f32_to_bf16(&self, x: DevicePtr, y: DevicePtr, n: usize) -> Result<()> {
        self.l(self.k.f32_to_bf16)
            .grid([grid_1d(n)?, 1, 1])
            .arg_ptr(x)
            .arg_ptr(y)
            .arg_u64(n as u64)
            .launch(self.stream)
    }

    pub fn add_bf16(&self, a: DevicePtr, b: DevicePtr, out: DevicePtr, n: usize) -> Result<()> {
        self.l(self.k.add_bf16)
            .grid([grid_1d(n)?, 1, 1])
            .arg_ptr(a)
            .arg_ptr(b)
            .arg_ptr(out)
            .arg_u64(n as u64)
            .launch(self.stream)
    }

    pub fn embed(
        &self,
        table: DevicePtr,
        ids: DevicePtr,
        out: DevicePtr,
        t: usize,
        d: usize,
    ) -> Result<()> {
        self.l(self.k.embed)
            .grid([t as u32, 1, 1])
            .arg_ptr(table)
            .arg_ptr(ids)
            .arg_ptr(out)
            .arg_u32(d as u32)
            .launch(self.stream)
    }

    /// Embedding gather: dispatches to per-row `FP8_E4M3` gather when `embed_fp8` is active
    /// (`ATLAS_DSV41_FP8_EMBED=1`), otherwise falls back to BF16 `embed`.
    pub fn embed_maybe_fp8(
        &self,
        table: DevicePtr,
        embed_fp8: Option<Fp8HeadWeight>,
        ids: DevicePtr,
        out: DevicePtr,
        t: usize,
        d: usize,
    ) -> Result<()> {
        if let (Some(ef), Some(kernel)) = (embed_fp8, self.k.fp8_embed_gather) {
            return KernelLaunch::new(self.gpu, kernel)
                .grid([(d as u32).div_ceil(256), t as u32, 1])
                .block([256, 1, 1])
                .arg_ptr(ids)
                .arg_ptr(ef.fp8)
                .arg_ptr(ef.rscale)
                .arg_ptr(out)
                .arg_i32(t as i32)
                .arg_i32(d as i32)
                .launch(self.stream);
        }
        ensure!(
            table.0 != 0,
            "embed_maybe_fp8: BF16 embed table was reclaimed without an active FP8 embed kernel"
        );
        self.embed(table, ids, out, t, d)
    }

    pub fn hc_expand(
        &self,
        x: DevicePtr,
        h: DevicePtr,
        pre_mix: DevicePtr,
        t: usize,
        d: usize,
    ) -> Result<()> {
        self.l(self.k.hc_expand)
            .grid([t as u32, 1, 1])
            .arg_ptr(x)
            .arg_ptr(h)
            .arg_ptr(pre_mix)
            .arg_u32(d as u32)
            .launch(self.stream)
    }

    /// `rows` rows of width `n`, bf16 in and out (may alias).
    pub fn rmsnorm(
        &self,
        x: DevicePtr,
        w: DevicePtr,
        y: DevicePtr,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.l(self.k.rmsnorm)
            .grid([rows as u32, 1, 1])
            .arg_ptr(x)
            .arg_ptr(w)
            .arg_ptr(y)
            .arg_u32(n as u32)
            .arg_f32(eps)
            .launch(self.stream)
    }

    #[allow(clippy::too_many_arguments)]
    /// `raw` is the split path's partials buffer ([`HC_RAW_BYTES`], `PassScratch::hc_raw`).
    pub fn hc_mixes(
        &self,
        h: DevicePtr,
        hc: &HcParams,
        pre: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        t: usize,
        d: usize,
        iters: u32,
        eps: f32,
        hc_eps: f32,
        raw: DevicePtr,
    ) -> Result<()> {
        // Decode-kind passes up to BATCH_VERIFY_MAX_T rows (T=1 decode, T=6 DSpark verify,
        // C=4 k=5 batched verify T=24): 25 x T blocks, bit-identical to the one-block kernel.
        if let Some((dot, finish)) = self
            .k
            .hc_split
            .filter(|_| (1..=BATCH_VERIFY_MAX_T).contains(&t) && decode_pass() && !raw.is_null())
        {
            KernelLaunch::new(self.gpu, dot)
                .grid([25, t as u32, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(h)
                .arg_ptr(hc.func)
                .arg_ptr(raw)
                .arg_u32(d as u32)
                .launch(self.stream)?;
            return KernelLaunch::new(self.gpu, finish)
                .grid([t as u32, 1, 1])
                .block([32, 1, 1])
                .arg_ptr(raw)
                .arg_ptr(hc.scale)
                .arg_ptr(hc.base)
                .arg_ptr(pre)
                .arg_ptr(post)
                .arg_ptr(comb)
                .arg_u32(d as u32)
                .arg_u32(iters)
                .arg_f32(eps)
                .arg_f32(hc_eps)
                .launch(self.stream);
        }
        if let Some(tb) = self.k.hc_mixes_v2.filter(|_| !decode_pass()) {
            return self
                .l(tb)
                .grid([t as u32, 1, 1])
                .arg_ptr(h)
                .arg_ptr(hc.func)
                .arg_ptr(hc.scale)
                .arg_ptr(hc.base)
                .arg_ptr(pre)
                .arg_ptr(post)
                .arg_ptr(comb)
                .arg_u32(d as u32)
                .arg_u32(iters)
                .arg_f32(eps)
                .arg_f32(hc_eps)
                .launch(self.stream);
        }
        self.l(self.k.hc_mixes)
            .grid([t as u32, 1, 1])
            .arg_ptr(h)
            .arg_ptr(hc.func)
            .arg_ptr(hc.scale)
            .arg_ptr(hc.base)
            .arg_ptr(pre)
            .arg_ptr(post)
            .arg_ptr(comb)
            .arg_u32(d as u32)
            .arg_u32(iters)
            .arg_f32(eps)
            .arg_f32(hc_eps)
            .launch(self.stream)
    }

    /// Whether this pass runs the fused mHC kernels ([`HC_FUSED_ENV`], never on decode passes,
    /// which keep decode's tuned split path).
    pub fn hc_fused_on(&self) -> bool {
        self.k.hc_fused.is_some() && !decode_pass()
    }

    /// Fused `[hc_post(y = ya (+ yb), post_in, comb_in)] -> hc_mixes -> hc_pre(side_pre) ->
    /// rmsnorm` over `h` (in place) into `x`; `ya == NULL` skips the post stage.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_fused(
        &self,
        ya: DevicePtr,
        yb: DevicePtr,
        post_in: DevicePtr,
        comb_in: DevicePtr,
        h: DevicePtr,
        hc: &HcParams,
        pre: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        side_pre: DevicePtr,
        norm_w: DevicePtr,
        x: DevicePtr,
        t: usize,
        d: usize,
        iters: u32,
        eps: f32,
        hc_eps: f32,
    ) -> Result<()> {
        self.hc_fused_with_scratch(
            ya, yb, post_in, comb_in, h, hc, pre, post, comb, side_pre, norm_w, x, t, d, iters,
            eps, hc_eps, None,
        )
    }

    /// Returns `true` when the Tensor Core `hc_gemm` path AND fused `dsv41_hc_add_post_ssq`
    /// are active for this `(t, d, scratch_bytes)` on the current pass.
    pub fn hc_gemm_ssq_active(&self, t: usize, d: usize, scratch_bytes: usize) -> bool {
        let align256 = |v: usize| (v + 255) & !255;
        let need_scratch = align256(24 * 4 * d * 2) + align256(t * 24 * 4) + align256(t * 4);
        t >= 256
            && d.is_multiple_of(4)
            && !decode_pass()
            && !replay_pass()
            && self.stream == self.gpu.default_stream()
            && self.k.hc_gemm.is_some()
            && self.k.hc_add_post_ssq.is_some()
            && scratch_bytes >= need_scratch
    }

    /// Like [`Self::hc_fused`], optionally using `scratch` (`(ptr, bytes)`) on large prefill chunks
    /// (`t >= 256`) to replace 8,192 scalar reads of `hc.func` with one batched cuBLASLt GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_fused_with_scratch(
        &self,
        ya: DevicePtr,
        yb: DevicePtr,
        post_in: DevicePtr,
        comb_in: DevicePtr,
        h: DevicePtr,
        hc: &HcParams,
        pre: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        side_pre: DevicePtr,
        norm_w: DevicePtr,
        x: DevicePtr,
        t: usize,
        d: usize,
        iters: u32,
        eps: f32,
        hc_eps: f32,
        scratch: Option<(DevicePtr, usize)>,
    ) -> Result<()> {
        self.hc_fused_with_scratch_rs(
            ya, yb, post_in, comb_in, h, hc, pre, post, comb, side_pre, norm_w, x, t, d, iters,
            eps, hc_eps, scratch, None,
        )
    }

    /// Like [`Self::hc_fused_with_scratch`], accepting an optional precomputed `rs_in` buffer
    /// (produced by [`Self::hc_add_post_ssq`] at the end of the previous non-engram layer) so
    /// when `ya` is null the redundant `dsv41_hc_post_ssq(ya=null)` read of `h` is skipped.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_fused_with_scratch_rs(
        &self,
        ya: DevicePtr,
        yb: DevicePtr,
        post_in: DevicePtr,
        comb_in: DevicePtr,
        h: DevicePtr,
        hc: &HcParams,
        pre: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        side_pre: DevicePtr,
        norm_w: DevicePtr,
        x: DevicePtr,
        t: usize,
        d: usize,
        iters: u32,
        eps: f32,
        hc_eps: f32,
        scratch: Option<(DevicePtr, usize)>,
        precomputed_rs: Option<DevicePtr>,
    ) -> Result<()> {
        let r_dim = 4 * d;
        let align256 = |v: usize| (v + 255) & !255;
        let fn_bf16_bytes = align256(24 * r_dim * 2);
        let mix_raw_bytes = align256(t * 24 * 4);
        let rs_bytes = align256(t * 4);
        let use_precomputed = ya.is_null() && precomputed_rs.is_some();
        let need_scratch =
            fn_bf16_bytes + mix_raw_bytes + if use_precomputed { 0 } else { rs_bytes };
        if t >= 256
            && d.is_multiple_of(4)
            && !decode_pass()
            && !replay_pass()
            && self.stream == self.gpu.default_stream()
            && let Some((post_ssq, epi_norm)) = self.k.hc_gemm
            && let Some((s_ptr, s_bytes)) = scratch
            && s_bytes >= need_scratch
        {
            let fn_bf16 = s_ptr;
            let mix_raw = s_ptr.offset(fn_bf16_bytes);
            let rs_buf = if let Some(rs_pre) = precomputed_rs.filter(|_| ya.is_null()) {
                rs_pre
            } else {
                let rs_tmp = mix_raw.offset(mix_raw_bytes);
                self.l(post_ssq)
                    .grid([t as u32, 1, 1])
                    .arg_ptr(ya)
                    .arg_ptr(yb)
                    .arg_ptr(post_in)
                    .arg_ptr(comb_in)
                    .arg_ptr(h)
                    .arg_ptr(rs_tmp)
                    .arg_u32(d as u32)
                    .arg_f32(eps)
                    .launch(self.stream)?;
                rs_tmp
            };
            self.f32_to_bf16(hc.func, fn_bf16, 24 * r_dim)?;
            // `no_split_k = false` is intentional here: `K=20480, N=24` needs split-K for SM
            // occupancy and feeds Sinkhorn-normalized mHC mixes rather than indexer top-k.
            gemm_act_weight_t_typed_pinned(
                h.0,
                r_dim as u32,
                fn_bf16.0,
                mix_raw.0,
                24,
                t as u32,
                24,
                r_dim as u32,
                GemmDtype::Bf16,
                GemmDtype::F32,
                false,
                8192,
                self.stream,
            )?;
            return self
                .l(epi_norm)
                .grid([t as u32, 1, 1])
                .arg_ptr(h)
                .arg_ptr(mix_raw)
                .arg_ptr(rs_buf)
                .arg_ptr(hc.scale)
                .arg_ptr(hc.base)
                .arg_ptr(pre)
                .arg_ptr(post)
                .arg_ptr(comb)
                .arg_ptr(side_pre)
                .arg_ptr(norm_w)
                .arg_ptr(x)
                .arg_u32(d as u32)
                .arg_u32(iters)
                .arg_f32(eps)
                .arg_f32(hc_eps)
                .launch(self.stream);
        }
        let (fused, _) = self
            .k
            .hc_fused
            .context("hc_fused: kernels not loaded (ATLAS_DSV41_HC_FUSED=0)")?;
        ensure!(
            d <= 5120,
            "hc_fused: hidden {d} > the v3 kernel's shared-memory row (5120)"
        );
        self.l(fused)
            .grid([t as u32, 1, 1])
            .arg_ptr(ya)
            .arg_ptr(yb)
            .arg_ptr(post_in)
            .arg_ptr(comb_in)
            .arg_ptr(h)
            .arg_ptr(hc.func)
            .arg_ptr(hc.scale)
            .arg_ptr(hc.base)
            .arg_ptr(pre)
            .arg_ptr(post)
            .arg_ptr(comb)
            .arg_ptr(side_pre)
            .arg_ptr(norm_w)
            .arg_ptr(x)
            .arg_u32(d as u32)
            .arg_u32(iters)
            .arg_f32(eps)
            .arg_f32(hc_eps)
            .launch(self.stream)
    }

    /// `add_bf16(ya, yb)` then `hc_post` in place on `h`, plus `rs_out[t] = rsqrt(mean(h^2)+eps)`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_add_post_ssq(
        &self,
        ya: DevicePtr,
        yb: DevicePtr,
        h: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        rs_out: DevicePtr,
        t: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let add_post_ssq = self
            .k
            .hc_add_post_ssq
            .context("hc_add_post_ssq: kernel not loaded (ATLAS_DSV41_HC_GEMM=0)")?;
        self.l(add_post_ssq)
            .grid([t as u32, 1, 1])
            .arg_ptr(ya)
            .arg_ptr(yb)
            .arg_ptr(h)
            .arg_ptr(post)
            .arg_ptr(comb)
            .arg_ptr(rs_out)
            .arg_u32(d as u32)
            .arg_f32(eps)
            .launch(self.stream)
    }

    /// `add_bf16(ya, yb)` then `hc_post` in place on `h`, one pass.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_add_post(
        &self,
        ya: DevicePtr,
        yb: DevicePtr,
        h: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        t: usize,
        d: usize,
    ) -> Result<()> {
        let (_, add_post) = self
            .k
            .hc_fused
            .context("hc_add_post: kernels not loaded (ATLAS_DSV41_HC_FUSED=0)")?;
        self.l(add_post)
            .grid([t as u32, 1, 1])
            .arg_ptr(ya)
            .arg_ptr(yb)
            .arg_ptr(h)
            .arg_ptr(post)
            .arg_ptr(comb)
            .arg_u32(d as u32)
            .launch(self.stream)
    }

    pub fn hc_pre(
        &self,
        h: DevicePtr,
        pre: DevicePtr,
        y: DevicePtr,
        t: usize,
        d: usize,
    ) -> Result<()> {
        self.l(self.k.hc_pre)
            .grid([t as u32, 1, 1])
            .arg_ptr(h)
            .arg_ptr(pre)
            .arg_ptr(y)
            .arg_u32(d as u32)
            .launch(self.stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_post(
        &self,
        y: DevicePtr,
        res: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        out: DevicePtr,
        t: usize,
        d: usize,
    ) -> Result<()> {
        self.l(self.k.hc_post)
            .grid([t as u32, 1, 1])
            .arg_ptr(y)
            .arg_ptr(res)
            .arg_ptr(post)
            .arg_ptr(comb)
            .arg_ptr(out)
            .arg_u32(d as u32)
            .launch(self.stream)
    }

    pub fn swiglu(
        &self,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: usize,
        limit: f32,
    ) -> Result<()> {
        self.l(self.k.swiglu)
            .grid([grid_1d(n)?, 1, 1])
            .arg_ptr(gate)
            .arg_ptr(up)
            .arg_ptr(out)
            .arg_u64(n as u64)
            .arg_f32(limit)
            .launch(self.stream)
    }

    /// Rotate the last `2 * table.half` dims of each `[heads, head_dim]` row of `x` in place.
    /// `pos` is a device `[rows]` i32 array of absolute positions into `table`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_tail(
        &self,
        x: DevicePtr,
        pos: DevicePtr,
        table: &RopeTable,
        rows: usize,
        heads: usize,
        head_dim: usize,
        inverse: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        KernelLaunch::new(self.gpu, self.k.rope_tail)
            .grid([rows as u32, heads as u32, 1])
            .block([table.half as u32, 1, 1])
            .arg_ptr(x)
            .arg_ptr(pos)
            .arg_ptr(table.cos)
            .arg_ptr(table.sin)
            .arg_u32(heads as u32)
            .arg_u32(head_dim as u32)
            .arg_u32(table.half as u32)
            .arg_i32(inverse as i32)
            .launch(self.stream)
    }

    pub fn engram_rows_bf16(
        &self,
        rows: DevicePtr,
        dead: DevicePtr,
        out: DevicePtr,
        n: usize,
    ) -> Result<()> {
        self.l(self.k.engram_rows_bf16)
            .grid([grid_1d(n)?, 1, 1])
            .arg_ptr(rows)
            .arg_ptr(dead)
            .arg_ptr(out)
            .arg_u64(n as u64)
            .launch(self.stream)
    }

    pub fn engram_gate(
        &self,
        h: DevicePtr,
        kv: DevicePtr,
        weight: DevicePtr,
        t: usize,
        hc: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        self.l(self.k.engram_gate)
            .grid([t as u32, hc as u32, 1])
            .arg_ptr(h)
            .arg_ptr(kv)
            .arg_ptr(weight)
            .arg_u32(d as u32)
            .arg_f32(eps)
            .launch(self.stream)
    }

    /// DSpark seed column block: `out[t, off..off+d] = bf16(mean_i h[t, i, :])`, row stride `ld`.
    pub fn hc_mean_bf16(
        &self,
        h: DevicePtr,
        out: DevicePtr,
        t: usize,
        d: usize,
        ld: usize,
        off: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        self.l(self.k.hc_mean_bf16)
            .grid([t as u32, 1, 1])
            .arg_ptr(h)
            .arg_ptr(out)
            .arg_u32(d as u32)
            .arg_u32(ld as u32)
            .arg_u32(off as u32)
            .launch(self.stream)
    }

    pub fn mul_bf16_to_f32(
        &self,
        a: DevicePtr,
        b: DevicePtr,
        out: DevicePtr,
        n: usize,
    ) -> Result<()> {
        self.l(self.k.mul_bf16_to_f32)
            .grid([grid_1d(n)?, 1, 1])
            .arg_ptr(a)
            .arg_ptr(b)
            .arg_ptr(out)
            .arg_u64(n as u64)
            .launch(self.stream)
    }

    /// `out[m, n] = x[m, k] @ w[n, k]^T`, bf16, fp32 accumulate.
    pub fn linear_bf16(
        &self,
        x: DevicePtr,
        w: DevicePtr,
        out: DevicePtr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        gemm_act_weight_t_typed_ex(
            x.0,
            k as u32,
            w.0,
            out.0,
            n as u32,
            m as u32,
            n as u32,
            k as u32,
            GemmDtype::Bf16,
            GemmDtype::Bf16,
            NO_SPLIT_K,
            self.stream,
        )
    }

    /// Strided bf16 GEMM, for the grouped `wo_a` (column slices of wider row-major matrices).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_strided(
        &self,
        x: DevicePtr,
        lda: usize,
        w: DevicePtr,
        out: DevicePtr,
        ldc: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        gemm_act_weight_t_typed_ex(
            x.0,
            lda as u32,
            w.0,
            out.0,
            ldc as u32,
            m as u32,
            n as u32,
            k as u32,
            GemmDtype::Bf16,
            GemmDtype::Bf16,
            NO_SPLIT_K,
            self.stream,
        )
    }

    /// TRUE fp32 GEMM (no TF32): `out[m, n] = x[m, k] @ w[n, k]^T`.
    pub fn linear_f32(
        &self,
        x: DevicePtr,
        w: DevicePtr,
        out: DevicePtr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        gemm_act_weight_t_typed_ex(
            x.0,
            k as u32,
            w.0,
            out.0,
            n as u32,
            m as u32,
            n as u32,
            k as u32,
            GemmDtype::F32,
            GemmDtype::F32,
            NO_SPLIT_K,
            self.stream,
        )
    }

    /// [`Self::linear_bf16_strided`] in fixed [`MM_TILE`]-row tiles. `x` and `out` must hold
    /// [`tiled_rows`]`(m)` rows (the last tile touches slack rows; their contents are garbage
    /// and nothing may read them).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_tiled(
        &self,
        x: DevicePtr,
        lda: usize,
        w: DevicePtr,
        out: DevicePtr,
        ldc: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        for r in (0..m).step_by(MM_TILE) {
            gemm_act_weight_t_typed_ex(
                x.offset(r * lda * 2).0,
                lda as u32,
                w.0,
                out.offset(r * ldc * 2).0,
                ldc as u32,
                MM_TILE as u32,
                n as u32,
                k as u32,
                GemmDtype::Bf16,
                GemmDtype::Bf16,
                NO_SPLIT_K,
                self.stream,
            )?;
        }
        Ok(())
    }

    /// TRUE fp32 GEMM in fixed [`MM_TILE`]-row tiles; same slack-row contract.
    pub fn linear_f32_tiled(
        &self,
        x: DevicePtr,
        w: DevicePtr,
        out: DevicePtr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        for r in (0..m).step_by(MM_TILE) {
            gemm_act_weight_t_typed_ex(
                x.offset(r * k * 4).0,
                k as u32,
                w.0,
                out.offset(r * n * 4).0,
                n as u32,
                MM_TILE as u32,
                n as u32,
                k as u32,
                GemmDtype::F32,
                GemmDtype::F32,
                NO_SPLIT_K,
                self.stream,
            )?;
        }
        Ok(())
    }

    /// Verify upfront that every strip chunk (`min(m - row, max_chunk)`) has a loaded
    /// kernel before launching any strip, preventing partial writes followed by fallback.
    fn has_all_strip_kernels(m: usize, max_chunk: usize, need: impl Fn(usize) -> bool) -> bool {
        let mut row = 0usize;
        while row < m {
            let chunk = (m - row).min(max_chunk);
            if !need(chunk) {
                return false;
            }
            row += chunk;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_nvfp4_to_mxfp8(
        &self,
        nv_quant_k: KernelHandle,
        nv: Nvfp4SpineWeight,
        out_e4m3: DevicePtr,
        out_scale: DevicePtr,
        row_off: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<()> {
        KernelLaunch::new(self.gpu, nv_quant_k)
            .grid([(k as u32).div_ceil(256), (n_rows as u32).div_ceil(4), 1])
            .block([128, 1, 1])
            .arg_ptr(nv.e2m1)
            .arg_ptr(nv.bscale)
            .arg_ptr(nv.rscale)
            .arg_ptr(out_e4m3)
            .arg_ptr(out_scale)
            .arg_i32(row_off as i32)
            .arg_i32(n_rows as i32)
            .arg_i32(k as i32)
            .launch(self.stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bf16_to_mxfp8(
        &self,
        quant_k: KernelHandle,
        src_bf16: DevicePtr,
        out_e4m3: DevicePtr,
        out_scale: DevicePtr,
        rows: usize,
        k: usize,
        ld: usize,
    ) -> Result<()> {
        KernelLaunch::new(self.gpu, quant_k)
            .grid([(k / 128) as u32, (rows as u32).div_ceil(4), 1])
            .block([128, 1, 1])
            .arg_ptr(src_bf16)
            .arg_ptr(out_e4m3)
            .arg_ptr(out_scale)
            .arg_u32(rows as u32)
            .arg_u32(k as u32)
            .arg_u32(ld as u32)
            .launch(self.stream)
    }

    /// Direct NVFP4 -> OCP MXFP8 linear (`dsv41_nvfp4_to_mxfp8_128x4_sm121` +
    /// `dsv41_bf16_to_mxfp8_128x4_strided` + `cublaslt::mxfp8_gemm_block_scaled`),
    /// bypassing the intermediate BF16 weight dequantization round-trip completely.
    /// When `x_scratch` (the otherwise-idle `wscratch` buffer) has larger capacity than the
    /// remainder of `mxfp8_scratch`, activations are quantized into `x_scratch`, allowing
    /// `wo_b` (`8192 x 5120 x 8192`) to execute in ONE single GEMM instead of `2 x 4096`.
    #[allow(clippy::too_many_arguments)]
    fn try_linear_nvfp4_mxfp8(
        &self,
        x: DevicePtr,
        lda: usize,
        w: &Fp8Linear,
        row_off: usize,
        n_rows: usize,
        out: DevicePtr,
        ldc: usize,
        m: usize,
        x_scratch: Option<(DevicePtr, usize)>,
    ) -> Result<bool> {
        let k = w.k;
        if self.stream != self.gpu.default_stream()
            || m < 256
            || decode_pass()
            || replay_pass()
            || fp8_force_rowtile()
            || w.weight.0 != 0
            || row_off + n_rows > w.n
            || !n_rows.is_multiple_of(128)
            || !k.is_multiple_of(128)
            || !lda.is_multiple_of(4)
            || lda < k
            || !ldc.is_multiple_of(8)
            || ldc < n_rows
            || !x.0.is_multiple_of(8)
            || !out.0.is_multiple_of(16)
        {
            return Ok(false);
        }
        let (Some(nv), Some(nv_quant_k), Some(x_quant_k), Some((mxfp8_ptr, mxfp8_bytes))) = (
            w.nvfp4,
            self.k.nvfp4_to_mxfp8_128x4,
            self.k.bf16_to_mxfp8_128x4,
            self.k.mxfp8_scratch,
        ) else {
            return Ok(false);
        };
        if !nv.e2m1.0.is_multiple_of(4) || !mxfp8_ptr.0.is_multiple_of(256) {
            return Ok(false);
        }
        let align256 = |v: usize| (v + 255) & !255;
        let w_e4m3_bytes = align256(n_rows * k);
        let w_scale_bytes = align256(spark_runtime::cublaslt::block_scale_padded_bytes(
            n_rows as u32,
            k as u32,
            spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
        ));
        let w_total = w_e4m3_bytes + w_scale_bytes;
        if w_total > mxfp8_bytes {
            return Ok(false);
        }
        let rem_avail = mxfp8_bytes - w_total;
        let (x_base, x_avail) = match x_scratch {
            Some((xp, xb))
                if xb > rem_avail
                    && xp.0 != 0
                    && xp.0.is_multiple_of(256)
                    && xp != mxfp8_ptr
                    && xp != x
                    && xp != out =>
            {
                (xp, xb)
            }
            _ => (mxfp8_ptr.offset(w_total), rem_avail),
        };
        let mut tile_m = m.min(8192);
        loop {
            let x_e4m3 = align256(tile_m * k);
            let x_scale = align256(spark_runtime::cublaslt::block_scale_padded_bytes(
                tile_m as u32,
                k as u32,
                spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
            ));
            if x_e4m3 + x_scale <= x_avail {
                break;
            }
            if tile_m <= 128 {
                return Ok(false);
            }
            tile_m = (tile_m / 2).max(128) & !127usize;
        }

        let w_e4m3 = mxfp8_ptr;
        let w_scale = mxfp8_ptr.offset(w_e4m3_bytes);
        self.launch_nvfp4_to_mxfp8(nv_quant_k, nv, w_e4m3, w_scale, row_off, n_rows, k)?;

        let mut r = 0usize;
        while r < m {
            let tm = (m - r).min(tile_m);
            let x_scale = x_base.offset(align256(tm * k));
            self.launch_bf16_to_mxfp8(
                x_quant_k,
                x.offset(r * lda * 2),
                x_base,
                x_scale,
                tm,
                k,
                lda,
            )?;
            spark_runtime::cublaslt::mxfp8_gemm_block_scaled(
                x_base.0,
                x_scale.0,
                w_e4m3.0,
                w_scale.0,
                out.offset(r * ldc * 2).0,
                tm as u32,
                n_rows as u32,
                k as u32,
                ldc as u32,
                1.0,
                0.0,
                self.stream,
            )?;
            r += tm;
        }
        Ok(true)
    }

    /// Grouped direct NVFP4 -> MXFP8 projection (used for `attn_block` `wo_a`: 8 groups of
    /// `1024 x 4096`), verifying upfront that all groups fit before launching any group so the
    /// intermediate `64 MiB` BF16 dequant of `wo_a` is completely eliminated.
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_nvfp4_mxfp8_grouped(
        &self,
        x: DevicePtr,
        lda: usize,
        w: &Fp8Linear,
        out: DevicePtr,
        ldc: usize,
        m: usize,
        n_groups: usize,
        group_n: usize,
        group_k: usize,
        wscratch: DevicePtr,
    ) -> Result<bool> {
        if w.k != group_k
            || w.n != n_groups * group_n
            || self.stream != self.gpu.default_stream()
            || m < 256
            || decode_pass()
            || replay_pass()
            || fp8_force_rowtile()
            || w.weight.0 != 0
            || !group_n.is_multiple_of(128)
            || !group_k.is_multiple_of(128)
            || !lda.is_multiple_of(4)
            || lda < n_groups * group_k
            || !ldc.is_multiple_of(8)
            || ldc < n_groups * group_n
            || !x.0.is_multiple_of(8)
            || !out.0.is_multiple_of(16)
        {
            return Ok(false);
        }
        let (Some(nv), Some(_), Some(_), Some((mxfp8_ptr, mxfp8_bytes))) = (
            w.nvfp4,
            self.k.nvfp4_to_mxfp8_128x4,
            self.k.bf16_to_mxfp8_128x4,
            self.k.mxfp8_scratch,
        ) else {
            return Ok(false);
        };
        if !nv.e2m1.0.is_multiple_of(4) || !mxfp8_ptr.0.is_multiple_of(256) {
            return Ok(false);
        }
        // Verify upfront that at least a 128-row activation tile fits alongside one group's weight.
        let align256 = |v: usize| (v + 255) & !255;
        let w_total = align256(group_n * group_k)
            + align256(spark_runtime::cublaslt::block_scale_padded_bytes(
                group_n as u32,
                group_k as u32,
                spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
            ));
        if w_total > mxfp8_bytes {
            return Ok(false);
        }
        let x_scratch_bytes = w.n * w.k * 2;
        let x_avail = (mxfp8_bytes - w_total).max(
            if wscratch.0 != 0 && wscratch.0.is_multiple_of(256) && wscratch != mxfp8_ptr {
                x_scratch_bytes
            } else {
                0
            },
        );
        let min_x = align256(128 * group_k)
            + align256(spark_runtime::cublaslt::block_scale_padded_bytes(
                128,
                group_k as u32,
                spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
            ));
        if min_x > x_avail {
            return Ok(false);
        }
        prof(self, "dense/gemm", || {
            for g in 0..n_groups {
                let ran = self.try_linear_nvfp4_mxfp8(
                    x.offset(g * group_k * 2),
                    lda,
                    w,
                    g * group_n,
                    group_n,
                    out.offset(g * group_n * 2),
                    ldc,
                    m,
                    Some((wscratch, x_scratch_bytes)),
                )?;
                ensure!(ran, "grouped NVFP4->MXFP8 group {g} unexpectedly fell back");
            }
            Ok(())
        })?;
        Ok(true)
    }

    /// Execute two projections sharing the same BF16 activation `x[m, k]` (`(wq_a, wkv)` or
    /// `(shared.w1, shared.w3)`), quantizing `x` to OCP MXFP8 ONCE and reusing `(x_e4m3, x_scale)`
    /// across both weights during prefill. Falls back to two `linear_fp8_tiled` calls otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_pair_shared_x(
        &self,
        x: DevicePtr,
        w_a: &Fp8Linear,
        out_a: DevicePtr,
        w_b: &Fp8Linear,
        out_b: DevicePtr,
        wscratch: DevicePtr,
        m: usize,
    ) -> Result<()> {
        let k = w_a.k;
        if k == w_b.k
            && self.stream == self.gpu.default_stream()
            && (256..=8192).contains(&m)
            && !decode_pass()
            && !replay_pass()
            && !fp8_force_rowtile()
            && !(fp8_fused_all() && self.k.fp8_fused.is_some())
            && k.is_multiple_of(128)
            && w_a.n.is_multiple_of(128)
            && w_b.n.is_multiple_of(128)
            && x.0.is_multiple_of(8)
            && wscratch.0.is_multiple_of(8)
            && out_a.0.is_multiple_of(16)
            && out_b.0.is_multiple_of(16)
            && let Some(quant_k) = self.k.bf16_to_mxfp8_128x4
            && let Some((mxfp8_ptr, mxfp8_bytes)) = self.k.mxfp8_scratch
            && mxfp8_ptr.0.is_multiple_of(256)
        {
            let align256 = |v: usize| (v + 255) & !255;
            let x_e4m3_bytes = align256(m * k);
            let x_scale_bytes = align256(spark_runtime::cublaslt::block_scale_padded_bytes(
                m as u32,
                k as u32,
                spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
            ));
            let x_total = x_e4m3_bytes + x_scale_bytes;
            let w_bytes = |n: usize| {
                align256(n * k)
                    + align256(spark_runtime::cublaslt::block_scale_padded_bytes(
                        n as u32,
                        k as u32,
                        spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
                    ))
            };
            let max_w_total = w_bytes(w_a.n).max(w_bytes(w_b.n));
            if x_total + max_w_total <= mxfp8_bytes {
                let x_e4m3 = mxfp8_ptr;
                let x_scale = mxfp8_ptr.offset(x_e4m3_bytes);
                let w_e4m3 = mxfp8_ptr.offset(x_total);
                return prof(self, "dense/gemm", || {
                    self.launch_bf16_to_mxfp8(quant_k, x, x_e4m3, x_scale, m, k, k)?;
                    for (w, out) in [(w_a, out_a), (w_b, out_b)] {
                        let w_scale = w_e4m3.offset(align256(w.n * k));
                        if w.weight.0 == 0
                            && let (Some(nv), Some(nv_k)) = (w.nvfp4, self.k.nvfp4_to_mxfp8_128x4)
                            && nv.e2m1.0.is_multiple_of(4)
                        {
                            self.launch_nvfp4_to_mxfp8(nv_k, nv, w_e4m3, w_scale, 0, w.n, k)?;
                        } else {
                            self.dequant(w, wscratch)?;
                            self.launch_bf16_to_mxfp8(
                                quant_k, wscratch, w_e4m3, w_scale, w.n, k, k,
                            )?;
                        }
                        spark_runtime::cublaslt::mxfp8_gemm_block_scaled(
                            x_e4m3.0,
                            x_scale.0,
                            w_e4m3.0,
                            w_scale.0,
                            out.0,
                            m as u32,
                            w.n as u32,
                            k as u32,
                            w.n as u32,
                            1.0,
                            0.0,
                            self.stream,
                        )?;
                    }
                    Ok(())
                });
            }
        }
        self.linear_fp8_tiled(x, w_a, wscratch, out_a, m)?;
        self.linear_fp8_tiled(x, w_b, wscratch, out_b, m)
    }

    pub fn linear_fp8_tiled(
        &self,
        x: DevicePtr,
        w: &Fp8Linear,
        scratch: DevicePtr,
        out: DevicePtr,
        m: usize,
    ) -> Result<()> {
        if m == 1 && decode_pass() && self.k.fp8_gemv_m1.is_some() {
            return self.fp8_gemv_m1(x, w, out, w.n, 0);
        }
        if m <= BATCH_VERIFY_MAX_T && decode_pass() && self.k.fp8_gemv_m8.is_some() {
            return self.fp8_gemv_rows(x, w.k, w, out, w.n, m, w.n, 0);
        }
        // The kernel choice depends on the WEIGHT (N, K) and pass kind only, never on M: every
        // row of a given weight takes the same kernel whatever the chunking, so chunk invariance
        // holds by construction rather than by fused == cuBLAS bytewise. Decode passes returned
        // above. Replay passes (REPLAY_FUSED): every aligned shape, even when FP8_FUSED=1 is also
        // set, since at <= 128 rows the dequant copy of the weight dominates.
        let fused_here = (fp8_fused_all() && fused_wins(w.n, w.k))
            || (replay_fused_enabled()
                && replay_pass()
                && w.n.is_multiple_of(128)
                && w.k.is_multiple_of(32));
        if let Some(f) = self.k.fp8_fused
            && w.weight.0 != 0
            && !fp8_force_rowtile()
            && fp8_policy() == Fp8Policy::Pinned
            && fused_here
        {
            return prof(self, "dense/fused", || {
                f.linear(self.gpu, x, w.k, w, out, w.n, m, self.stream)
            });
        }
        let scratch_bytes = w.n * w.k * 2;
        if m >= 256
            && !fp8_force_rowtile()
            && w.weight.0 == 0
            && w.nvfp4.is_some()
            && self.k.nvfp4_to_mxfp8_128x4.is_some()
            && self.k.mxfp8_scratch.is_some()
        {
            let mut ran = false;
            prof(self, "dense/gemm", || {
                ran = self.try_linear_nvfp4_mxfp8(
                    x,
                    w.k,
                    w,
                    0,
                    w.n,
                    out,
                    w.n,
                    m,
                    Some((scratch, scratch_bytes)),
                )?;
                Ok(())
            })?;
            if ran {
                return Ok(());
            }
        }
        prof(self, "dense/dequant", || self.dequant(w, scratch))?;
        prof(self, "dense/gemm", || {
            if m > MM_TILE && !fp8_force_rowtile() {
                self.linear_bf16_policy_with_x_scratch(
                    x,
                    w.k,
                    scratch,
                    out,
                    w.n,
                    m,
                    w.n,
                    w.k,
                    Some((scratch, scratch_bytes)),
                )
            } else {
                self.linear_bf16_tiled(x, w.k, scratch, out, w.n, m, w.n, w.k)
            }
        })
    }

    /// Like [`Self::linear_fp8_tiled`], but when the fallback bf16 dequantization of `w` exceeds
    /// `scratch_bytes`, slices `w` along output rows (`n`) in multiples of 32 so oversized weights
    /// (`engram.wkv`, `mtp.0.main_proj`) fit inside a smaller shared `wscratch` buffer with
    /// bit-identical outputs.
    ///
    /// # Errors
    /// Returns an error if `scratch_bytes` cannot hold even 32 dequantized rows of `w` or if any
    /// underlying GPU launch fails.
    pub fn linear_fp8_tiled_capped(
        &self,
        x: DevicePtr,
        w: &Fp8Linear,
        scratch: DevicePtr,
        scratch_bytes: usize,
        out: DevicePtr,
        m: usize,
    ) -> Result<()> {
        if m == 1 && decode_pass() && self.k.fp8_gemv_m1.is_some() {
            return self.fp8_gemv_m1(x, w, out, w.n, 0);
        }
        if m <= BATCH_VERIFY_MAX_T && decode_pass() && self.k.fp8_gemv_m8.is_some() {
            return self.fp8_gemv_rows(x, w.k, w, out, w.n, m, w.n, 0);
        }
        let needed_bytes = w.n * w.k * 2;
        if needed_bytes <= scratch_bytes {
            return self.linear_fp8_tiled(x, w, scratch, out, m);
        }
        let fused_here = (fp8_fused_all() && fused_wins(w.n, w.k))
            || (replay_fused_enabled()
                && replay_pass()
                && w.n.is_multiple_of(128)
                && w.k.is_multiple_of(32));
        if let Some(f) = self.k.fp8_fused
            && w.weight.0 != 0
            && !fp8_force_rowtile()
            && fp8_policy() == Fp8Policy::Pinned
            && fused_here
        {
            return prof(self, "dense/fused", || {
                f.linear(self.gpu, x, w.k, w, out, w.n, m, self.stream)
            });
        }
        let row_bytes = w.k * 2;
        let raw_rows = scratch_bytes / row_bytes;
        let max_rows = if raw_rows >= 128 {
            raw_rows & !127usize
        } else {
            raw_rows & !31usize
        };
        ensure!(
            max_rows >= 32,
            "linear_fp8_tiled_capped: wscratch ({scratch_bytes} B) cannot hold 32 rows of k={}",
            w.k
        );
        let mut r0 = 0usize;
        while r0 < w.n {
            let rn = (w.n - r0).min(max_rows);
            let sub = w.row_slice(r0, rn)?;
            if m >= 256
                && !fp8_force_rowtile()
                && sub.weight.0 == 0
                && sub.nvfp4.is_some()
                && self.k.nvfp4_to_mxfp8_128x4.is_some()
                && self.k.mxfp8_scratch.is_some()
            {
                let mut ran = false;
                prof(self, "dense/gemm", || {
                    ran = self.try_linear_nvfp4_mxfp8(
                        x,
                        w.k,
                        w,
                        r0,
                        rn,
                        out.offset(r0 * 2),
                        w.n,
                        m,
                        Some((scratch, scratch_bytes)),
                    )?;
                    Ok(())
                })?;
                if ran {
                    r0 += rn;
                    continue;
                }
            }
            prof(self, "dense/dequant", || self.dequant(&sub, scratch))?;
            prof(self, "dense/gemm", || {
                if m > MM_TILE && !fp8_force_rowtile() {
                    self.linear_bf16_policy_with_x_scratch(
                        x,
                        w.k,
                        scratch,
                        out.offset(r0 * 2),
                        w.n,
                        m,
                        rn,
                        w.k,
                        Some((scratch, scratch_bytes)),
                    )
                } else {
                    self.linear_bf16_tiled(x, w.k, scratch, out.offset(r0 * 2), w.n, m, rn, w.k)
                }
            })?;
            r0 += rn;
        }
        Ok(())
    }

    /// Quantize `x` (strided `lda`) and `w` (contiguous `k`) on-the-fly from BF16 into OCP MXFP8
    /// inside `scratch_ptr[..scratch_bytes]` (optionally staging quantized activations in
    /// `x_scratch` after `w` is quantized when `x_scratch` is a dead transient dequant buffer)
    /// and execute Blackwell `cublaslt::mxfp8_gemm_block_scaled`.
    /// Returns `Ok(true)` if executed, `Ok(false)` if scratch cannot fit even 128 activation rows.
    #[allow(clippy::too_many_arguments)]
    fn try_linear_mxfp8_from_bf16(
        &self,
        quant_k: KernelHandle,
        scratch_ptr: DevicePtr,
        scratch_bytes: usize,
        x: DevicePtr,
        lda: usize,
        w: DevicePtr,
        out: DevicePtr,
        ldc: usize,
        m: usize,
        n: usize,
        k: usize,
        x_scratch: Option<(DevicePtr, usize)>,
    ) -> Result<bool> {
        if !lda.is_multiple_of(4)
            || lda < k
            || !ldc.is_multiple_of(8)
            || ldc < n
            || !x.0.is_multiple_of(8)
            || !w.0.is_multiple_of(8)
            || !out.0.is_multiple_of(16)
            || !scratch_ptr.0.is_multiple_of(256)
        {
            return Ok(false);
        }
        let align256 = |v: usize| (v + 255) & !255;
        let w_e4m3_bytes = align256(n * k);
        let w_scale_bytes = align256(spark_runtime::cublaslt::block_scale_padded_bytes(
            n as u32,
            k as u32,
            spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
        ));
        let w_total = w_e4m3_bytes + w_scale_bytes;
        if w_total > scratch_bytes {
            return Ok(false);
        }
        let rem_avail = scratch_bytes - w_total;
        let (x_e4m3, avail) = match x_scratch {
            Some((xp, xb))
                if xb > rem_avail
                    && xp.0 != 0
                    && xp.0.is_multiple_of(256)
                    && xp != scratch_ptr
                    && xp != x
                    && xp != out =>
            {
                (xp, xb)
            }
            _ => (scratch_ptr.offset(w_total), rem_avail),
        };
        let mut tile_m = m.min(8192);
        loop {
            let x_e4m3_sz = align256(tile_m * k);
            let x_scale = align256(spark_runtime::cublaslt::block_scale_padded_bytes(
                tile_m as u32,
                k as u32,
                spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
            ));
            if x_e4m3_sz + x_scale <= avail {
                break;
            }
            if tile_m <= 128 {
                return Ok(false);
            }
            tile_m = (tile_m / 2).max(128) & !127usize;
        }

        let w_e4m3 = scratch_ptr;
        let w_scale = scratch_ptr.offset(w_e4m3_bytes);
        self.launch_bf16_to_mxfp8(quant_k, w, w_e4m3, w_scale, n, k, k)?;

        let mut r = 0usize;
        while r < m {
            let tm = (m - r).min(tile_m);
            let x_scale = x_e4m3.offset(align256(tm * k));
            self.launch_bf16_to_mxfp8(quant_k, x.offset(r * lda * 2), x_e4m3, x_scale, tm, k, lda)?;
            spark_runtime::cublaslt::mxfp8_gemm_block_scaled(
                x_e4m3.0,
                x_scale.0,
                w_e4m3.0,
                w_scale.0,
                out.offset(r * ldc * 2).0,
                tm as u32,
                n as u32,
                k as u32,
                ldc as u32,
                1.0,
                0.0,
                self.stream,
            )?;
            r += tm;
        }
        Ok(true)
    }

    /// A bf16 GEMM with M > MM_TILE issued under [`fp8_policy`] (the FP8 dense row policy).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_policy(
        &self,
        x: DevicePtr,
        lda: usize,
        w: DevicePtr,
        out: DevicePtr,
        ldc: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.linear_bf16_policy_with_x_scratch(x, lda, w, out, ldc, m, n, k, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bf16_policy_with_x_scratch(
        &self,
        x: DevicePtr,
        lda: usize,
        w: DevicePtr,
        out: DevicePtr,
        ldc: usize,
        m: usize,
        n: usize,
        k: usize,
        x_scratch: Option<(DevicePtr, usize)>,
    ) -> Result<()> {
        if self.stream == self.gpu.default_stream()
            && m >= 256
            && n.is_multiple_of(128)
            && k.is_multiple_of(128)
            && lda.is_multiple_of(4)
            && lda >= k
            && ldc.is_multiple_of(8)
            && ldc >= n
            && x.0.is_multiple_of(8)
            && w.0.is_multiple_of(8)
            && out.0.is_multiple_of(16)
            && !decode_pass()
            && !replay_pass()
            && let Some(quant_k) = self.k.bf16_to_mxfp8_128x4
            && let Some((scratch_ptr, scratch_bytes)) = self.k.mxfp8_scratch
            && self.try_linear_mxfp8_from_bf16(
                quant_k,
                scratch_ptr,
                scratch_bytes,
                x,
                lda,
                w,
                out,
                ldc,
                m,
                n,
                k,
                x_scratch,
            )?
        {
            return Ok(());
        }
        let fm = fp8_fixed_m();
        match fp8_policy() {
            Fp8Policy::RowTile => self.linear_bf16_tiled(x, lda, w, out, ldc, m, n, k),
            Fp8Policy::Untiled => self.linear_bf16_strided(x, lda, w, out, ldc, m, n, k),
            Fp8Policy::FixedM => {
                self.linear_bf16_strided(x, lda, w, out, ldc, if fm >= m { fm } else { m }, n, k)
            }
            Fp8Policy::Pinned => gemm_act_weight_t_typed_pinned(
                x.0,
                lda as u32,
                w.0,
                out.0,
                ldc as u32,
                m as u32,
                n as u32,
                k as u32,
                GemmDtype::Bf16,
                GemmDtype::Bf16,
                NO_SPLIT_K,
                fm.max(MM_TILE * 32) as u32,
                self.stream,
            ),
        }
    }

    /// Quantize `w` on GPU from FP8 block-32 to block-16 NVFP4 (`E2M1` + `u8` block scale +
    /// `f32` row scale) and attach the device buffers to `w.nvfp4`.
    pub fn quantize_fp8_linear_to_nvfp4(
        &self,
        w: &mut Fp8Linear,
        track: &mut impl FnMut(DevicePtr),
    ) -> Result<()> {
        let kernel = self.k.nvfp4_quant.context(
            "nvfp4_quant kernel not loaded (set ATLAS_DSV41_NVFP4_SPINE=1 or shared_only)",
        )?;
        ensure!(
            w.k.is_multiple_of(16),
            "NVFP4 spine requires K % 16 == 0, got K = {}",
            w.k
        );
        let e2m1_bytes = w.n * (w.k / 2);
        let bscale_bytes = w.n * (w.k / 16);
        let rscale_bytes = w.n * 4;
        let e2m1 = self.gpu.alloc(e2m1_bytes.max(256))?;
        track(e2m1);
        let bscale = self.gpu.alloc(bscale_bytes.max(256))?;
        track(bscale);
        let rscale = self.gpu.alloc(rscale_bytes.max(256))?;
        track(rscale);

        KernelLaunch::new(self.gpu, kernel)
            .grid([w.n as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(w.weight)
            .arg_ptr(w.scale)
            .arg_ptr(e2m1)
            .arg_ptr(bscale)
            .arg_ptr(rscale)
            .arg_i32(w.n as i32)
            .arg_i32(w.k as i32)
            .launch(self.stream)?;

        w.nvfp4 = Some(Nvfp4SpineWeight {
            e2m1,
            bscale,
            rscale,
        });
        Ok(())
    }

    /// Quantize `[vocab, hidden]` BF16 LM head on GPU into per-row `FP8_E4M3` + `f32` row scales.
    pub fn quantize_head_to_fp8(
        &self,
        head_bf16: DevicePtr,
        vocab: usize,
        hidden: usize,
        track: &mut impl FnMut(DevicePtr),
    ) -> Result<Fp8HeadWeight> {
        let kernel = self
            .k
            .fp8_head_quant
            .context("fp8_head_quant not loaded (set ATLAS_DSV41_FP8_HEAD=1)")?;
        let fp8 = self.gpu.alloc((vocab * hidden).max(256))?;
        track(fp8);
        let rscale = self.gpu.alloc((vocab * 4).max(256))?;
        track(rscale);
        KernelLaunch::new(self.gpu, kernel)
            .grid([vocab as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(head_bf16)
            .arg_ptr(fp8)
            .arg_ptr(rscale)
            .arg_i32(vocab as i32)
            .arg_i32(hidden as i32)
            .launch(self.stream)?;
        Ok(Fp8HeadWeight {
            fp8,
            rscale,
            vocab,
            hidden,
        })
    }

    /// LM head projection (`[m, hidden] -> [m, vocab]`): dispatches to per-row `FP8_E4M3` GEMV
    /// (chunked in strips of `GEMV_MAX_M = 8` rows) when `head_fp8` is present
    /// (`ATLAS_DSV41_FP8_HEAD=1`), else `linear_bf16_tiled`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_head(
        &self,
        x: DevicePtr,
        head_bf16: DevicePtr,
        head_fp8: Option<Fp8HeadWeight>,
        out: DevicePtr,
        m: usize,
        vocab: usize,
        hidden: usize,
    ) -> Result<()> {
        if let (Some(fh), Some(kernel)) = (head_fp8, self.k.fp8_head_gemv_rows) {
            // M >= 9 with N_CTA=32 SMEM-cached TC: reads the 662 MiB FP8 head ONCE per <= 64-row
            // strip (4x less L2 activation traffic, zero split-K reduction).
            let pick_head_n32 = |chunk: usize| {
                if chunk <= 16 {
                    self.k.fp8_head_tc_n32_m16
                } else if chunk <= 32 {
                    self.k.fp8_head_tc_n32_m32
                } else {
                    self.k.fp8_head_tc_n32_m64
                }
            };
            if nvfp4_n32_enabled()
                && m > GEMV_MAX_M
                && hidden.is_multiple_of(64)
                && vocab >= 1536
                && Self::has_all_strip_kernels(m, 64, |c| pick_head_n32(c).is_some())
            {
                let mut row = 0;
                while row < m {
                    let chunk = (m - row).min(64);
                    let k_n32 = pick_head_n32(chunk)
                        .expect("head n32 strip kernel availability verified upfront");
                    KernelLaunch::new(self.gpu, k_n32)
                        .grid([(vocab as u32).div_ceil(32), 1, 1])
                        .block([128, 1, 1])
                        .arg_ptr(x.offset(row * hidden * 2))
                        .arg_i32(hidden as i32)
                        .arg_ptr(fh.fp8)
                        .arg_ptr(fh.rscale)
                        .arg_ptr(out.offset(row * vocab * 2))
                        .arg_i32(vocab as i32)
                        .arg_i32(vocab as i32)
                        .arg_i32(hidden as i32)
                        .arg_i32(chunk as i32)
                        .launch(self.stream)?;
                    row += chunk;
                }
                return Ok(());
            }
            // M in 8..=32 fallback: single-pass Split-K CTA Tensor Core reads the 662 MiB head ONCE.
            let tc_kernel = if (8..=MM_TILE).contains(&m) {
                self.k.fp8_head_tc_m16
            } else if (MM_TILE + 1..=2 * MM_TILE).contains(&m) {
                self.k.fp8_head_tc_m32
            } else {
                None
            };
            if hidden.is_multiple_of(64)
                && let Some(tc_kernel) = tc_kernel
            {
                return KernelLaunch::new(self.gpu, tc_kernel)
                    .grid([(vocab as u32).div_ceil(8), 1, 1])
                    .block([128, 1, 1])
                    .arg_ptr(x)
                    .arg_i32(hidden as i32)
                    .arg_ptr(fh.fp8)
                    .arg_ptr(fh.rscale)
                    .arg_ptr(out)
                    .arg_i32(vocab as i32)
                    .arg_i32(vocab as i32)
                    .arg_i32(hidden as i32)
                    .arg_i32(m as i32)
                    .launch(self.stream);
            }
            let mut row = 0;
            while row < m {
                let chunk = (m - row).min(GEMV_MAX_M);
                KernelLaunch::new(self.gpu, kernel)
                    .grid([(vocab as u32).div_ceil(GEMV_WARPS), 1, 1])
                    .block([32 * GEMV_WARPS, 1, 1])
                    .arg_ptr(x.offset(row * hidden * 2))
                    .arg_i32(hidden as i32)
                    .arg_ptr(fh.fp8)
                    .arg_ptr(fh.rscale)
                    .arg_ptr(out.offset(row * vocab * 2))
                    .arg_i32(vocab as i32)
                    .arg_i32(vocab as i32)
                    .arg_i32(hidden as i32)
                    .arg_i32(chunk as i32)
                    .launch(self.stream)?;
                row += chunk;
            }
            return Ok(());
        }
        ensure!(
            head_bf16.0 != 0,
            "linear_head: BF16 head weight was reclaimed without an active FP8 head kernel"
        );
        self.linear_bf16_tiled(x, hidden, head_bf16, out, vocab, m, vocab, hidden)
    }

    #[allow(clippy::too_many_arguments)]
    fn nvfp4_gemv_rows_inner(
        &self,
        kernel: KernelHandle,
        x: DevicePtr,
        ldx: usize,
        nv: Nvfp4SpineWeight,
        w: &Fp8Linear,
        out: DevicePtr,
        ldo: usize,
        m: usize,
        n_per_group: usize,
        x_group_stride: usize,
    ) -> Result<()> {
        KernelLaunch::new(self.gpu, kernel)
            .grid([(w.n as u32).div_ceil(GEMV_WARPS), 1, 1])
            .block([32 * GEMV_WARPS, 1, 1])
            .arg_ptr(x)
            .arg_i32(ldx as i32)
            .arg_ptr(nv.e2m1)
            .arg_ptr(nv.bscale)
            .arg_ptr(nv.rscale)
            .arg_ptr(out)
            .arg_i32(ldo as i32)
            .arg_i32(w.n as i32)
            .arg_i32(w.k as i32)
            .arg_i32(m as i32)
            .arg_i32(n_per_group as i32)
            .arg_i32(x_group_stride as i32)
            .launch(self.stream)
    }

    /// Fused NVFP4 shared expert `swiglu(x @ w1^T, x @ w3^T, limit)` for decode/verify passes
    /// (`1 <= m <= BATCH_VERIFY_MAX_T`). Returns `Ok(true)` if dispatched, `Ok(false)` if the
    /// caller should run the unfused `w1` + `w3` + `swiglu` path.
    pub fn nvfp4_shared_swiglu(
        &self,
        x: DevicePtr,
        w1: &Fp8Linear,
        w3: &Fp8Linear,
        out: DevicePtr,
        m: usize,
        limit: f32,
    ) -> Result<bool> {
        if !decode_pass() || !(1..=BATCH_VERIFY_MAX_T).contains(&m) || w1.n != w3.n || w1.k != w3.k
        {
            return Ok(false);
        }
        let (Some(nv1), Some(nv3)) = (w1.nvfp4, w3.nvfp4) else {
            return Ok(false);
        };
        if m == 1
            && w1.k.is_multiple_of(32)
            && let Some(kernel) = self.k.nvfp4_shared_swiglu_m1
        {
            KernelLaunch::new(self.gpu, kernel)
                .grid([(w1.n as u32).div_ceil(4), 1, 1])
                .block([128, 1, 1])
                .arg_ptr(x)
                .arg_ptr(nv1.e2m1)
                .arg_ptr(nv1.bscale)
                .arg_ptr(nv1.rscale)
                .arg_ptr(nv3.e2m1)
                .arg_ptr(nv3.bscale)
                .arg_ptr(nv3.rscale)
                .arg_ptr(out)
                .arg_i32(w1.n as i32)
                .arg_i32(w1.k as i32)
                .arg_f32(limit)
                .launch(self.stream)?;
            return Ok(true);
        }
        if m >= 2 && w1.k.is_multiple_of(128) && self.k.nvfp4_shared_swiglu_tc_m8.is_some() {
            // M >= 9 with N >= 1536: high-reuse N_CTA=32 SMEM-cached TC (<= 64 rows per pass).
            let pick_swiglu_n32 = |chunk: usize| {
                if chunk <= 16 {
                    self.k.nvfp4_shared_swiglu_tc_n32_m16
                } else if chunk <= 32 {
                    self.k.nvfp4_shared_swiglu_tc_n32_m32
                } else {
                    self.k.nvfp4_shared_swiglu_tc_n32_m64
                }
            };
            if nvfp4_n32_enabled()
                && m > GEMV_MAX_M
                && w1.n >= 1536
                && Self::has_all_strip_kernels(m, 64, |c| pick_swiglu_n32(c).is_some())
            {
                let mut row = 0;
                while row < m {
                    let chunk = (m - row).min(64);
                    let k_n32 = pick_swiglu_n32(chunk)
                        .expect("swiglu n32 strip kernel availability verified upfront");
                    KernelLaunch::new(self.gpu, k_n32)
                        .grid([(w1.n as u32).div_ceil(32), 1, 1])
                        .block([128, 1, 1])
                        .arg_ptr(x.offset(row * w1.k * 2))
                        .arg_i32(w1.k as i32)
                        .arg_ptr(nv1.e2m1)
                        .arg_ptr(nv1.bscale)
                        .arg_ptr(nv1.rscale)
                        .arg_ptr(nv3.e2m1)
                        .arg_ptr(nv3.bscale)
                        .arg_ptr(nv3.rscale)
                        .arg_ptr(out.offset(row * w1.n * 2))
                        .arg_i32(w1.n as i32)
                        .arg_i32(w1.n as i32)
                        .arg_i32(w1.k as i32)
                        .arg_i32(chunk as i32)
                        .arg_f32(limit)
                        .launch(self.stream)?;
                    row += chunk;
                }
                return Ok(true);
            }
            let pick_swiglu_tc = |chunk: usize| {
                if chunk <= GEMV_MAX_M {
                    self.k.nvfp4_shared_swiglu_tc_m8
                } else if chunk <= MM_TILE {
                    self.k.nvfp4_shared_swiglu_tc_m16
                } else {
                    self.k.nvfp4_shared_swiglu_tc_m32
                }
            };
            if !Self::has_all_strip_kernels(m, 2 * MM_TILE, |c| pick_swiglu_tc(c).is_some()) {
                return Ok(false);
            }
            let mut row = 0;
            while row < m {
                let chunk = (m - row).min(2 * MM_TILE);
                let kernel = pick_swiglu_tc(chunk)
                    .expect("swiglu tc strip kernel availability verified upfront");
                KernelLaunch::new(self.gpu, kernel)
                    .grid([(w1.n as u32).div_ceil(8), 1, 1])
                    .block([128, 1, 1])
                    .arg_ptr(x.offset(row * w1.k * 2))
                    .arg_i32(w1.k as i32)
                    .arg_ptr(nv1.e2m1)
                    .arg_ptr(nv1.bscale)
                    .arg_ptr(nv1.rscale)
                    .arg_ptr(nv3.e2m1)
                    .arg_ptr(nv3.bscale)
                    .arg_ptr(nv3.rscale)
                    .arg_ptr(out.offset(row * w1.n * 2))
                    .arg_i32(w1.n as i32)
                    .arg_i32(w1.n as i32)
                    .arg_i32(w1.k as i32)
                    .arg_i32(chunk as i32)
                    .arg_f32(limit)
                    .launch(self.stream)?;
                row += chunk;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// `out[n] = x_g . dequant(w)[n]` for ONE activation row, reading the fp8 weight directly
    /// (`dsv41_decode.cu`) or its block-16 NVFP4 shadow when `ATLAS_DSV41_NVFP4_SPINE=1`.
    /// Row n uses activation group `n / n_per_group`, which starts `x_group_stride` elements
    /// after the previous one (0 for a plain linear).
    pub fn fp8_gemv_m1(
        &self,
        x: DevicePtr,
        w: &Fp8Linear,
        out: DevicePtr,
        n_per_group: usize,
        x_group_stride: usize,
    ) -> Result<()> {
        if let Some(nv) = w.nvfp4 {
            if w.k.is_multiple_of(32)
                && x_group_stride.is_multiple_of(8)
                && let Some(kernel) = self.k.nvfp4_gemv_m1
            {
                return KernelLaunch::new(self.gpu, kernel)
                    .grid([(w.n as u32).div_ceil(4), 1, 1])
                    .block([128, 1, 1])
                    .arg_ptr(x)
                    .arg_ptr(nv.e2m1)
                    .arg_ptr(nv.bscale)
                    .arg_ptr(nv.rscale)
                    .arg_ptr(out)
                    .arg_i32(w.n as i32)
                    .arg_i32(w.k as i32)
                    .arg_i32(n_per_group as i32)
                    .arg_i32(x_group_stride as i32)
                    .launch(self.stream);
            }
            if let Some(kernel) = self.k.nvfp4_gemv_rows {
                return self.nvfp4_gemv_rows_inner(
                    kernel,
                    x,
                    w.k,
                    nv,
                    w,
                    out,
                    w.n,
                    1,
                    n_per_group,
                    x_group_stride,
                );
            }
        }
        let kernel = self.k.fp8_gemv_m1.context("fp8 GEMV not loaded")?;
        ensure!(
            w.k.is_multiple_of(16) && (n_per_group == w.n || n_per_group.is_multiple_of(32)),
            "fp8 GEMV extents: n {} k {} group {n_per_group}",
            w.n,
            w.k
        );
        KernelLaunch::new(self.gpu, kernel)
            .grid([(w.n as u32).div_ceil(GEMV_WARPS), 1, 1])
            .block([32 * GEMV_WARPS, 1, 1])
            .arg_ptr(x)
            .arg_ptr(w.weight)
            .arg_ptr(w.scale)
            .arg_ptr(out)
            .arg_u32(w.n as u32)
            .arg_u32(w.k as u32)
            .arg_u32(n_per_group as u32)
            .arg_u32(x_group_stride as u32)
            .launch(self.stream)
    }

    /// [`Self::fp8_gemv_m1`] for `m` (`1..=2*MM_TILE`) activation rows `ldx` elements apart, writing
    /// output rows `ldo` apart. NVFP4 dispatches to Split-K CTA Tensor Core (`m16n8k16`) reading
    /// weights ONCE per `<= 16`-row strip; native FP8 strip-mines `fp8_gemv_m8` in chunks of `<= 8`.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_gemv_rows(
        &self,
        x: DevicePtr,
        ldx: usize,
        w: &Fp8Linear,
        out: DevicePtr,
        ldo: usize,
        m: usize,
        n_per_group: usize,
        x_group_stride: usize,
    ) -> Result<()> {
        ensure!(
            (1..=BATCH_VERIFY_MAX_T).contains(&m),
            "small-M GEMV: m = {m}"
        );
        if let Some(nv) = w.nvfp4 {
            if m == 1 && ldx == w.k && ldo == w.n {
                return self.fp8_gemv_m1(x, w, out, n_per_group, x_group_stride);
            }
            let tc_aligned = w.k.is_multiple_of(128)
                && (n_per_group == w.n || n_per_group.is_multiple_of(8))
                && ldx.is_multiple_of(2)
                && x_group_stride.is_multiple_of(2);
            if m >= 2 && tc_aligned && self.k.nvfp4_tc_m8.is_some() {
                // High-reuse N_CTA=32 SMEM-cached TC (4x less L2 activation traffic, zero split-K)
                // for M >= 9 and large N >= 1536 (wq_b, wo_a, wo_b, shared.w2).
                let n32_aligned = nvfp4_n32_enabled()
                    && m > GEMV_MAX_M
                    && w.n >= 1536
                    && (n_per_group == w.n || n_per_group.is_multiple_of(32))
                    && ldx.is_multiple_of(8)
                    && x_group_stride.is_multiple_of(8);
                let pick_nvfp4_n32 = |chunk: usize| {
                    if chunk <= 16 {
                        self.k.nvfp4_tc_n32_m16
                    } else if chunk <= 32 {
                        self.k.nvfp4_tc_n32_m32
                    } else {
                        self.k.nvfp4_tc_n32_m64
                    }
                };
                if n32_aligned
                    && Self::has_all_strip_kernels(m, 64, |c| pick_nvfp4_n32(c).is_some())
                {
                    let mut row = 0;
                    while row < m {
                        let chunk = (m - row).min(64);
                        let k_n32 = pick_nvfp4_n32(chunk)
                            .expect("nvfp4 n32 strip kernel availability verified upfront");
                        KernelLaunch::new(self.gpu, k_n32)
                            .grid([(w.n as u32).div_ceil(32), 1, 1])
                            .block([128, 1, 1])
                            .arg_ptr(x.offset(row * ldx * 2))
                            .arg_i32(ldx as i32)
                            .arg_ptr(nv.e2m1)
                            .arg_ptr(nv.bscale)
                            .arg_ptr(nv.rscale)
                            .arg_ptr(out.offset(row * ldo * 2))
                            .arg_i32(ldo as i32)
                            .arg_i32(w.n as i32)
                            .arg_i32(w.k as i32)
                            .arg_i32(chunk as i32)
                            .arg_i32(n_per_group as i32)
                            .arg_i32(x_group_stride as i32)
                            .launch(self.stream)?;
                        row += chunk;
                    }
                    return Ok(());
                }
                let pick_nvfp4_tc = |chunk: usize| {
                    if chunk <= GEMV_MAX_M {
                        self.k.nvfp4_tc_m8.map(|k| (k, 256u32))
                    } else if chunk <= MM_TILE {
                        self.k.nvfp4_tc_m16.map(|k| (k, 128u32))
                    } else {
                        self.k.nvfp4_tc_m32.map(|k| (k, 128u32))
                    }
                };
                if Self::has_all_strip_kernels(m, 2 * MM_TILE, |c| pick_nvfp4_tc(c).is_some()) {
                    let mut row = 0;
                    while row < m {
                        let chunk = (m - row).min(2 * MM_TILE);
                        let (kernel, block) = pick_nvfp4_tc(chunk)
                            .expect("nvfp4 tc strip kernel availability verified upfront");
                        KernelLaunch::new(self.gpu, kernel)
                            .grid([(w.n as u32).div_ceil(8), 1, 1])
                            .block([block, 1, 1])
                            .arg_ptr(x.offset(row * ldx * 2))
                            .arg_i32(ldx as i32)
                            .arg_ptr(nv.e2m1)
                            .arg_ptr(nv.bscale)
                            .arg_ptr(nv.rscale)
                            .arg_ptr(out.offset(row * ldo * 2))
                            .arg_i32(ldo as i32)
                            .arg_i32(w.n as i32)
                            .arg_i32(w.k as i32)
                            .arg_i32(chunk as i32)
                            .arg_i32(n_per_group as i32)
                            .arg_i32(x_group_stride as i32)
                            .launch(self.stream)?;
                        row += chunk;
                    }
                    return Ok(());
                }
            }
            if let Some(kernel) = self.k.nvfp4_gemv_rows {
                let mut row = 0;
                while row < m {
                    let chunk = (m - row).min(GEMV_MAX_M);
                    self.nvfp4_gemv_rows_inner(
                        kernel,
                        x.offset(row * ldx * 2),
                        ldx,
                        nv,
                        w,
                        out.offset(row * ldo * 2),
                        ldo,
                        chunk,
                        n_per_group,
                        x_group_stride,
                    )?;
                    row += chunk;
                }
                return Ok(());
            }
        }
        let kernel = self.k.fp8_gemv_m8.context("small-M fp8 GEMV not loaded")?;
        ensure!(
            w.k.is_multiple_of(16) && (n_per_group == w.n || n_per_group.is_multiple_of(32)),
            "fp8 GEMV extents: n {} k {} group {n_per_group}",
            w.n,
            w.k
        );
        ensure!(
            ldx.is_multiple_of(8),
            "fp8 GEMV: x row stride {ldx} must keep 16-byte alignment"
        );
        let mut row = 0;
        while row < m {
            let chunk = (m - row).min(GEMV_MAX_M);
            KernelLaunch::new(self.gpu, kernel)
                .grid([(w.n as u32).div_ceil(GEMV_WARPS), 1, 1])
                .block([32 * GEMV_WARPS, 1, 1])
                .arg_ptr(x.offset(row * ldx * 2))
                .arg_ptr(w.weight)
                .arg_ptr(w.scale)
                .arg_ptr(out.offset(row * ldo * 2))
                .arg_u32(w.n as u32)
                .arg_u32(w.k as u32)
                .arg_u32(n_per_group as u32)
                .arg_u32(x_group_stride as u32)
                .arg_u32(chunk as u32)
                .arg_u32(ldx as u32)
                .arg_u32(ldo as u32)
                .launch(self.stream)?;
            row += chunk;
        }
        Ok(())
    }

    /// `pos[i] = *dstart + i`, `wpos[i, j] = *dstart + i - (window-1) + j` (-1 below 0), for the
    /// pass's `t` rows: the device form of the host `window_positions` upload (graph replay).
    pub fn decode_positions(
        &self,
        dstart: DevicePtr,
        pos: DevicePtr,
        wpos: DevicePtr,
        t: usize,
        window: usize,
    ) -> Result<()> {
        KernelLaunch::new(self.gpu, self.k.decode_positions)
            .grid([t as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(dstart)
            .arg_ptr(pos)
            .arg_ptr(wpos)
            .arg_i32(window as i32)
            .launch(self.stream)
    }

    /// `ring[(*dstart + i) % ring_n] = kv[i]` for `t` rows of `row_elems` bf16 (graph replay).
    pub fn ring_write(
        &self,
        kv: DevicePtr,
        ring: DevicePtr,
        dstart: DevicePtr,
        t: usize,
        ring_n: usize,
        row_elems: usize,
    ) -> Result<()> {
        ensure!(
            row_elems.is_multiple_of(8),
            "ring_write: row of {row_elems} elements"
        );
        KernelLaunch::new(self.gpu, self.k.ring_write)
            .grid([t as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(kv)
            .arg_ptr(ring)
            .arg_ptr(dstart)
            .arg_i32(ring_n as i32)
            .arg_i32(row_elems as i32)
            .launch(self.stream)
    }

    /// Dequantize `w` to bf16 into `scratch` (at least `w.n * w.k * 2` bytes).
    /// When the source FP8 spine was reclaimed (`w.weight == 0`), dequantizes from `w.nvfp4`.
    pub fn dequant(&self, w: &Fp8Linear, scratch: DevicePtr) -> Result<()> {
        if w.weight.0 == 0
            && let (Some(nv), Some(kernel)) = (w.nvfp4, self.k.nvfp4_dequant)
        {
            let blocks = w.n * (w.k / 16);
            return KernelLaunch::new(self.gpu, kernel)
                .grid([grid_1d(blocks)?, 1, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(nv.e2m1)
                .arg_ptr(nv.bscale)
                .arg_ptr(nv.rscale)
                .arg_ptr(scratch)
                .arg_i32(w.n as i32)
                .arg_i32(w.k as i32)
                .launch(self.stream);
        }
        KernelLaunch::new(self.gpu, self.k.dequant)
            .grid([div_ceil(w.k as u32, BLOCK), w.n as u32, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(w.weight)
            .arg_ptr(w.scale)
            .arg_ptr(scratch)
            .arg_u32(w.n as u32)
            .arg_u32(w.k as u32)
            .launch(self.stream)
    }

    /// `out[m, w.n] = x[m, w.k] @ dequant(w)^T` through a transient bf16 copy of `w`.
    pub fn linear_fp8(
        &self,
        x: DevicePtr,
        w: &Fp8Linear,
        scratch: DevicePtr,
        out: DevicePtr,
        m: usize,
    ) -> Result<()> {
        self.dequant(w, scratch)?;
        self.linear_bf16(x, scratch, out, m, w.n, w.k)
    }
}

/// `hc_{attn,ffn}_{fn,scale,base}`: fp32 [24, HC*D], [3], [24].
#[derive(Clone, Copy, Debug)]
pub struct HcParams {
    pub func: DevicePtr,
    pub scale: DevicePtr,
    pub base: DevicePtr,
}

impl HcParams {
    /// `prefix` is `layers.N.hc_attn` or `layers.N.hc_ffn`.
    pub fn load(store: &WeightStore, prefix: &str, hc: usize, d: usize) -> Result<Self> {
        let nmix = (2 + hc) * hc;
        Ok(Self {
            func: f32_tensor(store, &format!("{prefix}_fn"), &[nmix, hc * d])?,
            scale: f32_tensor(store, &format!("{prefix}_scale"), &[3])?,
            base: f32_tensor(store, &format!("{prefix}_base"), &[nmix])?,
        })
    }
}

/// A tensor that MUST be fp32 in the store with this exact shape — no silent bf16 cast.
///
/// This exists because `dense_auto` converts an fp32 tensor to bf16. For the router bias
/// (mean ~9.8, std 0.036) that rounds to steps of 0.0625 — larger than the spread that
/// decides routing. fp32 tensors are consumed as fp32 here, always.
pub fn f32_tensor(store: &WeightStore, name: &str, shape: &[usize]) -> Result<DevicePtr> {
    let t = store.get(name)?;
    ensure!(
        t.dtype == WeightDtype::FP32,
        "{name}: expected F32, got {:?}",
        t.dtype
    );
    ensure!(
        t.shape == shape,
        "{name}: expected shape {shape:?}, got {:?}",
        t.shape
    );
    Ok(t.ptr)
}

/// A bf16 tensor with an exact shape.
pub fn bf16_tensor(store: &WeightStore, name: &str, shape: &[usize]) -> Result<DevicePtr> {
    let t = store.get(name)?;
    ensure!(
        t.dtype == WeightDtype::BF16,
        "{name}: expected BF16, got {:?}",
        t.dtype
    );
    ensure!(
        t.shape == shape,
        "{name}: expected shape {shape:?}, got {:?}",
        t.shape
    );
    Ok(t.ptr)
}

/// Block-16 NVFP4 (`E2M1` + `u8` block scale + `f32` row scale) shadow of an [`Fp8Linear`]
/// for decode/verify GEMV (`ATLAS_DSV41_NVFP4_SPINE=1`).
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4SpineWeight {
    pub e2m1: DevicePtr,
    pub bscale: DevicePtr,
    pub rscale: DevicePtr,
}

/// An FP8 e4m3 weight `[n, k]` with UE8M0 block-32 scales `[ceil(n/32), ceil(k/32)]`.
#[derive(Clone, Copy, Debug)]
pub struct Fp8Linear {
    pub weight: DevicePtr,
    pub scale: DevicePtr,
    pub n: usize,
    pub k: usize,
    pub nvfp4: Option<Nvfp4SpineWeight>,
}

impl Fp8Linear {
    /// Returns a contiguous row slice `[row_start .. row_start + row_count, k]` of this linear.
    ///
    /// `row_start` must be a multiple of 32 (FP8 block-32 scale alignment), and `row_count` must
    /// either be a multiple of 32 or reach `self.n`.
    ///
    /// # Errors
    /// Returns an error if alignment or bounds checks fail.
    pub fn row_slice(&self, row_start: usize, row_count: usize) -> Result<Self> {
        ensure!(
            row_start.is_multiple_of(32),
            "Fp8Linear::row_slice: row_start {row_start} must be a multiple of 32"
        );
        ensure!(
            row_count > 0 && row_start + row_count <= self.n,
            "Fp8Linear::row_slice: [{row_start}..+{row_count}] out of bounds for n={}",
            self.n
        );
        ensure!(
            row_count.is_multiple_of(32) || row_start + row_count == self.n,
            "Fp8Linear::row_slice: row_count {row_count} must be a multiple of 32 unless reaching n={}",
            self.n
        );
        let weight = if self.weight.0 != 0 {
            self.weight.offset(row_start * self.k)
        } else {
            DevicePtr(0)
        };
        let scale = if self.scale.0 != 0 {
            self.scale.offset((row_start / 32) * self.k.div_ceil(32))
        } else {
            DevicePtr(0)
        };
        let nvfp4 = self.nvfp4.map(|nv| Nvfp4SpineWeight {
            e2m1: nv.e2m1.offset(row_start * (self.k / 2)),
            bscale: nv.bscale.offset(row_start * (self.k / 16)),
            rscale: nv.rscale.offset(row_start * 4),
        });
        Ok(Self {
            weight,
            scale,
            n: row_count,
            k: self.k,
            nvfp4,
        })
    }

    /// `prefix` is e.g. `layers.2.attn.wq_a` (reads `.weight` and `.scale`).
    pub fn load(store: &WeightStore, prefix: &str, n: usize, k: usize) -> Result<Self> {
        let w = store.get(&format!("{prefix}.weight"))?;
        let s = store.get(&format!("{prefix}.scale"))?;
        ensure!(
            w.dtype == WeightDtype::FP8E4M3,
            "{prefix}.weight: expected F8_E4M3, got {:?}",
            w.dtype
        );
        ensure!(
            w.shape == [n, k],
            "{prefix}.weight: expected [{n}, {k}], got {:?}",
            w.shape
        );
        ensure!(
            s.dtype == WeightDtype::FP8E8M0,
            "{prefix}.scale: expected F8_E8M0, got {:?}",
            s.dtype
        );
        let want = [n.div_ceil(32), k.div_ceil(32)];
        ensure!(
            s.shape == want,
            "{prefix}.scale: expected block-32 scales {want:?}, got {:?} (a different block size \
             would dequantize every weight with the wrong scale)",
            s.shape
        );
        Ok(Self {
            weight: w.ptr,
            scale: s.ptr,
            n,
            k,
            nvfp4: None,
        })
    }

    pub fn bf16_bytes(&self) -> usize {
        self.n * self.k * 2
    }
}

/// One RoPE table: `cos`/`sin` fp32 `[positions, half]` on the device.
#[derive(Clone, Copy, Debug)]
pub struct RopeTable {
    pub cos: DevicePtr,
    pub sin: DevicePtr,
    pub half: usize,
    pub positions: usize,
}

/// RoPE / YaRN frequency parameters (matching the external Python reference's `precompute_freqs_cis`).
#[derive(Clone, Copy, Debug)]
pub struct RopeSpec {
    pub dim: usize,
    pub original_seq_len: usize,
    pub base: f64,
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

impl RopeSpec {
    /// Port of the external Python reference's `precompute_freqs_cis` (YaRN when
    /// `original_seq_len > 0`), returning per-pair inverse frequencies in fp32 as torch forms them.
    pub fn inv_freqs(&self) -> Vec<f32> {
        let dim = self.dim;
        // freqs = 1.0 / (base ** (arange(0, dim, 2, float32) / dim))  -- fp32 torch ops
        let mut f: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| {
                let e = (i as f32) / (dim as f32);
                1.0f32 / (self.base as f32).powf(e)
            })
            .collect();
        if self.original_seq_len > 0 {
            let corrected = |rot: f64| {
                dim as f64
                    * (self.original_seq_len as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * self.base.ln())
            };
            let low = corrected(self.beta_fast).floor().max(0.0);
            let high = corrected(self.beta_slow).ceil().min(dim as f64 - 1.0);
            let span = (high - low).max(1e-3) as f32;
            for (j, v) in f.iter_mut().enumerate() {
                let ramp = ((j as f32 - low as f32) / span).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                *v = *v / self.factor as f32 * (1.0 - smooth) + *v * smooth;
            }
        }
        f
    }

    /// Upload `[positions, dim/2]` cos and sin tables.
    pub fn upload(&self, gpu: &dyn GpuBackend, positions: usize) -> Result<RopeTable> {
        let inv = self.inv_freqs();
        let half = inv.len();
        let mut cos = Vec::with_capacity(positions * half);
        let mut sin = Vec::with_capacity(positions * half);
        for p in 0..positions {
            for &w in &inv {
                // torch.outer(arange(seqlen), freqs): the int position is promoted to fp32
                // and multiplied in fp32; polar() then takes cos/sin of that fp32 angle.
                let a = (p as f32) * w;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        struct PairGuard<'a> {
            gpu: &'a dyn GpuBackend,
            c: Option<DevicePtr>,
            s: Option<DevicePtr>,
        }
        impl Drop for PairGuard<'_> {
            fn drop(&mut self) {
                for p in [self.s.take(), self.c.take()].into_iter().flatten() {
                    if let Err(e) = self.gpu.free(p) {
                        tracing::warn!("RopeSpec::upload cleanup: freeing {:#x} failed: {e}", p.0);
                    }
                }
            }
        }
        let bytes = positions * half * 4;
        let c = gpu.alloc(bytes)?;
        let mut guard = PairGuard {
            gpu,
            c: Some(c),
            s: None,
        };
        let s = gpu.alloc(bytes)?;
        guard.s = Some(s);
        gpu.copy_h2d(bytemuck_f32(&cos), c)?;
        gpu.copy_h2d(bytemuck_f32(&sin), s)?;
        Ok(RopeTable {
            cos: guard.c.take().expect("cos guard armed"),
            sin: guard.s.take().expect("sin guard armed"),
            half,
            positions,
        })
    }
}

pub fn bytemuck_f32(v: &[f32]) -> &[u8] {
    // SAFETY: `v` is a valid shared slice of `f32`, so `v.as_ptr()` is non-null, aligned for `u8`
    // (alignment 1), and valid for reads of `size_of_val(v)` (<= `isize::MAX`) initialized bytes
    // within a single allocated object. `f32` has no padding bytes, every byte pattern is valid
    // `u8`, and the memory is immutable for the returned lifetime tied to `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub fn bytemuck_i32(v: &[i32]) -> &[u8] {
    // SAFETY: `v` is a valid shared slice of `i32`, so `v.as_ptr()` is non-null, aligned for `u8`
    // (alignment 1), and valid for reads of `size_of_val(v)` (<= `isize::MAX`) initialized bytes
    // within a single allocated object. `i32` has no padding bytes, every byte pattern is valid
    // `u8`, and the memory is immutable for the returned lifetime tied to `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub fn bytemuck_u32(v: &[u32]) -> &[u8] {
    // SAFETY: `v` is a valid shared slice of `u32`, so `v.as_ptr()` is non-null, aligned for `u8`
    // (alignment 1), and valid for reads of `size_of_val(v)` (<= `isize::MAX`) initialized bytes
    // within a single allocated object. `u32` has no padding bytes, every byte pattern is valid
    // `u8`, and the memory is immutable for the returned lifetime tied to `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel table is Copy and has no owner that could free a buffer, so building it must
    /// allocate NOTHING (it once allocated the split hc_mixes scratch on every load: a per-load
    /// leak caught by drop tests). Loaded twice with every decode path on.
    #[test]
    fn loading_the_kernel_table_allocates_nothing() {
        let gpu = spark_runtime::gpu::mock::MockGpuBackend::new();
        let flags = KernelLoadFlags {
            hc_fused: true,
            hc_fused_v3: false,
            hc_mixes_v2: false,
            dense_gemv: true,
            dense_gemv_small_m: true,
            hc_split: true,
            fp8_fused: false,
            nvfp4_spine: false,
            fp8_head: false,
            fp8_embed: false,
        };
        let before = gpu.alloc_count();
        let k1 = Dsv41Kernels::load_with_flags(&gpu, flags).expect("load");
        let k2 = Dsv41Kernels::load_with_flags(&gpu, flags).expect("load");
        assert!(
            k1.hc_split.is_some() && k2.hc_split.is_some(),
            "the split path must be loaded for this test to mean anything"
        );
        assert!(
            k1.fp8_gemv_m1.is_some() && k2.fp8_gemv_m1.is_some(),
            "the decode dense GEMV path must be loaded"
        );
        assert_eq!(
            gpu.alloc_count(),
            before,
            "Dsv41Kernels::load allocated device memory it can never free"
        );
        // Control: the counter does see an allocation.
        let p = gpu.alloc(HC_RAW_BYTES).expect("alloc");
        assert_eq!(
            gpu.alloc_count(),
            before + 1,
            "the mock's counter is not counting"
        );
        gpu.free(p).expect("free");
    }

    /// The two tables must differ, and only YaRN may bend the low frequencies.
    ///
    /// The control is built in: the non-YaRN spec must leave `inv_freqs` at the plain
    /// `base^(-i/dim)` curve, and the YaRN spec must NOT. A port that ignored
    /// `original_seq_len` would pass the first assertion and fail the second.
    #[test]
    fn yarn_bends_only_the_compressed_table() {
        let w = RopeSpec {
            dim: 64,
            original_seq_len: 0,
            base: 10000.0,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        let c = RopeSpec {
            original_seq_len: 65536,
            base: 160000.0,
            ..w
        };
        let fw = w.inv_freqs();
        for (i, v) in fw.iter().enumerate() {
            let plain = 1.0f32 / 10000f32.powf((2 * i) as f32 / 64.0);
            assert_eq!(*v, plain, "freqs_w pair {i} must be plain RoPE");
        }
        let fc = c.inv_freqs();
        let plain_c: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 160000f32.powf((2 * i) as f32 / 64.0))
            .collect();
        assert_eq!(
            fc[0], plain_c[0],
            "the highest frequency is left alone by YaRN"
        );
        assert!(
            (fc[31] - plain_c[31] / 16.0).abs() <= plain_c[31] * 1e-6,
            "the lowest frequency is divided by the YaRN factor: {} vs {}",
            fc[31],
            plain_c[31] / 16.0
        );
        assert_ne!(fc, plain_c, "freqs_c must NOT be plain RoPE");
    }

    #[test]
    fn nvfp4_spine_mode_parses_all_variants() {
        assert_eq!(Nvfp4SpineMode::from_env_value(None), Nvfp4SpineMode::Off);
        assert_eq!(
            Nvfp4SpineMode::from_env_value(Some("0")),
            Nvfp4SpineMode::Off
        );
        assert_eq!(
            Nvfp4SpineMode::from_env_value(Some("off")),
            Nvfp4SpineMode::Off
        );
        assert_eq!(
            Nvfp4SpineMode::from_env_value(Some("shared_only")),
            Nvfp4SpineMode::SharedOnly
        );
        assert_eq!(
            Nvfp4SpineMode::from_env_value(Some("shared")),
            Nvfp4SpineMode::SharedOnly
        );
        assert_eq!(
            Nvfp4SpineMode::from_env_value(Some("attn_only")),
            Nvfp4SpineMode::AttnOnly
        );
        assert_eq!(
            Nvfp4SpineMode::from_env_value(Some("ATTN_ONLY")),
            Nvfp4SpineMode::AttnOnly
        );
        assert_eq!(
            Nvfp4SpineMode::from_env_value(Some("attn")),
            Nvfp4SpineMode::AttnOnly
        );
        assert_eq!(
            Nvfp4SpineMode::from_env_value(Some("1")),
            Nvfp4SpineMode::All
        );
        assert_eq!(
            Nvfp4SpineMode::from_env_value(Some("all")),
            Nvfp4SpineMode::All
        );
    }

    #[test]
    fn fp8_linear_row_slice_offsets_fp8_and_nvfp4() {
        let base = Fp8Linear {
            weight: DevicePtr(0x10_0000),
            scale: DevicePtr(0x20_0000),
            n: 25_600,
            k: 6_144,
            nvfp4: Some(Nvfp4SpineWeight {
                e2m1: DevicePtr(0x30_0000),
                bscale: DevicePtr(0x40_0000),
                rscale: DevicePtr(0x50_0000),
            }),
        };
        let s = base.row_slice(5_120, 5_120).expect("aligned slice");
        assert_eq!(s.n, 5_120);
        assert_eq!(s.k, 6_144);
        assert_eq!(s.weight.0, 0x10_0000 + (5_120 * 6_144) as u64);
        assert_eq!(s.scale.0, 0x20_0000 + ((5_120 / 32) * (6_144 / 32)) as u64);
        let nv = s.nvfp4.expect("nvfp4 preserved");
        assert_eq!(nv.e2m1.0, 0x30_0000 + (5_120 * 3_072) as u64);
        assert_eq!(nv.bscale.0, 0x40_0000 + (5_120 * 384) as u64);
        assert_eq!(nv.rscale.0, 0x50_0000 + (5_120 * 4) as u64);

        let reclaimed = Fp8Linear {
            weight: DevicePtr(0),
            scale: DevicePtr(0),
            ..base
        };
        let sr = reclaimed.row_slice(10_240, 5_120).expect("reclaimed slice");
        assert_eq!(sr.weight.0, 0);
        assert_eq!(sr.scale.0, 0);
        assert!(base.row_slice(16, 5_120).is_err());
        assert!(base.row_slice(25_600, 32).is_err());
    }
}
