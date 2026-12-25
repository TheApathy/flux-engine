// SPDX-License-Identifier: AGPL-3.0-only

//! Served DeepSeek-V4.1: a standalone [`Model`] over [`V41Forward`], like the NLLB precedent
//! (`factory/build.rs` dispatches it before the decoder-only `TransformerLayer` stack).
//!
//! Why standalone: V4.1's residual is a 4-stream mHC state with a pre_mix carried between
//! blocks, the engram needs host token ids, and prefill is CED + SWA bounded replay (layers
//! 21..39 run once over the prompt tail). None of that fits the generic per-layer
//! `hidden/residual` loop without contorting it; here the validated forward runs as is.
//!
//! **Multi-sequence serving (up to [`DSV41_MAX_BATCH_SIZE`] concurrent sequences).** Each
//! live sequence owns its own window rings (`V41Seq`), compressed-KV caches (`CoreSlot` in
//! `Dsv41SparseCore`), and optional DSpark drafter rings (`DsparkSlot`), keyed by `V41Seq::id`.
//! `C = 1` runs CUDA-graphed decode / DSpark speculative verify; `C = 2..=8` runs eager batched
//! decode reading every dense, attention, routed-MoE (`V2-Verify`), and LM-head weight once
//! across the batch while keeping per-sequence DSpark rings warm for seamless `C > 1 -> C = 1`
//! transitions.

use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::sync::Mutex;

use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightStore;

use crate::layers::deepseek_v41_engram::EngramHashState;
use crate::traits::{Model, SequenceState};
use crate::weight_loader::deepseek_v41::attn_block::AttnCore;
use crate::weight_loader::deepseek_v41::device_allocs::{DeviceAllocs, SharedGpu};
use crate::weight_loader::deepseek_v41::dspark::{B, Dspark, MAX_BATCH_DSPARK, T_VERIFY};
use crate::weight_loader::deepseek_v41::forward::{PassHook, PrefillMode, V41Forward, V41Seq};
use crate::weight_loader::deepseek_v41::fwd::{Tap, V41Dims, V41RoutedMoe};
use crate::weight_loader::deepseek_v41::ops::{BATCH_VERIFY_MAX_T, Dsv41Kernels, Ops};

/// `swiglu_limit` and `routed_scaling_factor` of the checkpoint's text_config, shared by the
/// main routed MoE and the DSpark drafter's MoE.
const MOE_SWIGLU_LIMIT: f32 = 10.0;
const MOE_ROUTE_SCALE: f32 = 1.5;

/// Maximum concurrent sequences supported by [`Dsv41Model`] (`decode_batch` + `Dsv41SparseCore`
/// `BATCH_DECODE_MAX_T` + batched DSpark `MAX_BATCH_DSPARK = 16`).
pub const DSV41_MAX_BATCH_SIZE: usize = MAX_BATCH_DSPARK;

/// ATLAS_LOG_PINNED_ALGO=1: print the stream and every ATLAS_*/DSV41_* variable, so a serve
/// process and a driver process can be diffed for the environment they actually ran with.
pub fn log_run_identity(who: &str, stream: u64) {
    if std::env::var("ATLAS_LOG_PINNED_ALGO").as_deref() != Ok("1") {
        return;
    }
    tracing::info!("RUN_IDENTITY {who} stream={stream:#x}");
    let mut vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("ATLAS_") || k.starts_with("DSV41_"))
        .collect();
    vars.sort();
    for (k, v) in vars {
        tracing::info!("RUN_ENV {who} {k}={v}");
    }
}

/// The lanes' halves of the forward: the attention core (compress / index / sparse
/// attention) with its per-pass hook, and the routed MoE.
pub struct V41Lanes {
    pub hook: Box<dyn PassHook + Send + Sync>,
    pub core: Box<dyn AttnCore + Send + Sync>,
    pub moe: Box<dyn V41RoutedMoe + Send + Sync>,
    pub graph_compatible: bool,
}

/// The lanes' halves: attention2's sparse core (one object = core + hook, state model-wide)
/// and engine2's routed MoE over the FULL keep=124 arena.
#[allow(clippy::too_many_arguments)]
fn build_lanes(
    store: &WeightStore,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
    kernels: &Dsv41Kernels,
    shared: &crate::weight_loader::deepseek_v41::device_allocs::SharedGpu,
    fwd: &V41Forward,
    model_dir: &std::path::Path,
    max_seq: usize,
    max_chunk: usize,
    max_batch_size: usize,
    shared_lut: Option<std::sync::Arc<crate::weight_loader::deepseek_v41::fq15_moe::SharedQtipLut>>,
) -> Result<V41Lanes> {
    use crate::layers::deepseek_v41_attn::core::Dsv41SparseCore;
    use crate::weight_loader::deepseek_v41::cb3_arena::{Cb3ExpertArena, resolve_packed_keep};
    use crate::weight_loader::deepseek_v41::fq4_arena::{FQ4_PACK_SUBDIR, Fq4ExpertArena};
    use crate::weight_loader::deepseek_v41::fq4_moe::Fq4RoutedMoe;
    use crate::weight_loader::deepseek_v41::fq15_moe::{FQ15_PACK_SUBDIR, Fq15RoutedMoe};
    use crate::weight_loader::deepseek_v41::moe_forward::{Cb3RoutedMoe, RouterF32};
    let core = std::sync::Arc::new(Dsv41SparseCore::load_multi_slot(
        shared,
        store,
        config,
        max_seq,
        max_chunk,
        fwd.freqs_c,
    )?);
    let stream = gpu.default_stream();
    let fq15_dir = model_dir.join(FQ15_PACK_SUBDIR);
    if fq15_dir.join("manifest.json").is_file() {
        let routers = (0..config.num_hidden_layers)
            .map(|l| {
                Ok((
                    l,
                    RouterF32::load_bf16_only(store, l, config.hidden_size, gpu)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let moe = Fq15RoutedMoe::load_with_shared_lut(
            shared.clone(),
            config,
            &fq15_dir,
            routers,
            max_chunk,
            MOE_SWIGLU_LIMIT,
            MOE_ROUTE_SCALE,
            shared_lut,
            max_batch_size,
        )?;
        let graph_compatible = moe.is_graph_compatible();
        return Ok(V41Lanes {
            hook: Box::new(core.clone()),
            core: Box::new(core),
            moe: Box::new(moe),
            graph_compatible,
        });
    }
    let fq4_dir = model_dir.join(FQ4_PACK_SUBDIR);
    if fq4_dir.join("manifest.json").is_file() {
        let routers = (0..config.num_hidden_layers)
            .map(|l| {
                Ok((
                    l,
                    RouterF32::load_bf16_only(store, l, config.hidden_size, gpu)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let router_biases: Vec<(usize, Vec<f32>)> =
            routers.iter().map(|(l, r)| (*l, r.bias.clone())).collect();
        let arena = std::sync::Arc::new(Fq4ExpertArena::load(
            &fq4_dir,
            config.num_hidden_layers,
            Some(&router_biases),
            shared,
        )?);
        let moe = Fq4RoutedMoe::new(
            shared.clone(),
            config,
            arena,
            routers,
            MOE_SWIGLU_LIMIT,
            MOE_ROUTE_SCALE,
        )?;
        return Ok(V41Lanes {
            hook: Box::new(core.clone()),
            core: Box::new(core),
            moe: Box::new(moe),
            graph_compatible: false,
        });
    }

    if crate::weight_loader::deepseek_v41::native_index::serves_native_experts(model_dir) {
        use crate::weight_loader::deepseek_v41::native_moe::NativeRoutedMoe;
        let routers = (0..config.num_hidden_layers)
            .map(|l| RouterF32::load_bf16_only(store, l, config.hidden_size, gpu))
            .collect::<Result<Vec<_>>>()?;
        let moe = NativeRoutedMoe::load(
            shared.clone(),
            config,
            model_dir,
            &routers,
            MOE_SWIGLU_LIMIT,
            MOE_ROUTE_SCALE,
            max_chunk.max(BATCH_VERIFY_MAX_T).max(128),
            max_batch_size,
        )?;
        return Ok(V41Lanes {
            hook: Box::new(core.clone()),
            core: Box::new(core),
            moe: Box::new(moe),
            graph_compatible: false,
        });
    }

    let pack_dir = model_dir.join("k154-cb3");
    let manifest = std::fs::read_to_string(pack_dir.join("manifest.json")).with_context(|| {
        format!(
            "DeepSeek-V4.1 expert pack manifest at {} (or {})",
            fq4_dir.display(),
            pack_dir.display()
        )
    })?;
    let pack = atlas_core::config::ExpertPack::parse(&manifest, resolve_packed_keep()?)?;
    // The arena and the MoE own an Arc to the backend and FREE their memory on drop.
    let arena = std::sync::Arc::new(Cb3ExpertArena::load(&pack_dir, &pack, shared)?);
    tracing::info!(
        "DeepSeek-V4.1: {:.2} GB of CB3 experts resident (keep={})",
        arena.resident_bytes() as f64 / 1e9,
        arena.packed_keep()
    );
    let routers = (0..config.num_hidden_layers)
        .map(|l| {
            Ok((
                l,
                RouterF32::load(store, l, config.hidden_size, gpu, kernels, stream)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let moe = Cb3RoutedMoe::new(
        shared.clone(),
        *kernels,
        config,
        arena,
        routers,
        MOE_SWIGLU_LIMIT,
        MOE_ROUTE_SCALE,
        max_chunk.max(128),
    )?;
    Ok(V41Lanes {
        hook: Box::new(core.clone()),
        core: Box::new(core),
        moe: Box::new(moe),
        graph_compatible: true,
    })
}

/// Per-sequence DSpark counters and adaptive-k state, keyed by `V41Seq::id`.
#[derive(Default)]
struct SpecSeqState {
    steps: usize,
    accepted: usize,
    adapt: Option<(
        crate::weight_loader::deepseek_v41::dspark_adapt::AdaptiveK,
        usize,
    )>,
}

/// Uncommitted batched DSpark verify frame stored between `spec_verify_batch` and
/// `spec_commit_batch`.
struct BatchSpecPending {
    block_len: usize,
    /// `(seq_id, input_token, drafts)` parallel to the verified batch.
    entries: Vec<(u64, u32, Vec<u32>)>,
}

pub struct Dsv41Model {
    /// Owned backend handle. Every owner of device memory below holds its OWN clone, so the
    /// backend outlives all of them whatever the field drop order.
    gpu: SharedGpu,
    kernels: Dsv41Kernels,
    fwd: V41Forward,
    lanes: V41Lanes,
    model_dir: std::path::PathBuf,
    vocab: usize,
    max_batch_size: usize,
    mode: PrefillMode,
    /// The model's own allocations (the logits + device argmax output), freed on drop.
    own: DeviceAllocs,
    /// bf16 `[MM_TILE, vocab]` logits of the last prefill / decode / decode_batch.
    logits: DevicePtr,
    /// Optional GPU BF16 row-argmax kernel (`dspark_decode::dsv41_argmax_rows_bf16`) and its
    /// `[MM_TILE]` u32 output buffer for single-readback `argmax_on_device` / `argmax_batch`.
    argmax_rows: Option<spark_runtime::gpu::KernelHandle>,
    argmax_out: DevicePtr,
    seqs: Mutex<HashMap<usize, V41Seq>>,
    next_slot: Mutex<usize>,
    tap: Tap,
    /// The DSpark speculator (drafter loaded): `spec_verify`/`spec_commit` run
    /// its greedy and sampled steps. Behind a Mutex because its drafter MoE
    /// keeps interior scratch state.
    dspark: Option<Mutex<Dspark>>,
    /// Per-sequence DSpark stats and adaptive-k policy, keyed by `V41Seq::id`.
    spec_seq: Mutex<HashMap<u64, SpecSeqState>>,
    /// The sequence id, input token, and drafts of an uncommitted `spec_verify`.
    spec_pending: Mutex<Option<(u64, u32, Vec<u32>)>>,
    /// The uncommitted batched DSpark verify frame of `spec_verify_batch`.
    spec_batch_pending: Mutex<Option<BatchSpecPending>>,
    /// Whether the last spec_verify drew SAMPLED drafts (its q rows are valid).
    spec_sampled: Mutex<bool>,
}

/// `ATLAS_DSV41_DSPARK_ADAPTIVE=1`: serve chooses each step's draft count adaptively per sequence
/// (spec_verify with `verify_drafts: None`); off = always all 5.
pub const DSPARK_ADAPTIVE_ENV: &str = "ATLAS_DSV41_DSPARK_ADAPTIVE";

fn dspark_adaptive() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var(DSPARK_ADAPTIVE_ENV).as_deref() == Ok("1"))
}

fn dspark_batch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSV41_DSPARK_BATCH").as_deref() != Ok("0"))
}

/// Draft count `k` for a batched DSpark step of `batch` concurrent sequences
/// (`2..=MAX_BATCH_DSPARK`, i.e. `2..=16`) so both `batch * (k + 1) <= BATCH_VERIFY_MAX_T (80)`
/// and `batch * B <= MTP_MAX_T (80)` hold.
/// Returns `Some((k, is_pinned))` where `is_pinned` is `true` when `DSV41_DSPARK_BATCH_K` overrides
/// the default/adaptive choice.
fn dspark_batch_k(batch: usize) -> Option<(usize, bool)> {
    if !(2..=MAX_BATCH_DSPARK).contains(&batch) || !dspark_batch_enabled() {
        return None;
    }
    let max_k = (BATCH_VERIFY_MAX_T / batch).saturating_sub(1).min(B);
    if max_k == 0 {
        return None;
    }
    if let Ok(raw) = std::env::var("DSV41_DSPARK_BATCH_K")
        && let Ok(v) = raw.trim().parse::<usize>()
    {
        return if v == 0 {
            None
        } else {
            Some((v.min(max_k), true))
        };
    }
    Some((max_k, false))
}

/// Adaptive verify length `k in 0..=max_k` for a batched DSpark step of `batch` sequences using
/// each active sequence's decayed per-position conditional acceptance rates `conds`. Returning `0`
/// falls back cleanly to plain batched `decode_batch` (`M = batch`, zero draft cost) when batch
/// acceptance is too low to amortize extra MoE expert reads. Calibrated from GB10 `QTIP-APEX`
/// live wall timings across `C = 2..=4` and `k = 0..=3`, with periodic probes to `max_k` every
/// 32 steps so newly-accepted deeper positions are re-measured.
fn choose_batch_adaptive_k(
    batch: usize,
    max_k: usize,
    conds: &[[f64; B]],
    probe_due: bool,
) -> usize {
    if max_k == 0 || conds.is_empty() {
        return 0;
    }
    if probe_due {
        return max_k;
    }
    let c = batch as f64;
    // Calibrated on GB10 with `QTIP-APEX-72G-V2` (`QTIPA002`, `40/40 UMA`, `0%` pruned) on
    // heterogeneous `C=2..=4` batches (distinct prompts; identical-prompt batches verify faster
    // due to MoE expert-union overlap, e.g. `Sync Rust4` at `C=4, k=3` = `100.6-110.5 ms`):
    // C=2: plain=60.2ms, draft=7.9-8.6ms, verify+commit(k=1/2/3)=72.0/82.0/91.1ms;
    // C=3: plain=68.5ms, draft=9.0-9.8ms, verify+commit(k=1/2/3)=87.2/111.1/117.8ms;
    // C=4: plain=75.2-77.5ms, draft=11.2-12.1ms, verify+commit(k=2/3)=123.1-124.8/133.9-140.8ms.
    let draft_ms = 5.0 + 1.65 * c;
    let plain_ms = 42.5 + 8.6 * c;
    let (mut best_k, mut best_rate) = (0usize, 1.0 / plain_ms);
    for k in 1..=max_k {
        let mut expected_sum = 0.0;
        for cond in conds {
            let mut reach = 1.0;
            let mut exp_b = 1.0;
            for &p in &cond[..k] {
                reach *= p;
                exp_b += reach;
            }
            expected_sum += exp_b;
        }
        let mean_expected = expected_sum / conds.len() as f64;
        // Anchor k=0 strictly at plain_ms so verify(k=1) is never modeled faster than plain decode.
        let verify_ms = plain_ms + 1.8 + 5.15 * c * (k as f64);
        let rate = mean_expected / (draft_ms + verify_ms);
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    best_k
}

// SAFETY-adjacent: every field is either immutable after construction, behind a Mutex, or a
// device pointer; the lanes' trait objects are Send + Sync by bound.
impl Dsv41Model {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: &ModelConfig,
        store: &WeightStore,
        gpu: SharedGpu,
        model_dir: &std::path::Path,
        max_seq: usize,
        max_chunk: usize,
    ) -> Result<Self> {
        Self::new_inner(config, store, gpu, model_dir, max_seq, max_chunk, 1, None)
    }

    /// Builds [`Dsv41Model`] configured to serve up to `max_batch_size` (`1..=8`) concurrent
    /// sequences with isolated per-sequence native BF16 compressed KV caches.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_batch_size(
        config: &ModelConfig,
        store: &WeightStore,
        gpu: SharedGpu,
        model_dir: &std::path::Path,
        max_seq: usize,
        max_chunk: usize,
        max_batch_size: usize,
    ) -> Result<Self> {
        Self::new_inner(
            config,
            store,
            gpu,
            model_dir,
            max_seq,
            max_chunk,
            max_batch_size,
            None,
        )
    }

    /// Builds [`Dsv41Model`] with an explicit custom [`V41RoutedMoe`] implementation (e.g., an
    /// exact streaming upstream `MXFP4` oracle for 40-layer end-to-end KL divergence validation).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_custom_moe(
        config: &ModelConfig,
        store: &WeightStore,
        gpu: SharedGpu,
        model_dir: &std::path::Path,
        max_seq: usize,
        max_chunk: usize,
        custom_moe: Box<dyn V41RoutedMoe + Send + Sync>,
    ) -> Result<Self> {
        Self::new_inner(
            config,
            store,
            gpu,
            model_dir,
            max_seq,
            max_chunk,
            1,
            Some(custom_moe),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        config: &ModelConfig,
        store: &WeightStore,
        gpu: SharedGpu,
        model_dir: &std::path::Path,
        max_seq: usize,
        max_chunk: usize,
        max_batch_size: usize,
        custom_moe: Option<Box<dyn V41RoutedMoe + Send + Sync>>,
    ) -> Result<Self> {
        ensure!(
            (1..=DSV41_MAX_BATCH_SIZE).contains(&max_batch_size),
            "DeepSeek-V4.1 max_batch_size {max_batch_size} outside 1..={DSV41_MAX_BATCH_SIZE}"
        );
        gpu.bind_to_thread()?;
        // Nothing is leaked: every owner of device memory (the forward's scratch/tables, each
        // sequence's rings, the logits, the MoE, the arena) holds an Arc to the backend and frees
        // on drop, so dropping the model returns its device memory (TUI model swap).
        let shared: SharedGpu = gpu;
        let gpu: &dyn GpuBackend = shared.as_ref();
        let dims = V41Dims::from_config(config)?;
        let mut kernels_owned = Dsv41Kernels::load(gpu)?;
        let stream = gpu.default_stream();
        log_run_identity("serve", stream);
        let threads = std::env::var("ATLAS_DSV41_ENGRAM_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        let mut fwd = {
            let ops = Ops {
                gpu,
                k: &kernels_owned,
                stream,
            };
            V41Forward::load(
                store,
                &ops,
                dims,
                config.vocab_size,
                config.num_hidden_layers,
                max_chunk,
                max_seq,
                model_dir,
                threads,
            )?
        };
        // Take ownership of `V41Forward::load` GPU buffers immediately so any failure during
        // DSpark loading, seed allocation, or spine NVFP4 quantization frees them cleanly (`K7`).
        fwd.own_allocations(shared.clone());
        kernels_owned.mxfp8_scratch = fwd.scratch.mxfp8_scratch;
        let kernels = &kernels_owned;
        let ops = Ops {
            gpu,
            k: kernels,
            stream,
        };
        let mtp_apex_dir = if crate::weight_loader::deepseek_v41::dspark_enabled()
            && crate::weight_loader::deepseek_v41::has_mtp_qtip_apex(model_dir)
        {
            Some(crate::weight_loader::deepseek_v41::mtp_qtip_apex_dir(
                model_dir,
            ))
        } else {
            None
        };
        if crate::weight_loader::deepseek_v41::dspark_enabled() {
            // DSpark drafter (ATLAS_DSV41_DSPARK=1): its tensors are only in the store then.
            let bytes = crate::weight_loader::deepseek_v41::mtp::mtp_store_bytes(store);
            let load_fp4_experts = mtp_apex_dir.is_none();
            fwd.dspark = Some(
                crate::weight_loader::deepseek_v41::mtp::DsparkWeights::load_with_options(
                    store,
                    &dims,
                    config.vocab_size,
                    load_fp4_experts,
                )?,
            );
            fwd.enable_dspark_seed(gpu)?;
            fwd.quantize_dspark_spine_to_nvfp4(store, &ops)?;
            tracing::info!(
                "DeepSeek-V4.1 DSpark drafter loaded: {:.2} GB of mtp.* in the store (+ seed buffer{})",
                bytes as f64 / 1e9,
                if load_fp4_experts {
                    ""
                } else {
                    ", MTP-QTIP-APEX routed experts"
                }
            );
        }
        fwd.vision = load_vision(store, model_dir, dims.hidden, &shared)?;
        // Build shared 16 KB QTIP LUT4096 once (preferring direct `qtip_lut4096_f16.bin` over
        // `qtip_lut256_f16.bin`) and isolate backbone vs MTP LUTs if MTP ships a distinct local LUT
        // (e.g. QTIP-APEX-V3 backbone + V2 MTP).
        let fq15_dir =
            model_dir.join(crate::weight_loader::deepseek_v41::fq15_moe::FQ15_PACK_SUBDIR);
        let backbone_lut_path =
            crate::weight_loader::deepseek_v41::fq15_moe::resolve_qtip_lut_path(&fq15_dir);
        let backbone_uses_qtip_lut = custom_moe.is_none()
            && fq15_dir.join("manifest.json").is_file()
            && backbone_lut_path.is_some();
        let backbone_shared_lut =
            if backbone_uses_qtip_lut && let Some(ref lut_path) = backbone_lut_path {
                Some(
                    crate::weight_loader::deepseek_v41::fq15_moe::load_shared_qtip_lut(
                        &shared, lut_path,
                    )?,
                )
            } else {
                None
            };
        let mtp_shared_lut = if let Some(dir) = mtp_apex_dir.as_deref() {
            let mtp_local_lut =
                crate::weight_loader::deepseek_v41::fq15_moe::resolve_qtip_lut_path(dir);
            let same_as_backbone = match (backbone_lut_path.as_deref(), mtp_local_lut.as_deref()) {
                (Some(_), None) => true,
                (Some(bp), Some(mp)) => std::fs::read(bp).ok() == std::fs::read(mp).ok(),
                _ => false,
            };
            if same_as_backbone && backbone_shared_lut.is_some() {
                backbone_shared_lut.clone()
            } else if let Some(ref lut_path) = mtp_local_lut {
                Some(
                    crate::weight_loader::deepseek_v41::fq15_moe::load_shared_qtip_lut(
                        &shared, lut_path,
                    )?,
                )
            } else {
                backbone_shared_lut.clone()
            }
        } else {
            None
        };
        // BATCH_VERIFY_MAX_T (80) rows: covers up to C=16 k=4 (80 rows) and C=13 k=5 (78 rows) in one pass.
        // Allocated BEFORE DSpark so DSpark aliases `draft_logits` onto `logits` (-19.7 MiB UMA;
        // draft completes and consumes `draft_logits` strictly before target verify writes `logits`).
        let mut own = DeviceAllocs::owned(shared.clone());
        let logits = own.alloc(gpu, BATCH_VERIFY_MAX_T * config.vocab_size * 2)?;
        let argmax_out = own.alloc(gpu, (BATCH_VERIFY_MAX_T * 4).max(256))?;
        // Build DSpark BEFORE MoE lanes so MTP-QTIP-APEX (or ATLAS_DSV41_MTP_Q2=1 FP4 reclamation)
        // settles UMA footprint before Fq15RoutedMoe sizes its UMA headroom budget.
        let dspark = if fwd.dspark.is_some() {
            Some(Mutex::new(Dspark::new_with_apex(
                &shared,
                &fwd,
                Some(store),
                mtp_apex_dir.as_deref(),
                mtp_shared_lut,
                Some(logits),
                MOE_SWIGLU_LIMIT,
                MOE_ROUTE_SCALE,
            )?))
        } else {
            None
        };
        let lanes = if let Some(moe) = custom_moe {
            use crate::layers::deepseek_v41_attn::core::Dsv41SparseCore;
            let core = std::sync::Arc::new(Dsv41SparseCore::load_multi_slot(
                &shared,
                store,
                config,
                max_seq,
                max_chunk,
                fwd.freqs_c,
            )?);
            V41Lanes {
                hook: Box::new(core.clone()),
                core: Box::new(core),
                moe,
                graph_compatible: false,
            }
        } else {
            build_lanes(
                store,
                config,
                gpu,
                kernels,
                &shared,
                &fwd,
                model_dir,
                max_seq,
                max_chunk,
                max_batch_size,
                backbone_shared_lut,
            )?
        };
        if lanes.moe.wants_whole_prompt() {
            fwd.short_chunk = fwd.max_chunk;
        }
        // Whole-step CUDA graphs for Decode/Verify passes, segmented around the engram gathers
        // (measured full model: -3.21 ms/step, bit-identical to eager over 63 steps; see
        // V41Forward::step_graphed).
        // ON by default (window11): graphs are keyed per sequence (decode 1c2175d1c; window9's
        // cross-sequence fault is fixed) -- serve11g / serve11gd ran 7 sequences back to back, plain
        // and DSpark, every response text-equal to eager, +3.5..4.9% decode; the drop gate with
        // graphs passed (window10). ATLAS_DSV41_GRAPH=0 = eager.
        if lanes.graph_compatible && std::env::var("ATLAS_DSV41_GRAPH").as_deref() != Ok("0") {
            fwd.enable_graphs(gpu, lanes.hook.as_ref())?;
            tracing::info!(
                "DeepSeek-V4.1: decode CUDA graphs ON (segmented; ATLAS_DSV41_GRAPH=0 for eager)"
            );
        } else if !lanes.graph_compatible {
            tracing::info!(
                "DeepSeek-V4.1: experts tiered between memory and NVMe — decode running in eager mode"
            );
        }
        let mode = match std::env::var("ATLAS_DSV41_PREFILL").ok().as_deref() {
            None | Some("replay") => PrefillMode::Replay,
            Some("full") => {
                tracing::warn!(
                    "DeepSeek-V4.1: ATLAS_DSV41_PREFILL=full is a DEBUG mode (no SWA replay)"
                );
                PrefillMode::Full
            }
            Some(o) => bail!("ATLAS_DSV41_PREFILL={o}: use replay (default) or full"),
        };
        ensure!(
            !(matches!(mode, PrefillMode::Full) && fwd.dspark.is_some()),
            "DeepSeek-V4.1: ATLAS_DSV41_PREFILL=full cannot be combined with ATLAS_DSV41_DSPARK=1 \
             (Dspark::seed caps tail_rows at 128); use ATLAS_DSV41_PREFILL=replay"
        );
        let argmax_rows = gpu
            .kernel(
                crate::weight_loader::deepseek_v41::dspark::DSPARK_MODULE,
                "dsv41_argmax_rows_bf16",
            )
            .ok();
        let tap = match std::env::var("ATLAS_DSV41_TAP_DIR") {
            Ok(d) => Tap::to_dir(d.into(), Vec::new())?,
            Err(_) => Tap::off(),
        };
        tracing::info!(
            "DeepSeek-V4.1 served model ready: max_seq {max_seq}, max_batch {max_batch_size}, chunk {max_chunk}, prefill {mode:?}, DSpark speculation {}",
            if dspark.is_some() {
                "ON (DSpark)"
            } else {
                "off"
            }
        );
        Ok(Self {
            gpu: shared.clone(),
            kernels: kernels_owned,
            own,
            fwd,
            lanes,
            model_dir: model_dir.to_path_buf(),
            vocab: config.vocab_size,
            max_batch_size,
            mode,
            logits,
            argmax_rows,
            argmax_out,
            seqs: Mutex::new(HashMap::new()),
            next_slot: Mutex::new(0),
            tap,
            dspark,
            spec_seq: Mutex::new(HashMap::new()),
            spec_pending: Mutex::new(None),
            spec_batch_pending: Mutex::new(None),
            spec_sampled: Mutex::new(false),
        })
    }

    /// Run a stateless `M = 1..=8` verify pass at the current sequence position and immediately
    /// roll back attention/engram state so the sequence is bit-identical to before the call.
    pub fn probe_verify_logits(
        &self,
        ids: &[u32],
        seq: &SequenceState,
        out_bf16: &mut [u8],
    ) -> Result<()> {
        let need = ids.len() * self.vocab * 2;
        ensure!(
            out_bf16.len() == need,
            "probe_verify_logits: expected {need} bytes, got {}",
            out_bf16.len()
        );
        let ops = self.ops();
        let l = &self.lanes;
        self.with_seq(seq.slot_idx, |s| {
            let saved_len = s.len;
            self.fwd.verify(
                &ops,
                s,
                ids,
                l.hook.as_ref(),
                l.core.as_ref(),
                l.moe.as_ref(),
                &self.tap,
                self.logits,
            )?;
            self.gpu.synchronize(ops.stream)?;
            self.gpu.copy_d2h(self.logits, out_bf16)?;
            self.fwd.rollback(&ops, s, saved_len, l.hook.as_ref())
        })
    }

    fn ops(&self) -> Ops<'_> {
        Ops {
            gpu: self.gpu.as_ref(),
            k: &self.kernels,
            stream: self.gpu.default_stream(),
        }
    }

    fn with_seq<R>(&self, slot: usize, f: impl FnOnce(&mut V41Seq) -> Result<R>) -> Result<R> {
        let mut map = self.seqs.lock().expect("dsv41 seqs poisoned");
        let seq = map
            .get_mut(&slot)
            .context("dsv41: no state for slot (alloc_sequence not called?)")?;
        f(seq)
    }

    fn argmax_rows_gpu(&self, logits: DevicePtr, n: usize, stream: u64) -> Result<Vec<u32>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        if let Some(kernel) = self.argmax_rows
            && n <= BATCH_VERIFY_MAX_T
        {
            let run_stream = if stream == 0 {
                self.gpu.default_stream()
            } else {
                stream
            };
            spark_runtime::kernel_args::KernelLaunch::new(self.gpu.as_ref(), kernel)
                .grid([u32::try_from(n)?, 1, 1])
                .block([1024, 1, 1])
                .arg_ptr(logits)
                .arg_u32(u32::try_from(self.vocab)?)
                .arg_ptr(self.argmax_out)
                .launch(run_stream)?;
            self.gpu.synchronize(run_stream)?;
            let mut host = vec![0u8; n * 4];
            self.gpu.copy_d2h(self.argmax_out, &mut host)?;
            return Ok(host
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect());
        }
        (0..n)
            .map(|i| self.argmax_host(logits.offset(i * self.vocab * 2)))
            .collect()
    }

    fn argmax_host(&self, logits: DevicePtr) -> Result<u32> {
        let mut host = vec![0u8; self.vocab * 2];
        self.gpu.synchronize(self.gpu.default_stream())?;
        self.gpu.copy_d2h(logits, &mut host)?;
        let mut best = (0u32, f32::NEG_INFINITY);
        for (i, c) in host.chunks_exact(2).enumerate() {
            let v = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            if v > best.1 {
                best = (i as u32, v);
            }
        }
        Ok(best.0)
    }

    fn prefill_all(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        start: usize,
        last: bool,
    ) -> Result<DevicePtr> {
        let ops = self.ops();
        let (l, m) = (&self.lanes, self.mode);
        self.with_seq(seq.slot_idx, |s| {
            ensure!(
                s.len == start,
                "dsv41 prefill: sequence holds {} positions, chunk starts at {start}",
                s.len
            );
            if last {
                // The SAME entry the driver measures (V41Forward::prefill): its chunk loop, the engram
                // prefetch overlap, then the replay + head. Serve and driver prefill must not diverge.
                self.fwd.prefill(
                    &ops,
                    s,
                    tokens,
                    m,
                    l.hook.as_ref(),
                    l.core.as_ref(),
                    l.moe.as_ref(),
                    &self.tap,
                    self.logits,
                )?;
                // The drafter ring from the replay rows (the last tail_rows prompt positions).
                if let Some(ds) = &self.dspark {
                    let rows = s.tail_rows;
                    ds.lock().expect("dspark poisoned").seed_for(
                        &ops,
                        &self.fwd,
                        s.id,
                        rows,
                        s.len - rows,
                    )?;
                }
            } else {
                // A non-final piece of a prompt the scheduler split: encoder chunks with
                // background engram NVMe gather overlap (same pipeline as `V41Forward::prefill`).
                self.fwd.prefill_chunks_with_prefetch(
                    &ops,
                    s,
                    tokens,
                    m,
                    l.hook.as_ref(),
                    l.core.as_ref(),
                    l.moe.as_ref(),
                    &self.tap,
                )?;
            }
            Ok(())
        })?;
        self.gpu.synchronize(self.gpu.default_stream())?;
        seq.tokens.extend_from_slice(tokens);
        seq.seq_len = start + tokens.len();
        if last {
            seq.prompt_len = seq.seq_len;
        }
        Ok(self.logits)
    }
}

/// Returns whether `model_dir` ships `vision.patch_embed.proj.weight` in its safetensors index
/// (or single-shard `model.safetensors`).
fn checkpoint_has_vision_weights(model_dir: &std::path::Path) -> bool {
    let idx_path = model_dir.join("model.safetensors.index.json");
    if let Ok(raw) = std::fs::read_to_string(&idx_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(map) = val.get("weight_map").and_then(serde_json::Value::as_object)
    {
        return map.contains_key("vision.patch_embed.proj.weight");
    }
    model_dir.join("model.safetensors").is_file()
}

/// The V4.1 vision tower, when the checkpoint has one (`vision.*` tensors and a
/// `vision_config`). None for a text-only checkpoint or when `ATLAS_DSV41_SKIP_VISION=1`.
///
/// By default, vision/aligner weights (~925.6 MiB) are skipped at startup and lazily loaded on
/// the first multimodal request (`V41ImageSplice::new_lazy`). Set `ATLAS_DSV41_VISION_EAGER=1`
/// to preload them into UMA at startup.
fn load_vision(
    store: &WeightStore,
    model_dir: &std::path::Path,
    hidden: usize,
    shared: &SharedGpu,
) -> Result<Option<crate::weight_loader::deepseek_v41::image_splice::V41ImageSplice>> {
    let gpu = shared.as_ref();
    let eager_in_store = store.get("vision.patch_embed.proj.weight").is_ok();
    if !eager_in_store {
        if crate::weight_loader::deepseek_v41::skip_vision_enabled() {
            return Ok(None);
        }
        if !checkpoint_has_vision_weights(model_dir) {
            return Ok(None);
        }
    }
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let v = &raw["vision_config"];
    if !v.is_object() {
        return Ok(None);
    }
    let u = |k: &str| {
        v[k].as_u64()
            .map(|x| x as usize)
            .with_context(|| format!("vision_config.{k}"))
    };
    let hidden_size = u("hidden_size")?;
    let intermediate_size = u("intermediate_size")?;
    let num_attention_heads = u("num_attention_heads")?;
    let num_hidden_layers = u("num_hidden_layers")?;
    let patch_size = u("patch_size")?;
    let downsample_ratio = u("downsample_ratio")?;
    let rope_theta = v["rope_theta"]
        .as_f64()
        .context("vision_config.rope_theta")?;
    let max_image_tokens = u("max_image_tokens")?;

    if !eager_in_store {
        tracing::info!(
            "DeepSeek-V4.1 vision tower configured for LAZY loading (~925.6 MiB UMA saved idle; \
             loads on first image request; set {}=1 to preload eagerly)",
            crate::weight_loader::deepseek_v41::VISION_EAGER_ENV
        );
        return Ok(Some(
            crate::weight_loader::deepseek_v41::image_splice::V41ImageSplice::new_lazy(
                crate::weight_loader::deepseek_v41::image_splice::LazyVisionSpec {
                    model_dir: model_dir.to_path_buf(),
                    hidden_size,
                    intermediate_size,
                    num_attention_heads,
                    num_hidden_layers,
                    patch_size,
                    downsample_ratio,
                    rope_theta,
                    max_image_tokens,
                    text_hidden: hidden,
                    shared_gpu: shared.clone(),
                },
            ),
        ));
    }

    let enc = crate::layers::deepseek_vision::DeepSeekVisionEncoder::load_v41(
        store,
        hidden_size,
        intermediate_size,
        num_attention_heads,
        num_hidden_layers,
        patch_size,
        downsample_ratio,
        rope_theta,
        max_image_tokens,
        hidden,
        gpu,
        Some(shared.clone()),
    )?;
    // Memory: the tower's weights (~0.97 GB) are already in the store; the encoder
    // scratch arena (sized for max_image_tokens) is allocated lazily on the first
    // image and released right after `V41ImageSplice::encode()`.
    tracing::info!(
        "DeepSeek-V4.1 vision tower loaded eagerly (image input enabled): encoder scratch {:.2} GB \
         (lazy, allocated on first image and released after encode) + ~0.97 GB of vision/aligner weights in the store",
        enc.scratch_bytes()? as f64 / 1e9
    );
    Ok(Some(
        crate::weight_loader::deepseek_v41::image_splice::V41ImageSplice::new(
            enc,
            hidden,
            Some(shared.clone()),
        ),
    ))
}

impl Drop for Dsv41Model {
    /// Sequences still allocated when the model goes (a TUI swap mid-request) are freed here;
    /// everything else frees through its own `DeviceAllocs`.
    fn drop(&mut self) {
        if let Ok(mut map) = self.seqs.lock() {
            for (_, s) in map.drain() {
                if let Err(e) = s.free(self.gpu.as_ref()) {
                    tracing::warn!("Dsv41Model drop: freeing a live sequence failed: {e}");
                }
            }
        }
    }
}

impl Model for Dsv41Model {
    fn prepare_vision_embed(&self, images: &[(Vec<f32>, usize, usize)]) -> Result<()> {
        match &self.fwd.vision {
            Some(v) => v.encode(self.gpu.as_ref(), images),
            None if images.is_empty() => Ok(()),
            None => bail!("image input, but this DeepSeek-V4.1 model has no vision tower loaded"),
        }
    }

    fn supports_prefill_twophase(&self) -> bool {
        false
    }

    fn supports_mixed_forward(&self) -> bool {
        false
    }

    fn supports_batched_prefill(&self) -> bool {
        false
    }

    fn mixed_forward(
        &self,
        _decode_tokens: &[u32],
        _decode_seqs: &mut [&mut SequenceState],
        _prefill_tokens: &[u32],
        _prefill_seq: &mut SequenceState,
        _prefill_chunk_start: usize,
        _prefill_chunk_len: usize,
        _prefill_is_last: bool,
        _stream: u64,
    ) -> Result<crate::traits::MixedForwardResult> {
        bail!(
            "dsv41: mixed_forward is unsupported because decode_batch and prefill_chunk share a single logits buffer"
        )
    }

    fn prefill_batch_chunk(
        &self,
        streams: &mut [crate::traits::PrefillSlice<'_>],
        stream: u64,
    ) -> Result<Vec<DevicePtr>> {
        ensure!(
            streams.len() <= 1,
            "dsv41: prefill_batch_chunk is unsupported for {} concurrent streams because prefill_chunk shares a single logits buffer",
            streams.len()
        );
        let Some(slice) = streams.first_mut() else {
            return Ok(Vec::new());
        };
        let logits = self.prefill_chunk(
            slice.prompt_tokens,
            slice.seq,
            slice.chunk_start,
            slice.chunk_len,
            slice.is_last_chunk,
            stream,
        )?;
        Ok(vec![logits])
    }

    fn mixed_forward_batch(
        &self,
        _decode_tokens: &[u32],
        _decode_seqs: &mut [&mut SequenceState],
        _prefill_streams: &mut [crate::traits::PrefillSlice<'_>],
        _stream: u64,
    ) -> Result<crate::traits::MixedBatchResult> {
        bail!(
            "dsv41: mixed_forward_batch is unsupported because decode_batch and prefill_chunk share a single logits buffer"
        )
    }

    fn prefill(&self, tokens: &[u32], seq: &mut SequenceState, _stream: u64) -> Result<DevicePtr> {
        self.prefill_all(tokens, seq, 0, true)
    }

    fn prefill_chunk(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        chunk_len: usize,
        is_last_chunk: bool,
        _stream: u64,
    ) -> Result<DevicePtr> {
        ensure!(
            chunk_start + chunk_len <= tokens.len(),
            "dsv41 prefill_chunk: range past the prompt"
        );
        self.prefill_all(
            &tokens[chunk_start..chunk_start + chunk_len],
            seq,
            chunk_start,
            is_last_chunk,
        )
    }

    fn decode(&self, token: u32, seq: &mut SequenceState, _stream: u64) -> Result<DevicePtr> {
        let ops = self.ops();
        let l = &self.lanes;
        self.with_seq(seq.slot_idx, |s| {
            self.fwd.decode(
                &ops,
                s,
                token,
                l.hook.as_ref(),
                l.core.as_ref(),
                l.moe.as_ref(),
                &self.tap,
                self.logits,
            )?;
            // A plain step (non-greedy request, or near max_seq) still feeds the drafter ring,
            // so a later speculative step drafts from current context.
            if let Some(ds) = &self.dspark {
                ds.lock().expect("dspark poisoned").seed_for(
                    &ops,
                    &self.fwd,
                    s.id,
                    1,
                    s.len - 1,
                )?;
            }
            Ok(())
        })?;
        self.gpu.synchronize(self.gpu.default_stream())?;
        seq.tokens.push(token);
        seq.seq_len += 1;
        Ok(self.logits)
    }

    fn has_internal_spec(&self) -> bool {
        self.dspark.is_some()
    }

    fn internal_spec_max_drafts(&self) -> usize {
        if self.dspark.is_some() {
            crate::weight_loader::deepseek_v41::dspark::B
        } else {
            0
        }
    }

    fn supports_batched_internal_spec(&self) -> bool {
        self.dspark.is_some() && dspark_batch_enabled()
    }

    fn spec_verify(
        &self,
        token: u32,
        seq: &mut SequenceState,
        sampling: Option<&crate::traits::SpecSampling>,
        verify_drafts: Option<usize>,
        _stream: u64,
    ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let ds = self
            .dspark
            .as_ref()
            .context("dsv41 spec_verify: DSpark is not loaded")?;
        let ops = self.ops();
        let l = &self.lanes;
        let (seq_id, r) = self.with_seq(seq.slot_idx, |s| {
            let k = match verify_drafts {
                Some(k) => k,
                None if dspark_adaptive() => {
                    let mut map = self.spec_seq.lock().expect("dsv41 spec seq poisoned");
                    let entry = map.entry(s.id).or_default();
                    if entry.adapt.is_none() {
                        entry.adapt = Some((
                            crate::weight_loader::deepseek_v41::dspark_adapt::AdaptiveK::from_env(
                            )?,
                            0,
                        ));
                    }
                    let (policy, last) = entry.adapt.as_mut().expect("just set");
                    if let Some(costs) = l.moe.step_costs() {
                        policy.use_measured(costs);
                    }
                    *last = policy.choose();
                    *last
                }
                None => crate::weight_loader::deepseek_v41::dspark::B,
            };
            ensure!(
                (1..=crate::weight_loader::deepseek_v41::dspark::B).contains(&k),
                "dsv41 spec_verify: verify_drafts {k}"
            );
            ensure!(
                s.len == seq.seq_len,
                "dsv41 spec_verify: model holds {} positions, sequence {}",
                s.len,
                seq.seq_len
            );
            if s.len + T_VERIFY > self.fwd.max_seq {
                // The verify pass writes T_VERIFY positions; leave no stale sampled flag.
                *self
                    .spec_sampled
                    .lock()
                    .expect("dsv41 spec sampled poisoned") = false;
                return Ok((s.id, None));
            }
            let ds = ds.lock().expect("dspark poisoned");
            // Sampled drafts (T > 0): q_i = softmax(markov_logits_i / T) at the caller's uniforms.
            let draft_sampling = match sampling {
                Some(sp) => {
                    ensure!(
                        sp.temperature.is_finite() && sp.temperature > 1e-6,
                        "dsv41 spec_verify: sampled temperature {} must be finite and > 1e-6",
                        sp.temperature
                    );
                    // k uniforms (one per verified draft) or all B; drafts past k are drawn but
                    // never verified, so their uniform is irrelevant.
                    let n = sp.draft_uniforms.len();
                    ensure!(
                        n >= k && n <= crate::weight_loader::deepseek_v41::dspark::B,
                        "dsv41 spec_verify: {n} draft uniforms for {k} verified drafts"
                    );
                    ensure!(
                        sp.draft_uniforms
                            .iter()
                            .all(|&x| x.is_finite() && (0.0..1.0).contains(&x)),
                        "dsv41 spec_verify: draft uniforms must be finite and in [0, 1)"
                    );
                    let mut u = [0.5f32; crate::weight_loader::deepseek_v41::dspark::B];
                    u[..n].copy_from_slice(&sp.draft_uniforms);
                    Some((sp.temperature, u))
                }
                None => None,
            };
            ds.set_draft_sampling(draft_sampling);
            let res = ds.propose_verify(
                &ops,
                &self.fwd,
                s,
                token,
                l.hook.as_ref(),
                l.core.as_ref(),
                l.moe.as_ref(),
                &self.tap,
                self.logits,
                k,
            );
            let (drafts, _a, am) = match res {
                Ok(v) => v,
                Err(err) => {
                    *self
                        .spec_sampled
                        .lock()
                        .expect("dsv41 spec sampled poisoned") = false;
                    return Err(err);
                }
            };
            *self
                .spec_sampled
                .lock()
                .expect("dsv41 spec sampled poisoned") = draft_sampling.is_some();
            Ok((s.id, Some((drafts, am))))
        })?;
        if let Some((drafts, _)) = &r {
            *self
                .spec_pending
                .lock()
                .expect("dsv41 spec pending poisoned") = Some((seq_id, token, drafts.clone()));
        }
        Ok(r)
    }

    fn spec_draft_probs(&self) -> Option<DevicePtr> {
        let has_pending = self
            .spec_pending
            .lock()
            .expect("dsv41 spec pending poisoned")
            .is_some();
        let sampled = *self
            .spec_sampled
            .lock()
            .expect("dsv41 spec sampled poisoned");
        match (&self.dspark, has_pending && sampled) {
            (Some(ds), true) => Some(ds.lock().expect("dspark poisoned").draft_probs()),
            _ => None,
        }
    }

    fn spec_commit(&self, seq: &mut SequenceState, accepted: usize, _stream: u64) -> Result<()> {
        let ds = self
            .dspark
            .as_ref()
            .context("dsv41 spec_commit: DSpark is not loaded")?;
        let (pending_seq_id, token, drafts) = self
            .spec_pending
            .lock()
            .expect("dsv41 spec pending poisoned")
            .take()
            .context("dsv41 spec_commit without spec_verify")?;
        *self
            .spec_sampled
            .lock()
            .expect("dsv41 spec sampled poisoned") = false;
        ensure!(
            accepted <= drafts.len(),
            "dsv41 spec_commit: {accepted} > {} drafts",
            drafts.len()
        );
        let ops = self.ops();
        let pos = seq.seq_len;
        self.with_seq(seq.slot_idx, |s| {
            ensure!(
                s.id == pending_seq_id,
                "dsv41 spec_commit: pending frame belongs to seq {}, got seq {}",
                pending_seq_id,
                s.id
            );
            ds.lock().expect("dspark poisoned").commit(
                &ops,
                &self.fwd,
                s,
                pos,
                accepted,
                self.lanes.hook.as_ref(),
            )
        })?;
        {
            let mut map = self.spec_seq.lock().expect("dsv41 spec seq poisoned");
            let st = map.entry(pending_seq_id).or_default();
            if let Some((policy, k)) = st.adapt.as_mut() {
                *k = drafts.len();
                // Leading drafts kept (greedy match, or the sampled rejection rule's accept count).
                policy.observe(drafts.len(), accepted);
            }
            st.steps += 1;
            st.accepted += accepted;
        }
        seq.tokens.push(token);
        seq.tokens.extend_from_slice(&drafts[..accepted]);
        seq.seq_len += accepted + 1;
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn spec_verify_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
        _stream: u64,
    ) -> Result<Option<Vec<(Vec<u32>, Vec<u32>)>>> {
        let ds = self
            .dspark
            .as_ref()
            .context("dsv41 spec_verify_batch: DSpark is not loaded")?;
        let batch = seqs.len();
        ensure!(
            batch >= 2 && batch == tokens.len() && batch <= self.max_batch_size,
            "dsv41 spec_verify_batch: bad batch {batch} (tokens={}, max_batch_size={})",
            tokens.len(),
            self.max_batch_size
        );
        let Some((max_k, pinned)) = dspark_batch_k(batch) else {
            return Ok(None);
        };
        let ops = self.ops();
        let l = &self.lanes;

        struct RestoreSeqsGuard<'a> {
            map: std::sync::MutexGuard<'a, HashMap<usize, V41Seq>>,
            taken: Vec<(usize, V41Seq)>,
        }
        impl Drop for RestoreSeqsGuard<'_> {
            fn drop(&mut self) {
                for (slot, seq) in self.taken.drain(..) {
                    self.map.insert(slot, seq);
                }
            }
        }

        let (block_len, frames, pending_entries) = {
            let map = self.seqs.lock().expect("dsv41 seqs poisoned");
            // Read-only preflight before removing or mutating any sequence so `Ok(None)` leaves
            // every sequence untouched for safe `step_decode_only` fallback.
            let mut pre_ids = Vec::with_capacity(batch);
            for state in seqs.iter() {
                let s = map.get(&state.slot_idx).with_context(|| {
                    format!(
                        "dsv41 spec_verify_batch: missing live slot {}",
                        state.slot_idx
                    )
                })?;
                ensure!(
                    s.len == state.seq_len,
                    "dsv41 spec_verify_batch: slot {} holds {} positions, SequenceState {}",
                    state.slot_idx,
                    s.len,
                    state.seq_len
                );
                if s.len == 0
                    || s.len + B > self.fwd.freqs_w.positions
                    || s.len + max_k + 1 > self.fwd.max_seq
                {
                    return Ok(None);
                }
                pre_ids.push(s.id);
            }
            let k = if !pinned && dspark_adaptive() {
                let mut smap = self.spec_seq.lock().expect("dsv41 spec seq poisoned");
                let mut conds = Vec::with_capacity(batch);
                let mut probe_due = false;
                for &sid in &pre_ids {
                    let entry = smap.entry(sid).or_default();
                    if entry.adapt.is_none() {
                        entry.adapt = Some((
                            crate::weight_loader::deepseek_v41::dspark_adapt::AdaptiveK::from_env(
                            )?,
                            0,
                        ));
                    }
                    if entry.steps.is_multiple_of(32) {
                        probe_due = true;
                    }
                    let (policy, _) = entry.adapt.as_ref().expect("just set");
                    conds.push(policy.cond());
                }
                let chosen = choose_batch_adaptive_k(batch, max_k, &conds, probe_due);
                if chosen == 0 {
                    // Advance step counters so periodic probe steps re-check batched DSpark if
                    // the batch transitions from low-acceptance prose to structured code/math.
                    for &sid in &pre_ids {
                        smap.entry(sid).or_default().steps += 1;
                    }
                    return Ok(None);
                }
                for &sid in &pre_ids {
                    if let Some((_, last)) = smap.entry(sid).or_default().adapt.as_mut() {
                        *last = chosen;
                    }
                }
                chosen
            } else {
                max_k
            };
            let block_len = k + 1;
            let mut guard = RestoreSeqsGuard {
                map,
                taken: Vec::with_capacity(batch),
            };
            let mut seq_ids = Vec::with_capacity(batch);
            for state in seqs.iter() {
                let s = guard.map.remove(&state.slot_idx).with_context(|| {
                    format!(
                        "dsv41 spec_verify_batch: duplicate live slot {}",
                        state.slot_idx
                    )
                })?;
                seq_ids.push(s.id);
                guard.taken.push((state.slot_idx, s));
            }
            let mut refs: Vec<&mut V41Seq> = guard.taken.iter_mut().map(|(_, s)| s).collect();
            let frames = ds.lock().expect("dspark poisoned").propose_verify_batch(
                &ops,
                &self.fwd,
                &mut refs,
                tokens,
                l.hook.as_ref(),
                l.core.as_ref(),
                l.moe.as_ref(),
                &self.tap,
                self.logits,
                k,
            )?;
            let pending_entries: Vec<(u64, u32, Vec<u32>)> = seq_ids
                .into_iter()
                .zip(tokens.iter().copied())
                .zip(frames.iter())
                .map(|((sid, tok), (drafts, _))| (sid, tok, drafts.clone()))
                .collect();
            (block_len, frames, pending_entries)
        };
        *self
            .spec_batch_pending
            .lock()
            .expect("dsv41 spec batch pending poisoned") = Some(BatchSpecPending {
            block_len,
            entries: pending_entries,
        });
        Ok(Some(frames))
    }

    fn spec_commit_batch(
        &self,
        seqs: &mut [&mut SequenceState],
        accepted: &[usize],
        _stream: u64,
    ) -> Result<DevicePtr> {
        let ds = self
            .dspark
            .as_ref()
            .context("dsv41 spec_commit_batch: DSpark is not loaded")?;
        let pending = self
            .spec_batch_pending
            .lock()
            .expect("dsv41 spec batch pending poisoned")
            .take()
            .context("dsv41 spec_commit_batch without spec_verify_batch")?;
        let batch = seqs.len();
        ensure!(
            batch == pending.entries.len() && accepted.len() == batch,
            "dsv41 spec_commit_batch: batch={batch} pending={} accepted={}",
            pending.entries.len(),
            accepted.len()
        );
        for (b, &acc) in accepted.iter().enumerate() {
            ensure!(
                acc <= pending.entries[b].2.len(),
                "dsv41 spec_commit_batch: seq idx {b} accepted {acc} > {} drafts",
                pending.entries[b].2.len()
            );
        }
        let ops = self.ops();
        let starts: Vec<usize> = seqs.iter().map(|s| s.seq_len).collect();

        {
            struct RestoreSeqsGuard<'a> {
                map: std::sync::MutexGuard<'a, HashMap<usize, V41Seq>>,
                taken: Vec<(usize, V41Seq)>,
            }
            impl Drop for RestoreSeqsGuard<'_> {
                fn drop(&mut self) {
                    for (slot, seq) in self.taken.drain(..) {
                        self.map.insert(slot, seq);
                    }
                }
            }
            let map = self.seqs.lock().expect("dsv41 seqs poisoned");
            let mut guard = RestoreSeqsGuard {
                map,
                taken: Vec::with_capacity(batch),
            };
            for (b, state) in seqs.iter().enumerate() {
                let s = guard.map.remove(&state.slot_idx).with_context(|| {
                    format!(
                        "dsv41 spec_commit_batch: missing or duplicate live slot {}",
                        state.slot_idx
                    )
                })?;
                ensure!(
                    s.id == pending.entries[b].0,
                    "dsv41 spec_commit_batch: slot idx {b} pending seq {}, got {}",
                    pending.entries[b].0,
                    s.id
                );
                guard.taken.push((state.slot_idx, s));
            }
            let mut refs: Vec<&mut V41Seq> = guard.taken.iter_mut().map(|(_, s)| s).collect();
            ds.lock().expect("dspark poisoned").commit_batch(
                &ops,
                &self.fwd,
                &mut refs,
                &starts,
                accepted,
                pending.block_len,
                self.lanes.hook.as_ref(),
            )?;
        }

        // Compact each sequence b's bonus logit row `b * block_len + accepted[b]` into row `b`
        // in ascending order `b = 0..batch`. Since `block_len >= 2`, `src_row >= b` always and
        // `src_row != b` rows are strictly disjoint with zero write-before-read aliasing.
        let row_bytes = self.vocab * 2;
        for (b, &acc) in accepted.iter().enumerate() {
            let src_row = b * pending.block_len + acc;
            if src_row != b {
                self.gpu.copy_d2d_async(
                    self.logits.offset(src_row * row_bytes),
                    self.logits.offset(b * row_bytes),
                    row_bytes,
                    ops.stream,
                )?;
            }
        }
        self.gpu.synchronize(ops.stream)?;

        {
            let mut map = self.spec_seq.lock().expect("dsv41 spec seq poisoned");
            for (b, &(sid, _, ref drafts)) in pending.entries.iter().enumerate() {
                let st = map.entry(sid).or_default();
                if let Some((policy, last_k)) = st.adapt.as_mut() {
                    *last_k = drafts.len();
                    policy.observe(drafts.len(), accepted[b]);
                }
                st.steps += 1;
                st.accepted += accepted[b];
            }
        }
        for (b, seq) in seqs.iter_mut().enumerate() {
            let (_, token, ref drafts) = pending.entries[b];
            seq.tokens.push(token);
            seq.tokens.extend_from_slice(&drafts[..accepted[b]]);
            seq.seq_len += accepted[b] + 1;
        }
        Ok(self.logits)
    }

    fn decode_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
        stream: u64,
    ) -> Result<DevicePtr> {
        let batch = seqs.len();
        ensure!(
            batch >= 1 && batch == tokens.len() && batch <= self.max_batch_size,
            "dsv41: decode_batch size {batch} (tokens={}, max_batch_size={})",
            tokens.len(),
            self.max_batch_size
        );
        if batch == 1 {
            return self.decode(tokens[0], seqs[0], stream);
        }
        let ops = self.ops();
        let l = &self.lanes;
        {
            // Temporarily move the active batch's `V41Seq`s out of the map behind a drop guard
            // so we obtain disjoint `&mut V41Seq` borrows with zero unsafe and guaranteed
            // restoration on early error or unwind.
            struct RestoreSeqsGuard<'a> {
                map: std::sync::MutexGuard<'a, HashMap<usize, V41Seq>>,
                taken: Vec<(usize, V41Seq)>,
            }
            impl Drop for RestoreSeqsGuard<'_> {
                fn drop(&mut self) {
                    for (slot, seq) in self.taken.drain(..) {
                        self.map.insert(slot, seq);
                    }
                }
            }
            let map = self.seqs.lock().expect("dsv41 seqs poisoned");
            let mut guard = RestoreSeqsGuard {
                map,
                taken: Vec::with_capacity(batch),
            };
            let mut seq_ids = Vec::with_capacity(batch);
            let mut starts = Vec::with_capacity(batch);
            for state in seqs.iter() {
                let s = guard.map.remove(&state.slot_idx).with_context(|| {
                    format!(
                        "dsv41 decode_batch: missing or duplicate live slot {}",
                        state.slot_idx
                    )
                })?;
                ensure!(
                    s.len == state.seq_len,
                    "dsv41 decode_batch: slot {} holds {} positions, SequenceState {}",
                    state.slot_idx,
                    s.len,
                    state.seq_len
                );
                seq_ids.push(s.id);
                starts.push(s.len);
                guard.taken.push((state.slot_idx, s));
            }
            let mut refs: Vec<&mut V41Seq> = guard.taken.iter_mut().map(|(_, s)| s).collect();
            self.fwd.decode_batch(
                &ops,
                &mut refs,
                tokens,
                l.hook.as_ref(),
                l.core.as_ref(),
                l.moe.as_ref(),
                &self.tap,
                self.logits,
            )?;
            if let Some(ds) = &self.dspark {
                ds.lock()
                    .expect("dspark poisoned")
                    .seed_batch(&ops, &self.fwd, &seq_ids, &starts)?;
            }
        }
        self.gpu.synchronize(self.gpu.default_stream())?;
        for (seq, &tok) in seqs.iter_mut().zip(tokens) {
            seq.tokens.push(tok);
            seq.seq_len += 1;
        }
        Ok(self.logits)
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn bind_gpu_to_thread(&self) -> Result<()> {
        self.gpu.bind_to_thread()
    }

    fn alloc_sequence(&self) -> Result<SequenceState> {
        let mut map = self.seqs.lock().expect("dsv41 seqs poisoned");
        ensure!(
            map.len() < self.max_batch_size,
            "dsv41: {} live sequence(s) already allocated (max_batch_size={})",
            map.len(),
            self.max_batch_size
        );
        let hash = EngramHashState::for_checkpoint(&self.model_dir)?;
        let seq = V41Seq::new_for_prefill(
            self.gpu.as_ref(),
            &self.fwd.dims,
            hash,
            self.fwd.max_chunk,
            matches!(self.mode, PrefillMode::Replay),
        )?;
        let seq_id = seq.id;
        if let Err(err) = self.lanes.hook.alloc_slot(seq_id) {
            let _ = seq.free(self.gpu.as_ref());
            return Err(err);
        }
        if let Some(ds) = &self.dspark
            && let Err(err) = ds.lock().expect("dspark poisoned").alloc_slot(seq_id)
        {
            let _ = self.lanes.hook.free_slot(seq_id);
            let _ = seq.free(self.gpu.as_ref());
            return Err(err);
        }
        let slot = {
            let mut n = self.next_slot.lock().expect("slot poisoned");
            *n += 1;
            *n
        };
        map.insert(slot, seq);
        Ok(SequenceState::for_model_owned_state(slot))
    }

    fn free_sequence(&self, seq: &mut SequenceState) -> Result<()> {
        if seq.slot_idx == usize::MAX {
            return Ok(());
        }
        let removed = self
            .seqs
            .lock()
            .expect("dsv41 seqs poisoned")
            .remove(&seq.slot_idx);
        if let Some(s) = removed {
            let seq_id = s.id;
            // Sequence teardown is the abort boundary for an uncommitted verify frame of this
            // sequence. A failed or malformed frame is never replayed.
            {
                let mut pending = self
                    .spec_pending
                    .lock()
                    .expect("dsv41 spec pending poisoned");
                if pending.as_ref().is_some_and(|(sid, _, _)| *sid == seq_id) {
                    pending.take();
                    *self
                        .spec_sampled
                        .lock()
                        .expect("dsv41 spec sampled poisoned") = false;
                }
            }
            {
                let mut batch_pending = self
                    .spec_batch_pending
                    .lock()
                    .expect("dsv41 spec batch pending poisoned");
                if batch_pending
                    .as_ref()
                    .is_some_and(|p| p.entries.iter().any(|(sid, _, _)| *sid == seq_id))
                {
                    batch_pending.take();
                }
            }
            if let Some(ds) = &self.dspark {
                ds.lock().expect("dspark poisoned").free_slot(seq_id);
            }
            self.fwd.invalidate_graphs_for(self.gpu.as_ref(), seq_id)?;
            self.lanes.hook.free_slot(seq_id)?;
            s.free(self.gpu.as_ref())?;
            if let Some(st) = self
                .spec_seq
                .lock()
                .expect("dsv41 spec seq poisoned")
                .remove(&seq_id)
                && st.steps > 0
            {
                tracing::info!(
                    "DSpark (seq {seq_id}): {} speculative steps, {} drafts accepted ({:.2} tokens/step)",
                    st.steps,
                    st.accepted,
                    (st.steps + st.accepted) as f64 / st.steps as f64
                );
            }
            if let Some(ds) = &self.dspark {
                let no_live_seqs = self.seqs.lock().expect("dsv41 seqs poisoned").is_empty();
                let (phases, batch_phases) = {
                    let g = ds.lock().expect("dspark poisoned");
                    let seq_p = g
                        .phase_ms_by_seq
                        .lock()
                        .expect("phase poisoned")
                        .remove(&seq_id)
                        .unwrap_or_default();
                    let batch_p = if no_live_seqs {
                        let mut bp = g.batch_phase_ms.lock().expect("phase poisoned");
                        std::mem::take(&mut *bp)
                    } else {
                        std::collections::BTreeMap::new()
                    };
                    (seq_p, batch_p)
                };
                if !phases.is_empty() {
                    let n = phases.len() as f64;
                    let d = phases.iter().map(|x| x[0]).sum::<f64>() / n;
                    let v = phases.iter().map(|x| x[1]).sum::<f64>() / n;
                    let c = phases.iter().map(|x| x[2]).sum::<f64>() / n;
                    tracing::info!(
                        "DSpark phases (seq {seq_id}, {} steps): draft={d:.2}ms verify={v:.2}ms commit={c:.2}ms total={:.2}ms",
                        phases.len(),
                        d + v + c
                    );
                }
                for (batch_sz, bp) in batch_phases {
                    if bp.is_empty() {
                        continue;
                    }
                    let n = bp.len() as f64;
                    let d = bp.iter().map(|x| x[0]).sum::<f64>() / n;
                    let v = bp.iter().map(|x| x[1]).sum::<f64>() / n;
                    let c = bp.iter().map(|x| x[2]).sum::<f64>() / n;
                    tracing::info!(
                        "DSpark batch phases (C={batch_sz}, {} steps): draft={d:.2}ms verify={v:.2}ms commit={c:.2}ms total={:.2}ms",
                        bp.len(),
                        d + v + c
                    );
                }
            }
            if crate::weight_loader::deepseek_v41::ops::profile::enabled() {
                let rep = crate::weight_loader::deepseek_v41::ops::profile::report();
                eprintln!("[DSV41_PROF seq {seq_id}]\n{rep}");
            }
        }
        Ok(())
    }

    fn compact_sequence(&self, seq: &mut SequenceState, new_slot: usize) -> Result<bool> {
        let mut map = self.seqs.lock().expect("dsv41 seqs poisoned");
        // Claim-first contract: a slot another live sequence holds is never
        // a destination.
        if map.contains_key(&new_slot) {
            return Ok(false);
        }
        if let Some(s) = map.remove(&seq.slot_idx) {
            map.insert(new_slot, s);
        }
        seq.slot_idx = new_slot;
        Ok(true)
    }

    fn cache_sequence(&self, _seq: &SequenceState) {}

    fn num_free_blocks(&self) -> usize {
        1 << 20
    }

    fn synchronize_stream(&self, stream: u64) -> Result<()> {
        self.gpu.synchronize(stream)
    }

    fn default_stream(&self) -> u64 {
        self.gpu.default_stream()
    }

    fn copy_logits_to_host(&self, logits_ptr: DevicePtr, dst: &mut [u8]) -> Result<()> {
        self.gpu.copy_d2h(logits_ptr, dst)
    }

    fn logits_buffer_ptr(&self) -> DevicePtr {
        self.logits
    }

    fn argmax_on_device(&self, logits_ptr: DevicePtr, stream: u64) -> Result<u32> {
        Ok(self.argmax_rows_gpu(logits_ptr, 1, stream)?[0])
    }

    fn argmax_batch(&self, logits_ptr: DevicePtr, n: usize, stream: u64) -> Result<Vec<u32>> {
        self.argmax_rows_gpu(logits_ptr, n, stream)
    }

    // ── external-proposer / generic SSM hooks not applicable (V4.1 uses internal DSpark via spec_verify/spec_commit) ──

    fn hidden_after_norm(&self) -> DevicePtr {
        DevicePtr(0)
    }

    fn decode_verify(&self, _t: &[u32], _s: &mut SequenceState, _st: u64) -> Result<Vec<u32>> {
        bail!(
            "dsv41: external-proposer decode_verify is not used; use internal DSpark via spec_verify/spec_commit"
        )
    }

    // Refused, not no-ops: a generic speculation caller must never silently skip the restore of
    // the rings, compressor pending state and engram hash. DSpark rolls back through
    // `V41Forward::rollback` directly.
    fn checkpoint_ssm_states(&self, _seq: &mut SequenceState) -> Result<()> {
        anyhow::bail!(
            "dsv41: speculation state rollback goes through V41Forward::rollback (DSpark), not the generic SSM hooks"
        )
    }

    fn rollback_ssm_states(&self, _seq: &mut SequenceState, _n: usize) -> Result<()> {
        anyhow::bail!(
            "dsv41: speculation state rollback goes through V41Forward::rollback (DSpark), not the generic SSM hooks"
        )
    }

    fn generate_speculative(
        &self,
        _tokens: &[u32],
        _params: &spark_runtime::sampler::SamplingParams,
        _num_drafts: usize,
    ) -> Result<crate::engine::GenerateResult> {
        bail!(
            "dsv41: offline external-proposer generate_speculative is not supported; use internal DSpark via spec_verify/spec_commit"
        )
    }

    fn has_proposer(&self) -> bool {
        false
    }

    fn has_self_speculative(&self) -> bool {
        false
    }

    fn decode_draft(
        &self,
        _token: u32,
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<DevicePtr> {
        bail!("dsv41: self-speculative draft not supported")
    }

    fn decode_verify_graphed(
        &self,
        _t: &[u32; 2],
        _s: &mut SequenceState,
        _st: u64,
    ) -> Result<[u32; 2]> {
        bail!("dsv41: graphed verify not supported")
    }

    fn decode_verify_graphed_k3(
        &self,
        _t: &[u32; 3],
        _s: &mut SequenceState,
        _st: u64,
    ) -> Result<[u32; 3]> {
        bail!("dsv41: graphed verify not supported")
    }

    fn decode_verify_graphed_k4(
        &self,
        _t: &[u32; 4],
        _s: &mut SequenceState,
        _st: u64,
    ) -> Result<[u32; 4]> {
        bail!("dsv41: graphed verify not supported")
    }

    fn save_hidden_for_mtp(&self, _token_idx: usize, _stream: u64) -> Result<()> {
        Ok(())
    }

    fn run_mtp_propose(
        &self,
        _token: u32,
        _position: usize,
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Option<u32>> {
        Ok(None)
    }

    fn run_mtp_propose_multi(
        &self,
        _token: u32,
        _position: usize,
        _num_drafts: usize,
        _seq: &mut SequenceState,
        _stream: u64,
        _grammar_bitmask: Option<&[i32]>,
    ) -> Result<Vec<u32>> {
        Ok(Vec::new())
    }

    fn trim_proposer_state(
        &self,
        _seq: &mut SequenceState,
        _num_accepted: usize,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_adaptive_k_tracks_acceptance_regime() {
        let collapsed = [[0.10, 0.05, 0.05, 0.05, 0.05]; 4];
        assert_eq!(choose_batch_adaptive_k(4, 3, &collapsed, false), 0);

        let mid_prose = [[0.72, 0.35, 0.10, 0.10, 0.10]; 4];
        assert_eq!(choose_batch_adaptive_k(4, 3, &mid_prose, false), 1);

        let high_prose = [[0.72, 0.65, 0.20, 0.10, 0.10]; 4];
        assert_eq!(choose_batch_adaptive_k(4, 3, &high_prose, false), 2);

        let code = [[0.90, 0.88, 0.85, 0.80, 0.75]; 4];
        assert_eq!(choose_batch_adaptive_k(4, 3, &code, false), 3);

        // Probe step always verifies full max_k so deeper draft positions are re-measured.
        assert_eq!(choose_batch_adaptive_k(4, 3, &collapsed, true), 3);
    }
}
