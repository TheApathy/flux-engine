// SPDX-License-Identifier: AGPL-3.0-only

//! The attention lane's side of the V4.1 forward: `attn_block::AttnCore` + `forward::PassHook`.
//!
//! Architecture split: `attn_block.rs` computes qr, q, the window kv
//! and ring writes, `wpos`, the inverse RoPE and wo_a/wo_b. This file does, per layer:
//!
//! 1. the COMPRESSOR on kv-source layers {2,8,14,20}: this chunk's rows of `ckv`/`ik`, written
//!    at ABSOLUTE offsets into caches this object owns, plus the ratio-2 `pending` row. Nothing
//!    else can write them, so "ckv cleared per chunk" cannot be expressed;
//! 2. the INDEXER on index-source layers {2,8,14,20,24,28,32,36}: its own q/wts projections,
//!    the score, layer 20's candidate blocks, the top-k. Layer 20 also keeps the last-128-rows
//!    tail of its top-k and candidates, which the decoder replay installs before layer 21;
//! 3. the one-pass SPARSE ATTENTION on every layer (window-only on 0/1).
//!
//! The per-sequence state lives here because `Dsv41Model` serves ONE sequence. If it ever
//! serves several, this state moves into `V41Seq` by `&mut` — that is the trigger to watch.
//!
//! Parity is exercised via `crates/spark-model/examples/dsv41_attn_seam.rs`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::index::{
    CandidateMask, INDEX_HEAD_DIM, INDEX_HEADS, INDEX_TOPK, IndexKernels, IndexOps, cand_row_bytes,
    score_rows_per_block, score_width,
};
use crate::weight_loader::deepseek_v41::attn_block::{
    AttnCore, CoreArgs, CoreBatchArgs, RING, WINDOW,
};
use crate::weight_loader::deepseek_v41::device_allocs::{DeviceAllocs, SharedGpu};
use crate::weight_loader::deepseek_v41::dspark::T_VERIFY;
use crate::weight_loader::deepseek_v41::forward::{PassHook, PassKind};
use crate::weight_loader::deepseek_v41::fwd::Tap;
use crate::weight_loader::deepseek_v41::ops::{
    FWD_MODULE, Fp8Linear, Ops, RopeTable, bf16_tensor, bytemuck_i32,
};

/// Kernel module compiled from `cb3/dsv41_sparse_attn.cu`.
pub const ATTN_MODULE: &str = "dsv41_sparse_attn";
pub const KV_SOURCE_LAYERS: [usize; 4] = [2, 8, 14, 20];
pub const INDEX_SOURCE_LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
pub const CANDIDATE_SOURCE_LAYER: usize = 20;
/// Rows the decoder replay runs over (`window_size`).
pub const REPLAY_ROWS: usize = WINDOW;
pub const HEAD_DIM: usize = 512;
const HEADS_PER_BLOCK: usize = 8;
const ATTN_THREADS: u32 = 256;
/// Decode (T <= DECODE_MAX_T) uses the SPLIT-KV entry: keys cut into slices of this many,
/// one CTA per (row, head group, slice), then a combine. Measured at T=1 on runC_2048 L2's real
/// tensors: one-pass 527 us, split 82 us (6.4x; sweep 8/16/32/64 -> 16 fastest). Only the
/// within-row accumulation order changes: 99.98% of bf16 outputs identical to the one-pass
/// kernel, the rest 1 ulp (attn gate log). Used ONLY for Decode passes, so every PREFILL row
/// stays chunk-invariant bit-for-bit.
const DECODE_SLICE: usize = 16;
/// Maximum total decode/verify rows across a single or batched step (`C * block_len <= 16`, e.g.
/// `C = 4, k = 3 -> 16`, `C = 2, k = 5 -> 12`).
const DECODE_MAX_T: usize = 16;
/// Maximum combined rows `C * (k + 1)` in batched multi-sequence decode/verify (`core.rs`).
const BATCH_DECODE_MAX_T: usize = crate::weight_loader::deepseek_v41::ops::BATCH_VERIFY_MAX_T;
const HIDDEN: usize = 5120;
const Q_LORA: usize = 1280;
/// `wts` scale: `index_head_dim^-0.5 * index_n_heads^-0.5` = 1/64, exact in fp32.
const WTS_SCALE: f32 = 1.0 / 64.0;
const CANDIDATE_TOPK_BLOCKS: usize = 2048;
const CANDIDATE_BLOCK_SIZE: usize = 8;
/// `engine/model.py` MM_TILE. The reference runs EVERY activation GEMM on exactly this many
/// rows (`v41_ref.mm`), because cuBLAS picks its algorithm from M. Measured: with M = chunk
/// length, re-chunking the same prompt changed L20's replay-tail top-k on 19 of 128 rows.
const MM_TILE: usize = 16;
/// A prefill pass (the projection kernels are keyed on this, never on M).
fn is_prefill(st: &CoreState) -> bool {
    !st.batch_active && !matches!(st.kind, Some(PassKind::Decode | PassKind::Verify))
}

/// Default slot ID pre-allocated in [`SlotMode::SingleDefault`] for standalone single-sequence
/// drivers and gates.
const DEFAULT_SLOT_ID: u64 = 0;

/// How [`Dsv41SparseCore`] manages per-sequence compressed KV caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotMode {
    /// Pre-allocate slot `0` at load; `select_slot(_)` maps any unregistered ID to slot `0`.
    SingleDefault,
    /// Start with no KV slots; callers register/free each live sequence via `alloc_slot`/`free_slot`.
    ExplicitPerSequence,
}

/// `index_score_rows` tap: every this-many-th row of a pass (check_topk_overlap.py SAMPLE).
const TAP_ROW_STRIDE: usize = 64;

/// Bytes of the ONE fp32 score scratch all index layers share: `[rows, n_pad(max_seq)]`, rows =
/// [`score_rows_per_block`] (capped at the 32 MiB L2-resident budget: 48 rows at 128K, 16 at 1M).
/// Layers >= 20 run at ratio 1, so `n_c` reaches `max_seq`.
pub fn score_scratch_bytes(max_chunk: usize, max_seq: usize) -> usize {
    score_rows_per_block(max_chunk, max_seq) * score_width(max_seq) * 4
}

/// Run `gemm(x_tile, out_tile)` over `m` rows in MM_TILE-row tiles; the tail tile is zero-padded
/// so every call has the same M.
#[allow(clippy::too_many_arguments)]
fn tiled(
    gpu: &dyn GpuBackend,
    pad_in: DevicePtr,
    pad_out: DevicePtr,
    x: DevicePtr,
    out: DevicePtr,
    m: usize,
    in_row: usize,
    out_row: usize,
    stream: u64,
    gemm: impl Fn(DevicePtr, DevicePtr) -> Result<()>,
) -> Result<()> {
    let full = m / MM_TILE;
    for i in 0..full {
        gemm(
            x.offset(i * MM_TILE * in_row),
            out.offset(i * MM_TILE * out_row),
        )?;
    }
    let rem = m % MM_TILE;
    if rem > 0 {
        gpu.memset_async(pad_in, 0, MM_TILE * in_row, stream)?;
        gpu.copy_d2d_async(
            x.offset(full * MM_TILE * in_row),
            pad_in,
            rem * in_row,
            stream,
        )?;
        gemm(pad_in, pad_out)?;
        gpu.copy_d2d_async(
            pad_out,
            out.offset(full * MM_TILE * out_row),
            rem * out_row,
            stream,
        )?;
    }
    Ok(())
}

/// Per-phase wall time, ONLY when `ATLAS_DSV41_CORE_PROF=1`: every mark synchronizes the stream,
/// so a profiled run is slower and its total is not a throughput number. Off, it costs nothing.
struct Prof {
    on: bool,
    inner: Mutex<(Instant, BTreeMap<&'static str, (f64, u64)>)>,
}

impl Prof {
    fn new() -> Self {
        let on = std::env::var("ATLAS_DSV41_CORE_PROF").as_deref() == Ok("1");
        Self {
            on,
            inner: Mutex::new((Instant::now(), BTreeMap::new())),
        }
    }
    fn begin(&self, ops: &Ops) -> Result<()> {
        if self.on {
            ops.gpu.synchronize(ops.stream)?;
            self.inner.lock().expect("prof").0 = Instant::now();
        }
        Ok(())
    }
    fn mark(&self, ops: &Ops, name: &'static str) -> Result<()> {
        if self.on {
            ops.gpu.synchronize(ops.stream)?;
            let mut g = self.inner.lock().expect("prof");
            let now = Instant::now();
            let dt = now.duration_since(g.0).as_secs_f64() * 1e3;
            g.0 = now;
            let e = g.1.entry(name).or_insert((0.0, 0));
            e.0 += dt;
            e.1 += 1;
        }
        Ok(())
    }
}

/// Shared immutable compressor weights of one kv-source layer.
/// Per-sequence `ckv`/`ik`/`pending`/`before`/`save_kv`/`save_sc` buffers live in [`CoreSlot`].
struct KvSource {
    ratio: usize,
    /// r=2: fp32 copies (the reference runs this projection in TRUE fp32). r=1: bf16.
    wkv: DevicePtr,
    wgate: Option<DevicePtr>,
    norm: DevicePtr,
    wk: DevicePtr,
    k_norm: DevicePtr,
    rows_cap: usize,
}

/// Per-sequence compressed KV cache + ratio-2 pending state for one kv-source layer.
struct KvSlot {
    /// `[rows_cap, 512]` / `[rows_cap, 128]` bf16, `rows_cap = max_seq / r + 1`.
    ckv: DevicePtr,
    ik: DevicePtr,
    /// r=2 unpaired position carried across chunks: kv `[512]` f32 then score `[512]` f32.
    pending: DevicePtr,
    /// r=2 pending row saved before the last Verify pass for DSpark rollback.
    before: DevicePtr,
    /// r=2 per-sequence verify rollback staging (`[T_VERIFY, 512]` f32 each), isolated across
    /// concurrent sequences in batched DSpark verify (`block_len <= T_VERIFY`).
    save_kv: DevicePtr,
    save_sc: DevicePtr,
    has_pending: bool,
    /// Last compressor pass `(start, t, pending_before)` for rollback.
    last: Option<(usize, usize, bool)>,
}

/// Per-sequence mutable caches owned by [`Dsv41SparseCore`], keyed by `V41Seq::id`.
/// Dropping a `CoreSlot` frees every device buffer it allocated through [`Self::allocs`].
struct CoreSlot {
    kv: Vec<Option<KvSlot>>,
    tail: Tail,
    tail_state: TailState,
    /// Positions this sequence's core slot has absorbed (end of last pass, or rollback point).
    len: usize,
    /// Last kv-source layer published for this sequence: `(kv_layer, rows, ratio)`.
    /// Kept per-slot so interleaving another sequence between `EncoderChunk` and `Replay`
    /// never clobbers this sequence's L20 handle.
    published: Option<(usize, usize, usize)>,
    allocs: DeviceAllocs,
}

impl CoreSlot {
    fn allocate(shared: &SharedGpu, layers: &[Layer], n_pad_max: usize) -> Result<Self> {
        let gpu: &dyn GpuBackend = shared.as_ref();
        let mut allocs = DeviceAllocs::owned(shared.clone());
        let mut alloc = |bytes: usize| -> Result<DevicePtr> { allocs.alloc(gpu, bytes.max(256)) };

        let mut kv = Vec::with_capacity(layers.len());
        for lw in layers {
            if let Some(c) = &lw.kv {
                let ckv_bytes = c.rows_cap * HEAD_DIM * 2;
                let ik_bytes = c.rows_cap * INDEX_HEAD_DIM * 2;
                let ckv = alloc(ckv_bytes)?;
                let ik = alloc(ik_bytes)?;
                gpu.memset(ckv, 0, ckv_bytes)?;
                gpu.memset(ik, 0, ik_bytes)?;
                let (pending, before, save_kv, save_sc) = if c.ratio == 2 {
                    (
                        alloc(2 * HEAD_DIM * 4)?,
                        alloc(2 * HEAD_DIM * 4)?,
                        alloc(T_VERIFY * HEAD_DIM * 4)?,
                        alloc(T_VERIFY * HEAD_DIM * 4)?,
                    )
                } else {
                    (
                        DevicePtr::NULL,
                        DevicePtr::NULL,
                        DevicePtr::NULL,
                        DevicePtr::NULL,
                    )
                };
                kv.push(Some(KvSlot {
                    ckv,
                    ik,
                    pending,
                    before,
                    save_kv,
                    save_sc,
                    has_pending: false,
                    last: None,
                }));
            } else {
                kv.push(None);
            }
        }
        let tail = Tail {
            topk: [
                alloc(REPLAY_ROWS * INDEX_TOPK * 8)?,
                alloc(REPLAY_ROWS * INDEX_TOPK * 8)?,
            ],
            cand: [
                alloc(REPLAY_ROWS * cand_row_bytes(n_pad_max))?,
                alloc(REPLAY_ROWS * cand_row_bytes(n_pad_max))?,
            ],
            cand_cap: n_pad_max,
        };
        Ok(Self {
            kv,
            tail,
            tail_state: TailState::default(),
            len: 0,
            published: None,
            allocs,
        })
    }

    fn reset_for_new_prompt(&mut self) {
        for slot in self.kv.iter_mut().flatten() {
            slot.has_pending = false;
            slot.last = None;
        }
        self.len = 0;
        self.published = None;
        self.tail_state = TailState::default();
    }
}

struct Indexer {
    wq_b: Fp8Linear,
    weights_proj: DevicePtr,
}

struct Layer {
    ratio: usize,
    kv: Option<KvSource>,
    idx: Option<Indexer>,
}

/// Fixed scratch, sized at load.
struct Scratch {
    xf: DevicePtr,
    kvl: DevicePtr,
    sc: DevicePtr,
    latent: DevicePtr,
    pos: DevicePtr,
    deq: DevicePtr,
    qi: DevicePtr,
    wraw: DevicePtr,
    wts: DevicePtr,
    score: DevicePtr,
    score_bytes: usize,
    /// Rows the score/block scratch holds: the indexer walks a chunk in blocks of this many.
    score_rows: usize,
    cand: DevicePtr,
    blocks: DevicePtr,
    pad_in: DevicePtr,
    pad_out: DevicePtr,
    /// Shared active indexer selection `[max_chunk, 512]` i64 (reused across all 8 index layers,
    /// which execute sequentially; L20 copies its replay tail into `slot.tail.topk` before L24).
    topk: DevicePtr,
    /// Static decode: the pass's index-key rows before they are published `[DECODE_MAX_T, 128]`.
    iks: DevicePtr,
    /// Batched multi-sequence attention pointer tables (`[DECODE_MAX_T]` u64 each).
    batch_rings: DevicePtr,
    batch_ckvs: DevicePtr,
    /// TAPS: every TAP_ROW_STRIDE-th score row of the pass `[ceil(max_chunk / 64), n_pad]` fp32
    /// (`ATLAS_DSV41_TAP_INDEX_SCORE=1` at load, else NULL), and a small host-value buffer.
    tap_rows: DevicePtr,
    tap_val: DevicePtr,
}

/// Mutable per-core / per-pass state across all active sequence slots.
struct CoreState {
    slots: HashMap<u64, CoreSlot>,
    active_slot: u64,
    /// The selection the next attention reads, and the candidate mask the next indexer reads
    /// (single-sequence pass).
    topk: Option<DevicePtr>,
    cand: Option<(DevicePtr, usize)>,
    kind: Option<PassKind>,
    pass_start: usize,
    pass_t: usize,
    /// Static decode: where the pass start lives on the device when the caller owns it (graph
    /// replay), and whether the core has written its own copy for the current pass otherwise.
    dstart_ext: Option<DevicePtr>,
    dstart_written: bool,
    /// TAPS: the last indexer's score width and n_c (what `taps` dumps for that layer).
    tap_ld: usize,
    tap_n_c: usize,
    /// Active batched multi-sequence decode/verify state (`C >= 2`, `C * block_len <= DECODE_MAX_T`).
    batch_active: bool,
    batch_block_len: usize,
    batch_seq_ids: Vec<u64>,
    batch_starts: Vec<usize>,
    batch_topk: Option<DevicePtr>,
    batch_cand: Vec<Option<(DevicePtr, usize)>>,
}

impl CoreState {
    fn active_slot(&self) -> Result<&CoreSlot> {
        let id = self.active_slot;
        self.slots
            .get(&id)
            .with_context(|| format!("dsv41 sparse core: no slot allocated for seq_id {id}"))
    }

    fn active_slot_mut(&mut self) -> Result<&mut CoreSlot> {
        let id = self.active_slot;
        self.slots
            .get_mut(&id)
            .with_context(|| format!("dsv41 sparse core: no slot allocated for seq_id {id}"))
    }
}

#[derive(Default)]
struct TailState {
    cur: usize,
    rows: usize,
    ld: usize,
}

struct Tail {
    topk: [DevicePtr; 2],
    cand: [DevicePtr; 2],
    cand_cap: usize,
}

pub struct Dsv41SparseCore {
    shared: SharedGpu,
    slot_mode: SlotMode,
    layers: Vec<Layer>,
    eps: f32,
    max_chunk: usize,
    max_seq: usize,
    attn_kernel: KernelHandle,
    split_kernel: KernelHandle,
    /// Decode/verify tensor-core entry (defaults to `hpc = 32`,
    /// `dsv41_sparse_attn_mma32h`; `ATLAS_DSV41_ATTN_HPC` selects 16/32/64 heads
    /// per CTA and `ATLAS_DSV41_ATTN_FA=1` selects the FA2-style 16/32-head
    /// entry). `ATLAS_DSV41_ATTN_MMA=0` restores the one-pass kernel (A/B arm only).
    mma_kernel: Option<(KernelHandle, usize)>,
    /// Prefill (`t >= 256`) tensor-core entry (`dsv41_sparse_attn_mma64`, 64 heads/CTA):
    /// halves `CKV` random DRAM gathers once `CKV` exceeds L2, bit-identical to `mma32h`.
    /// Disabled when `ATLAS_DSV41_ATTN_HPC`, `ATLAS_DSV41_ATTN_FA=1`, or `ATLAS_DSV41_ATTN_MMA=0`
    /// is explicitly requested.
    mma_prefill_kernel: Option<(KernelHandle, usize)>,
    /// Single-launch batched `mma32h` across `C` sequences (`dsv41_sparse_attn_mma32h_batch`).
    mma_batch_kernel: Option<KernelHandle>,
    combine_kernel: KernelHandle,
    /// `[part_rows, 64, S, 2 + 512]` fp32 split partials (`part_rows = 1` by default, `-75.3 MiB`;
    /// expands to `T_VERIFY` only when `ATLAS_DSV41_ATTN_MMA_BATCH_MAX_C` forces batched split-KV).
    part: DevicePtr,
    part_rows: usize,
    /// `ATLAS_DSV41_ATTN_LB=1`: `dsv41_sparse_attn_split_lb` (the combine fused by last-block-done,
    /// byte-identical to split + combine) and its `[part_rows, 64 / 8]` u32 tickets (zeroed).
    split_lb: Option<(KernelHandle, DevicePtr)>,
    idx: IndexKernels,
    rope_c: RopeTable,
    s: Scratch,
    st: Mutex<CoreState>,
    prof: Prof,
    /// `ATLAS_DSV41_ATTN_SPLIT=0` forces the one-pass kernel for decode too (A/B arm only).
    split_on: bool,
    /// `ATLAS_DSV41_COMP_CUBLAS=1`: the ratio-2 compressor's fp32 projections and the indexer's
    /// weights_proj as the reference issues them (cuBLASLt, 16-row tiles) instead of the
    /// deterministic `dsv41_gemm_f32_nt` / `dsv41_gemm_bf16_smalln` (A/B arm only).
    comp_cublas_tiled: bool,
    /// `ATLAS_DSV41_CORE_STATIC=1` (or [`Self::set_static_decode`]): Decode/Verify passes with
    /// T <= DECODE_MAX_T run shape-static -- no launch reads a host value that changes per step.
    static_on: std::sync::atomic::AtomicBool,
    /// The core's own device copy of the pass start, used when no caller pointer is set.
    own_dstart: DevicePtr,
    /// Static decode score width: `score_width(max_seq)`, the widest any pass can need.
    static_ld: usize,
    /// Prefill projections as ONE launch (`ATLAS_DSV41_CORE_TILED=1` restores the 16-row tile
    /// loops, A/B only): index q via the fused FP8 GEMM, ik / L20 wkv via the pinned bf16 GEMM
    /// whenever `prefill == true` (while decode/verify passes keep the 16-row tile regardless of M).
    fp8: Option<super::fp8_gemm::Fp8Gemm>,
    /// Owns every shared device allocation above; per-sequence slot buffers live in each
    /// [`CoreSlot`]'s own `DeviceAllocs`. Both free automatically on drop.
    allocs: DeviceAllocs,
}

/// Max concurrent batch `C` kept on single-launch `mma32h_batch` before falling back to
/// per-sequence split-KV (`usize::MAX` by default; overridable via `ATLAS_DSV41_ATTN_MMA_BATCH_MAX_C`).
fn mma_batch_max_c() -> usize {
    static MAX_C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_C.get_or_init(|| {
        std::env::var("ATLAS_DSV41_ATTN_MMA_BATCH_MAX_C")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(usize::MAX)
    })
}

/// Widen a bf16 weight to an fp32 copy at load. Launches `dsv41_fwd::dsv41_bf16_to_f32` directly
/// rather than through `Dsv41Kernels::load`, which also allocates decode scratch this core would
/// not own (caught by the drop test: 46 live allocations, 45 recorded).
fn dev_f32_copy(
    gpu: &dyn GpuBackend,
    cvt: KernelHandle,
    bf: DevicePtr,
    out: DevicePtr,
    n: usize,
) -> Result<DevicePtr> {
    let stream = gpu.default_stream();
    KernelLaunch::new(gpu, cvt)
        .grid([u32::try_from(n.div_ceil(256))?, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(bf)
        .arg_ptr(out)
        .arg_u64(n as u64)
        .launch(stream)?;
    gpu.synchronize(stream)?;
    Ok(out)
}

impl Dsv41SparseCore {
    /// `freqs_c` is the forward's YaRN table (the compressed rows and every indexer query use
    /// it on every layer, SPEC sec 6). `max_seq` sizes the caches; `max_chunk` the scratch.
    /// Pre-allocates a single default KV slot for standalone drivers and gates.
    pub fn load(
        gpu: &SharedGpu,
        store: &WeightStore,
        config: &ModelConfig,
        max_seq: usize,
        max_chunk: usize,
        freqs_c: RopeTable,
    ) -> Result<Self> {
        Self::load_with_mode(
            gpu,
            store,
            config,
            max_seq,
            max_chunk,
            freqs_c,
            40,
            SlotMode::SingleDefault,
        )
    }

    /// Serving constructor: allocates per-sequence compressed KV caches on demand via
    /// [`PassHook::alloc_slot`] / [`PassHook::free_slot`] so multiple concurrent sequences stay
    /// isolated and idle memory stays minimal.
    pub fn load_multi_slot(
        gpu: &SharedGpu,
        store: &WeightStore,
        config: &ModelConfig,
        max_seq: usize,
        max_chunk: usize,
        freqs_c: RopeTable,
    ) -> Result<Self> {
        Self::load_with_mode(
            gpu,
            store,
            config,
            max_seq,
            max_chunk,
            freqs_c,
            40,
            SlotMode::ExplicitPerSequence,
        )
    }

    /// Layers `0..n_layers` only — for drivers that load a layer prefix of the checkpoint.
    pub fn load_prefix(
        shared: &SharedGpu,
        store: &WeightStore,
        config: &ModelConfig,
        max_seq: usize,
        max_chunk: usize,
        freqs_c: RopeTable,
        n_layers: usize,
    ) -> Result<Self> {
        Self::load_with_mode(
            shared,
            store,
            config,
            max_seq,
            max_chunk,
            freqs_c,
            n_layers,
            SlotMode::SingleDefault,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_with_mode(
        shared: &SharedGpu,
        store: &WeightStore,
        config: &ModelConfig,
        max_seq: usize,
        max_chunk: usize,
        freqs_c: RopeTable,
        n_layers: usize,
        slot_mode: SlotMode,
    ) -> Result<Self> {
        ensure!(
            (1..=40).contains(&n_layers),
            "n_layers {n_layers} outside 1..=40"
        );
        let gpu: &dyn GpuBackend = shared.as_ref();
        ensure!(
            config.num_attention_heads == 64,
            "V4.1 attention is 64 heads, config says {}",
            config.num_attention_heads
        );
        ensure!(
            max_chunk <= RING - WINDOW,
            "chunk {max_chunk} would overwrite window rows still in use"
        );
        ensure!(
            freqs_c.positions >= max_seq,
            "freqs_c covers {} positions, max_seq is {max_seq}",
            freqs_c.positions
        );
        let cvt = gpu
            .kernel(FWD_MODULE, "dsv41_bf16_to_f32")
            .context("dsv41_fwd::dsv41_bf16_to_f32 not in the PTX")?;
        let idx = IndexKernels::load(gpu)?;
        let split_kernel = gpu
            .kernel(ATTN_MODULE, "dsv41_sparse_attn_split")
            .context("dsv41_sparse_attn_split not in the PTX")?;
        // Heads per CTA for the tensor-core entry: 16 (4 warps), 32 or 64 (the same warps fused,
        // sharing one K gather per tile). All three are BYTE-IDENTICAL (attn gate); the choice is
        // speed only. Default uses `mma32h` for decode/verify (`t < 256`) and `mma64` for prefill
        // (`t >= 256`) unless `ATLAS_DSV41_ATTN_HPC` overrides it.
        let hpc_override: Option<usize> = std::env::var("ATLAS_DSV41_ATTN_HPC")
            .ok()
            .and_then(|v| v.parse().ok());
        let hpc = hpc_override.unwrap_or(32);
        let fa = std::env::var("ATLAS_DSV41_ATTN_FA").as_deref() == Ok("1");
        let mma_kernel = if std::env::var("ATLAS_DSV41_ATTN_MMA").as_deref() == Ok("0") {
            None
        } else {
            // ATLAS_DSV41_ATTN_FA=1: the FA2-style restructure (softmax in registers, 2 syncs per
            // tile), byte-identical to the mma entries by construction (attn gate). 16/32 only.
            let name = match (hpc, fa) {
                (16, false) => "dsv41_sparse_attn_mma",
                (32, false) => "dsv41_sparse_attn_mma32h",
                (64, false) => "dsv41_sparse_attn_mma64",
                (16, true) => "dsv41_sparse_attn_fa16h",
                (32, true) => "dsv41_sparse_attn_fa32h",
                (o, _) => anyhow::bail!(
                    "ATLAS_DSV41_ATTN_HPC={o}: use 16, 32 or 64 (16 or 32 with ATLAS_DSV41_ATTN_FA=1)"
                ),
            };
            Some((
                gpu.kernel(ATTN_MODULE, name)
                    .with_context(|| format!("{name} not in the PTX"))?,
                hpc,
            ))
        };
        let mma_prefill_kernel = if mma_kernel.is_some() && hpc_override.is_none() && !fa {
            Some((
                gpu.kernel(ATTN_MODULE, "dsv41_sparse_attn_mma64")
                    .context("dsv41_sparse_attn_mma64 not in the PTX")?,
                64,
            ))
        } else {
            None
        };
        let mma_batch_kernel = if mma_kernel.is_some() {
            let fa = std::env::var("ATLAS_DSV41_ATTN_FA").as_deref() == Ok("1");
            if fa {
                gpu.kernel(ATTN_MODULE, "dsv41_sparse_attn_fa32h_batch")
                    .or_else(|_| gpu.kernel(ATTN_MODULE, "dsv41_sparse_attn_mma32h_batch"))
                    .ok()
            } else {
                gpu.kernel(ATTN_MODULE, "dsv41_sparse_attn_mma32h_batch")
                    .ok()
            }
        } else {
            None
        };
        let combine_kernel = gpu
            .kernel(ATTN_MODULE, "dsv41_sparse_attn_combine")
            .context("dsv41_sparse_attn_combine not in the PTX")?;
        let attn_kernel = gpu
            .kernel(ATTN_MODULE, "dsv41_sparse_attn_w32")
            .with_context(|| {
                format!("{ATTN_MODULE}::dsv41_sparse_attn_w32 is not in the compiled PTX")
            })?;
        let total = std::cell::Cell::new(0usize);
        // Every allocation goes through ONE owned guard: freed when the core drops, and freed
        // with the error if this constructor fails half-way (TUI model swap).
        let allocs = std::cell::RefCell::new(DeviceAllocs::owned(shared.clone()));
        let alloc = |bytes: usize| -> Result<DevicePtr> {
            total.set(total.get() + bytes);
            allocs.borrow_mut().alloc(gpu, bytes.max(256))
        };

        let mut layers = Vec::with_capacity(n_layers);
        for layer in 0..n_layers {
            let ratio = *config
                .compress_ratios
                .get(layer)
                .with_context(|| format!("no compress_ratio for layer {layer}"))?;
            let p = |s: &str| format!("layers.{layer}.attn.{s}");
            let kv = if KV_SOURCE_LAYERS.contains(&layer) {
                ensure!(
                    ratio == 1 || ratio == 2,
                    "kv-source layer {layer} has ratio {ratio}"
                );
                ensure!(
                    store.contains(&p("compressor.wgate.weight")) == (ratio == 2),
                    "layer {layer}: compressor.wgate must exist exactly on ratio-2 layers"
                );
                let wkv_bf = bf16_tensor(store, &p("compressor.wkv.weight"), &[HEAD_DIM, HIDDEN])?;
                let (wkv, wgate) = if ratio == 2 {
                    let g = bf16_tensor(store, &p("compressor.wgate.weight"), &[HEAD_DIM, HIDDEN])?;
                    let wkv_f32 = dev_f32_copy(
                        gpu,
                        cvt,
                        wkv_bf,
                        alloc(HEAD_DIM * HIDDEN * 4)?,
                        HEAD_DIM * HIDDEN,
                    )?;
                    let wgate_f32 = dev_f32_copy(
                        gpu,
                        cvt,
                        g,
                        alloc(HEAD_DIM * HIDDEN * 4)?,
                        HEAD_DIM * HIDDEN,
                    )?;
                    if slot_mode == SlotMode::ExplicitPerSequence
                        && std::env::var("ATLAS_DSV41_NVFP4_RECLAIM_FP8").as_deref() != Ok("0")
                    {
                        gpu.synchronize(gpu.default_stream())?;
                        let _ = store.release_consumed_alias(
                            &p("compressor.wkv.weight"),
                            wkv_bf,
                            WeightDtype::BF16,
                            gpu,
                        )?;
                        let _ = store.release_consumed_alias(
                            &p("compressor.wgate.weight"),
                            g,
                            WeightDtype::BF16,
                            gpu,
                        )?;
                    }
                    (wkv_f32, Some(wgate_f32))
                } else {
                    (wkv_bf, None)
                };
                let rows_cap = max_seq / ratio + 1;
                Some(KvSource {
                    ratio,
                    wkv,
                    wgate,
                    norm: bf16_tensor(store, &p("compressor.norm.weight"), &[HEAD_DIM])?,
                    wk: bf16_tensor(store, &p("indexer.wk.weight"), &[INDEX_HEAD_DIM, HEAD_DIM])?,
                    k_norm: bf16_tensor(store, &p("indexer.k_norm.weight"), &[INDEX_HEAD_DIM])?,
                    rows_cap,
                })
            } else {
                None
            };
            let idx = if INDEX_SOURCE_LAYERS.contains(&layer) {
                let wq_b = Fp8Linear::load(
                    store,
                    &p("indexer.wq_b"),
                    INDEX_HEADS * INDEX_HEAD_DIM,
                    Q_LORA,
                )?;
                let wt = store.get(&p("indexer.weights_proj.weight"))?;
                ensure!(
                    wt.dtype == WeightDtype::BF16 && wt.shape == [INDEX_HEADS, HIDDEN],
                    "indexer.weights_proj: {:?} {:?}",
                    wt.dtype,
                    wt.shape
                );
                Some(Indexer {
                    wq_b,
                    weights_proj: wt.ptr,
                })
            } else {
                None
            };
            layers.push(Layer { ratio, kv, idx });
        }

        let n_pad_max = score_width(max_seq);
        let score_bytes = score_scratch_bytes(max_chunk, max_seq);
        // ATLAS_DSV41_SCORE_ROWS: GATE ONLY -- force smaller row blocks to prove blocking changes no
        // byte (runJ digest A/B). Never larger than the budget allows.
        let score_rows = match std::env::var("ATLAS_DSV41_SCORE_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(r) => r.clamp(DECODE_MAX_T, score_rows_per_block(max_chunk, max_seq)),
            None => score_rows_per_block(max_chunk, max_seq),
        };
        ensure!(
            score_rows >= DECODE_MAX_T,
            "score blocks of {score_rows} rows cannot hold a decode pass"
        );
        let row = HEAD_DIM * 4;
        let s = Scratch {
            xf: alloc(max_chunk * HIDDEN * 4)?,
            kvl: alloc((max_chunk + 1) * row)?,
            sc: alloc((max_chunk + 1) * row)?,
            latent: alloc((max_chunk + 1) * HEAD_DIM * 2)?,
            pos: alloc(max_chunk * 4)?,
            deq: alloc(INDEX_HEADS * INDEX_HEAD_DIM * Q_LORA * 2)?,
            qi: alloc(max_chunk * INDEX_HEADS * INDEX_HEAD_DIM * 2)?,
            wraw: alloc(max_chunk * INDEX_HEADS * 2)?,
            wts: alloc(max_chunk * INDEX_HEADS * 4)?,
            score: alloc(score_bytes)?,
            score_bytes,
            score_rows,
            cand: alloc(max_chunk * cand_row_bytes(n_pad_max))?,
            blocks: alloc(score_rows * n_pad_max.div_ceil(CANDIDATE_BLOCK_SIZE) * 4)?,
            pad_in: alloc(MM_TILE * HIDDEN * 4)?,
            pad_out: alloc(MM_TILE * INDEX_HEADS * INDEX_HEAD_DIM * 4)?,
            topk: alloc(max_chunk * INDEX_TOPK * 8)?,
            iks: alloc(BATCH_DECODE_MAX_T * INDEX_HEAD_DIM * 2)?,
            batch_rings: alloc(BATCH_DECODE_MAX_T * 8)?,
            batch_ckvs: alloc(BATCH_DECODE_MAX_T * 8)?,
            tap_rows: if std::env::var("ATLAS_DSV41_TAP_INDEX_SCORE").as_deref() == Ok("1") {
                alloc(max_chunk.div_ceil(TAP_ROW_STRIDE) * n_pad_max * 4)?
            } else {
                DevicePtr::NULL
            },
            tap_val: alloc(16)?,
        };
        let own_dstart = alloc(4)?;
        let part_rows = if mma_batch_max_c() < usize::MAX {
            T_VERIFY
        } else {
            1
        };
        let part = alloc(
            part_rows * 64 * (WINDOW + INDEX_TOPK).div_ceil(DECODE_SLICE) * (2 + HEAD_DIM) * 4,
        )?;
        let split_lb = if std::env::var("ATLAS_DSV41_ATTN_LB").as_deref() == Ok("1") {
            let k = gpu
                .kernel(ATTN_MODULE, "dsv41_sparse_attn_split_lb")
                .context("dsv41_sparse_attn_split_lb not in the PTX")?;
            let tickets_bytes = (part_rows * (64 / HEADS_PER_BLOCK) * 4).max(256);
            let tickets = alloc(tickets_bytes)?;
            gpu.memset(tickets, 0, tickets_bytes)?;
            Some((k, tickets))
        } else {
            None
        };
        let mut slots = HashMap::new();
        if slot_mode == SlotMode::SingleDefault {
            slots.insert(
                DEFAULT_SLOT_ID,
                CoreSlot::allocate(shared, &layers, n_pad_max)?,
            );
        }
        tracing::info!(
            "dsv41 sparse core: {:.2} GB shared device (score scratch {:.1} MB = [{score_rows}, {n_pad_max}] fp32; \
             max_seq {max_seq}, mode={slot_mode:?})",
            total.get() as f64 / 1e9,
            score_bytes as f64 / 1e6
        );
        if std::env::var("ATLAS_DSV41_GEMM_F32_V1").as_deref() == Ok("1") {
            // A/B arm only: the compressor's prefill projections back on the 64x64 GEMM.
            super::index::GEMM_F32_V1.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if std::env::var("ATLAS_DSV41_GEMV_F32").as_deref() == Ok("0") {
            // A/B arm only: route small-M compressor projections to the fp32 GEMM
            // (`dsv41_gemm_f32_nt_v2`, or `dsv41_gemm_f32_nt` when `GEMM_F32_V1` is set).
            super::index::GEMV_F32_OFF.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(Self {
            shared: shared.clone(),
            slot_mode,
            layers,
            eps: config.rms_norm_eps as f32,
            max_chunk,
            max_seq,
            attn_kernel,
            split_kernel,
            mma_kernel,
            mma_prefill_kernel,
            mma_batch_kernel,
            combine_kernel,
            part,
            part_rows,
            split_lb,
            idx,
            rope_c: freqs_c,
            s,
            st: Mutex::new(CoreState {
                slots,
                active_slot: DEFAULT_SLOT_ID,
                topk: None,
                cand: None,
                kind: None,
                pass_start: 0,
                pass_t: 0,
                dstart_ext: None,
                dstart_written: false,
                tap_ld: 0,
                tap_n_c: 0,
                batch_active: false,
                batch_block_len: 1,
                batch_seq_ids: Vec::new(),
                batch_starts: Vec::new(),
                batch_topk: None,
                batch_cand: Vec::new(),
            }),
            prof: Prof::new(),
            allocs: allocs.into_inner(),
            split_on: std::env::var("ATLAS_DSV41_ATTN_SPLIT").as_deref() != Ok("0"),
            comp_cublas_tiled: std::env::var("ATLAS_DSV41_COMP_CUBLAS").as_deref() == Ok("1"),
            static_on: std::sync::atomic::AtomicBool::new(
                std::env::var("ATLAS_DSV41_CORE_STATIC").as_deref() == Ok("1"),
            ),
            own_dstart,
            static_ld: n_pad_max,
            fp8: if std::env::var("ATLAS_DSV41_CORE_TILED").as_deref() == Ok("1") {
                None
            } else {
                Some(super::fp8_gemm::Fp8Gemm::load(gpu)?)
            },
        })
    }

    /// Device allocations this core (plus all currently allocated sequence slots) owns.
    pub fn allocation_count(&self) -> usize {
        let slot_allocs: usize = self
            .st
            .lock()
            .expect("core state poisoned")
            .slots
            .values()
            .map(|slot| slot.allocs.len())
            .sum();
        self.allocs.len() + slot_allocs
    }

    /// Allocate per-sequence compressed KV caches (`ckv`, `ik`, `pending`, `tail`) for `seq_id`.
    pub fn alloc_slot(&self, seq_id: u64) -> Result<()> {
        if self.slot_mode == SlotMode::SingleDefault {
            return Ok(());
        }
        let slot = CoreSlot::allocate(&self.shared, &self.layers, self.static_ld)?;
        let mut st = self.st.lock().expect("core state poisoned");
        ensure!(
            !st.slots.contains_key(&seq_id),
            "dsv41 sparse core: slot already allocated for seq_id {seq_id}"
        );
        st.slots.insert(seq_id, slot);
        Ok(())
    }

    /// Free per-sequence compressed KV caches for `seq_id` (RAII drop releases all GPU buffers).
    pub fn free_slot(&self, seq_id: u64) -> Result<()> {
        if self.slot_mode == SlotMode::SingleDefault {
            return Ok(());
        }
        let mut st = self.st.lock().expect("core state poisoned");
        st.slots.remove(&seq_id);
        Ok(())
    }

    /// Bind subsequent single-sequence passes on this core to `seq_id`.
    pub fn select_slot(&self, seq_id: u64) -> Result<()> {
        let mut st = self.st.lock().expect("core state poisoned");
        match self.slot_mode {
            SlotMode::SingleDefault => {
                st.active_slot = DEFAULT_SLOT_ID;
            }
            SlotMode::ExplicitPerSequence => {
                ensure!(
                    st.slots.contains_key(&seq_id),
                    "dsv41 sparse core: select_slot({seq_id}) for unallocated sequence"
                );
                st.active_slot = seq_id;
            }
        }
        Ok(())
    }

    /// This layer's `(ckv, ik)` caches for the active slot, if it is a kv-source layer (for gates).
    pub fn caches(&self, layer: usize) -> Option<(DevicePtr, DevicePtr)> {
        let st = self.st.lock().expect("core state poisoned");
        let slot = st.slots.get(&st.active_slot)?;
        slot.kv.get(layer)?.as_ref().map(|k| (k.ckv, k.ik))
    }

    /// The selection the current pass's attention reads, and L20's replay tail
    /// `(topk, cand, cand_ld, rows)` (for gates).
    pub fn current_topk(&self) -> Option<DevicePtr> {
        self.st.lock().expect("core state poisoned").topk
    }
    pub fn current_candidates(&self) -> Option<(DevicePtr, usize)> {
        self.st.lock().expect("core state poisoned").cand
    }
    pub fn replay_tail(&self) -> (DevicePtr, DevicePtr, usize, usize) {
        let st = self.st.lock().expect("core state poisoned");
        let slot = st.active_slot().expect("replay_tail without active slot");
        (
            slot.tail.topk[slot.tail_state.cur],
            slot.tail.cand[slot.tail_state.cur],
            slot.tail_state.ld,
            slot.tail_state.rows,
        )
    }

    /// `ATLAS_DSV41_CORE_PROF=1` breakdown so far: (phase, total ms, calls), then resets it.
    pub fn prof_take(&self) -> Vec<(&'static str, f64, u64)> {
        let mut g = self.prof.inner.lock().expect("prof");
        std::mem::take(&mut g.1)
            .into_iter()
            .map(|(k, (ms, n))| (k, ms, n))
            .collect()
    }

    /// DSpark ROLLBACK: discard every position >= `n` (`engine/model.py` `Caches.rollback`).
    ///
    /// Only the ratio-2 compressor carries state across positions: its unpaired `pending` row.
    /// It is restored from the LAST pass's saved inputs: `n` even -> nothing pending; else the
    /// row for position n-1, which is either in the last pass (its saved projection) or the one
    /// that pass started from. Everything else is append-only at absolute offsets -- ckv/ik rows,
    /// L20's cache, the rings (the caller's) -- so rows >= n are simply rewritten by the next
    /// pass before anything reads them (compressed row j is visible only to positions >= j*r,
    /// and the next pass writes row j before attending). Rolling back past the last pass's
    /// start is refused: those inputs are no longer kept.
    pub fn rollback(&self, gpu: &dyn GpuBackend, n: usize, stream: u64) -> Result<()> {
        self.rollback_inner(gpu, n, true, stream)
    }

    /// NEGATIVE CONTROL ONLY: truncate the length but SKIP the pending restore -- the bug the
    /// rollback gate must be able to see.
    pub fn control_rollback_without_restore(
        &self,
        gpu: &dyn GpuBackend,
        n: usize,
        stream: u64,
    ) -> Result<()> {
        self.rollback_inner(gpu, n, false, stream)
    }

    fn rollback_inner(
        &self,
        gpu: &dyn GpuBackend,
        n: usize,
        restore: bool,
        stream: u64,
    ) -> Result<()> {
        let mut st = self.st.lock().expect("core state poisoned");
        let slot = st.active_slot_mut()?;
        ensure!(
            n <= slot.len,
            "rollback({n}) past the {} positions held",
            slot.len
        );
        let row = HEAD_DIM * 4;
        for (layer, lw) in self.layers.iter().enumerate() {
            let Some(c) = lw.kv.as_ref() else { continue };
            if c.ratio != 2 || !restore {
                continue;
            }
            let kslot = slot.kv[layer].as_mut().expect("kv slot matches layer");
            let Some((s0, t0, pend_before)) = kslot.last else {
                // Never compressed in this sequence (a gate driving a subset of layers): it holds
                // no pending row to restore.
                ensure!(
                    !kslot.has_pending,
                    "layer {layer}: pending row with no compressor pass recorded"
                );
                continue;
            };
            if n.is_multiple_of(2) {
                kslot.has_pending = false;
                continue;
            }
            let p = n - 1; // the position left unpaired at n
            if p >= s0 && p < s0 + t0 {
                ensure!(
                    t0 <= T_VERIFY,
                    "layer {layer}: rollback({n}) into prefill chunk of length {t0} > {T_VERIFY} is not supported"
                );
                gpu.copy_d2d_async(
                    kslot.save_kv.offset((p - s0) * row),
                    kslot.pending,
                    row,
                    stream,
                )?;
                gpu.copy_d2d_async(
                    kslot.save_sc.offset((p - s0) * row),
                    kslot.pending.offset(row),
                    row,
                    stream,
                )?;
            } else if p + 1 == s0 {
                ensure!(
                    pend_before,
                    "layer {layer}: position {p} should have been pending before the pass at {s0}"
                );
                gpu.copy_d2d_async(kslot.before, kslot.pending, 2 * row, stream)?;
            } else {
                anyhow::bail!(
                    "rollback({n}) reaches before the last pass (start {s0}); the compressor input for position {p} is no longer kept"
                );
            }
            kslot.has_pending = true;
        }
        slot.len = n;
        st.kind = None; // the next pass starts clean
        st.batch_active = false;
        Ok(())
    }

    /// NEGATIVE CONTROL ONLY: forget the carried ratio-2 row at `layer`, as a port that
    /// dropped it would. Nothing in the forward calls it.
    pub fn control_drop_pending(&self, layer: usize) {
        let mut st = self.st.lock().expect("core state poisoned");
        if let Ok(slot) = st.active_slot_mut()
            && let Some(Some(kslot)) = slot.kv.get_mut(layer)
        {
            kslot.has_pending = false;
        }
    }

    /// GATE SCAFFOLDING ONLY: install a captured state for the decoder replay — L20's
    /// compressed cache (`rows` rows of ckv/ik, copied into the core's OWN caches) and the replay
    /// tail's candidate mask `[tail_rows, cand_ld]` — so a capture holding only replay layers
    /// (runI: L24/L28) can be gated teacher-forced. Nothing in the forward calls it.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_seed_replay(
        &self,
        gpu: &dyn GpuBackend,
        ckv: DevicePtr,
        ik: DevicePtr,
        rows: usize,
        cand: DevicePtr,
        cand_ld: usize,
        tail_rows: usize,
    ) -> Result<()> {
        let c = self
            .layers
            .get(CANDIDATE_SOURCE_LAYER)
            .and_then(|l| l.kv.as_ref())
            .context("layer 20 not loaded")?;
        let mut st = self.st.lock().expect("core state poisoned");
        let slot = st.active_slot_mut()?;
        ensure!(
            rows <= c.rows_cap && cand_ld <= slot.tail.cand_cap && tail_rows <= REPLAY_ROWS,
            "seed exceeds the caches"
        );
        let kslot = slot.kv[CANDIDATE_SOURCE_LAYER]
            .as_ref()
            .context("layer 20 kv slot missing")?;
        gpu.copy_d2d(ckv, kslot.ckv, rows * HEAD_DIM * 2)?;
        gpu.copy_d2d(ik, kslot.ik, rows * INDEX_HEAD_DIM * 2)?;
        let cur = slot.tail_state.cur;
        gpu.copy_d2d(
            cand,
            slot.tail.cand[cur],
            tail_rows * cand_row_bytes(cand_ld),
        )?;
        gpu.memset(slot.tail.topk[cur], 0xFF, REPLAY_ROWS * INDEX_TOPK * 8)?;
        slot.tail_state = TailState {
            cur,
            rows: tail_rows,
            ld: cand_ld,
        };
        slot.published = Some((CANDIDATE_SOURCE_LAYER, rows, c.ratio));
        Ok(())
    }

    fn compress(&self, ops: &Ops, a: &CoreArgs, st: &mut CoreState) -> Result<()> {
        let (layer, t, start, stream) = (a.layer, a.t, a.start, ops.stream);
        let c = self.layers[layer].kv.as_ref().expect("kv-source");
        let prefill = is_prefill(st);
        let slot = st.active_slot_mut()?;
        let kslot = slot.kv[layer].as_mut().expect("kv slot");
        let gpu = ops.gpu;
        let iops = IndexOps {
            gpu,
            k: &self.idx,
            stream,
        };
        let s = &self.s;
        let r = c.ratio;
        let row = HEAD_DIM * 4;
        self.prof.begin(ops)?;
        let (j0, nj) = if r == 2 {
            let pend = usize::from(kslot.has_pending);
            let n = t + pend;
            ensure!(
                t <= self.max_chunk,
                "compress: {t} rows exceed max_chunk {}",
                self.max_chunk
            );
            if pend == 1 {
                gpu.copy_d2d_async(kslot.pending, kslot.before, 2 * row, stream)?; // for rollback
            }
            kslot.last = Some((start, t, pend == 1));
            ops.bf16_to_f32(a.x, s.xf, t * HIDDEN)?;
            self.prof.mark(ops, "compress.x_to_f32")?;
            if pend == 1 {
                gpu.copy_d2d_async(kslot.pending, s.kvl, row, stream)?;
                gpu.copy_d2d_async(kslot.pending.offset(row), s.sc, row, stream)?;
            }
            let wgate = c.wgate.expect("ratio-2 has a gate");
            if self.comp_cublas_tiled {
                tiled(
                    gpu,
                    s.pad_in,
                    s.pad_out,
                    s.xf,
                    s.kvl.offset(pend * row),
                    t,
                    HIDDEN * 4,
                    row,
                    stream,
                    |x, o| ops.linear_f32(x, c.wkv, o, MM_TILE, HEAD_DIM, HIDDEN),
                )?;
                tiled(
                    gpu,
                    s.pad_in,
                    s.pad_out,
                    s.xf,
                    s.sc.offset(pend * row),
                    t,
                    HIDDEN * 4,
                    row,
                    stream,
                    |x, o| ops.linear_f32(x, wgate, o, MM_TILE, HEAD_DIM, HIDDEN),
                )?;
            } else {
                iops.gemm_f32(s.xf, c.wkv, s.kvl.offset(pend * row), t, HEAD_DIM, HIDDEN)?;
                iops.gemm_f32(s.xf, wgate, s.sc.offset(pend * row), t, HEAD_DIM, HIDDEN)?;
            }
            self.prof.mark(
                ops,
                if self.comp_cublas_tiled {
                    "compress.gemm_f32_x2.cublas16"
                } else {
                    "compress.gemm_f32_x2"
                },
            )?;
            if t <= T_VERIFY {
                gpu.copy_d2d_async(s.kvl.offset(pend * row), kslot.save_kv, t * row, stream)?; // for rollback
                gpu.copy_d2d_async(s.sc.offset(pend * row), kslot.save_sc, t * row, stream)?;
            }
            if n % 2 == 1 {
                gpu.copy_d2d_async(s.kvl.offset((n - 1) * row), kslot.pending, row, stream)?;
                gpu.copy_d2d_async(
                    s.sc.offset((n - 1) * row),
                    kslot.pending.offset(row),
                    row,
                    stream,
                )?;
            }
            kslot.has_pending = n % 2 == 1;
            iops.combine2(s.kvl, s.sc, s.latent, n / 2, HEAD_DIM)?;
            self.prof.mark(ops, "compress.combine")?;
            ((start - pend) / 2, n / 2)
        } else {
            self.lin_bf16(ops, prefill, a.x, c.wkv, s.latent, t, HEAD_DIM, HIDDEN)?;
            self.prof.mark(ops, "compress.gemm_bf16")?;
            (start, t)
        };
        ensure!(
            j0 + nj <= c.rows_cap,
            "layer {layer}: compressed row {} past the cache ({} rows, max_seq {})",
            j0 + nj,
            c.rows_cap,
            self.max_seq
        );
        if nj > 0 {
            ops.rmsnorm(s.latent, c.norm, s.latent, nj, HEAD_DIM, self.eps)?;
            iops.iota(s.pos, j0 * r, r, nj)?; // compressed row j sits at absolute position j*r
            self.prof.mark(ops, "compress.norm")?;
            // The index key from the PRE-RoPE latent, straight into the cache.
            let ik = kslot.ik.offset(j0 * INDEX_HEAD_DIM * 2);
            self.lin_bf16(
                ops,
                prefill,
                s.latent,
                c.wk,
                ik,
                nj,
                INDEX_HEAD_DIM,
                HEAD_DIM,
            )?;
            self.prof.mark(ops, "compress.ik_gemm")?;
            ops.rmsnorm(ik, c.k_norm, ik, nj, INDEX_HEAD_DIM, self.eps)?;
            ops.rope_tail(ik, s.pos, &self.rope_c, nj, 1, INDEX_HEAD_DIM, false)?;
            let ckv = kslot.ckv.offset(j0 * HEAD_DIM * 2);
            gpu.copy_d2d_async(s.latent, ckv, nj * HEAD_DIM * 2, stream)?;
            ops.rope_tail(ckv, s.pos, &self.rope_c, nj, 1, HEAD_DIM, false)?;
            self.prof.mark(ops, "compress.norm_rope_write")?;
        }
        slot.published = Some((layer, j0 + nj, r));
        Ok(())
    }

    /// Shape-static form of [`Self::compress`] for Decode/Verify (`ATLAS_DSV41_CORE_STATIC`): the
    /// same kernels on FIXED shapes, the parity, row offsets and row counts read on the device
    /// from `dstart`. The projections always land at slots 1..=t, a pending row at slot 0, and
    /// the pairs start at slot 1 - p; up to `ceil(t / 2)` rows are normalised and RoPE'd, and only
    /// the pass's `(t + p) / 2` are published. Host bookkeeping is the dynamic path's.
    fn compress_static(
        &self,
        ops: &Ops,
        a: &CoreArgs,
        st: &mut CoreState,
        dstart: DevicePtr,
    ) -> Result<()> {
        let (layer, t, start, stream) = (a.layer, a.t, a.start, ops.stream);
        let c = self.layers[layer].kv.as_ref().expect("kv-source");
        let prefill = is_prefill(st);
        let slot = st.active_slot_mut()?;
        let kslot = slot.kv[layer].as_mut().expect("kv slot");
        let gpu = ops.gpu;
        let iops = IndexOps {
            gpu,
            k: &self.idx,
            stream,
        };
        let s = &self.s;
        let r = c.ratio;
        let row = HEAD_DIM * 4;
        // The unpublished rows are RoPE'd too: their positions must stay inside the table.
        ensure!(
            start + t <= self.rope_c.positions,
            "static compress at {start}+{t} past freqs_c ({})",
            self.rope_c.positions
        );
        let nmax = if r == 2 {
            // Every pass is contiguous from 0 (begin_pass), so the pending row exists exactly when
            // start is odd -- the device's p. Derived, not asserted: the skip-restore rollback
            // CONTROL leaves has_pending stale on purpose and must diverge, not stop.
            let pend = start % 2 == 1;
            gpu.copy_d2d_async(kslot.pending, kslot.before, 2 * row, stream)?; // for rollback (read only if pend)
            kslot.last = Some((start, t, pend));
            ops.bf16_to_f32(a.x, s.xf, t * HIDDEN)?;
            iops.comp2_pending_in(kslot.pending, s.kvl, s.sc, HEAD_DIM, dstart)?;
            let wgate = c.wgate.expect("ratio-2 has a gate");
            let (kv1, sc1) = (s.kvl.offset(row), s.sc.offset(row));
            if self.comp_cublas_tiled {
                tiled(
                    gpu,
                    s.pad_in,
                    s.pad_out,
                    s.xf,
                    kv1,
                    t,
                    HIDDEN * 4,
                    row,
                    stream,
                    |x, o| ops.linear_f32(x, c.wkv, o, MM_TILE, HEAD_DIM, HIDDEN),
                )?;
                tiled(
                    gpu,
                    s.pad_in,
                    s.pad_out,
                    s.xf,
                    sc1,
                    t,
                    HIDDEN * 4,
                    row,
                    stream,
                    |x, o| ops.linear_f32(x, wgate, o, MM_TILE, HEAD_DIM, HIDDEN),
                )?;
            } else {
                iops.gemm_f32(s.xf, c.wkv, kv1, t, HEAD_DIM, HIDDEN)?;
                iops.gemm_f32(s.xf, wgate, sc1, t, HEAD_DIM, HIDDEN)?;
            }
            if t <= T_VERIFY {
                gpu.copy_d2d_async(kv1, kslot.save_kv, t * row, stream)?; // for rollback
                gpu.copy_d2d_async(sc1, kslot.save_sc, t * row, stream)?;
            }
            iops.comp2_pending_out(s.kvl, s.sc, kslot.pending, HEAD_DIM, t, dstart)?;
            kslot.has_pending = (t + usize::from(pend)) % 2 == 1;
            iops.combine2_dev(s.kvl, s.sc, s.latent, t, HEAD_DIM, dstart)?;
            t.div_ceil(2)
        } else {
            self.lin_bf16(ops, prefill, a.x, c.wkv, s.latent, t, HEAD_DIM, HIDDEN)?;
            t
        };
        let (j0, nj) = if r == 2 {
            ((start - start % 2) / 2, (t + start % 2) / 2)
        } else {
            (start, t)
        };
        ensure!(
            j0 + nj <= c.rows_cap,
            "layer {layer}: compressed row {} past the cache ({} rows)",
            j0 + nj,
            c.rows_cap
        );
        ops.rmsnorm(s.latent, c.norm, s.latent, nmax, HEAD_DIM, self.eps)?;
        iops.iota_dev(s.pos, dstart, r == 2, r, nmax)?;
        self.lin_bf16(
            ops,
            prefill,
            s.latent,
            c.wk,
            s.iks,
            nmax,
            INDEX_HEAD_DIM,
            HEAD_DIM,
        )?;
        ops.rmsnorm(s.iks, c.k_norm, s.iks, nmax, INDEX_HEAD_DIM, self.eps)?;
        ops.rope_tail(s.iks, s.pos, &self.rope_c, nmax, 1, INDEX_HEAD_DIM, false)?;
        iops.publish_rows(s.iks, kslot.ik, INDEX_HEAD_DIM * 2, nmax, r, t, dstart)?;
        ops.rope_tail(s.latent, s.pos, &self.rope_c, nmax, 1, HEAD_DIM, false)?;
        iops.publish_rows(s.latent, kslot.ckv, HEAD_DIM * 2, nmax, r, t, dstart)?;
        slot.published = Some((layer, j0 + nj, r));
        Ok(())
    }

    /// The device pass start when this pass runs shape-static, else `None`. Without a caller
    /// pointer the core writes its own copy once per pass (fine ungraphed; a graph must use
    /// [`Self::set_device_start`], or the write would be captured with a frozen value).
    fn static_start(&self, ops: &Ops, st: &mut CoreState) -> Result<Option<DevicePtr>> {
        let on = self.static_on.load(std::sync::atomic::Ordering::Relaxed)
            && matches!(st.kind, Some(PassKind::Decode | PassKind::Verify))
            && st.pass_t <= DECODE_MAX_T;
        if !on {
            return Ok(None);
        }
        if let Some(d) = st.dstart_ext {
            return Ok(Some(d));
        }
        if !st.dstart_written {
            let v = u32::try_from(st.pass_start).context("start overflows the device i32")?;
            ops.gpu
                .memset_u32_async(self.own_dstart, v, 1, ops.stream)?;
            st.dstart_written = true;
        }
        Ok(Some(self.own_dstart))
    }

    /// Turn shape-static Decode/Verify passes on or off (gates A/B both arms on one core).
    pub fn set_static_decode(&self, on: bool) {
        self.static_on
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// GRAPH REPLAY: the device i32 holding each pass's start (the position of row 0), written by
    /// the caller BEFORE the core's first launch of the pass and not changed until its last. The
    /// POINTER may be changed between passes (any call; a graph bakes in the one it captured
    /// with), never within a pass. One scalar can serve Decode and Verify alike. `None` = the
    /// core's own copy, written by the core itself (ungraphed runs only).
    pub fn set_device_start(&self, ptr: Option<DevicePtr>) {
        self.st.lock().expect("core state poisoned").dstart_ext = ptr;
    }

    /// GRAPH REPLAY: the host bookkeeping of a static Decode/Verify pass that was REPLAYED rather
    /// than run (the core's `run` is not called): `begin_pass` plus each ratio-2 layer's pending
    /// and rollback record, exactly as `compress_static` leaves them. Launches nothing.
    pub fn replay_step(&self, kind: PassKind, start: usize, t: usize) -> Result<()> {
        ensure!(
            self.static_on.load(std::sync::atomic::Ordering::Relaxed)
                && matches!(kind, PassKind::Decode | PassKind::Verify)
                && t <= DECODE_MAX_T,
            "replay_step({kind:?}, {start}, {t}) is not a static pass"
        );
        PassHook::begin_pass(self, kind, start, t)?;
        let mut st = self.st.lock().expect("core state poisoned");
        ensure!(
            st.dstart_ext.is_some(),
            "replay_step without a caller-owned device start"
        );
        let slot = st.active_slot_mut()?;
        for (layer, lw) in self.layers.iter().enumerate() {
            // Only layers the forward actually drives (every ratio-2 layer in the model; a gate
            // driving a subset must not gain rollback records for layers it never ran).
            if lw.kv.as_ref().is_some_and(|c| c.ratio == 2)
                && let Some(kslot) = slot.kv[layer].as_mut()
                && kslot.last.is_some()
            {
                let pend = start % 2 == 1; // as compress_static
                kslot.last = Some((start, t, pend));
                kslot.has_pending = (t + usize::from(pend)) % 2 == 1;
            }
        }
        Ok(())
    }

    /// TAPS: keep rows r0..r0+r's sampled score rows (every TAP_ROW_STRIDE-th of the pass) before
    /// the next row block or layer overwrites the scratch. No-op unless enabled at load.
    fn tap_score_rows(
        &self,
        gpu: &dyn GpuBackend,
        r0: usize,
        r: usize,
        n_pad: usize,
        stream: u64,
    ) -> Result<()> {
        if self.s.tap_rows == DevicePtr::NULL {
            return Ok(());
        }
        for row in (r0.div_ceil(TAP_ROW_STRIDE) * TAP_ROW_STRIDE..r0 + r).step_by(TAP_ROW_STRIDE) {
            let src = self.s.score.offset((row - r0) * n_pad * 4);
            gpu.copy_d2d_async(
                src,
                self.s.tap_rows.offset(row / TAP_ROW_STRIDE * n_pad * 4),
                n_pad * 4,
                stream,
            )?;
        }
        Ok(())
    }

    /// `out[m, n] = x[m, k] @ w[n, k]^T` bf16. The kernel is keyed on the PASS KIND, never on M
    /// (an M switch would put a <= 16-row prefill tail on a different kernel than the same rows in
    /// a big chunk): every prefill pass (encoder / full chunk / replay) takes ONE pinned launch at
    /// any M; Decode/Verify keep the 16-row tile, so their rows are unchanged and T=1 == T=6. With
    /// ATLAS_DSV41_CORE_TILED=1 (`fp8` = None) every pass takes the original tile loop.
    #[allow(clippy::too_many_arguments)]
    fn lin_bf16(
        &self,
        ops: &Ops,
        prefill: bool,
        x: DevicePtr,
        w: DevicePtr,
        out: DevicePtr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if self.fp8.is_some() && prefill {
            return ops.linear_bf16_policy(x, k, w, out, n, m, n, k);
        }
        tiled(
            ops.gpu,
            self.s.pad_in,
            self.s.pad_out,
            x,
            out,
            m,
            k * 2,
            n * 2,
            ops.stream,
            |xx, o| ops.linear_bf16(xx, w, o, MM_TILE, n, k),
        )
    }

    fn index(
        &self,
        ops: &Ops,
        a: &CoreArgs,
        st: &mut CoreState,
        dstart: Option<DevicePtr>,
    ) -> Result<()> {
        let (layer, t, start, stream) = (a.layer, a.t, a.start, ops.stream);
        let lw = &self.layers[layer];
        let w = lw.idx.as_ref().expect("index-source");
        let (kv_layer, rows, ratio) = st
            .active_slot()?
            .published
            .context("no compressed cache published before the indexer")?;
        let ik = st.active_slot()?.kv[kv_layer]
            .as_ref()
            .context("published kv slot missing")?
            .ik;
        // The reference asserts sh.ratio == w.ratio on every layer.
        ensure!(
            ratio == lw.ratio,
            "layer {layer} (ratio {}) would read a cache built at ratio {ratio}",
            lw.ratio
        );
        let gpu = ops.gpu;
        let iops = IndexOps {
            gpu,
            k: &self.idx,
            stream,
        };
        let s = &self.s;
        let n_c = (start + t) / ratio;
        ensure!(
            n_c <= rows,
            "layer {layer}: {n_c} compressed rows visible, {rows} published"
        );
        if n_c == 0 && dstart.is_none() {
            gpu.memset_async(s.topk, 0xFF, t * INDEX_TOPK * 8, stream)?; // all -1
            st.topk = Some(s.topk);
            return Ok(());
        }
        // Static: one fixed width; the kernels stop at score_width(n_c) for the start they read.
        let n_pad = if dstart.is_some() {
            self.static_ld
        } else {
            score_width(n_c)
        };
        ensure!(
            t.min(s.score_rows) * n_pad * 4 <= s.score_bytes,
            "score [{}, {n_pad}] exceeds the scratch",
            t.min(s.score_rows)
        );

        // q_i = rope_c(bf16(qr @ dequant(wq_b)^T)); wts = bf16(x @ weights_proj^T) * 1/64
        self.prof.begin(ops)?;
        let qrow = INDEX_HEADS * INDEX_HEAD_DIM * 2;
        if let Some(f) = &self.fp8 {
            // The FP8 weight read directly, one launch, row-invariant at every M.
            f.linear(
                gpu,
                a.qr,
                Q_LORA,
                &w.wq_b,
                s.qi,
                INDEX_HEADS * INDEX_HEAD_DIM,
                t,
                stream,
            )?;
        } else {
            ops.dequant(&w.wq_b, s.deq)?;
            self.prof.mark(ops, "index.dequant_wq_b")?;
            tiled(
                gpu,
                s.pad_in,
                s.pad_out,
                a.qr,
                s.qi,
                t,
                Q_LORA * 2,
                qrow,
                stream,
                |x, o| ops.linear_bf16(x, s.deq, o, MM_TILE, w.wq_b.n, w.wq_b.k),
            )?;
        }
        self.prof.mark(ops, "index.q_gemm")?;
        match dstart {
            Some(d) => iops.iota_dev(s.pos, d, false, 1, t)?,
            None => iops.iota(s.pos, start, 1, t)?,
        }
        ops.rope_tail(
            s.qi,
            s.pos,
            &self.rope_c,
            t,
            INDEX_HEADS,
            INDEX_HEAD_DIM,
            false,
        )?;
        if self.comp_cublas_tiled {
            tiled(
                gpu,
                s.pad_in,
                s.pad_out,
                a.x,
                s.wraw,
                t,
                HIDDEN * 2,
                INDEX_HEADS * 2,
                stream,
                |x, o| ops.linear_bf16(x, w.weights_proj, o, MM_TILE, INDEX_HEADS, HIDDEN),
            )?;
        } else {
            iops.gemm_bf16_smalln(a.x, w.weights_proj, s.wraw, t, INDEX_HEADS, HIDDEN)?;
        }
        iops.wts(s.wraw, s.wts, WTS_SCALE, t * INDEX_HEADS)?;
        self.prof.mark(ops, "index.q_rope_wts")?;

        // Candidates prune only the layers AFTER the source (use_cand in model.py).
        let cand_in = match st.cand {
            Some((mask, ld)) if layer > CANDIDATE_SOURCE_LAYER => Some(CandidateMask { mask, ld }),
            _ => None,
        };
        let is_src = layer == CANDIDATE_SOURCE_LAYER;
        if let Some(d) = dstart {
            // Static decode/verify: t <= DECODE_MAX_T <= score_rows, one block.
            iops.score_dev(s.qi, ik, s.wts, cand_in, s.score, t, n_pad, d, ratio)?;
            self.tap_score_rows(gpu, 0, t, n_pad, stream)?;
            self.prof.mark(ops, "index.score")?;
            if is_src {
                iops.select_candidates_dev(
                    s.score,
                    s.blocks,
                    s.cand,
                    t,
                    n_pad,
                    d,
                    ratio,
                    CANDIDATE_TOPK_BLOCKS,
                    CANDIDATE_BLOCK_SIZE,
                )?;
                self.prof.mark(ops, "index.candidates")?;
            }
            iops.topk_dev(s.score, s.topk, t, n_pad, d, ratio)?;
        } else {
            // Row blocks bounded for L2 residency (<= 20 MiB < 24 MB GB10 L2) and s.score capacity:
            // score, candidates and top-k are all per row (row r's compress_lens comes from its
            // absolute position start + r0 + r), so blocking changes no byte.
            let l2_rows = ((20 * 1024 * 1024) / (n_pad * 4) / 16 * 16)
                .clamp(48.min(s.score_rows), s.score_rows)
                .max(1);
            for r0 in (0..t).step_by(l2_rows) {
                let r = l2_rows.min(t - r0);
                let cand_b = cand_in.map(|c| CandidateMask {
                    mask: c.mask.offset(r0 * cand_row_bytes(c.ld)),
                    ld: c.ld,
                });
                iops.score(
                    s.qi.offset(r0 * qrow),
                    ik,
                    s.wts.offset(r0 * INDEX_HEADS * 4),
                    cand_b,
                    s.score,
                    r,
                    rows,
                    n_pad,
                    start + r0,
                    ratio,
                )?;
                self.tap_score_rows(gpu, r0, r, n_pad, stream)?;
                self.prof.mark(ops, "index.score")?;
                if is_src {
                    let cand_out = s.cand.offset(r0 * cand_row_bytes(n_pad));
                    iops.select_candidates(
                        s.score,
                        s.blocks,
                        cand_out,
                        r,
                        n_pad,
                        start + r0,
                        ratio,
                        CANDIDATE_TOPK_BLOCKS,
                        CANDIDATE_BLOCK_SIZE,
                    )?;
                    self.prof.mark(ops, "index.candidates")?;
                }
                iops.topk(
                    s.score,
                    s.topk.offset(r0 * INDEX_TOPK * 8),
                    r,
                    n_pad,
                    n_c,
                    start + r0,
                    ratio,
                )?;
                if r0 + r < t {
                    self.prof.mark(ops, "index.topk")?;
                }
            }
        }
        if is_src {
            st.cand = Some((s.cand, n_pad));
        }
        st.tap_ld = n_pad;
        st.tap_n_c = n_c;
        st.topk = Some(s.topk);
        self.prof.mark(ops, "index.topk")?;
        if layer == CANDIDATE_SOURCE_LAYER && st.kind == Some(PassKind::EncoderChunk) {
            self.keep_tail(gpu, st, start, t, s.topk, n_pad, stream)?;
            self.prof.mark(ops, "index.keep_tail")?;
        }
        Ok(())
    }

    /// Append this encoder chunk's L20 rows to the replay tail (`Model._rep_keep`): the last
    /// <= 128 prompt rows, which can span chunks. Ping-pong buffers.
    #[allow(clippy::too_many_arguments)]
    fn keep_tail(
        &self,
        gpu: &dyn GpuBackend,
        st: &mut CoreState,
        start: usize,
        t: usize,
        topk: DevicePtr,
        n_pad: usize,
        stream: u64,
    ) -> Result<()> {
        let slot = st.active_slot_mut()?;
        let tl = &mut slot.tail_state;
        if start == 0 {
            *tl = TailState::default();
        }
        ensure!(
            n_pad <= slot.tail.cand_cap,
            "candidate width {n_pad} exceeds the tail's {}",
            slot.tail.cand_cap
        );
        ensure!(
            n_pad >= tl.ld,
            "candidate width shrank within a prompt ({} -> {n_pad})",
            tl.ld
        );
        let take = t.min(REPLAY_ROWS);
        let keep = (tl.rows + take).min(REPLAY_ROWS) - take;
        let (src, dst) = (tl.cur, 1 - tl.cur);
        let (tk, cd) = (&slot.tail.topk, &slot.tail.cand);
        // Older rows were scored against fewer columns: pad with 0, as _rep_tail pads False.
        // Bit rows (cand_row_bytes): a narrower older row's bits are its leading blocks, and the
        // zeroed rest reads as "not a candidate", exactly as the byte form padded False.
        let (old_rb, new_rb) = (cand_row_bytes(tl.ld), cand_row_bytes(n_pad));
        gpu.memset_async(cd[dst], 0, REPLAY_ROWS * new_rb, stream)?;
        if keep > 0 {
            let from = tl.rows - keep;
            gpu.copy_d2d_async(
                tk[src].offset(from * INDEX_TOPK * 8),
                tk[dst],
                keep * INDEX_TOPK * 8,
                stream,
            )?;
            gpu.copy_d2d_2d_async(
                cd[src].offset(from * old_rb),
                old_rb,
                cd[dst],
                new_rb,
                old_rb,
                keep,
                stream,
            )?;
        }
        let from = t - take;
        gpu.copy_d2d_async(
            topk.offset(from * INDEX_TOPK * 8),
            tk[dst].offset(keep * INDEX_TOPK * 8),
            take * INDEX_TOPK * 8,
            stream,
        )?;
        gpu.copy_d2d_2d_async(
            self.s.cand.offset(from * new_rb),
            new_rb,
            cd[dst].offset(keep * new_rb),
            new_rb,
            new_rb,
            take,
            stream,
        )?;
        *tl = TailState {
            cur: dst,
            rows: keep + take,
            ld: n_pad,
        };
        Ok(())
    }

    fn attend(&self, ops: &Ops, a: &CoreArgs, st: &CoreState) -> Result<()> {
        let ratio = self.layers[a.layer].ratio;
        let (ckv, cidx, rows) = if ratio == 0 {
            (DevicePtr::NULL, DevicePtr::NULL, 0)
        } else {
            let slot = st.active_slot()?;
            let (kv_layer, rows, r) = slot
                .published
                .context("sparse attention before any compressed cache")?;
            ensure!(
                r == ratio,
                "layer {} (ratio {ratio}) would attend over a cache built at ratio {r}",
                a.layer
            );
            let ckv = slot.kv[kv_layer]
                .as_ref()
                .context("published kv slot missing")?
                .ckv;
            (
                ckv,
                st.topk
                    .context("sparse attention before any top-k in this pass")?,
                rows,
            )
        };
        ensure!(
            rows > 0 || ratio == 0,
            "layer {}: empty compressed cache",
            a.layer
        );
        if a.t == 0 {
            return Ok(());
        }
        let scale = (HEAD_DIM as f32).powf(-0.5);
        // Split-KV wins at `t == 1` (40 splits saturate 48 SMs: 3.62 ms vs 4.25 ms); for `t >= 2`
        // (DSpark Verify `M = 2..6`), one-pass `mma32h` avoids writing/reading 2.5 GB of split
        // partials per step (4.18 ms vs 24.81 ms at M=6, 5.9x faster, exact one-pass softmax).
        if matches!(st.kind, Some(PassKind::Decode | PassKind::Verify)) && a.t == 1 && self.split_on
        {
            let keys = WINDOW + if ratio == 0 { 0 } else { INDEX_TOPK };
            let splits = keys.div_ceil(DECODE_SLICE);
            if let Some((k, tickets)) = self.split_lb {
                return KernelLaunch::new(ops.gpu, k)
                    .grid([a.t as u32, (64 / HEADS_PER_BLOCK) as u32, splits as u32])
                    .block([ATTN_THREADS, 1, 1])
                    .arg_ptr(a.q)
                    .arg_ptr(a.ring)
                    .arg_ptr(a.wpos)
                    .arg_ptr(ckv)
                    .arg_ptr(cidx)
                    .arg_ptr(self.part)
                    .arg_ptr(a.sink)
                    .arg_ptr(a.out)
                    .arg_ptr(tickets)
                    .arg_i32(a.t as i32)
                    .arg_i32(64)
                    .arg_i32(HEAD_DIM as i32)
                    .arg_i32(WINDOW as i32)
                    .arg_i32(INDEX_TOPK as i32)
                    .arg_i32(a.ring_len as i32)
                    .arg_i32(a.win_lo as i32)
                    .arg_f32(scale)
                    .arg_i32(DECODE_SLICE as i32)
                    .launch(ops.stream);
            }
            KernelLaunch::new(ops.gpu, self.split_kernel)
                .grid([a.t as u32, (64 / HEADS_PER_BLOCK) as u32, splits as u32])
                .block([ATTN_THREADS, 1, 1])
                .arg_ptr(a.q)
                .arg_ptr(a.ring)
                .arg_ptr(a.wpos)
                .arg_ptr(ckv)
                .arg_ptr(cidx)
                .arg_ptr(self.part)
                .arg_i32(a.t as i32)
                .arg_i32(64)
                .arg_i32(HEAD_DIM as i32)
                .arg_i32(WINDOW as i32)
                .arg_i32(INDEX_TOPK as i32)
                .arg_i32(a.ring_len as i32)
                .arg_i32(a.win_lo as i32)
                .arg_f32(scale)
                .arg_i32(DECODE_SLICE as i32)
                .launch(ops.stream)?;
            return KernelLaunch::new(ops.gpu, self.combine_kernel)
                .grid([a.t as u32, 64, 1])
                .block([ATTN_THREADS, 1, 1])
                .arg_ptr(self.part)
                .arg_ptr(a.sink)
                .arg_ptr(a.out)
                .arg_i32(64)
                .arg_i32(HEAD_DIM as i32)
                .arg_i32(splits as i32)
                .launch(ops.stream);
        }
        let (kernel, heads_per_cta, threads) = match (self.mma_prefill_kernel, self.mma_kernel) {
            (Some((k, hpc)), _) if a.t >= 256 => (k, hpc, (hpc / 16 * 128) as u32),
            (_, Some((k, hpc))) => (k, hpc, (hpc / 16 * 128) as u32),
            (_, None) => (self.attn_kernel, HEADS_PER_BLOCK, ATTN_THREADS),
        };
        KernelLaunch::new(ops.gpu, kernel)
            .grid([a.t as u32, (64 / heads_per_cta) as u32, 1])
            .block([threads, 1, 1])
            .arg_ptr(a.q)
            .arg_ptr(a.ring)
            .arg_ptr(a.wpos)
            .arg_ptr(ckv)
            .arg_ptr(cidx)
            .arg_ptr(a.sink)
            .arg_ptr(a.out)
            .arg_i32(a.t as i32)
            .arg_i32(64)
            .arg_i32(HEAD_DIM as i32)
            .arg_i32(WINDOW as i32)
            .arg_i32(INDEX_TOPK as i32)
            .arg_i32(a.ring_len as i32)
            .arg_i32(a.win_lo as i32)
            .arg_f32(scale)
            .launch(ops.stream)
    }

    /// Batched multi-sequence decode/verify compressor (`C * block_len <= DECODE_MAX_T`): runs
    /// dense projections once across all `C * block_len` rows, saves per-slot rollback inputs,
    /// updates per-slot ratio-2 pending state, and publishes completed `ckv`/`ik` rows to each
    /// sequence's own [`CoreSlot`].
    fn compress_batch(&self, ops: &Ops, a: &CoreBatchArgs<'_>, st: &mut CoreState) -> Result<()> {
        let layer = a.layer;
        let c_batch = a.seq_ids.len();
        let block_len = a.block_len;
        let total_t = c_batch * block_len;
        let stream = ops.stream;
        let c = self.layers[layer].kv.as_ref().expect("kv-source");
        let gpu = ops.gpu;
        let iops = IndexOps {
            gpu,
            k: &self.idx,
            stream,
        };
        let s = &self.s;
        let r = c.ratio;
        let row = HEAD_DIM * 4;
        ensure!(
            total_t <= BATCH_DECODE_MAX_T && block_len <= T_VERIFY,
            "compress_batch: total_t={total_t} block_len={block_len} exceeds limits ({BATCH_DECODE_MAX_T}, {T_VERIFY})"
        );
        self.prof.begin(ops)?;
        if r == 2 {
            ops.bf16_to_f32(a.x, s.xf, total_t * HIDDEN)?;
            let wgate = c.wgate.expect("ratio-2 has a gate");
            if self.comp_cublas_tiled {
                tiled(
                    gpu,
                    s.pad_in,
                    s.pad_out,
                    s.xf,
                    s.kvl,
                    total_t,
                    HIDDEN * 4,
                    row,
                    stream,
                    |x, o| ops.linear_f32(x, c.wkv, o, MM_TILE, HEAD_DIM, HIDDEN),
                )?;
                tiled(
                    gpu,
                    s.pad_in,
                    s.pad_out,
                    s.xf,
                    s.sc,
                    total_t,
                    HIDDEN * 4,
                    row,
                    stream,
                    |x, o| ops.linear_f32(x, wgate, o, MM_TILE, HEAD_DIM, HIDDEN),
                )?;
            } else {
                iops.gemm_f32(s.xf, c.wkv, s.kvl, total_t, HEAD_DIM, HIDDEN)?;
                iops.gemm_f32(s.xf, wgate, s.sc, total_t, HEAD_DIM, HIDDEN)?;
            }
            let pair_base = total_t;
            let mut completed: Vec<(u64, usize, i32)> = Vec::with_capacity(total_t);
            for (b, (&sid, &start)) in a.seq_ids.iter().zip(a.starts).enumerate() {
                let base_row = b * block_len;
                let slot = st
                    .slots
                    .get_mut(&sid)
                    .with_context(|| format!("compress_batch: missing slot for seq_id {sid}"))?;
                let kslot = slot.kv[layer].as_mut().expect("kv slot");
                let pend = usize::from(kslot.has_pending);
                if pend == 1 {
                    ensure!(
                        start >= 1,
                        "compress_batch: seq {sid} layer {layer} has pending row at start=0"
                    );
                    gpu.copy_d2d_async(kslot.pending, kslot.before, 2 * row, stream)?;
                }
                // Save this sequence's verify inputs into its own isolated rollback staging.
                gpu.copy_d2d_async(
                    s.kvl.offset(base_row * row),
                    kslot.save_kv,
                    block_len * row,
                    stream,
                )?;
                gpu.copy_d2d_async(
                    s.sc.offset(base_row * row),
                    kslot.save_sc,
                    block_len * row,
                    stream,
                )?;
                kslot.last = Some((start, block_len, pend == 1));
                let n = pend + block_len;
                let n_pairs = n / 2;
                let j0 = (start - pend) / 2;
                ensure!(
                    j0 + n_pairs <= c.rows_cap,
                    "layer {layer}: compressed row {} past the cache ({} rows, max_seq {})",
                    j0 + n_pairs,
                    c.rows_cap,
                    self.max_seq
                );
                if n_pairs > 0 {
                    let pair_idx = completed.len();
                    ensure!(
                        pair_base + 2 * (pair_idx + n_pairs) <= self.max_chunk + 1,
                        "compress_batch: pairs exceed scratch capacity for max_chunk {}",
                        self.max_chunk
                    );
                    let dst_off = (pair_base + 2 * pair_idx) * row;
                    if pend == 1 {
                        gpu.copy_d2d_async(kslot.pending, s.kvl.offset(dst_off), row, stream)?;
                        gpu.copy_d2d_async(
                            kslot.pending.offset(row),
                            s.sc.offset(dst_off),
                            row,
                            stream,
                        )?;
                        let take_new = 2 * n_pairs - 1;
                        gpu.copy_d2d_async(
                            s.kvl.offset(base_row * row),
                            s.kvl.offset(dst_off + row),
                            take_new * row,
                            stream,
                        )?;
                        gpu.copy_d2d_async(
                            s.sc.offset(base_row * row),
                            s.sc.offset(dst_off + row),
                            take_new * row,
                            stream,
                        )?;
                    } else {
                        let take_new = 2 * n_pairs;
                        gpu.copy_d2d_async(
                            s.kvl.offset(base_row * row),
                            s.kvl.offset(dst_off),
                            take_new * row,
                            stream,
                        )?;
                        gpu.copy_d2d_async(
                            s.sc.offset(base_row * row),
                            s.sc.offset(dst_off),
                            take_new * row,
                            stream,
                        )?;
                    }
                    for p in 0..n_pairs {
                        let row_j = j0 + p;
                        completed.push((sid, row_j, i32::try_from(row_j * 2)?));
                    }
                }
                if n % 2 == 1 {
                    let tail_row = base_row + block_len - 1;
                    gpu.copy_d2d_async(s.kvl.offset(tail_row * row), kslot.pending, row, stream)?;
                    gpu.copy_d2d_async(
                        s.sc.offset(tail_row * row),
                        kslot.pending.offset(row),
                        row,
                        stream,
                    )?;
                    kslot.has_pending = true;
                } else {
                    kslot.has_pending = false;
                }
                slot.published = Some((layer, j0 + n_pairs, 2));
            }
            if !completed.is_empty() {
                let k = completed.len();
                ensure!(
                    k <= BATCH_DECODE_MAX_T,
                    "compress_batch: {k} completed pairs exceed s.iks capacity ({BATCH_DECODE_MAX_T})"
                );
                iops.combine2(
                    s.kvl.offset(pair_base * row),
                    s.sc.offset(pair_base * row),
                    s.latent,
                    k,
                    HEAD_DIM,
                )?;
                ops.rmsnorm(s.latent, c.norm, s.latent, k, HEAD_DIM, self.eps)?;
                let pos_i32: Vec<i32> = completed.iter().map(|&(_, _, p)| p).collect();
                gpu.copy_h2d_async(bytemuck_i32(&pos_i32), s.pos, stream)?;
                self.lin_bf16(
                    ops,
                    false,
                    s.latent,
                    c.wk,
                    s.iks,
                    k,
                    INDEX_HEAD_DIM,
                    HEAD_DIM,
                )?;
                ops.rmsnorm(s.iks, c.k_norm, s.iks, k, INDEX_HEAD_DIM, self.eps)?;
                ops.rope_tail(s.iks, s.pos, &self.rope_c, k, 1, INDEX_HEAD_DIM, false)?;
                ops.rope_tail(s.latent, s.pos, &self.rope_c, k, 1, HEAD_DIM, false)?;
                for (idx, &(sid, row_j, _)) in completed.iter().enumerate() {
                    let kslot = st.slots.get(&sid).expect("slot verified above").kv[layer]
                        .as_ref()
                        .expect("kv slot");
                    gpu.copy_d2d_async(
                        s.iks.offset(idx * INDEX_HEAD_DIM * 2),
                        kslot.ik.offset(row_j * INDEX_HEAD_DIM * 2),
                        INDEX_HEAD_DIM * 2,
                        stream,
                    )?;
                    gpu.copy_d2d_async(
                        s.latent.offset(idx * HEAD_DIM * 2),
                        kslot.ckv.offset(row_j * HEAD_DIM * 2),
                        HEAD_DIM * 2,
                        stream,
                    )?;
                }
            }
        } else {
            self.lin_bf16(ops, false, a.x, c.wkv, s.latent, total_t, HEAD_DIM, HIDDEN)?;
            ops.rmsnorm(s.latent, c.norm, s.latent, total_t, HEAD_DIM, self.eps)?;
            let mut pos_i32 = Vec::with_capacity(total_t);
            for &start in a.starts {
                for j in 0..block_len {
                    pos_i32.push(i32::try_from(start + j)?);
                }
            }
            gpu.copy_h2d_async(bytemuck_i32(&pos_i32), s.pos, stream)?;
            self.lin_bf16(
                ops,
                false,
                s.latent,
                c.wk,
                s.iks,
                total_t,
                INDEX_HEAD_DIM,
                HEAD_DIM,
            )?;
            ops.rmsnorm(s.iks, c.k_norm, s.iks, total_t, INDEX_HEAD_DIM, self.eps)?;
            ops.rope_tail(
                s.iks,
                s.pos,
                &self.rope_c,
                total_t,
                1,
                INDEX_HEAD_DIM,
                false,
            )?;
            ops.rope_tail(s.latent, s.pos, &self.rope_c, total_t, 1, HEAD_DIM, false)?;
            for (b, (&sid, &start)) in a.seq_ids.iter().zip(a.starts).enumerate() {
                ensure!(
                    start + block_len <= c.rows_cap,
                    "layer {layer}: compressed row {} past the cache ({} rows, max_seq {})",
                    start + block_len,
                    c.rows_cap,
                    self.max_seq
                );
                let slot = st
                    .slots
                    .get_mut(&sid)
                    .with_context(|| format!("compress_batch: missing slot for seq_id {sid}"))?;
                let kslot = slot.kv[layer].as_ref().expect("kv slot");
                let base_row = b * block_len;
                gpu.copy_d2d_async(
                    s.iks.offset(base_row * INDEX_HEAD_DIM * 2),
                    kslot.ik.offset(start * INDEX_HEAD_DIM * 2),
                    block_len * INDEX_HEAD_DIM * 2,
                    stream,
                )?;
                gpu.copy_d2d_async(
                    s.latent.offset(base_row * HEAD_DIM * 2),
                    kslot.ckv.offset(start * HEAD_DIM * 2),
                    block_len * HEAD_DIM * 2,
                    stream,
                )?;
                slot.published = Some((layer, start + block_len, 1));
            }
        }
        Ok(())
    }

    /// Batched multi-sequence decode/verify indexer (`C * block_len <= DECODE_MAX_T`): runs
    /// `wq_b`, RoPE, and `weights_proj` once across all `C * block_len` rows, then scores &
    /// selects top-k per sequence against its own `ik` cache and positions.
    fn index_batch(&self, ops: &Ops, a: &CoreBatchArgs<'_>, st: &mut CoreState) -> Result<()> {
        let layer = a.layer;
        let c_batch = a.seq_ids.len();
        let block_len = a.block_len;
        let total_t = c_batch * block_len;
        let stream = ops.stream;
        let lw = &self.layers[layer];
        let w = lw.idx.as_ref().expect("index-source");
        let gpu = ops.gpu;
        let iops = IndexOps {
            gpu,
            k: &self.idx,
            stream,
        };
        let s = &self.s;
        let qrow = INDEX_HEADS * INDEX_HEAD_DIM * 2;
        if let Some(f) = &self.fp8 {
            f.linear(
                gpu,
                a.qr,
                Q_LORA,
                &w.wq_b,
                s.qi,
                INDEX_HEADS * INDEX_HEAD_DIM,
                total_t,
                stream,
            )?;
        } else {
            ops.dequant(&w.wq_b, s.deq)?;
            tiled(
                gpu,
                s.pad_in,
                s.pad_out,
                a.qr,
                s.qi,
                total_t,
                Q_LORA * 2,
                qrow,
                stream,
                |x, o| ops.linear_bf16(x, s.deq, o, MM_TILE, w.wq_b.n, w.wq_b.k),
            )?;
        }
        let mut pos_i32 = Vec::with_capacity(total_t);
        for &start in a.starts {
            for j in 0..block_len {
                pos_i32.push(i32::try_from(start + j)?);
            }
        }
        gpu.copy_h2d_async(bytemuck_i32(&pos_i32), s.pos, stream)?;
        ops.rope_tail(
            s.qi,
            s.pos,
            &self.rope_c,
            total_t,
            INDEX_HEADS,
            INDEX_HEAD_DIM,
            false,
        )?;
        if self.comp_cublas_tiled {
            tiled(
                gpu,
                s.pad_in,
                s.pad_out,
                a.x,
                s.wraw,
                total_t,
                HIDDEN * 2,
                INDEX_HEADS * 2,
                stream,
                |x, o| ops.linear_bf16(x, w.weights_proj, o, MM_TILE, INDEX_HEADS, HIDDEN),
            )?;
        } else {
            iops.gemm_bf16_smalln(a.x, w.weights_proj, s.wraw, total_t, INDEX_HEADS, HIDDEN)?;
        }
        iops.wts(s.wraw, s.wts, WTS_SCALE, total_t * INDEX_HEADS)?;

        let is_src = layer == CANDIDATE_SOURCE_LAYER;
        let cand_stride = cand_row_bytes(self.static_ld);
        for (b, (&sid, &start)) in a.seq_ids.iter().zip(a.starts).enumerate() {
            let base_row = b * block_len;
            let slot = st
                .slots
                .get(&sid)
                .with_context(|| format!("index_batch: missing slot for seq_id {sid}"))?;
            let (kv_layer, rows, ratio) = slot
                .published
                .context("index_batch: no compressed cache published before indexer")?;
            ensure!(
                ratio == lw.ratio,
                "layer {layer} (ratio {}) would read a cache built at ratio {ratio}",
                lw.ratio
            );
            let ik = slot.kv[kv_layer]
                .as_ref()
                .context("index_batch: published kv slot missing")?
                .ik;
            let n_c = (start + block_len) / ratio;
            ensure!(
                n_c <= rows,
                "layer {layer}: {n_c} compressed rows visible, {rows} published for seq {sid}"
            );
            let topk_b = s.topk.offset(base_row * INDEX_TOPK * 8);
            if n_c == 0 {
                gpu.memset_async(topk_b, 0xFF, block_len * INDEX_TOPK * 8, stream)?;
                if is_src {
                    st.batch_cand[b] = None;
                }
                continue;
            }
            let n_pad = score_width(n_c);
            ensure!(
                n_pad <= self.static_ld,
                "index_batch: n_pad {n_pad} exceeds static_ld {} (n_c={n_c}, max_seq={})",
                self.static_ld,
                self.max_seq
            );
            ensure!(
                block_len * n_pad * 4 <= s.score_bytes,
                "index_batch: score [{block_len}, {n_pad}] exceeds scratch"
            );
            let cand_in = if layer > CANDIDATE_SOURCE_LAYER {
                st.batch_cand[b].map(|(mask, ld)| CandidateMask { mask, ld })
            } else {
                None
            };
            iops.score(
                s.qi.offset(base_row * qrow),
                ik,
                s.wts.offset(base_row * INDEX_HEADS * 4),
                cand_in,
                s.score,
                block_len,
                rows,
                n_pad,
                start,
                ratio,
            )?;
            if is_src {
                let cand_out = s.cand.offset(base_row * cand_stride);
                iops.select_candidates(
                    s.score,
                    s.blocks,
                    cand_out,
                    block_len,
                    n_pad,
                    start,
                    ratio,
                    CANDIDATE_TOPK_BLOCKS,
                    CANDIDATE_BLOCK_SIZE,
                )?;
                st.batch_cand[b] = Some((cand_out, n_pad));
            }
            iops.topk(s.score, topk_b, block_len, n_pad, n_c, start, ratio)?;
        }
        st.batch_topk = Some(s.topk);
        Ok(())
    }

    /// Batched multi-sequence decode/verify attention (`C * block_len <= DECODE_MAX_T`): launches
    /// single-pass `dsv41_sparse_attn_mma32h_batch` across all `C * block_len` rows in ONE launch
    /// (4.25 ms vs 41.6 ms for 40-split decode at `M = 16`), falling back to per-sequence split-KV
    /// only when `ATLAS_DSV41_ATTN_MMA=0`.
    fn attend_batch(&self, ops: &Ops, a: &CoreBatchArgs<'_>, st: &CoreState) -> Result<()> {
        let ratio = self.layers[a.layer].ratio;
        let c_batch = a.seq_ids.len();
        let block_len = a.block_len;
        let total_t = c_batch * block_len;
        let scale = (HEAD_DIM as f32).powf(-0.5);
        let topk_base = if ratio == 0 {
            DevicePtr::NULL
        } else {
            st.batch_topk
                .context("attend_batch: sparse attention before any top-k in this pass")?
        };
        // `mma32h_batch` eliminates split-KV partials across C=2..=16 verify (`C=8` verify 198ms
        // vs 400ms on per-seq `split_lb`), while `block_len == 1` (`decode_batch`) uses per-seq
        // `split_lb`. Still overridable via `ATLAS_DSV41_ATTN_MMA_BATCH_MAX_C` for A/B studies.
        let mma_batch_max_c = mma_batch_max_c();
        if let Some(k_batch) = self.mma_batch_kernel
            && block_len >= 2
            && c_batch <= mma_batch_max_c
        {
            let mut ring_bytes = Vec::with_capacity(c_batch * 8);
            let mut ckv_bytes = Vec::with_capacity(if ratio == 0 { 0 } else { c_batch * 8 });
            for (&sid, &ring_b) in a.seq_ids.iter().zip(a.rings) {
                ring_bytes.extend_from_slice(&ring_b.0.to_le_bytes());
                if ratio != 0 {
                    let slot = st
                        .slots
                        .get(&sid)
                        .with_context(|| format!("attend_batch: missing slot for seq_id {sid}"))?;
                    let (kv_layer, rows, r) = slot
                        .published
                        .context("attend_batch: sparse attention before any compressed cache")?;
                    ensure!(
                        r == ratio,
                        "layer {} (ratio {ratio}) would attend over a cache built at ratio {r}",
                        a.layer
                    );
                    ensure!(
                        rows > 0,
                        "layer {}: empty compressed cache for seq {sid}",
                        a.layer
                    );
                    let ckv = slot.kv[kv_layer]
                        .as_ref()
                        .context("attend_batch: published kv slot missing")?
                        .ckv;
                    ckv_bytes.extend_from_slice(&ckv.0.to_le_bytes());
                }
            }
            ops.gpu
                .copy_h2d_async(&ring_bytes, self.s.batch_rings, ops.stream)?;
            let ckvs_ptr = if ratio == 0 {
                DevicePtr::NULL
            } else {
                ops.gpu
                    .copy_h2d_async(&ckv_bytes, self.s.batch_ckvs, ops.stream)?;
                self.s.batch_ckvs
            };
            return KernelLaunch::new(ops.gpu, k_batch)
                .grid([total_t as u32, (64 / 32) as u32, 1])
                .block([256, 1, 1])
                .arg_ptr(a.q)
                .arg_ptr(self.s.batch_rings)
                .arg_ptr(a.wpos)
                .arg_ptr(ckvs_ptr)
                .arg_ptr(topk_base)
                .arg_ptr(a.sink)
                .arg_ptr(a.out)
                .arg_i32(total_t as i32)
                .arg_i32(block_len as i32)
                .arg_i32(64)
                .arg_i32(HEAD_DIM as i32)
                .arg_i32(WINDOW as i32)
                .arg_i32(INDEX_TOPK as i32)
                .arg_i32(a.ring_len as i32)
                .arg_i32(a.win_lo as i32)
                .arg_f32(scale)
                .launch(ops.stream);
        }
        let keys = WINDOW + if ratio == 0 { 0 } else { INDEX_TOPK };
        let splits = keys.div_ceil(DECODE_SLICE);
        for (b, (&sid, &ring_b)) in a.seq_ids.iter().zip(a.rings).enumerate() {
            let base_row = b * block_len;
            let (ckv_b, cidx_b) = if ratio == 0 {
                (DevicePtr::NULL, DevicePtr::NULL)
            } else {
                let slot = st
                    .slots
                    .get(&sid)
                    .with_context(|| format!("attend_batch: missing slot for seq_id {sid}"))?;
                let (kv_layer, rows, r) = slot
                    .published
                    .context("attend_batch: sparse attention before any compressed cache")?;
                ensure!(
                    r == ratio,
                    "layer {} (ratio {ratio}) would attend over a cache built at ratio {r}",
                    a.layer
                );
                ensure!(
                    rows > 0,
                    "layer {}: empty compressed cache for seq {sid}",
                    a.layer
                );
                let ckv = slot.kv[kv_layer]
                    .as_ref()
                    .context("attend_batch: published kv slot missing")?
                    .ckv;
                (ckv, topk_base.offset(base_row * INDEX_TOPK * 8))
            };
            let q_b = a.q.offset(base_row * 64 * HEAD_DIM * 2);
            let wpos_b = a.wpos.offset(base_row * WINDOW * 4);
            let out_b = a.out.offset(base_row * 64 * HEAD_DIM * 2);
            // Match single-seq `attend` at small C (`block_len >= 2`), while `block_len == 1`
            // (`decode_batch`) and large batches (`c_batch > mma_batch_max_c`) run per-sequence
            // `split_lb` for full 48-SM occupancy and single-sequence L2 locality.
            if self.split_on
                && (block_len == 1 || (c_batch > mma_batch_max_c && block_len <= self.part_rows))
            {
                // Sequences run serially on `ops.stream` and `block_len <= T_VERIFY <= DECODE_MAX_T`,
                // so reusing `self.part` / `tickets` at offset 0 supports `total_t > DECODE_MAX_T`
                // without growing the split-KV buffer.
                let part_b = self.part;
                if let Some((k, tickets)) = self.split_lb {
                    let tickets_b = tickets;
                    KernelLaunch::new(ops.gpu, k)
                        .grid([
                            block_len as u32,
                            (64 / HEADS_PER_BLOCK) as u32,
                            splits as u32,
                        ])
                        .block([ATTN_THREADS, 1, 1])
                        .arg_ptr(q_b)
                        .arg_ptr(ring_b)
                        .arg_ptr(wpos_b)
                        .arg_ptr(ckv_b)
                        .arg_ptr(cidx_b)
                        .arg_ptr(part_b)
                        .arg_ptr(a.sink)
                        .arg_ptr(out_b)
                        .arg_ptr(tickets_b)
                        .arg_i32(block_len as i32)
                        .arg_i32(64)
                        .arg_i32(HEAD_DIM as i32)
                        .arg_i32(WINDOW as i32)
                        .arg_i32(INDEX_TOPK as i32)
                        .arg_i32(a.ring_len as i32)
                        .arg_i32(a.win_lo as i32)
                        .arg_f32(scale)
                        .arg_i32(DECODE_SLICE as i32)
                        .launch(ops.stream)?;
                } else {
                    KernelLaunch::new(ops.gpu, self.split_kernel)
                        .grid([
                            block_len as u32,
                            (64 / HEADS_PER_BLOCK) as u32,
                            splits as u32,
                        ])
                        .block([ATTN_THREADS, 1, 1])
                        .arg_ptr(q_b)
                        .arg_ptr(ring_b)
                        .arg_ptr(wpos_b)
                        .arg_ptr(ckv_b)
                        .arg_ptr(cidx_b)
                        .arg_ptr(part_b)
                        .arg_i32(block_len as i32)
                        .arg_i32(64)
                        .arg_i32(HEAD_DIM as i32)
                        .arg_i32(WINDOW as i32)
                        .arg_i32(INDEX_TOPK as i32)
                        .arg_i32(a.ring_len as i32)
                        .arg_i32(a.win_lo as i32)
                        .arg_f32(scale)
                        .arg_i32(DECODE_SLICE as i32)
                        .launch(ops.stream)?;
                    KernelLaunch::new(ops.gpu, self.combine_kernel)
                        .grid([block_len as u32, 64, 1])
                        .block([ATTN_THREADS, 1, 1])
                        .arg_ptr(part_b)
                        .arg_ptr(a.sink)
                        .arg_ptr(out_b)
                        .arg_i32(64)
                        .arg_i32(HEAD_DIM as i32)
                        .arg_i32(splits as i32)
                        .launch(ops.stream)?;
                }
            } else {
                let (kernel, heads_per_cta, threads) = match self.mma_kernel {
                    Some((k, hpc)) => (k, hpc, (hpc / 16 * 128) as u32),
                    None => (self.attn_kernel, HEADS_PER_BLOCK, ATTN_THREADS),
                };
                KernelLaunch::new(ops.gpu, kernel)
                    .grid([block_len as u32, (64 / heads_per_cta) as u32, 1])
                    .block([threads, 1, 1])
                    .arg_ptr(q_b)
                    .arg_ptr(ring_b)
                    .arg_ptr(wpos_b)
                    .arg_ptr(ckv_b)
                    .arg_ptr(cidx_b)
                    .arg_ptr(a.sink)
                    .arg_ptr(out_b)
                    .arg_i32(block_len as i32)
                    .arg_i32(64)
                    .arg_i32(HEAD_DIM as i32)
                    .arg_i32(WINDOW as i32)
                    .arg_i32(INDEX_TOPK as i32)
                    .arg_i32(a.ring_len as i32)
                    .arg_i32(a.win_lo as i32)
                    .arg_f32(scale)
                    .launch(ops.stream)?;
            }
        }
        Ok(())
    }
}

impl PassHook for Dsv41SparseCore {
    fn alloc_slot(&self, seq_id: u64) -> Result<()> {
        Dsv41SparseCore::alloc_slot(self, seq_id)
    }

    fn free_slot(&self, seq_id: u64) -> Result<()> {
        Dsv41SparseCore::free_slot(self, seq_id)
    }

    fn select_slot(&self, seq_id: u64) -> Result<()> {
        Dsv41SparseCore::select_slot(self, seq_id)
    }

    /// DSpark: `V41Forward::rollback` calls this after a Verify pass. NEGATIVE CONTROL ONLY:
    /// `ATLAS_DSV41_CONTROL_SKIP_ROLLBACK_RESTORE=1` rolls the length back without restoring the
    /// ratio-2 compressor carry (the gate must then fail).
    fn rollback(&self, ops: &Ops, n: usize) -> Result<()> {
        let restore =
            std::env::var("ATLAS_DSV41_CONTROL_SKIP_ROLLBACK_RESTORE").as_deref() != Ok("1");
        self.rollback_inner(ops.gpu, n, restore, ops.stream)
    }

    fn enable_graph(&self, dstart: DevicePtr) -> Result<()> {
        self.set_static_decode(true);
        self.set_device_start(Some(dstart));
        Ok(())
    }

    fn replay_step(&self, kind: PassKind, start: usize, t: usize) -> Result<()> {
        Dsv41SparseCore::replay_step(self, kind, start, t)
    }

    fn begin_batch_decode(&self, seq_ids: &[u64], starts: &[usize]) -> Result<()> {
        PassHook::begin_batch_verify(self, seq_ids, starts, 1)
    }

    fn begin_batch_verify(
        &self,
        seq_ids: &[u64],
        starts: &[usize],
        block_len: usize,
    ) -> Result<()> {
        let c = seq_ids.len();
        let total_t = c.saturating_mul(block_len);
        ensure!(
            c >= 2
                && (1..=T_VERIFY).contains(&block_len)
                && total_t <= BATCH_DECODE_MAX_T
                && total_t <= self.max_chunk
                && starts.len() == c,
            "begin_batch_verify: bad batch c={c} block_len={block_len} starts={} \
             max_total={BATCH_DECODE_MAX_T} max_chunk={}",
            starts.len(),
            self.max_chunk
        );
        let mut st = self.st.lock().expect("core state poisoned");
        let mut seen = std::collections::HashSet::with_capacity(c);
        for (&sid, &start) in seq_ids.iter().zip(starts) {
            ensure!(
                seen.insert(sid),
                "begin_batch_verify: duplicate seq_id {sid} in batch"
            );
            ensure!(
                start
                    .checked_add(block_len)
                    .is_some_and(|end| end <= self.max_seq),
                "begin_batch_verify: seq {sid} end {} exceeds max_seq {}",
                start.saturating_add(block_len),
                self.max_seq
            );
            let slot = st
                .slots
                .get(&sid)
                .with_context(|| format!("begin_batch_verify: no slot for seq_id {sid}"))?;
            ensure!(
                start == slot.len,
                "begin_batch_verify: seq {sid} pass at {start} but core holds {} positions",
                slot.len
            );
        }
        for (&sid, &start) in seq_ids.iter().zip(starts) {
            let slot = st.slots.get_mut(&sid).expect("verified above");
            slot.len = start + block_len;
        }
        st.batch_active = true;
        st.batch_block_len = block_len;
        st.batch_seq_ids.clear();
        st.batch_seq_ids.extend_from_slice(seq_ids);
        st.batch_starts.clear();
        st.batch_starts.extend_from_slice(starts);
        st.batch_topk = None;
        st.batch_cand.clear();
        st.batch_cand.resize(c, None);
        st.kind = None;
        st.topk = None;
        st.cand = None;
        Ok(())
    }

    fn begin_pass(&self, kind: PassKind, start: usize, t: usize) -> Result<()> {
        ensure!(
            t <= self.max_chunk,
            "pass of {t} rows exceeds max_chunk {}",
            self.max_chunk
        );
        let mut st = self.st.lock().expect("core state poisoned");
        st.batch_active = false;
        let prev_kind = st.kind;
        let new_prompt = start == 0 && kind == PassKind::EncoderChunk;
        if self.prof.on
            && (kind == PassKind::Replay
                || new_prompt
                || (kind == PassKind::Decode && prev_kind != Some(PassKind::Decode)))
        {
            // Report what the core spent since the last report (the encoder chunks before the
            // replay; the replay before the first decode step).
            let rows = self.prof_take();
            let total: f64 = rows.iter().map(|r| r.1).sum();
            eprintln!(
                "dsv41 core profile before {kind:?} (synchronized per phase): total {total:.1} ms"
            );
            for (k, ms, n) in rows {
                eprintln!(
                    "  {k:28} {ms:9.2} ms  {n:5} calls  {:8.3} ms/call",
                    ms / n as f64
                );
            }
        }
        let replay_handles = {
            let slot = st.active_slot_mut()?;
            if start == 0 && matches!(kind, PassKind::EncoderChunk | PassKind::FullChunk) {
                // A new prompt: nothing is carried. NEVER on Decode or Replay, which continue the
                // sequence -- a reset there would wipe ckv's pending row and the replay tail.
                slot.reset_for_new_prompt();
            }
            if kind != PassKind::Replay {
                // Encoder/decode passes continue the sequence exactly where it stands (a rolled-back
                // sequence resumes AT the rollback point, never past it).
                ensure!(
                    start == slot.len || start == 0,
                    "pass at {start} but the core holds {} positions",
                    slot.len
                );
                slot.len = start + t;
            }
            if kind == PassKind::Replay {
                // Layers 21..23 attend with L20's tail selection; 24..36 score inside its
                // candidate pool. Both belong to the QUERIES, carried from the encoder pass.
                ensure!(
                    slot.tail_state.rows == t,
                    "replay over {t} rows but the L20 tail holds {}",
                    slot.tail_state.rows
                );
                Some((
                    slot.tail.topk[slot.tail_state.cur],
                    slot.tail.cand[slot.tail_state.cur],
                    slot.tail_state.ld,
                ))
            } else {
                None
            }
        };
        st.kind = Some(kind);
        st.pass_start = start;
        st.pass_t = t;
        st.dstart_written = false;
        match replay_handles {
            Some((topk, cand, ld)) => {
                st.topk = Some(topk);
                st.cand = Some((cand, ld));
            }
            None => {
                st.topk = None;
                st.cand = None;
            }
        }
        Ok(())
    }
}

impl AttnCore for Dsv41SparseCore {
    /// On index-source layers, in the oracle's names: `topk` `[t, 512]` i64 (the selection this
    /// layer's attention used), `n_c` `[1]` i64, and with ATLAS_DSV41_TAP_INDEX_SCORE=1
    /// `index_score_rows` `[ceil(t / 64), n_pad]` fp32 (check_topk_overlap.py's miss triage).
    fn taps(&self, ops: &Ops, tap: &Tap, layer: usize, t: usize) -> Result<()> {
        if self.layers.get(layer).is_none_or(|l| l.idx.is_none()) {
            return Ok(());
        }
        let st = self.st.lock().expect("core state poisoned");
        let topk = st.topk.context("tap: no top-k after an index layer")?;
        tap.bytes(ops, "topk", layer, topk, t * INDEX_TOPK * 8)?;
        ops.gpu.synchronize(ops.stream)?;
        ops.gpu
            .copy_h2d(&(st.tap_n_c as i64).to_le_bytes(), self.s.tap_val)?;
        tap.bytes(ops, "n_c", layer, self.s.tap_val, 8)?;
        if self.s.tap_rows != DevicePtr::NULL {
            tap.bytes(
                ops,
                "index_score_rows",
                layer,
                self.s.tap_rows,
                t.div_ceil(TAP_ROW_STRIDE) * st.tap_ld * 4,
            )?;
        }
        Ok(())
    }

    fn run(&self, ops: &Ops, a: &CoreArgs) -> Result<()> {
        ensure!(
            a.layer < self.layers.len(),
            "layer {} out of range",
            a.layer
        );
        let mut st = self.st.lock().expect("core state poisoned");
        ensure!(
            !st.batch_active && st.kind.is_some() && a.start == st.pass_start && a.t == st.pass_t,
            "core.run(layer {}, start {}, t {}) outside the pass begun at ({}, {})",
            a.layer,
            a.start,
            a.t,
            st.pass_start,
            st.pass_t
        );
        let lw = &self.layers[a.layer];
        let dstart = self.static_start(ops, &mut st)?;
        if lw.kv.is_some() {
            match dstart {
                Some(d) => self.compress_static(ops, a, &mut st, d)?,
                None => self.compress(ops, a, &mut st)?,
            }
        }
        if lw.idx.is_some() {
            self.index(ops, a, &mut st, dstart)?;
        }
        self.prof.begin(ops)?;
        self.attend(ops, a, &st)?;
        let split = matches!(st.kind, Some(PassKind::Decode | PassKind::Verify))
            && a.t == 1
            && self.split_on;
        self.prof.mark(
            ops,
            match (lw.ratio == 0, split) {
                (true, false) => "attn.window_only",
                (true, true) => "attn.window_only.split",
                (false, false) => {
                    if self.mma_kernel.is_some() {
                        "attn.sparse.mma"
                    } else {
                        "attn.sparse"
                    }
                }
                (false, true) => "attn.sparse.split",
            },
        )
    }

    fn run_batch(&self, ops: &Ops, a: &CoreBatchArgs<'_>) -> Result<()> {
        ensure!(
            a.layer < self.layers.len(),
            "run_batch: layer {} out of range",
            a.layer
        );
        let mut st = self.st.lock().expect("core state poisoned");
        ensure!(
            st.batch_active
                && a.block_len == st.batch_block_len
                && a.seq_ids == st.batch_seq_ids.as_slice()
                && a.starts == st.batch_starts.as_slice(),
            "core.run_batch(layer {}) outside an active begin_batch_decode/verify",
            a.layer
        );
        let lw = &self.layers[a.layer];
        if lw.kv.is_some() {
            self.compress_batch(ops, a, &mut st)?;
        }
        if lw.idx.is_some() {
            self.index_batch(ops, a, &mut st)?;
        }
        self.attend_batch(ops, a, &st)
    }
}

/// `Dsv41Model` holds the hook and the core in two separate boxes; one shared core serves both:
/// `let c = Arc::new(Dsv41SparseCore::load(..)?); hook: Box::new(c.clone()), core: Box::new(c)`.
impl PassHook for std::sync::Arc<Dsv41SparseCore> {
    fn alloc_slot(&self, seq_id: u64) -> Result<()> {
        self.as_ref().alloc_slot(seq_id)
    }
    fn free_slot(&self, seq_id: u64) -> Result<()> {
        self.as_ref().free_slot(seq_id)
    }
    fn select_slot(&self, seq_id: u64) -> Result<()> {
        self.as_ref().select_slot(seq_id)
    }
    fn begin_pass(&self, kind: PassKind, start: usize, t: usize) -> Result<()> {
        self.as_ref().begin_pass(kind, start, t)
    }
    fn begin_batch_decode(&self, seq_ids: &[u64], starts: &[usize]) -> Result<()> {
        self.as_ref().begin_batch_decode(seq_ids, starts)
    }
    fn begin_batch_verify(
        &self,
        seq_ids: &[u64],
        starts: &[usize],
        block_len: usize,
    ) -> Result<()> {
        self.as_ref().begin_batch_verify(seq_ids, starts, block_len)
    }
    fn rollback(&self, ops: &Ops, n: usize) -> Result<()> {
        PassHook::rollback(self.as_ref(), ops, n)
    }
    fn enable_graph(&self, dstart: DevicePtr) -> Result<()> {
        PassHook::enable_graph(self.as_ref(), dstart)
    }
    fn replay_step(&self, kind: PassKind, start: usize, t: usize) -> Result<()> {
        PassHook::replay_step(self.as_ref(), kind, start, t)
    }
}

impl AttnCore for std::sync::Arc<Dsv41SparseCore> {
    fn run(&self, ops: &Ops, a: &CoreArgs) -> Result<()> {
        self.as_ref().run(ops, a)
    }

    fn run_batch(&self, ops: &Ops, a: &CoreBatchArgs<'_>) -> Result<()> {
        self.as_ref().run_batch(ops, a)
    }

    fn taps(&self, ops: &Ops, tap: &Tap, layer: usize, t: usize) -> Result<()> {
        self.as_ref().taps(ops, tap, layer, t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model boxes the core as `Box<dyn AttnCore + Send + Sync>`.
    #[test]
    fn the_core_can_be_shared_across_the_models_two_boxes() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Dsv41SparseCore>();
        assert_send_sync::<std::sync::Arc<Dsv41SparseCore>>();
    }

    use spark_runtime::gpu::mock::MockGpuBackend;
    use spark_runtime::weights::WeightTensor;
    use std::collections::HashMap;
    use std::sync::Arc;

    /// A store holding exactly the tensors the core looks up for layers `0..n_layers`, at fake
    /// device addresses (the core never allocates weights, so they do not enter the count).
    fn fake_store(skip_layer: Option<usize>, n_layers: usize) -> WeightStore {
        let mut m = HashMap::new();
        let mut next = 0x7000_0000u64;
        let mut put = |name: String, dtype: WeightDtype, shape: Vec<usize>| {
            next += 0x10_0000;
            m.insert(
                name,
                WeightTensor {
                    ptr: DevicePtr(next),
                    shape,
                    dtype,
                },
            );
        };
        for l in (0..n_layers).filter(|l| Some(*l) != skip_layer) {
            let p = |x: &str| format!("layers.{l}.attn.{x}");
            if KV_SOURCE_LAYERS.contains(&l) {
                put(
                    p("compressor.wkv.weight"),
                    WeightDtype::BF16,
                    vec![HEAD_DIM, HIDDEN],
                );
                if l < 20 {
                    put(
                        p("compressor.wgate.weight"),
                        WeightDtype::BF16,
                        vec![HEAD_DIM, HIDDEN],
                    );
                }
                put(
                    p("compressor.norm.weight"),
                    WeightDtype::BF16,
                    vec![HEAD_DIM],
                );
                put(
                    p("indexer.wk.weight"),
                    WeightDtype::BF16,
                    vec![INDEX_HEAD_DIM, HEAD_DIM],
                );
                put(
                    p("indexer.k_norm.weight"),
                    WeightDtype::BF16,
                    vec![INDEX_HEAD_DIM],
                );
            }
            if INDEX_SOURCE_LAYERS.contains(&l) {
                put(
                    p("indexer.wq_b.weight"),
                    WeightDtype::FP8E4M3,
                    vec![INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA],
                );
                put(
                    p("indexer.wq_b.scale"),
                    WeightDtype::FP8E8M0,
                    vec![INDEX_HEADS * INDEX_HEAD_DIM / 32, Q_LORA / 32],
                );
                put(
                    p("indexer.weights_proj.weight"),
                    WeightDtype::BF16,
                    vec![INDEX_HEADS, HIDDEN],
                );
            }
        }
        WeightStore::from_map(m)
    }

    fn v41_config() -> ModelConfig {
        let mut c = ModelConfig::qwen3_next_80b_nvfp4();
        c.num_attention_heads = 64;
        c.rms_norm_eps = 1e-20;
        c.compress_ratios = [0usize, 0]
            .into_iter()
            .chain(std::iter::repeat_n(2, 18))
            .chain(std::iter::repeat_n(1, 20))
            .collect();
        c
    }

    fn rope() -> RopeTable {
        RopeTable {
            cos: DevicePtr(0x6000_0000),
            sin: DevicePtr(0x6800_0000),
            half: 32,
            positions: 4096,
        }
    }

    /// TUI model swap: every device allocation the core makes is freed when it drops.
    /// NEGATIVE CONTROL: a core that is leaked (never dropped) keeps its allocations, so the
    /// count below can fail -- and does, for the leaking arm.
    #[test]
    fn the_core_frees_every_allocation_on_drop() {
        let mock = Arc::new(MockGpuBackend::new());
        let shared: SharedGpu = mock.clone();
        let store = fake_store(None, 40);
        let core = Dsv41SparseCore::load(&shared, &store, &v41_config(), 1024, 64, rope()).unwrap();
        let n = mock.alloc_count();
        assert!(
            n > 20,
            "the core allocates its caches, tail and scratch ({n})"
        );
        assert_eq!(
            core.allocation_count(),
            n,
            "every live allocation is recorded by the core's guard"
        );
        drop(core);
        assert_eq!(
            mock.alloc_count(),
            0,
            "dropping the core must free everything it allocated"
        );

        let leaked =
            Dsv41SparseCore::load(&shared, &store, &v41_config(), 1024, 64, rope()).unwrap();
        std::mem::forget(leaked); // CONTROL: the leak the swap test must be able to see
        assert_eq!(
            mock.alloc_count(),
            n,
            "a leaked core keeps all {n} allocations"
        );
    }

    /// A load that fails half-way (layer 14's tensors missing, after layers 2 and 8 allocated
    /// their caches) frees what it already took.
    #[test]
    fn a_failed_load_frees_its_partial_allocations() {
        let mock = Arc::new(MockGpuBackend::new());
        let shared: SharedGpu = mock.clone();
        let err = Dsv41SparseCore::load(
            &shared,
            &fake_store(Some(14), 40),
            &v41_config(),
            1024,
            64,
            rope(),
        );
        assert!(err.is_err(), "layer 14 has no tensors, the load must fail");
        assert_eq!(
            mock.alloc_count(),
            0,
            "the half-built core must free layers 2/8's caches"
        );
    }

    /// Score scratch sizing: n_pad rounds max_seq up to 512 columns and caps rows to the 32 MiB
    /// L2-resident budget (48 rows at 128K, floor 16 rows at 1M).
    #[test]
    fn score_scratch_is_one_chunk_by_the_widest_row() {
        assert_eq!(score_scratch_bytes(512, 8192), 512 * 8192 * 4);
        assert_eq!(score_scratch_bytes(512, 8193), 512 * 8704 * 4);
        assert_eq!(score_scratch_bytes(8192, 131_072), 48 * 131_072 * 4);
        // 1M context: floor of 16 rows.
        assert_eq!(score_scratch_bytes(3968, 1 << 20), 16 * (1 << 20) * 4);
    }

    /// Multi-slot serving mode: starts with zero sequence KV slots, allocates per-sequence slots
    /// on demand, frees them individually on `free_slot`, and frees all remaining slots on drop.
    #[test]
    fn multi_slot_alloc_and_free_returns_every_allocation() {
        let mock = Arc::new(MockGpuBackend::new());
        let shared: SharedGpu = mock.clone();
        let store = fake_store(None, 40);
        let core =
            Dsv41SparseCore::load_multi_slot(&shared, &store, &v41_config(), 1024, 64, rope())
                .expect("load_multi_slot");
        let base_allocs = mock.alloc_count();
        assert_eq!(core.allocation_count(), base_allocs);

        for seq_id in 1..=4 {
            core.alloc_slot(seq_id).expect("alloc_slot");
        }
        let four_slot_allocs = mock.alloc_count();
        assert!(
            four_slot_allocs > base_allocs,
            "4 slots must allocate per-sequence KV buffers ({four_slot_allocs} vs {base_allocs})"
        );
        assert_eq!(core.allocation_count(), four_slot_allocs);
        let per_slot = (four_slot_allocs - base_allocs) / 4;
        assert_eq!(four_slot_allocs, base_allocs + 4 * per_slot);

        // Free two slots individually and confirm exact device memory return.
        core.free_slot(2).expect("free_slot(2)");
        core.free_slot(4).expect("free_slot(4)");
        assert_eq!(mock.alloc_count(), base_allocs + 2 * per_slot);
        assert_eq!(core.allocation_count(), base_allocs + 2 * per_slot);

        // Drop the core with slots 1 and 3 still live: RAII frees every remaining buffer.
        drop(core);
        assert_eq!(
            mock.alloc_count(),
            0,
            "dropping core with live slots must free every allocation"
        );
    }

    /// Interleaving another sequence's pass between sequence 2's encoder chunk and replay must
    /// preserve sequence 2's per-slot length, published L20 cache, and replay tail independently.
    #[test]
    fn multi_slot_interleaved_prefill_and_batch_decode_stay_isolated() {
        let mock = Arc::new(MockGpuBackend::new());
        let shared: SharedGpu = mock.clone();
        let store = fake_store(None, 40);
        let core =
            Dsv41SparseCore::load_multi_slot(&shared, &store, &v41_config(), 1024, 64, rope())
                .expect("load_multi_slot");
        core.alloc_slot(10).expect("alloc slot 10");
        core.alloc_slot(20).expect("alloc slot 20");

        // Sequence 10 prefills 8 tokens, sequence 20 prefills 12 tokens.
        core.select_slot(10).expect("select 10");
        core.begin_pass(PassKind::EncoderChunk, 0, 8)
            .expect("seq 10 encoder");
        let c10 = core.caches(20).expect("seq 10 L20 caches");

        core.select_slot(20).expect("select 20");
        core.begin_pass(PassKind::EncoderChunk, 0, 12)
            .expect("seq 20 encoder");
        let c20 = core.caches(20).expect("seq 20 L20 caches");
        assert_ne!(
            c10, c20,
            "each sequence must own distinct compressed KV caches"
        );

        // Sequence 10 runs a decode step while sequence 20 stays at 12 positions.
        core.select_slot(10).expect("select 10");
        core.begin_pass(PassKind::Decode, 8, 1)
            .expect("seq 10 decode");

        // Now batched decode runs both at their own distinct positions (9 and 12).
        core.begin_batch_decode(&[10, 20], &[9, 12])
            .expect("begin_batch_decode");
        // Next batch step advances independently to (10 and 13).
        core.begin_batch_decode(&[10, 20], &[10, 13])
            .expect("second begin_batch_decode");
    }

    /// Multi-slot mode fails closed on unallocated slots, duplicate slot allocations, and
    /// duplicate sequence IDs in a batch.
    #[test]
    fn multi_slot_rejects_unallocated_and_duplicate_slots() {
        let mock = Arc::new(MockGpuBackend::new());
        let shared: SharedGpu = mock.clone();
        let store = fake_store(None, 40);
        let core =
            Dsv41SparseCore::load_multi_slot(&shared, &store, &v41_config(), 1024, 64, rope())
                .expect("load_multi_slot");

        assert!(
            core.select_slot(99).is_err(),
            "selecting an unallocated slot must fail"
        );
        core.alloc_slot(1).expect("alloc 1");
        assert!(
            core.alloc_slot(1).is_err(),
            "double-allocating the same seq_id must fail"
        );
        assert!(
            core.begin_batch_decode(&[1, 1], &[0, 0]).is_err(),
            "duplicate seq_id in batch must fail"
        );
        assert!(
            core.begin_batch_decode(&[1, 2], &[0, 0]).is_err(),
            "missing seq_id in batch must fail"
        );
    }

    /// Batched verify (`C = 4, block_len = 4 -> 16 <= DECODE_MAX_T`) tracks independent lengths
    /// per sequence, allows independent per-sequence rollbacks, and rejects total rows > 16.
    #[test]
    fn batch_verify_advances_and_rolls_back_per_sequence_independently() {
        let mock = Arc::new(MockGpuBackend::new());
        let shared: SharedGpu = mock.clone();
        let store = fake_store(None, 40);
        let core =
            Dsv41SparseCore::load_multi_slot(&shared, &store, &v41_config(), 1024, 64, rope())
                .expect("load_multi_slot");
        for sid in 1..=4 {
            core.alloc_slot(sid).expect("alloc");
            core.select_slot(sid).expect("select");
            core.begin_pass(PassKind::EncoderChunk, 0, sid as usize * 3)
                .expect("prefill");
        }
        // C=4, block_len=4 -> total_t = 16 (accepted).
        core.begin_batch_verify(&[1, 2, 3, 4], &[3, 6, 9, 12], 4)
            .expect("begin_batch_verify 4x4");
        // Independent rollbacks: seq 1 keeps 1, seq 2 keeps 3, seq 3 keeps 2, seq 4 keeps all 4.
        for (sid, keep_len) in [(1, 4), (2, 9), (3, 11)] {
            core.select_slot(sid).expect("select");
            core.rollback(mock.as_ref(), keep_len, 0)
                .expect("independent rollback");
        }
        // Next batch verify resumes each sequence at its exact rolled-back length.
        core.begin_batch_verify(&[1, 2, 3, 4], &[4, 9, 11, 16], 4)
            .expect("second begin_batch_verify");
        // Oversized cohort (> BATCH_DECODE_MAX_T) must fail closed.
        let over_c = (BATCH_DECODE_MAX_T / 5) + 1;
        let over_sids: Vec<u64> = (1..=over_c as u64).collect();
        for &sid in &over_sids {
            if sid > 4 {
                core.alloc_slot(sid).expect("alloc extra");
                core.select_slot(sid).expect("select extra");
                core.begin_pass(PassKind::EncoderChunk, 0, 8)
                    .expect("prefill extra");
            }
        }
        let over_starts: Vec<usize> = over_sids
            .iter()
            .map(|&sid| match sid {
                1 => 8,
                2 => 13,
                3 => 15,
                4 => 20,
                _ => 8,
            })
            .collect();
        assert!(
            core.begin_batch_verify(&over_sids, &over_starts, 5)
                .is_err(),
            "C * block_len > BATCH_DECODE_MAX_T must fail"
        );
    }

    #[test]
    fn batch_verify_rejects_total_t_exceeding_max_chunk_and_end_exceeding_max_seq() {
        let mock = Arc::new(MockGpuBackend::new());
        let shared: SharedGpu = mock.clone();
        let store = fake_store(None, 40);
        // max_seq = 1024, max_chunk = 64 (< BATCH_DECODE_MAX_T = 80).
        let core =
            Dsv41SparseCore::load_multi_slot(&shared, &store, &v41_config(), 1024, 64, rope())
                .expect("load_multi_slot");
        let sids: Vec<u64> = (1..=14).collect();
        for &sid in &sids {
            core.alloc_slot(sid).expect("alloc");
        }
        let zeros = vec![0usize; 14];
        // K3: c=14, block_len=5 -> total_t = 70 <= BATCH_DECODE_MAX_T (80), but > max_chunk (64).
        assert!(
            core.begin_batch_verify(&sids, &zeros, 5).is_err(),
            "total_t > max_chunk must be rejected before writing core scratch"
        );

        // K4: advance seq 1 and seq 2 right up to max_seq=1024, then verify end=1025 fails cleanly
        // without mutating either slot's length.
        for &sid in &[1u64, 2u64] {
            core.select_slot(sid).expect("select");
            for chunk_idx in 0..16 {
                core.begin_pass(PassKind::EncoderChunk, chunk_idx * 64, 64)
                    .expect("advance to 1024");
            }
        }
        assert!(
            core.begin_batch_verify(&[1, 2], &[1024, 1024], 1).is_err(),
            "start + block_len > max_seq must fail closed (K4)"
        );
    }
}
