// SPDX-License-Identifier: AGPL-3.0-only

//! The DeepSeek-V4.1 model forward: embedding -> 40 blocks -> head, in the reference's
//! prefill shape, **CED + Decoder SWA Bounded Replay** (matching the external Python
//! reference's encoder-only prefill and decoder replay):
//!
//! ```text
//! prefill, per chunk:  layers 0..=20 over the chunk      (the ENCODER: everything that
//!                                                         writes global KV)
//! prefill, once:       layers 21..=39 over the LAST min(128, P) prompt tokens, window
//!                      truncated to that segment (win_lo = P - n), reusing L20's
//!                      top-k / candidate rows for those tokens            (the REPLAY)
//! decode:              all 40 layers, one token
//! ```
//!
//! The replay is exact for the prompt's last row and is what the production engine serves;
//! a full-prompt decoder is a debug mode only (`PrefillMode::Full`).

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightStore;

use super::attn_block::{
    self, AttnCore, AttnScratch, HEAD_DIM, RING, V41AttnWeights, WINDOW, compress_ratio,
};
use super::fwd::{
    BlockControl, PassScratch, Tap, V41AttentionBlock, V41BlockWeights, V41Dims, V41RoutedMoe,
    block,
};
use super::ops::{Ops, RopeSpec, RopeTable, bf16_tensor, bytemuck_u32, prof};
use crate::layers::deepseek_v41_engram::{
    EngramGather, EngramHashState, N_HEAD_COLS, engram_dead_heads, engram_dead_heads_with_carry,
    update_dead_carry,
};

/// Set to dump `engram_in` (the block's `h` going INTO the engram projection),
/// `engram_rows_masked` (the post-mask, cast-to-bf16 rows the wkv linear
/// actually reads) alongside the existing `engram_out` tap, and to log the
/// masked-head count per chunk from the EXECUTING path (host-side, from the
/// same buffer that gets uploaded to the device -- not a separate recompute).
/// Off by default: the extra taps cost a D2H copy nobody wants paying for on
/// every run.
pub const ENGRAM_DEBUG_ENV: &str = "ATLAS_DSV41_ENGRAM_DEBUG";

/// Prompts at least this long prefill in `max_chunk` pieces; shorter ones in [`SHORT_CHUNK`].
pub const LONG_PROMPT: usize = 3072;
/// The chunk for prompts under [`LONG_PROMPT`] tokens (measured faster than 3968 at 4096 tokens).
pub const SHORT_CHUNK: usize = 2048;

fn engram_debug() -> bool {
    std::env::var(ENGRAM_DEBUG_ENV).is_ok()
}

/// Diagnostic override for the prefill dead-head mask on the executing path, allowing
/// direct comparison between ported, disabled, and shifted masks. `ported` (default, unset)
/// is the production path and is a no-op. Never applies to decode: decode computes dead
/// heads block-locally with no cross-chunk carry.
pub const ENGRAM_DEAD_ARM_ENV: &str = "ATLAS_DSV41_ENGRAM_DEAD_ARM";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeadArm {
    Ported,
    Off,
    Shifted,
}

fn dead_arm() -> Result<DeadArm> {
    match std::env::var(ENGRAM_DEAD_ARM_ENV) {
        Err(_) => Ok(DeadArm::Ported),
        Ok(v) => match v.as_str() {
            "ported" => Ok(DeadArm::Ported),
            "off" => Ok(DeadArm::Off),
            "shifted" => Ok(DeadArm::Shifted),
            other => anyhow::bail!("{ENGRAM_DEAD_ARM_ENV}: ported|off|shifted, got {other}"),
        },
    }
}

/// Apply `arm` to an already-computed [T, N_HEAD_COLS] mask. `Ported` is a no-op (returns
/// `dead` unchanged); the other two exist only for this attribution tool.
fn apply_dead_arm(arm: DeadArm, dead: Vec<bool>, t: usize) -> Vec<bool> {
    match arm {
        DeadArm::Ported => dead,
        DeadArm::Off => vec![false; dead.len()],
        DeadArm::Shifted => {
            // Same construction as dead_heads.rs's own negative control: OR the mask with
            // itself shifted forward one position.
            let mut wrong = dead.clone();
            for p in (1..t).rev() {
                for c in 0..N_HEAD_COLS {
                    wrong[p * N_HEAD_COLS + c] =
                        dead[p * N_HEAD_COLS + c] || dead[(p - 1) * N_HEAD_COLS + c];
                }
            }
            wrong
        }
    }
}

/// `candidate_source_layer`: the last encoder layer.
pub const ENCODER_LAST: usize = 20;
pub const N_LAYERS: usize = 40;

/// Which pass a core call belongs to. The attention lane's state machine keys on it: the
/// replay must install L20's tail selection before layer 21 and must not recompute it on
/// the inheriting layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    /// Layers 0..=20 over one prompt chunk.
    EncoderChunk,
    /// Layers 21..=39 over the last min(128, P) prompt rows.
    Replay,
    /// One generated token through all 40 layers.
    Decode,
    /// DSpark verify: the accepted token plus the drafts (T <= 8) through all 40 layers. Behaves as
    /// Decode everywhere (decode-size kernels, no dead-head carry); followed by a rollback.
    Verify,
    /// Debug: all 40 layers over a whole prompt chunk (no replay).
    FullChunk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillMode {
    /// THE prefill path.
    Replay,
    /// Debug only: every layer over every prompt token.
    Full,
}

/// Per-pass hook for the sparse attention core, called once before the first layer of a pass.
pub trait PassHook {
    /// Allocate per-sequence KV caches for `seq_id` (no-op for single-slot cores).
    fn alloc_slot(&self, _seq_id: u64) -> Result<()> {
        Ok(())
    }
    /// Free per-sequence KV caches for `seq_id` (no-op for single-slot cores).
    fn free_slot(&self, _seq_id: u64) -> Result<()> {
        Ok(())
    }
    /// Bind subsequent single-sequence pass calls to `seq_id` (no-op for single-slot cores).
    fn select_slot(&self, _seq_id: u64) -> Result<()> {
        Ok(())
    }
    fn begin_pass(&self, kind: PassKind, start: usize, t: usize) -> Result<()>;
    /// Begin a batched multi-sequence decode pass (`C = 2..=8`, one token per sequence).
    fn begin_batch_decode(&self, _seq_ids: &[u64], _starts: &[usize]) -> Result<()> {
        anyhow::bail!("this attention core does not support batched multi-sequence decode")
    }
    /// Begin a batched multi-sequence verify pass (`C >= 2`, `block_len` contiguous tokens per
    /// sequence, `C * block_len <= MM_TILE`).
    fn begin_batch_verify(
        &self,
        _seq_ids: &[u64],
        _starts: &[usize],
        _block_len: usize,
    ) -> Result<()> {
        anyhow::bail!("this attention core does not support batched multi-sequence verify")
    }
    /// DSpark rollback contract: discard every position >= `n` after a Verify pass (resetting
    /// carried sequence length and index/candidate state; append-only window rings and compressed
    /// caches are overwritten on subsequent writes). The default REFUSES: a core that carries
    /// state across positions and does not implement this would otherwise silently keep rejected
    /// drafts' state.
    fn rollback(&self, _ops: &Ops, n: usize) -> Result<()> {
        anyhow::bail!("this attention core cannot roll back (to {n} positions)")
    }
    /// CUDA-graph decode: switch the core to shape-static Decode/Verify passes reading their
    /// start from the device i32 `dstart`. Refuses by default (a core that is not shape-static
    /// would replay a stale shape silently).
    fn enable_graph(&self, _dstart: DevicePtr) -> Result<()> {
        anyhow::bail!("this attention core is not shape-static; decode graphs need one")
    }
    /// CUDA-graph decode: the host bookkeeping of a pass that was REPLAYED (its launches came
    /// from a graph, `run` was not called).
    fn replay_step(&self, kind: PassKind, start: usize, _t: usize) -> Result<()> {
        anyhow::bail!("this attention core cannot account for a replayed {kind:?} pass at {start}")
    }
}

/// Per-sequence state this module owns. (ckv / ik / pending belong to the attention lane.)
pub struct V41Seq {
    /// Unique per allocation (process-wide): CUDA graphs bake this sequence's buffers in and
    /// are keyed by it, so a new sequence never replays a graph captured on a freed one.
    pub id: u64,
    /// One window ring per layer, `[ring_lens[l], 512]` bf16, slot = pos % ring_lens[l].
    pub rings: Vec<DevicePtr>,
    /// Slot capacity of each layer's window ring (`rings[l]`).
    pub ring_lens: Vec<usize>,
    pub hash: EngramHashState,
    /// Positions absorbed so far.
    pub len: usize,
    /// The last min(128, len) rows of the ENCODER output stream and its pre_mix, carried
    /// across chunks for the replay (`Model._rep_keep`).
    pub tail_h: DevicePtr,
    pub tail_pre: DevicePtr,
    pub tail_rows: usize,
    /// Token ids of those tail rows (the replay's MoE routes by them).
    pub tail_ids: Vec<u32>,
    /// The trailing up-to-`MAX_LOOKBACK` raw IDs from the most recently processed
    /// chunk/token, carried so `engram_dead_heads_with_carry` sees look-back
    /// across a chunk boundary just as full-prompt hashing does, rather than the
    /// local block-only fallback used for decode.
    pub dead_carry: Vec<u32>,
    /// Prefetched engram hashes, keyed by chunk `start_pos`. Populated by
    /// [`V41Forward::plan_engram_prefetch`] before the chunk loop runs; `pass()` consumes
    /// (removes) an entry here instead of calling `hash.forward()` again when one exists, since
    /// the hash state is append-only and can only be advanced once per position.
    pub engram_hash_cache: std::collections::HashMap<usize, Vec<i64>>,
    /// Prefetched, dequantized (host, PRE-mask) engram rows, keyed by `(start_pos, layer)`.
    /// `run_layers` checks here first and uploads straight from it, skipping the synchronous
    /// NVMe gather, whenever an entry exists (either already received off
    /// `engram_prefetch_rx`, or inserted directly by a caller that isn't using the channel).
    pub engram_row_cache: std::collections::HashMap<(usize, usize), Vec<f32>>,
    /// Set for the duration of a prefetching `prefill()` call: the channel a background thread
    /// is sending `((start_pos, layer), rows)` down, in job order (chunk-major, then this
    /// model's engram layers in order). `run_layers`'s engram branch blocks on this -- not on a
    /// per-chunk wait in `prefill`'s loop -- so the wait happens exactly when that SPECIFIC
    /// layer's rows are needed, overlapping with every layer before it in the SAME chunk (the
    /// embedding step plus layers 0..L-1), not only with earlier chunks. A single-chunk prompt
    /// (chunk >= prompt length) has no chunk-level overlap to exploit at all; per-layer overlap
    /// is what makes prefetch pay off there.
    pub engram_prefetch_rx: Option<std::sync::mpsc::Receiver<((usize, usize), Result<Vec<f32>>)>>,
}

impl V41Seq {
    pub fn new(gpu: &dyn GpuBackend, dims: &V41Dims, hash: EngramHashState) -> Result<Self> {
        Self::new_with_ring_lens(gpu, dims, hash, RING, RING)
    }

    /// Allocate per-sequence rings sized to the configured prefill mode and `max_chunk`:
    /// - Encoder layers (`L0..=20`) use `(max_chunk + WINDOW).clamp(DEC_RING, RING)` slots.
    /// - Decoder layers (`L21..=39`) use `DEC_RING = 256` slots under `PrefillMode::Replay`
    ///   (since Replay runs at most `WINDOW = 128` rows and decode/verify runs `<= 8` rows),
    ///   saving `149.6 MiB/seq` at `chunk=8192` and `269.1 MiB/seq` at `chunk=2048`.
    /// - Under `PrefillMode::Full` (debug), all 40 layers use the encoder ring capacity.
    pub fn new_for_prefill(
        gpu: &dyn GpuBackend,
        dims: &V41Dims,
        hash: EngramHashState,
        max_chunk: usize,
        replay_mode: bool,
    ) -> Result<Self> {
        let enc_ring = (max_chunk + WINDOW).clamp(attn_block::DEC_RING, RING);
        let dec_ring = if replay_mode {
            attn_block::DEC_RING
        } else {
            enc_ring
        };
        Self::new_with_ring_lens(gpu, dims, hash, enc_ring, dec_ring)
    }

    fn new_with_ring_lens(
        gpu: &dyn GpuBackend,
        dims: &V41Dims,
        hash: EngramHashState,
        enc_ring: usize,
        dec_ring: usize,
    ) -> Result<Self> {
        struct SeqAllocGuard<'a> {
            gpu: &'a dyn GpuBackend,
            ptrs: Vec<DevicePtr>,
        }
        impl SeqAllocGuard<'_> {
            fn alloc(&mut self, bytes: usize) -> Result<DevicePtr> {
                let p = self.gpu.alloc(bytes)?;
                self.ptrs.push(p);
                Ok(p)
            }
            fn disarm(mut self) {
                self.ptrs.clear();
            }
        }
        impl Drop for SeqAllocGuard<'_> {
            fn drop(&mut self) {
                for p in self.ptrs.drain(..).rev() {
                    if let Err(e) = self.gpu.free(p) {
                        tracing::warn!("V41Seq::new cleanup: freeing {:#x} failed: {e}", p.0);
                    }
                }
            }
        }

        let mut guard = SeqAllocGuard {
            gpu,
            ptrs: Vec::with_capacity(N_LAYERS + 2),
        };
        let mut rings = Vec::with_capacity(N_LAYERS);
        let mut ring_lens = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let rlen = if l <= ENCODER_LAST {
                enc_ring
            } else {
                dec_ring
            };
            let bytes = rlen * HEAD_DIM * 2;
            let r = guard.alloc(bytes)?;
            gpu.memset(r, 0, bytes)?;
            rings.push(r);
            ring_lens.push(rlen);
        }
        let tail_h = guard.alloc(WINDOW * dims.hc * dims.hidden * 2)?;
        let tail_pre = guard.alloc(WINDOW * dims.hc * 4)?;
        guard.disarm();
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Ok(Self {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            rings,
            ring_lens,
            hash,
            len: 0,
            tail_h,
            tail_pre,
            tail_rows: 0,
            tail_ids: Vec::new(),
            dead_carry: Vec::new(),
            engram_hash_cache: std::collections::HashMap::new(),
            engram_row_cache: std::collections::HashMap::new(),
            engram_prefetch_rx: None,
        })
    }

    pub fn free(self, gpu: &dyn GpuBackend) -> Result<()> {
        for r in self.rings {
            gpu.free(r)?;
        }
        gpu.free(self.tail_h)?;
        gpu.free(self.tail_pre)
    }
}

/// Everything resident for the forward, independent of any one sequence.
pub struct V41Forward {
    pub dims: V41Dims,
    pub vocab: usize,
    pub blocks: Vec<V41BlockWeights>,
    pub attn: Vec<V41AttnWeights>,
    pub embed: DevicePtr,
    pub embed_fp8: Option<super::ops::Fp8HeadWeight>,
    /// Cached BF16 copy of row `IMAGE_SENTINEL_ID` saved before `embed` is quantized to FP8 and
    /// released, keeping vision padding splice functional under `ATLAS_DSV41_FP8_EMBED=1`.
    pub embed_sentinel: Option<DevicePtr>,
    pub norm: DevicePtr,
    pub head: DevicePtr,
    pub head_fp8: Option<super::ops::Fp8HeadWeight>,
    pub freqs_c: RopeTable,
    pub freqs_w: RopeTable,
    pub scratch: PassScratch,
    pub attn_scratch: AttnScratch,
    pub engram: Vec<(usize, EngramGather)>,
    /// V4.1 image input (the tower + prompt-embedding splice); None = text-only.
    pub vision: Option<super::image_splice::V41ImageSplice>,
    pub ids_dev: DevicePtr,
    pub max_chunk: usize,
    /// Chunk for prompts under [`LONG_PROMPT`] tokens: [`SHORT_CHUNK`] unless the routed MoE
    /// [`V41RoutedMoe::wants_whole_prompt`].
    pub short_chunk: usize,
    pub max_seq: usize,
    /// Every device allocation this forward made (scratch, RoPE tables, ids, the engram
    /// q*k weight products), freed on drop once [`Self::own_allocations`] hands it a backend.
    /// Until then (the driver) it only records them.
    pub allocs: super::device_allocs::DeviceAllocs,
    /// DSpark seed (`main_hiddens`): bf16 `[rows, 3 * hidden]`, filled with the
    /// hc-mean of the INPUT stream of L37, L38, L39 on every pass that runs them (replay,
    /// decode, verify). `None` unless the drafter is loaded (`enable_dspark_seed`).
    pub dspark_seed: Option<DevicePtr>,
    /// The DSpark drafter's weights (store-resident), when loaded. Consumed by
    /// [`super::dspark::Dspark`]'s draft/verify path.
    pub dspark: Option<super::mtp::DsparkWeights>,
    /// Whole-step CUDA graphs for Decode/Verify passes (`enable_graphs`); None = eager.
    pub graph: Option<GraphState>,
}

/// CUDA-graph state: the device start scalar, the engram rows gathered BEFORE the graph (the
/// NVMe gather is host work and cannot be captured), and one instantiated graph per
/// (pass kind, rows, sequence) -- the rings baked into a graph belong to one sequence, so the
/// first pass of a new sequence destroys every graph of the previous one.
pub struct GraphState {
    pub dstart: DevicePtr,
    /// (engram layer, rows buffer `[MAX_T, 24, 256]` f32).
    pub pre_rows: Vec<(usize, DevicePtr)>,
    graphs: std::sync::Mutex<
        std::collections::HashMap<(u8, usize, u64), spark_runtime::gpu::GraphHandle>,
    >,
    /// Graphs captured so far (a replay never adds one).
    pub captures: std::sync::atomic::AtomicUsize,
    /// The `V41Seq::id` the cached graphs were captured on.
    seq_id: std::sync::Mutex<Option<u64>>,
    /// Destroys every instantiated graph on drop (TUI model swap), when the forward owns its
    /// allocations (served model); the driver leaves this None.
    owner: Option<super::device_allocs::SharedGpu>,
}

impl Drop for GraphState {
    fn drop(&mut self) {
        let Some(gpu) = &self.owner else { return };
        let _ = gpu.bind_to_thread();
        for (_, h) in self
            .graphs
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default()
        {
            if let Err(e) = gpu.destroy_graph(h) {
                tracing::warn!("GraphState drop: destroying a decode graph failed: {e}");
            }
        }
    }
}

/// Rows a graphed pass may carry (Decode = 1, Verify = 1 + drafts).
pub const GRAPH_MAX_T: usize = 8;

pub fn rope_specs() -> (RopeSpec, RopeSpec) {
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
    (c, w)
}

impl V41Forward {
    /// `n_layers < 40` is for the driver's partial runs; serving always passes 40.
    pub fn load(
        store: &WeightStore,
        ops: &Ops,
        dims: V41Dims,
        vocab: usize,
        n_layers: usize,
        max_chunk: usize,
        max_seq: usize,
        model_dir: &std::path::Path,
        engram_threads: usize,
    ) -> Result<Self> {
        struct LoadAllocGuard<'a> {
            gpu: &'a dyn GpuBackend,
            ptrs: Vec<DevicePtr>,
        }
        impl LoadAllocGuard<'_> {
            fn track(&mut self, p: DevicePtr) {
                self.ptrs.push(p);
            }
            fn track_slice(&mut self, ps: &[DevicePtr]) {
                self.ptrs.extend_from_slice(ps);
            }
            fn disarm(mut self) {
                self.ptrs.clear();
            }
        }
        impl Drop for LoadAllocGuard<'_> {
            fn drop(&mut self) {
                for p in self.ptrs.drain(..).rev() {
                    if let Err(e) = self.gpu.free(p) {
                        tracing::warn!("V41Forward::load cleanup: freeing {:#x} failed: {e}", p.0);
                    }
                }
            }
        }

        let mut guard = LoadAllocGuard {
            gpu: ops.gpu,
            ptrs: Vec::new(),
        };
        let mut blocks = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let b = V41BlockWeights::load(store, l, &dims, ops)?;
            if let Some(e) = &b.engram {
                guard.track(e.weight);
            }
            blocks.push(b);
        }
        let mut attn = (0..n_layers)
            .map(|l| V41AttnWeights::load(store, l, dims.hidden))
            .collect::<Result<Vec<_>>>()?;
        let spine_mode = super::ops::nvfp4_spine_mode();
        if spine_mode != super::ops::Nvfp4SpineMode::Off {
            let quant_shared = matches!(
                spine_mode,
                super::ops::Nvfp4SpineMode::SharedOnly | super::ops::Nvfp4SpineMode::All
            );
            let quant_attn_bulk = matches!(
                spine_mode,
                super::ops::Nvfp4SpineMode::AttnOnly | super::ops::Nvfp4SpineMode::All
            );
            let quant_attn_sensitive = spine_mode == super::ops::Nvfp4SpineMode::All;
            let t0 = std::time::Instant::now();
            let mut total_bytes = 0usize;
            let mut track = |p: DevicePtr| guard.track(p);
            for (b, a) in blocks.iter_mut().zip(attn.iter_mut()) {
                if quant_shared {
                    for w in [&mut b.shared.w1, &mut b.shared.w2, &mut b.shared.w3] {
                        ops.quantize_fp8_linear_to_nvfp4(w, &mut track)?;
                        total_bytes += w.n * (w.k / 2) + w.n * (w.k / 16) + w.n * 4;
                    }
                }
                if quant_attn_bulk {
                    for w in [&mut a.wq_b, &mut a.wo_a, &mut a.wo_b] {
                        ops.quantize_fp8_linear_to_nvfp4(w, &mut track)?;
                        total_bytes += w.n * (w.k / 2) + w.n * (w.k / 16) + w.n * 4;
                    }
                }
                if quant_attn_sensitive {
                    for w in [&mut a.wq_a, &mut a.wkv] {
                        ops.quantize_fp8_linear_to_nvfp4(w, &mut track)?;
                        total_bytes += w.n * (w.k / 2) + w.n * (w.k / 16) + w.n * 4;
                    }
                    if let Some(engram) = &mut b.engram {
                        ops.quantize_fp8_linear_to_nvfp4(&mut engram.wkv, &mut track)?;
                        let w = &engram.wkv;
                        total_bytes += w.n * (w.k / 2) + w.n * (w.k / 16) + w.n * 4;
                    }
                }
            }
            ops.gpu.synchronize(ops.stream)?;
            let reclaim_fp8 = std::env::var("ATLAS_DSV41_NVFP4_RECLAIM_FP8").as_deref() != Ok("0");
            let mut freed_bytes = 0usize;
            if reclaim_fp8 {
                use spark_runtime::weights::WeightDtype;
                let mut release_linear =
                    |l: usize, suffix: &str, w: &mut super::ops::Fp8Linear| -> Result<()> {
                        let wname = format!("layers.{l}.{suffix}.weight");
                        let sname = format!("layers.{l}.{suffix}.scale");
                        freed_bytes += store.release_consumed_alias(
                            &wname,
                            w.weight,
                            WeightDtype::FP8E4M3,
                            ops.gpu,
                        )?;
                        freed_bytes += store.release_consumed_alias(
                            &sname,
                            w.scale,
                            WeightDtype::FP8E8M0,
                            ops.gpu,
                        )?;
                        w.weight = DevicePtr(0);
                        w.scale = DevicePtr(0);
                        Ok(())
                    };
                for (l, (b, a)) in blocks.iter_mut().zip(attn.iter_mut()).enumerate() {
                    if quant_shared {
                        for (suffix, w) in [
                            ("ffn.shared_experts.w1", &mut b.shared.w1),
                            ("ffn.shared_experts.w2", &mut b.shared.w2),
                            ("ffn.shared_experts.w3", &mut b.shared.w3),
                        ] {
                            release_linear(l, suffix, w)?;
                        }
                    }
                    if quant_attn_bulk {
                        for (suffix, w) in [
                            ("attn.wq_b", &mut a.wq_b),
                            ("attn.wo_a", &mut a.wo_a),
                            ("attn.wo_b", &mut a.wo_b),
                        ] {
                            release_linear(l, suffix, w)?;
                        }
                    }
                    if quant_attn_sensitive {
                        for (suffix, w) in [("attn.wq_a", &mut a.wq_a), ("attn.wkv", &mut a.wkv)] {
                            release_linear(l, suffix, w)?;
                        }
                        if let Some(engram) = &mut b.engram {
                            release_linear(l, "engram.wkv", &mut engram.wkv)?;
                        }
                    }
                }
            }
            let scope_desc = match spine_mode {
                super::ops::Nvfp4SpineMode::All => "shared + attn + engram",
                super::ops::Nvfp4SpineMode::SharedOnly => "shared_only (attn stays FP8)",
                super::ops::Nvfp4SpineMode::AttnOnly => {
                    "attn_only (wq_b/wo_a/wo_b NVFP4; shared/wq_a/wkv/engram stay FP8)"
                }
                super::ops::Nvfp4SpineMode::Off => unreachable!(),
            };
            tracing::info!(
                "dsv41: quantized {} layers of dense spine ({scope_desc}) to block-16 NVFP4 \
                 ({:.2} GiB, reclaimed {:.2} GiB FP8) in {:.2}s",
                n_layers,
                total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                freed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }
        // `EngramProj::forward` and `Dspark::seed` row-slice oversized linears (`engram.wkv`
        // [25600, 6144] and `mtp.0.main_proj` [5120, 15360]) via `linear_fp8_tiled_capped`, so
        // `wscratch` only needs to fit the largest per-layer attn/shared linear (80 MiB for
        // `wq_b`/`wo_b`, down from 300 MiB for un-sliced `engram.wkv`).
        let largest = blocks
            .iter()
            .flat_map(|b| [b.shared.w1, b.shared.w2, b.shared.w3].into_iter())
            .map(|w| w.n * w.k)
            .chain(attn.iter().map(|a| a.largest_weight()))
            .max()
            .unwrap_or(0);
        let (c, w) = rope_specs();
        // FP8 dense GEMMs at M > 16 are issued at ONE M for every chunk (see ops::fp8_fixed_m);
        // every activation buffer below holds tiled_rows(max(max_chunk, 128)) rows.
        super::ops::set_fp8_fixed_m(super::ops::tiled_rows(max_chunk.max(WINDOW)));
        let engram = blocks
            .iter()
            .filter(|b| b.engram.is_some())
            .map(|b| {
                Ok((
                    b.layer,
                    EngramGather::open(model_dir, b.layer, engram_threads)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut embed = bf16_tensor(store, "embed.weight", &[vocab, dims.hidden])?;
        let mut embed_sentinel = None;
        let embed_fp8 = if super::ops::fp8_embed_enabled() {
            let t0 = std::time::Instant::now();
            let sentinel_idx = super::image_splice::IMAGE_SENTINEL_ID as usize;
            if sentinel_idx < vocab {
                let row_bytes = dims.hidden * 2;
                let sentinel_buf = ops.gpu.alloc(row_bytes)?;
                guard.track(sentinel_buf);
                ops.gpu.copy_d2d_async(
                    embed.offset(sentinel_idx * row_bytes),
                    sentinel_buf,
                    row_bytes,
                    ops.stream,
                )?;
                embed_sentinel = Some(sentinel_buf);
            }
            let mut track = |p: DevicePtr| guard.track(p);
            let fe = ops.quantize_head_to_fp8(embed, vocab, dims.hidden, &mut track)?;
            ops.gpu.synchronize(ops.stream)?;
            let freed = store.release_consumed_alias(
                "embed.weight",
                embed,
                spark_runtime::weights::WeightDtype::BF16,
                ops.gpu,
            )?;
            embed = DevicePtr(0);
            tracing::info!(
                "dsv41: quantized embed [{vocab}, {}] to per-row FP8_E4M3 ({:.0} MiB, \
                 reclaimed {:.0} MiB BF16, vision sentinel cached={}) in {:.2}s",
                dims.hidden,
                (vocab * dims.hidden) as f64 / (1024.0 * 1024.0),
                freed as f64 / (1024.0 * 1024.0),
                embed_sentinel.is_some(),
                t0.elapsed().as_secs_f64()
            );
            Some(fe)
        } else {
            None
        };
        let norm = bf16_tensor(store, "norm.weight", &[dims.hidden])?;
        let mut head = bf16_tensor(store, "head.weight", &[vocab, dims.hidden])?;
        let head_fp8 = if super::ops::fp8_head_enabled() {
            let t0 = std::time::Instant::now();
            let mut track = |p: DevicePtr| guard.track(p);
            let fh = ops.quantize_head_to_fp8(head, vocab, dims.hidden, &mut track)?;
            ops.gpu.synchronize(ops.stream)?;
            let freed = store.release_consumed_alias(
                "head.weight",
                head,
                spark_runtime::weights::WeightDtype::BF16,
                ops.gpu,
            )?;
            head = DevicePtr(0);
            tracing::info!(
                "dsv41: quantized LM head [{vocab}, {}] to per-row FP8_E4M3 ({:.0} MiB, \
                 reclaimed {:.0} MiB BF16) in {:.2}s",
                dims.hidden,
                (vocab * dims.hidden) as f64 / (1024.0 * 1024.0),
                freed as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
            Some(fh)
        } else {
            None
        };
        let freqs_c = c.upload(ops.gpu, max_seq + 8)?;
        guard.track(freqs_c.cos);
        guard.track(freqs_c.sin);
        let freqs_w = w.upload(ops.gpu, max_seq + 8)?;
        guard.track(freqs_w.cos);
        guard.track(freqs_w.sin);
        let scratch = PassScratch::new(ops.gpu, &dims, max_chunk.max(WINDOW), largest)?;
        guard.track_slice(scratch.allocations());
        let attn_scratch = AttnScratch::new(ops.gpu, max_chunk.max(WINDOW))?;
        guard.track_slice(attn_scratch.allocations());
        let ids_dev = ops
            .gpu
            .alloc(super::ops::tiled_rows(max_chunk.max(WINDOW)) * 4)?;
        guard.disarm();
        Ok(Self {
            dims,
            vocab,
            embed,
            embed_fp8,
            embed_sentinel,
            norm,
            head,
            head_fp8,
            freqs_c,
            freqs_w,
            scratch,
            attn_scratch,
            ids_dev,
            blocks,
            attn,
            engram,
            vision: None,
            max_chunk,
            short_chunk: SHORT_CHUNK,
            max_seq,
            allocs: super::device_allocs::DeviceAllocs::unowned(),
            dspark_seed: None,
            dspark: None,
            graph: None,
        })
    }

    /// Turn on whole-step CUDA graphs for Decode/Verify passes. `hook` is switched to its
    /// shape-static mode reading the same device start. Safe to call before or after
    /// [`Self::own_allocations`].
    pub fn enable_graphs(&mut self, gpu: &dyn GpuBackend, hook: &dyn PassHook) -> Result<()> {
        let dstart = gpu.alloc(256)?;
        self.allocs.adopt(dstart);
        let mut pre_rows = Vec::new();
        for (layer, _) in &self.engram {
            let p = gpu.alloc(GRAPH_MAX_T * N_HEAD_COLS * 256 * 4)?;
            self.allocs.adopt(p);
            pre_rows.push((*layer, p));
        }
        hook.enable_graph(dstart)?;
        self.graph = Some(GraphState {
            dstart,
            pre_rows,
            graphs: std::sync::Mutex::new(std::collections::HashMap::new()),
            captures: std::sync::atomic::AtomicUsize::new(0),
            seq_id: std::sync::Mutex::new(None),
            owner: self.allocs.owner(),
        });
        Ok(())
    }

    /// Destroy cached decode graphs captured against `seq_id` before freeing its buffers.
    pub fn invalidate_graphs_for(&self, gpu: &dyn GpuBackend, seq_id: u64) -> Result<()> {
        let Some(g) = &self.graph else {
            return Ok(());
        };
        let mut cur = g.seq_id.lock().expect("graph seq poisoned");
        if *cur != Some(seq_id) {
            return Ok(());
        }
        let old = std::mem::take(&mut *g.graphs.lock().expect("graph cache poisoned"));
        *cur = None;
        if !old.is_empty() {
            gpu.synchronize(gpu.default_stream())?;
            for (_, h) in old {
                gpu.destroy_graph(h)?;
            }
        }
        Ok(())
    }

    /// Allocate the DSpark seed buffer (safe to call before or after [`Self::own_allocations`]).
    ///
    /// Sized to `128` rows (`tiled_rows(WINDOW.max(BATCH_VERIFY_MAX_T))`), matching the maximum
    /// rows ever consumed by `Dspark::seed` (`WINDOW = 128` replay tail) and `batch_step`
    /// (`BATCH_VERIFY_MAX_T = 80`), rather than `max_chunk` (`-236 MiB` at `chunk=8192`).
    pub fn enable_dspark_seed(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        let rows = super::ops::tiled_rows(WINDOW.max(super::ops::BATCH_VERIFY_MAX_T));
        let cols = super::mtp::DSPARK_TARGET_LAYERS.len() * self.dims.hidden;
        let p = gpu.alloc(rows * cols * 2)?;
        self.allocs.adopt(p);
        self.dspark_seed = Some(p);
        Ok(())
    }

    /// Take ownership of every allocation made in [`Self::load`] (plus any buffers created by
    /// [`Self::enable_dspark_seed`] or [`Self::enable_graphs`] if called beforehand) so dropping
    /// the forward frees them (serving). The driver skips this and lets process exit clean up.
    pub fn own_allocations(&mut self, gpu: super::device_allocs::SharedGpu) {
        if self.allocs.is_owned() {
            if let Some(g) = &mut self.graph {
                g.owner = self.allocs.owner();
            }
            return;
        }
        let mut a = super::device_allocs::DeviceAllocs::owned(gpu.clone());
        for p in self
            .scratch
            .allocations()
            .iter()
            .chain(self.attn_scratch.allocations())
        {
            a.adopt(*p);
        }
        for t in [self.freqs_c, self.freqs_w] {
            a.adopt(t.cos);
            a.adopt(t.sin);
        }
        a.adopt(self.ids_dev);
        if let Some(fe) = self.embed_fp8 {
            a.adopt(fe.fp8);
            a.adopt(fe.rscale);
        }
        if let Some(sentinel) = self.embed_sentinel {
            a.adopt(sentinel);
        }
        if let Some(fh) = self.head_fp8 {
            a.adopt(fh.fp8);
            a.adopt(fh.rscale);
        }
        if let Some(p) = self.dspark_seed {
            a.adopt(p);
        }
        if let Some(g) = &mut self.graph {
            a.adopt(g.dstart);
            for (_, p) in &g.pre_rows {
                a.adopt(*p);
            }
            g.owner = Some(gpu);
        }
        for b in &self.blocks {
            if let Some(e) = &b.engram {
                a.adopt(e.weight);
                if let Some(nv) = e.wkv.nvfp4 {
                    a.adopt(nv.e2m1);
                    a.adopt(nv.bscale);
                    a.adopt(nv.rscale);
                }
            }
            for w in [&b.shared.w1, &b.shared.w2, &b.shared.w3] {
                if let Some(nv) = w.nvfp4 {
                    a.adopt(nv.e2m1);
                    a.adopt(nv.bscale);
                    a.adopt(nv.rscale);
                }
            }
        }
        for attn in &self.attn {
            for w in [&attn.wq_a, &attn.wq_b, &attn.wkv, &attn.wo_a, &attn.wo_b] {
                if let Some(nv) = w.nvfp4 {
                    a.adopt(nv.e2m1);
                    a.adopt(nv.bscale);
                    a.adopt(nv.rscale);
                }
            }
        }
        if let Some(ds) = &self.dspark {
            if let Some(nv) = ds.head.main_proj.nvfp4 {
                a.adopt(nv.e2m1);
                a.adopt(nv.bscale);
                a.adopt(nv.rscale);
            }
            for blk in &ds.blocks {
                for w in [
                    &blk.shared.w1,
                    &blk.shared.w2,
                    &blk.shared.w3,
                    &blk.attn.wq_a,
                    &blk.attn.wq_b,
                    &blk.attn.wkv,
                    &blk.attn.wo_a,
                    &blk.attn.wo_b,
                ] {
                    if let Some(nv) = w.nvfp4 {
                        a.adopt(nv.e2m1);
                        a.adopt(nv.bscale);
                        a.adopt(nv.rscale);
                    }
                }
            }
        }
        self.allocs = a;
    }

    /// Quantizes DSpark drafter dense FP8 linears (`mtp.{0,1,2}` attention, shared experts, and
    /// `mtp.0.main_proj`, ~539 MiB FP8 -> ~303 MiB NVFP4) whenever NVFP4 spine is active
    /// (`All`, `AttnOnly`, or `SharedOnly`), reclaiming the source FP8 tensors from `store`.
    /// Skips allocation entirely when backbone dense spine stays in FP8 (`Nvfp4SpineMode::Off`).
    /// Safe to call before or after [`Self::own_allocations`]: newly allocated NVFP4 buffers
    /// are adopted into `self.allocs` if ownership has already been transferred, or collected
    /// from `self.dspark` when [`Self::own_allocations`] runs later. Call before
    /// [`super::dspark::Dspark::new_with_apex`].
    ///
    /// # Errors
    /// Returns an error if GPU quantization or store reclamation fails.
    pub fn quantize_dspark_spine_to_nvfp4(&mut self, store: &WeightStore, ops: &Ops) -> Result<()> {
        if super::ops::nvfp4_spine_mode() == super::ops::Nvfp4SpineMode::Off {
            return Ok(());
        }
        let Some(ds) = &mut self.dspark else {
            return Ok(());
        };
        struct AllocGuard<'a> {
            gpu: &'a dyn GpuBackend,
            ptrs: Vec<DevicePtr>,
        }
        impl Drop for AllocGuard<'_> {
            fn drop(&mut self) {
                for p in self.ptrs.drain(..).rev() {
                    if let Err(e) = self.gpu.free(p) {
                        tracing::warn!(
                            "quantize_dspark_spine_to_nvfp4 cleanup: freeing {:#x} failed: {e}",
                            p.0
                        );
                    }
                }
            }
        }
        let mut guard = AllocGuard {
            gpu: ops.gpu,
            ptrs: Vec::new(),
        };
        let t0 = std::time::Instant::now();
        let mut total_bytes = 0usize;
        let mut track = |p: DevicePtr| guard.ptrs.push(p);
        ops.quantize_fp8_linear_to_nvfp4(&mut ds.head.main_proj, &mut track)?;
        {
            let w = &ds.head.main_proj;
            total_bytes += w.n * (w.k / 2) + w.n * (w.k / 16) + w.n * 4;
        }
        for blk in &mut ds.blocks {
            for w in [
                &mut blk.shared.w1,
                &mut blk.shared.w2,
                &mut blk.shared.w3,
                &mut blk.attn.wq_a,
                &mut blk.attn.wq_b,
                &mut blk.attn.wkv,
                &mut blk.attn.wo_a,
                &mut blk.attn.wo_b,
            ] {
                ops.quantize_fp8_linear_to_nvfp4(w, &mut track)?;
                total_bytes += w.n * (w.k / 2) + w.n * (w.k / 16) + w.n * 4;
            }
        }
        ops.gpu.synchronize(ops.stream)?;

        let reclaim_fp8 = std::env::var("ATLAS_DSV41_NVFP4_RECLAIM_FP8").as_deref() != Ok("0");
        let mut freed_bytes = 0usize;
        if reclaim_fp8 {
            use spark_runtime::weights::WeightDtype;
            let mut release_linear = |prefix: &str, w: &mut super::ops::Fp8Linear| -> Result<()> {
                let wname = format!("{prefix}.weight");
                let sname = format!("{prefix}.scale");
                freed_bytes += store.release_consumed_alias(
                    &wname,
                    w.weight,
                    WeightDtype::FP8E4M3,
                    ops.gpu,
                )?;
                freed_bytes +=
                    store.release_consumed_alias(&sname, w.scale, WeightDtype::FP8E8M0, ops.gpu)?;
                w.weight = DevicePtr(0);
                w.scale = DevicePtr(0);
                Ok(())
            };
            release_linear("mtp.0.main_proj", &mut ds.head.main_proj)?;
            for blk in &mut ds.blocks {
                let k = blk.k;
                for (suffix, w) in [
                    ("ffn.shared_experts.w1", &mut blk.shared.w1),
                    ("ffn.shared_experts.w2", &mut blk.shared.w2),
                    ("ffn.shared_experts.w3", &mut blk.shared.w3),
                    ("attn.wq_a", &mut blk.attn.wq_a),
                    ("attn.wq_b", &mut blk.attn.wq_b),
                    ("attn.wkv", &mut blk.attn.wkv),
                    ("attn.wo_a", &mut blk.attn.wo_a),
                    ("attn.wo_b", &mut blk.attn.wo_b),
                ] {
                    release_linear(&format!("mtp.{k}.{suffix}"), w)?;
                }
            }
        }
        // Only disarm `guard` AFTER all fallible `release_consumed_alias` calls succeed (`K7`).
        // If `self.allocs` already owns allocations (called after `own_allocations`), adopt the
        // new NVFP4 pointers immediately so they are freed on drop.
        if self.allocs.is_owned() {
            for p in guard.ptrs.drain(..) {
                self.allocs.adopt(p);
            }
        } else {
            guard.ptrs.clear();
        }
        tracing::info!(
            "dsv41: quantized {} DSpark MTP dense blocks + main_proj to block-16 NVFP4 \
             ({:.0} MiB, reclaimed {:.0} MiB FP8) in {:.2}s",
            ds.blocks.len(),
            total_bytes as f64 / (1024.0 * 1024.0),
            freed_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    fn rope(&self, layer: usize) -> &RopeTable {
        if compress_ratio(layer) != 0 {
            &self.freqs_c
        } else {
            &self.freqs_w
        }
    }

    /// Layers `layers` over `t` rows at absolute `start`, in place on `scratch.h/pre_mix`.
    #[allow(clippy::too_many_arguments)]
    fn run_layers(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        layers: std::ops::Range<usize>,
        t: usize,
        start: usize,
        win_lo: usize,
        hashes: Option<&[i64]>,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
    ) -> Result<()> {
        self.run_layers_pre(
            ops, seq, layers, t, start, win_lo, hashes, None, core, moe, tap,
        )
    }

    /// [`Self::run_layers`] with the engram rows optionally PRE-GATHERED per layer (graph mode:
    /// the NVMe gather ran before the capture/replay).
    #[allow(clippy::too_many_arguments)]
    fn run_layers_pre(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        layers: std::ops::Range<usize>,
        t: usize,
        start: usize,
        win_lo: usize,
        hashes: Option<&[i64]>,
        pre: Option<&[(usize, DevicePtr)]>,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
    ) -> Result<()> {
        let s = &self.scratch;
        let positions = if super::ops::graph_start().is_none() && !layers.is_empty() {
            attn_block::upload_single_positions(
                ops,
                &self.attn_scratch,
                start,
                t,
                self.freqs_c.positions.min(self.freqs_w.positions),
            )?;
            attn_block::SinglePositions::Preloaded
        } else {
            attn_block::SinglePositions::Upload
        };
        for l in layers {
            let w = &self.blocks[l];
            if let (Some(e), Some(pre)) = (&w.engram, pre) {
                let rows = pre
                    .iter()
                    .find(|(pl, _)| *pl == l)
                    .context("no pre-gathered engram rows")?
                    .1;
                e.forward(ops, s.h, rows, s.engram_dead, t, s, &self.dims)?;
            } else if let Some(e) = &w.engram {
                let all = hashes.context("engram layer reached without hashes")?;
                let li = if l == 1 { 0 } else { 1 };
                let rows: Vec<i64> = (0..t)
                    .flat_map(|tok| {
                        all[(tok * 2 + li) * 24..(tok * 2 + li + 1) * 24]
                            .iter()
                            .copied()
                    })
                    .collect();
                let g = &self
                    .engram
                    .iter()
                    .find(|(el, _)| *el == l)
                    .context("no engram gather")?
                    .1;
                // A prefetch thread may already have this chunk's rows staged in host memory
                // (see `V41Forward::prefill`/`engram_prefetch_rx`); if so, skip the synchronous
                // NVMe gather and just upload. Falls back to the live gather otherwise (decode,
                // or prefill without prefetch) -- correctness never depends on prefetch having
                // run. Blocking on the CHANNEL here, not on a cache check alone, is what gives
                // per-LAYER overlap: this wait only happens when THIS layer's rows are actually
                // needed, so it overlaps with every layer before it in the same chunk (the
                // embed step and layers 0..L-1), not only with earlier chunks -- the thing that
                // makes prefetch pay off even on a single-chunk prompt.
                if !seq.engram_row_cache.contains_key(&(start, l))
                    && let Some(rx) = &seq.engram_prefetch_rx
                {
                    loop {
                        let (key, host) = rx.recv().context(
                            "engram prefetch thread ended before sending this layer's rows",
                        )?;
                        let found = key == (start, l);
                        seq.engram_row_cache.insert(key, host?);
                        if found {
                            break;
                        }
                    }
                }
                match seq.engram_row_cache.remove(&(start, l)) {
                    Some(host) => {
                        prof(ops, "engram.upload_prefetched", || {
                            EngramGather::upload_rows(&host, s.engram_rows, ops.gpu, ops.stream, l)
                        })?;
                    }
                    None => {
                        prof(ops, "engram.gather", || {
                            g.gather_rows_gpu(&rows, t, s.engram_rows, ops.gpu, ops.stream)
                        })?;
                    }
                }
                let debug = engram_debug();
                if debug {
                    tap.bf16(
                        ops,
                        "engram_in",
                        l,
                        s.h,
                        &[t, self.dims.hc, self.dims.hidden],
                    )?;
                    tap.f32(
                        ops,
                        "engram_rows_premask",
                        l,
                        s.engram_rows,
                        &[t, N_HEAD_COLS, 256],
                    )?;
                }
                // `pass` uploaded this chunk's dead-head mask into `s.engram_dead`.
                prof(ops, "engram.proj", || {
                    e.forward(ops, s.h, s.engram_rows, s.engram_dead, t, s, &self.dims)
                })?;
                if debug {
                    // The mask+cast the wkv linear actually reads, AFTER dsv41_engram_rows_bf16
                    // runs -- if this doesn't differ from engram_rows_premask on a chunk the
                    // executing mask log says has masked cells, the mask isn't reaching the GEMM.
                    tap.bf16(
                        ops,
                        "engram_rows_masked",
                        l,
                        s.engram_rows_bf16,
                        &[t, N_HEAD_COLS, 256],
                    )?;
                }
                tap.bf16(
                    ops,
                    "engram_out",
                    l,
                    s.h,
                    &[t, self.dims.hc, self.dims.hidden],
                )?;
            }
            if let (Some(seed), Some(col)) = (
                self.dspark_seed,
                super::mtp::DSPARK_TARGET_LAYERS
                    .iter()
                    .position(|&x| x == l),
            ) {
                let seed_cap = super::ops::tiled_rows(WINDOW.max(super::ops::BATCH_VERIFY_MAX_T));
                ensure!(
                    t <= seed_cap,
                    "dspark_seed: layer {l} pass of {t} rows exceeds seed capacity {seed_cap} \
                     (PrefillMode::Full cannot be combined with DSpark)"
                );
                let d = self.dims.hidden;
                ops.hc_mean_bf16(
                    s.h,
                    seed,
                    t,
                    d,
                    super::mtp::DSPARK_TARGET_LAYERS.len() * d,
                    col * d,
                )?;
            }
            let adapter = AttnAdapter {
                fwd: self,
                ring: seq.rings[l],
                ring_len: seq.ring_lens[l],
                win_lo,
                positions,
                core,
                tap,
            };
            block(
                ops,
                w,
                &self.dims,
                s,
                t,
                start,
                &adapter,
                moe,
                tap,
                BlockControl::None,
            )?;
        }
        Ok(())
    }

    /// Embed `ids` into the stream, hash them for the engram, run `layers`.
    #[allow(clippy::too_many_arguments)]
    fn pass(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        ids: &[u32],
        start: usize,
        layers: std::ops::Range<usize>,
        kind: PassKind,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
    ) -> Result<()> {
        let t = ids.len();
        ensure!(
            seq.len == start,
            "sequence holds {} positions, pass starts at {start}",
            seq.len
        );
        ensure!(
            start + t <= self.max_seq,
            "position {} exceeds max_seq {}",
            start + t,
            self.max_seq
        );
        // `prefetch_engram` may have already computed this chunk's hashes (and advanced
        // `seq.hash`'s append-only state) up front; reuse them instead of calling forward()
        // again, which would either panic (position mismatch) or double-count.
        let hashes = match seq.engram_hash_cache.remove(&start) {
            Some(h) => h,
            None => seq.hash.forward(ids, start, None)?,
        };
        // Prefill carries the trailing MAX_LOOKBACK raw IDs across chunks, matching
        // full-prompt hashing sliced per chunk (see `deepseek_v41_engram::dead_heads`).
        // Decode and verify do not carry across chunks: they compute dead heads from
        // their own block IDs only (carrying into decode would misfire on the first
        // generated token after an image-ending prompt). Replay never reaches an engram
        // layer.
        let mut dead_bools = match kind {
            PassKind::Decode | PassKind::Verify => engram_dead_heads(ids),
            _ => engram_dead_heads_with_carry(&seq.dead_carry, ids),
        };
        if !matches!(kind, PassKind::Decode | PassKind::Verify) {
            // Attribution tool only, real path is a no-op (`DeadArm::Ported`) -- see
            // `apply_dead_arm`'s doc. Applied AFTER the carry, so `--dead-arm shifted`'s shift
            // is relative to what the executing path actually computed, not a re-derivation.
            dead_bools = apply_dead_arm(dead_arm()?, dead_bools, t);
        }
        let dead: Vec<u8> = dead_bools.into_iter().map(u8::from).collect();
        if !matches!(kind, PassKind::Decode | PassKind::Verify) {
            update_dead_carry(&mut seq.dead_carry, ids);
        }
        if engram_debug() {
            // Straight off the host buffer this chunk is about to upload -- proves the mask
            // reaches the point of upload, not merely that it was computed somewhere upstream.
            let masked_cells = dead.iter().filter(|&&d| d != 0).count();
            let masked_positions = dead
                .chunks(N_HEAD_COLS)
                .filter(|row| row.iter().any(|&d| d != 0))
                .count();
            eprintln!(
                "ENGRAM_DEBUG pass start={start} t={t}: masked_cells={masked_cells}/{} masked_positions={masked_positions}/{t}",
                dead.len()
            );
        }
        ops.gpu
            .copy_h2d_async(&dead, self.scratch.engram_dead, ops.stream)?;
        ops.gpu
            .copy_h2d_async(bytemuck_u32(ids), self.ids_dev, ops.stream)?;
        ops.embed_maybe_fp8(
            self.embed,
            self.embed_fp8,
            self.ids_dev,
            self.scratch.x,
            t,
            self.dims.hidden,
        )?;
        // Image spans (prefill only; decode ids are never image ids). A no-op, with no
        // GPU work, unless this request encoded images.
        if !matches!(kind, PassKind::Decode | PassKind::Verify)
            && let Some(v) = &self.vision
        {
            v.splice_with_sentinel(
                ops.gpu,
                ops.stream,
                self.embed,
                self.embed_sentinel,
                ids,
                start,
                self.scratch.x,
            )?;
        }
        ops.hc_expand(
            self.scratch.x,
            self.scratch.h,
            self.scratch.pre_mix,
            t,
            self.dims.hidden,
        )?;
        // Decode-size kernels key on the PASS KIND (never on t): see ops::set_decode_pass.
        super::ops::set_decode_pass(matches!(kind, PassKind::Decode | PassKind::Verify));
        super::ops::set_replay_pass(matches!(kind, PassKind::Replay));
        hook.select_slot(seq.id)?;
        hook.begin_pass(kind, start, t)?;
        moe.begin_pass(ids)?;
        self.run_layers(ops, seq, layers, t, start, 0, Some(&hashes), core, moe, tap)?;
        seq.len = start + t;
        Ok(())
    }

    /// Keep the last `min(128, …)` encoder output rows across chunks (`_rep_keep`).
    fn keep_tail(&self, ops: &Ops, seq: &mut V41Seq, ids: &[u32]) -> Result<()> {
        let t = ids.len();
        seq.tail_ids.extend_from_slice(ids);
        let drop = seq.tail_ids.len().saturating_sub(WINDOW);
        seq.tail_ids.drain(..drop);
        let (hc, d) = (self.dims.hc, self.dims.hidden);
        let (hrow, prow) = (hc * d * 2, hc * 4);
        let take = t.min(WINDOW);
        let keep_old = (WINDOW - take).min(seq.tail_rows);
        if keep_old > 0 && keep_old < seq.tail_rows {
            // shift the newest `keep_old` old rows to the front (non-overlapping when
            // keep_old <= tail_rows - keep_old; otherwise go through the x scratch)
            let from = seq.tail_rows - keep_old;
            let tmp_h = self.scratch.engram_kv;
            ops.gpu.copy_d2d_async(
                seq.tail_h.offset(from * hrow),
                tmp_h,
                keep_old * hrow,
                ops.stream,
            )?;
            ops.gpu
                .copy_d2d_async(tmp_h, seq.tail_h, keep_old * hrow, ops.stream)?;
            let tmp_p = self.scratch.engram_rows;
            ops.gpu.copy_d2d_async(
                seq.tail_pre.offset(from * prow),
                tmp_p,
                keep_old * prow,
                ops.stream,
            )?;
            ops.gpu
                .copy_d2d_async(tmp_p, seq.tail_pre, keep_old * prow, ops.stream)?;
        }
        let src = t - take;
        ops.gpu.copy_d2d_async(
            self.scratch.h.offset(src * hrow),
            seq.tail_h.offset(keep_old * hrow),
            take * hrow,
            ops.stream,
        )?;
        ops.gpu.copy_d2d_async(
            self.scratch.pre_mix.offset(src * prow),
            seq.tail_pre.offset(keep_old * prow),
            take * prow,
            ops.stream,
        )?;
        seq.tail_rows = keep_old + take;
        Ok(())
    }

    /// One prompt chunk at `seq.len`. Replay mode runs only the encoder (layers 0..=20) and
    /// keeps the stream's tail; Full mode runs every layer. Call [`Self::finish_prefill`]
    /// after the LAST chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        chunk: &[u32],
        mode: PrefillMode,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
    ) -> Result<()> {
        ensure!(
            !chunk.is_empty() && chunk.len() <= self.max_chunk,
            "chunk of {} (max {})",
            chunk.len(),
            self.max_chunk
        );
        let start = seq.len;
        if start == 0 {
            seq.tail_rows = 0;
            seq.tail_ids.clear();
            // Defensive reset: V41Seq is rebuilt per request today, so this is
            // currently empty, but clearing guards against stale `dead_carry` leaking
            // across requests if a sequence slot is ever reused.
            seq.dead_carry.clear();
        }
        let n = self.blocks.len();
        match mode {
            PrefillMode::Replay => {
                let enc = 0..(ENCODER_LAST + 1).min(n);
                self.pass(
                    ops,
                    seq,
                    chunk,
                    start,
                    enc,
                    PassKind::EncoderChunk,
                    hook,
                    core,
                    moe,
                    tap,
                )?;
                self.keep_tail(ops, seq, chunk)
            }
            PrefillMode::Full => {
                self.pass(
                    ops,
                    seq,
                    chunk,
                    start,
                    0..n,
                    PassKind::FullChunk,
                    hook,
                    core,
                    moe,
                    tap,
                )?;
                seq.tail_rows = chunk.len(); // rows of the last chunk live in scratch.h
                Ok(())
            }
        }
    }

    /// After the last prompt chunk: the decoder replay (Replay mode), then bf16 logits
    /// `[vocab]` of the prompt's last row.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_prefill(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        mode: PrefillMode,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
    ) -> Result<()> {
        let n = self.blocks.len();
        let t = seq.tail_rows;
        ensure!(t > 0, "finish_prefill before any prompt chunk");
        if mode == PrefillMode::Replay && n > ENCODER_LAST + 1 {
            // decoder_replay: layers 21..39 over the tail, window truncated to it.
            let start = seq.len - t;
            let (hrow, prow) = (self.dims.hc * self.dims.hidden * 2, self.dims.hc * 4);
            ops.gpu
                .copy_d2d_async(seq.tail_h, self.scratch.h, t * hrow, ops.stream)?;
            ops.gpu
                .copy_d2d_async(seq.tail_pre, self.scratch.pre_mix, t * prow, ops.stream)?;
            super::ops::set_decode_pass(false);
            super::ops::set_replay_pass(true);
            hook.select_slot(seq.id)?;
            hook.begin_pass(PassKind::Replay, start, t)?;
            ensure!(
                seq.tail_ids.len() == t,
                "replay tail holds {} ids for {t} rows",
                seq.tail_ids.len()
            );
            moe.begin_pass(&seq.tail_ids)?;
            let r = self.run_layers(
                ops,
                seq,
                (ENCODER_LAST + 1)..n,
                t,
                start,
                start,
                None,
                core,
                moe,
                tap,
            );
            super::ops::set_replay_pass(false);
            r?;
        }
        prof(ops, "head", || {
            super::fwd::final_logits_last_row_head(
                ops,
                &self.dims,
                &self.scratch,
                t,
                self.norm,
                self.head,
                self.head_fp8,
                self.vocab,
                logits,
            )
        })
    }

    /// Encoder chunks over `ids` (split into `prefill_chunk_len(ids.len())` pieces) with
    /// background engram NVMe gather overlap when `ATLAS_DSV41_ENGRAM_PREFETCH != 0`.
    /// Used by both [`Self::prefill`] (final prompt segment) and non-final scheduler prefill
    /// chunks so multi-chunk 128K prompts overlap `engram.gather` on EVERY chunk, not only the last.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunks_with_prefetch(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        ids: &[u32],
        mode: PrefillMode,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
    ) -> Result<()> {
        ensure!(!ids.is_empty(), "empty prompt");
        let chunk_len = self.prefill_chunk_len(ids.len());
        let prefetch = !self.engram.is_empty()
            && std::env::var("ATLAS_DSV41_ENGRAM_PREFETCH").as_deref() != Ok("0");
        if !prefetch {
            for chunk in ids.chunks(chunk_len) {
                self.prefill_chunk(ops, seq, chunk, mode, hook, core, moe, tap)?;
            }
            return Ok(());
        }

        // Real overlap requires the chunk loop (this thread's GPU work) to run INSIDE the same
        // scope as the background gather thread, not after it -- joining before this thread
        // reaches the loop (the original version of this code did exactly that bug: it moved
        // the ~73 ms/chunk NVMe cost earlier without ever overlapping it, still fully serial;
        // caught before it was ever GPU-measured). `receiver.recv()` below blocks only on THIS
        // chunk's own (start, layer) result, so a chunk whose gather finished early costs
        // nothing extra, and a chunk that hasn't finished yet blocks no more than the
        // synchronous path already would have.
        let (hashes_by_start, jobs) = self.plan_engram_prefetch(seq, ids)?;
        for (start, hashes) in hashes_by_start {
            seq.engram_hash_cache.insert(start, hashes);
        }
        // Staging memory bound: each row is ENGRAM_HEAD_DIM=256 f32 = 1024 B,
        // 24 rows/token/layer (24 KiB/token/layer, 48 KiB/token across both engram layers).
        // Bounded by max_seq (e.g., 8192 * 48 KiB ~= 384 MiB worst case). Logged rather
        // than capped so prefetched gathers stay off the chunk critical path.
        let staging_bytes: usize = jobs.iter().map(|(_, _, ids)| ids.len() * 256 * 4).sum();
        tracing::debug!(
            "engram prefetch: {} jobs, {:.1} MiB staged",
            jobs.len(),
            staging_bytes as f64 / (1024.0 * 1024.0)
        );
        let (tx, rx) = std::sync::mpsc::sync_channel::<((usize, usize), Result<Vec<f32>>)>(2);
        std::thread::scope(|scope| -> Result<()> {
            scope.spawn(move || {
                for (start, l, row_ids) in jobs {
                    let g = &self
                        .engram
                        .iter()
                        .find(|(el, _)| *el == l)
                        .expect("layer just read from self.engram")
                        .1;
                    let t = row_ids.len() / 24;
                    // A closed receiver (main thread returned early on an earlier error, or
                    // dropped the receiver at the end of prefill) just stops the sends -- not an
                    // error on this side.
                    if tx
                        .send(((start, l), g.gather_rows_host(&row_ids, t)))
                        .is_err()
                    {
                        return;
                    }
                }
            });
            // NOT waited on here: `run_layers`'s engram branch blocks on `seq.engram_prefetch_rx`
            // itself, exactly when it reaches a given (start, layer), so the wait overlaps with
            // every layer before it in the SAME chunk -- not just with earlier chunks. A single-
            // chunk prompt has no chunk-level overlap to exploit; this is what makes prefetch
            // pay off there at all.
            struct PrefetchRxGuard<'a>(&'a mut V41Seq);
            impl PrefetchRxGuard<'_> {
                fn seq_mut(&mut self) -> &mut V41Seq {
                    self.0
                }
            }
            impl Drop for PrefetchRxGuard<'_> {
                fn drop(&mut self) {
                    // Always close the receiver before leaving `scope` so the background
                    // gather thread exits promptly on early error/unwind and no stale
                    // receiver remains attached to `seq`.
                    self.0.engram_prefetch_rx = None;
                }
            }
            seq.engram_prefetch_rx = Some(rx);
            let mut seq_guard = PrefetchRxGuard(seq);
            for chunk in ids.chunks(chunk_len) {
                self.prefill_chunk(ops, seq_guard.seq_mut(), chunk, mode, hook, core, moe, tap)?;
            }
            drop(seq_guard);
            Ok(())
        })
    }

    /// The whole prompt: chunks of `max_chunk`, then [`Self::finish_prefill`].
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        ids: &[u32],
        mode: PrefillMode,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
    ) -> Result<()> {
        self.prefill_chunks_with_prefetch(ops, seq, ids, mode, hook, core, moe, tap)?;
        self.finish_prefill(ops, seq, mode, hook, core, moe, tap, logits)
    }

    /// DSpark verify: `ids` (the accepted token + the drafts, <= 8) at positions `seq.len..`, as ONE
    /// Verify pass through every layer; bf16 logits of EVERY row, `[t, vocab]` (row i predicts
    /// position seq.len + i + 1). `logits` must hold `tiled_rows(t)` rows. Follow with
    /// [`Self::rollback`] to the accepted length.
    #[allow(clippy::too_many_arguments)]
    pub fn verify(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        ids: &[u32],
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
    ) -> Result<()> {
        ensure!(
            !ids.is_empty() && ids.len() <= super::ops::GEMV_MAX_M,
            "verify block of {} ids",
            ids.len()
        );
        if self.graph.is_some() {
            return self.step_graphed(ops, seq, ids, PassKind::Verify, hook, core, moe, logits);
        }
        let start = seq.len;
        self.pass(
            ops,
            seq,
            ids,
            start,
            0..self.blocks.len(),
            PassKind::Verify,
            hook,
            core,
            moe,
            tap,
        )?;
        prof(ops, "head", || {
            super::fwd::final_logits_rows_head(
                ops,
                &self.dims,
                &self.scratch,
                ids.len(),
                self.norm,
                self.head,
                self.head_fp8,
                self.vocab,
                logits,
            )
        })
    }

    /// Discard every position >= `n` (after a Verify pass): the attention core's carried state
    /// (`hook`), the engram n-gram history, and the sequence length. The window rings and the
    /// compressed caches are append-only (subsequent writes overwrite any rejected suffix).
    pub fn rollback(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        n: usize,
        hook: &dyn PassHook,
    ) -> Result<()> {
        ensure!(
            n <= seq.len,
            "rollback to {n} positions but the sequence holds {}",
            seq.len
        );
        if n == seq.len {
            return Ok(());
        }
        hook.select_slot(seq.id)?;
        hook.rollback(ops, n)?;
        seq.hash.rollback(n)?;
        seq.len = n;
        Ok(())
    }

    /// The chunk a whole-prompt prefill of `n` tokens uses (measured on an 8192-token prompt:
    /// chunk 3968 gave 1791 vs chunk 2048 at 1712 tok/s with byte-identical logits; on a
    /// 2048-4096 prompt 3968 lost to 2048): `max_chunk` for prompts of at least [`LONG_PROMPT`]
    /// tokens, else at most [`SHORT_CHUNK`]. Output does not depend on it (chunk invariance).
    pub fn prefill_chunk_len(&self, n: usize) -> usize {
        if n >= LONG_PROMPT {
            self.max_chunk
        } else {
            self.max_chunk.min(self.short_chunk)
        }
    }

    /// Compute every chunk's engram hashes up front (cheap, CPU-only, must be sequential --
    /// the hash cache is append-only) and the row-gather job list, WITHOUT touching NVMe.
    /// Split out of `prefill` so the hash-forward calls (which need `&mut seq`) happen before
    /// `prefill`'s `std::thread::scope` borrows `seq` for the chunk loop.
    fn plan_engram_prefetch(
        &self,
        seq: &mut V41Seq,
        ids: &[u32],
    ) -> Result<(Vec<(usize, Vec<i64>)>, Vec<(usize, usize, Vec<i64>)>)> {
        let mut start = seq.len;
        let mut hashes_by_start = Vec::new();
        let mut jobs: Vec<(usize, usize, Vec<i64>)> = Vec::new();
        for chunk in ids.chunks(self.prefill_chunk_len(ids.len())) {
            let t = chunk.len();
            let hashes = seq.hash.forward(chunk, start, None)?;
            for &(l, _) in &self.engram {
                let li = if l == 1 { 0 } else { 1 };
                let rows: Vec<i64> = (0..t)
                    .flat_map(|tok| {
                        hashes[(tok * 2 + li) * 24..(tok * 2 + li + 1) * 24]
                            .iter()
                            .copied()
                    })
                    .collect();
                jobs.push((start, l, rows));
            }
            hashes_by_start.push((start, hashes));
            start += t;
        }
        Ok((hashes_by_start, jobs))
    }

    /// One decode step at position `seq.len`; bf16 logits `[vocab]`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        token: u32,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
    ) -> Result<()> {
        if self.graph.is_some() {
            return self.step_graphed(
                ops,
                seq,
                &[token],
                PassKind::Decode,
                hook,
                core,
                moe,
                logits,
            );
        }
        let start = seq.len;
        self.pass(
            ops,
            seq,
            &[token],
            start,
            0..self.blocks.len(),
            PassKind::Decode,
            hook,
            core,
            moe,
            tap,
        )?;
        prof(ops, "head", || {
            super::fwd::final_logits_last_row_head(
                ops,
                &self.dims,
                &self.scratch,
                1,
                self.norm,
                self.head,
                self.head_fp8,
                self.vocab,
                logits,
            )
        })
    }

    /// One batched multi-sequence decode step (`C = 1..=GEMV_MAX_M`), writing bf16 logits
    /// `[C, vocab]` to `logits`. For `C == 1`, delegates to [`Self::decode`] (preserving CUDA
    /// graphs). For `C >= 2`, runs eager decode-size kernels reading every weight matrix once
    /// across all sequences while routing attention & engram state independently per sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_batch(
        &self,
        ops: &Ops,
        seqs: &mut [&mut V41Seq],
        tokens: &[u32],
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
    ) -> Result<()> {
        let c = seqs.len();
        ensure!(
            c >= 1 && c == tokens.len() && c <= super::ops::GEMV_MAX_M,
            "decode_batch: bad batch size {c} (tokens={}, max={})",
            tokens.len(),
            super::ops::GEMV_MAX_M
        );
        if c == 1 {
            return self.decode(ops, seqs[0], tokens[0], hook, core, moe, tap, logits);
        }
        self.batch_step(ops, seqs, tokens, 1, hook, core, moe, tap, logits)
    }

    /// One batched multi-sequence DSpark verify pass (`C >= 1`, `block_len = k + 1` contiguous
    /// tokens per sequence, `C * block_len <= MM_TILE`), writing bf16 logits
    /// `[C * block_len, vocab]` to `logits`. Every weight matrix (dense spine, attention, routed
    /// MoE `V2-Verify`, and FP8 LM head TC) is read once across all `C * block_len` rows. Follow
    /// with per-sequence [`Self::rollback`] to each sequence's accepted length.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_batch(
        &self,
        ops: &Ops,
        seqs: &mut [&mut V41Seq],
        block_ids: &[u32],
        block_len: usize,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
    ) -> Result<()> {
        let c = seqs.len();
        ensure!(
            c >= 1
                && (1..=super::dspark::T_VERIFY).contains(&block_len)
                && block_ids.len() == c * block_len
                && c * block_len <= super::ops::BATCH_VERIFY_MAX_T,
            "verify_batch: bad shape c={c} block_len={block_len} ids={} max_total={}",
            block_ids.len(),
            super::ops::BATCH_VERIFY_MAX_T
        );
        if c == 1 {
            return self.verify(ops, seqs[0], block_ids, hook, core, moe, tap, logits);
        }
        self.batch_step(
            ops, seqs, block_ids, block_len, hook, core, moe, tap, logits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_step(
        &self,
        ops: &Ops,
        seqs: &mut [&mut V41Seq],
        block_ids: &[u32],
        block_len: usize,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
    ) -> Result<()> {
        let c = seqs.len();
        let total_t = c
            .checked_mul(block_len)
            .context("batch_step: c * block_len overflow")?;
        ensure!(
            block_ids.len() == total_t,
            "batch_step: block_ids len {} != c*block_len ({total_t})",
            block_ids.len()
        );
        ensure!(
            total_t <= self.attn_scratch.max_t,
            "batch_step: total_t {total_t} exceeds max_chunk {}",
            self.attn_scratch.max_t
        );
        let (seq_ids, starts, hashes, dead) =
            prepare_batch_step_hashes(seqs, block_ids, block_len, self.max_seq)?;

        let s = &self.scratch;
        let prefetch_engram = !self.engram.is_empty()
            && std::env::var("ATLAS_DSV41_ENGRAM_PREFETCH").as_deref() != Ok("0");
        let engram_jobs: Vec<(usize, Vec<i64>)> = if prefetch_engram {
            self.engram
                .iter()
                .map(|&(l, _)| {
                    let li = if l == 1 { 0 } else { 1 };
                    let rows: Vec<i64> = (0..total_t)
                        .flat_map(|tok| {
                            hashes[(tok * 2 + li) * 24..(tok * 2 + li + 1) * 24]
                                .iter()
                                .copied()
                        })
                        .collect();
                    (l, rows)
                })
                .collect()
        } else {
            Vec::new()
        };

        std::thread::scope(|scope| -> Result<()> {
            let rx = if !engram_jobs.is_empty() {
                let (tx, rx) =
                    std::sync::mpsc::sync_channel::<(usize, Result<Vec<f32>>)>(engram_jobs.len());
                scope.spawn(move || {
                    for (l, row_ids) in engram_jobs {
                        let Some((_, g)) = self.engram.iter().find(|(el, _)| *el == l) else {
                            let _ = tx
                                .send((l, Err(anyhow::anyhow!("no engram gather for layer {l}"))));
                            return;
                        };
                        if tx.send((l, g.gather_rows_host(&row_ids, total_t))).is_err() {
                            return;
                        }
                    }
                });
                Some(rx)
            } else {
                None
            };

            let mut prefetched_rows: std::collections::HashMap<usize, Vec<f32>> =
                std::collections::HashMap::with_capacity(self.engram.len());

            let run_res = (|| -> Result<()> {
                ops.gpu.copy_h2d_async(&dead, s.engram_dead, ops.stream)?;
                ops.gpu
                    .copy_h2d_async(bytemuck_u32(block_ids), self.ids_dev, ops.stream)?;
                attn_block::upload_batch_positions(
                    ops,
                    &self.attn_scratch,
                    &starts,
                    block_len,
                    self.freqs_c.positions.min(self.freqs_w.positions),
                )?;
                ops.embed_maybe_fp8(
                    self.embed,
                    self.embed_fp8,
                    self.ids_dev,
                    s.x,
                    total_t,
                    self.dims.hidden,
                )?;
                ops.hc_expand(s.x, s.h, s.pre_mix, total_t, self.dims.hidden)?;

                super::ops::set_graph_start(None);
                super::ops::set_decode_pass(true);
                super::ops::set_replay_pass(false);
                if block_len == 1 {
                    hook.begin_batch_decode(&seq_ids, &starts)?;
                } else {
                    hook.begin_batch_verify(&seq_ids, &starts, block_len)?;
                }
                moe.begin_pass(block_ids)?;

                let mut layer_rings = Vec::with_capacity(c);
                for l in 0..self.blocks.len() {
                    let w = &self.blocks[l];
                    if let Some(e) = &w.engram {
                        if let Some(rx) = &rx {
                            while !prefetched_rows.contains_key(&l) {
                                let (recv_l, host_res) = rx.recv().context(
                                    "batch_step engram prefetch ended before layer rows arrived",
                                )?;
                                prefetched_rows.insert(recv_l, host_res?);
                            }
                            let host = prefetched_rows
                                .remove(&l)
                                .with_context(|| format!("missing prefetched engram layer {l}"))?;
                            prof(ops, "engram.upload_prefetched", || {
                                EngramGather::upload_rows(
                                    &host,
                                    s.engram_rows,
                                    ops.gpu,
                                    ops.stream,
                                    l,
                                )
                            })?;
                        } else {
                            let li = if l == 1 { 0 } else { 1 };
                            let rows: Vec<i64> = (0..total_t)
                                .flat_map(|tok| {
                                    hashes[(tok * 2 + li) * 24..(tok * 2 + li + 1) * 24]
                                        .iter()
                                        .copied()
                                })
                                .collect();
                            let g = &self
                                .engram
                                .iter()
                                .find(|(el, _)| *el == l)
                                .context("no engram gather")?
                                .1;
                            prof(ops, "engram.gather", || {
                                g.gather_rows_gpu(
                                    &rows,
                                    total_t,
                                    s.engram_rows,
                                    ops.gpu,
                                    ops.stream,
                                )
                            })?;
                        }
                        prof(ops, "engram.proj", || {
                            e.forward(
                                ops,
                                s.h,
                                s.engram_rows,
                                s.engram_dead,
                                total_t,
                                s,
                                &self.dims,
                            )
                        })?;
                    }
                    if let (Some(seed), Some(col)) = (
                        self.dspark_seed,
                        super::mtp::DSPARK_TARGET_LAYERS
                            .iter()
                            .position(|&x| x == l),
                    ) {
                        let seed_cap =
                            super::ops::tiled_rows(WINDOW.max(super::ops::BATCH_VERIFY_MAX_T));
                        ensure!(
                            total_t <= seed_cap,
                            "dspark_seed: batch layer {l} total_t {total_t} exceeds seed capacity {seed_cap}"
                        );
                        let d = self.dims.hidden;
                        ops.hc_mean_bf16(
                            s.h,
                            seed,
                            total_t,
                            d,
                            super::mtp::DSPARK_TARGET_LAYERS.len() * d,
                            col * d,
                        )?;
                    }
                    layer_rings.clear();
                    let ring_len = seqs[0].ring_lens[l];
                    for seq in seqs.iter() {
                        ensure!(
                            seq.ring_lens[l] == ring_len,
                            "batch_step: layer {l} ring_len mismatch ({} != {ring_len})",
                            seq.ring_lens[l]
                        );
                        layer_rings.push(seq.rings[l]);
                    }
                    let adapter = BatchAttnAdapter {
                        fwd: self,
                        rings: &layer_rings,
                        ring_len,
                        seq_ids: &seq_ids,
                        starts: &starts,
                        block_len,
                        core,
                        tap,
                    };
                    block(
                        ops,
                        w,
                        &self.dims,
                        s,
                        total_t,
                        0,
                        &adapter,
                        moe,
                        tap,
                        BlockControl::None,
                    )?;
                }
                Ok(())
            })();
            // Drop receiver before leaving scope so a background gather stops promptly on error.
            drop(rx);
            run_res
        })?;

        for seq in seqs.iter_mut() {
            seq.len += block_len;
        }
        prof(ops, "head", || {
            super::fwd::final_logits_rows_head(
                ops,
                &self.dims,
                s,
                total_t,
                self.norm,
                self.head,
                self.head_fp8,
                self.vocab,
                logits,
            )
        })
    }

    /// One Decode (t = 1) or Verify (t <= 8) pass as a CUDA GRAPH. Host work that cannot be
    /// captured runs first: the engram hashing and both layers' NVMe row gathers, the dead-head
    /// mask and ids uploads, the MoE's id upload, and the device start. The first step of each
    /// (kind, t, sequence) captures the graph (the core runs and keeps its host bookkeeping);
    /// every later one replays it (the core accounts via `replay_step`). Logits land in `logits`
    /// exactly as the eager paths leave them (last row for Decode, all rows for Verify).
    #[allow(clippy::too_many_arguments)]
    pub fn step_graphed(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        ids: &[u32],
        kind: PassKind,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        logits: DevicePtr,
    ) -> Result<()> {
        let g = self
            .graph
            .as_ref()
            .context("step_graphed without enable_graphs")?;
        ensure!(
            matches!(kind, PassKind::Decode | PassKind::Verify),
            "only Decode/Verify passes are graphed, not {kind:?}"
        );
        let t = ids.len();
        ensure!((1..=GRAPH_MAX_T).contains(&t), "graphed pass of {t} rows");
        let start = seq.len;
        ensure!(
            start + t <= self.max_seq,
            "position {} exceeds max_seq {}",
            start + t,
            self.max_seq
        );
        let (gpu, stream) = (ops.gpu, ops.stream);
        // ---- host work, outside the graph
        let hashes = seq.hash.forward(ids, start, None)?;
        let dead: Vec<u8> = engram_dead_heads(ids).into_iter().map(u8::from).collect();
        gpu.copy_h2d_async(&dead, self.scratch.engram_dead, stream)?;
        gpu.copy_h2d_async(bytemuck_u32(ids), self.ids_dev, stream)?;
        // NEGATIVE CONTROL ONLY: ATLAS_DSV41_CONTROL_FREEZE_GRAPH_START=1 never advances the
        // device start after the first pass, as a graph that baked in its position would.
        let freeze = std::env::var("ATLAS_DSV41_CONTROL_FREEZE_GRAPH_START").as_deref() == Ok("1");
        if !freeze || g.graphs.lock().expect("graph cache poisoned").is_empty() {
            gpu.memset_u32_async(g.dstart, start as u32, 1, stream)?;
        }
        super::ops::set_decode_pass(true);
        moe.begin_pass(ids)?;
        // Segments. SEGMENTED (default): one graph per span between engram
        // layers, each engram layer's NVMe gather issued right before ITS segment, so the host
        // reads while the GPU runs the previous segment (eager's overlap). Otherwise one graph
        // for the whole pass with both gathers in front of it.
        let n = self.blocks.len();
        // Default ON (measured full model: -3.21 ms/step vs eager; one whole-pass graph only -0.8,
        // its NVMe gathers serialised). `ATLAS_DSV41_GRAPH_SEGMENTED=0` = one graph (A/B only).
        let segmented = std::env::var("ATLAS_DSV41_GRAPH_SEGMENTED").as_deref() != Ok("0");
        let mut bounds: Vec<usize> = vec![0];
        if segmented {
            bounds.extend(
                g.pre_rows
                    .iter()
                    .map(|(l, _)| *l)
                    .filter(|&l| l > 0 && l < n),
            );
            bounds.sort_unstable();
            bounds.dedup();
        }
        bounds.push(n);
        let gather = |layer: usize, buf: DevicePtr| -> Result<()> {
            let li = if layer == 1 { 0 } else { 1 };
            let rows: Vec<i64> = (0..t)
                .flat_map(|tok| {
                    hashes[(tok * 2 + li) * 24..(tok * 2 + li + 1) * 24]
                        .iter()
                        .copied()
                })
                .collect();
            let gth = &self
                .engram
                .iter()
                .find(|(el, _)| *el == layer)
                .context("no engram gather")?
                .1;
            gth.gather_rows_gpu(&rows, t, buf, gpu, stream)
        };
        if !segmented {
            for (layer, buf) in &g.pre_rows {
                gather(*layer, *buf)?;
            }
        }
        // A new sequence: its rings/tails are different buffers (or the SAME addresses reused by
        // the allocator for different roles), so no graph of the previous one may be replayed.
        // NEGATIVE CONTROL ONLY: ATLAS_DSV41_CONTROL_GRAPH_KEEP_STALE=1 keeps and replays them.
        let keep_stale =
            std::env::var("ATLAS_DSV41_CONTROL_GRAPH_KEEP_STALE").as_deref() == Ok("1");
        {
            let mut cur = g.seq_id.lock().expect("graph seq poisoned");
            if *cur != Some(seq.id) {
                if !keep_stale {
                    let old = std::mem::take(&mut *g.graphs.lock().expect("graph cache poisoned"));
                    if !old.is_empty() {
                        gpu.synchronize(stream)?;
                        for (_, h) in old {
                            gpu.destroy_graph(h)?;
                        }
                    }
                }
                *cur = Some(seq.id);
            }
        }
        let base_key = (kind as u8, t, if keep_stale { 0 } else { seq.id });
        let replay = g
            .graphs
            .lock()
            .expect("graph cache poisoned")
            .contains_key(&(
                base_key.0,
                base_key.1,
                base_key.2 ^ ((bounds.len() as u64) << 56),
            ));
        super::ops::set_graph_start(Some(g.dstart));
        let r = (|| -> Result<()> {
            hook.select_slot(seq.id)?;
            if replay {
                hook.replay_step(kind, start, t)?;
            } else {
                hook.begin_pass(kind, start, t)?;
            }
            let mut captured: Vec<((u8, usize, u64), spark_runtime::gpu::GraphHandle)> = Vec::new();
            let loop_res = (|| -> Result<()> {
                for (si, w) in bounds.windows(2).enumerate() {
                    let (lo, hi) = (w[0], w[1]);
                    if segmented && let Some((_, buf)) = g.pre_rows.iter().find(|(l, _)| *l == lo) {
                        gather(lo, *buf)?;
                    }
                    // Keys: segment 0 of a (kind, t, sequence) carries the segment COUNT in the top
                    // byte, so a segmented and an unsegmented capture never alias.
                    let key = (
                        base_key.0,
                        base_key.1,
                        base_key.2 ^ (((bounds.len() as u64) << 56) | ((si as u64) << 48)),
                    );
                    let h = if replay {
                        g.graphs
                            .lock()
                            .expect("graph cache poisoned")
                            .get(&key)
                            .copied()
                            .context("graph segment missing")?
                    } else {
                        gpu.begin_capture(stream)?;
                        let body = self.graph_segment(
                            ops,
                            seq,
                            t,
                            start,
                            kind,
                            lo..hi,
                            &g.pre_rows,
                            core,
                            moe,
                            logits,
                        );
                        let graph = gpu.end_capture(stream);
                        // `end_capture` always runs before `body`'s error (if any)
                        // propagates, so the stream is never left reported as
                        // capturing. But a failed `body` with a successfully
                        // instantiated, nonzero graph handle means `graph` here
                        // is a partial, inconsistent sequence of layers (only the
                        // ones that ran before the failure) — it must be
                        // destroyed, not cached or launched, same as
                        // `trait_impl::capture_guard::CaptureGuard`'s Drop path.
                        if body.is_err()
                            && let Ok(partial) = &graph
                            && partial.0 != 0
                            && let Err(e) = gpu.destroy_graph(*partial)
                        {
                            tracing::error!(
                                "DSV4.1 graph_segment: failed to destroy the partial graph from \
                                 an aborted capture (kind={kind:?}, segment {lo}..{hi}): {e:#}"
                            );
                        }
                        body?;
                        let h = graph?;
                        captured.push((key, h));
                        h
                    };
                    gpu.launch_graph(h, stream)?;
                }
                Ok(())
            })();
            if let Err(err) = loop_res {
                if !captured.is_empty() {
                    let _ = gpu.synchronize(stream);
                    for (_, h) in captured {
                        if let Err(e) = gpu.destroy_graph(h) {
                            tracing::error!(
                                "DSV4.1 step_graphed: failed to destroy captured segment graph \
                                 after partial capture failure: {e:#}"
                            );
                        }
                    }
                }
                return Err(err);
            }
            if !captured.is_empty() {
                let count = captured.len();
                let mut cache = g.graphs.lock().expect("graph cache poisoned");
                for (key, h) in captured {
                    cache.insert(key, h);
                }
                g.captures
                    .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        })();
        super::ops::set_graph_start(None);
        r?;
        seq.len = start + t;
        Ok(())
    }

    /// Layers `layers` of a graphed Decode/Verify pass, in eager order: the embed before layer 0
    /// and the head after the last layer.
    #[allow(clippy::too_many_arguments)]
    fn graph_segment(
        &self,
        ops: &Ops,
        seq: &mut V41Seq,
        t: usize,
        start: usize,
        kind: PassKind,
        layers: std::ops::Range<usize>,
        pre: &[(usize, DevicePtr)],
        core: &dyn AttnCore,
        moe: &dyn V41RoutedMoe,
        logits: DevicePtr,
    ) -> Result<()> {
        let s = &self.scratch;
        let last = layers.end == self.blocks.len();
        if layers.start == 0 {
            ops.embed_maybe_fp8(
                self.embed,
                self.embed_fp8,
                self.ids_dev,
                s.x,
                t,
                self.dims.hidden,
            )?;
            ops.hc_expand(s.x, s.h, s.pre_mix, t, self.dims.hidden)?;
        }
        self.run_layers_pre(
            ops,
            seq,
            layers,
            t,
            start,
            0,
            None,
            Some(pre),
            core,
            moe,
            &Tap::off(),
        )?;
        if !last {
            return Ok(());
        }
        match kind {
            PassKind::Decode => super::fwd::final_logits_last_row_head(
                ops,
                &self.dims,
                s,
                t,
                self.norm,
                self.head,
                self.head_fp8,
                self.vocab,
                logits,
            ),
            _ => super::fwd::final_logits_rows_head(
                ops,
                &self.dims,
                s,
                t,
                self.norm,
                self.head,
                self.head_fp8,
                self.vocab,
                logits,
            ),
        }
    }
}

/// `V41AttentionBlock` for one layer's call: the projections here, the core from the lane.
struct AttnAdapter<'a> {
    fwd: &'a V41Forward,
    ring: DevicePtr,
    ring_len: usize,
    win_lo: usize,
    positions: attn_block::SinglePositions,
    core: &'a dyn AttnCore,
    tap: &'a Tap,
}

impl V41AttentionBlock for AttnAdapter<'_> {
    fn forward(
        &self,
        ops: &Ops,
        layer: usize,
        x: DevicePtr,
        out: DevicePtr,
        t: usize,
        start: usize,
    ) -> Result<()> {
        attn_block::attention_with_positions_and_ring_len(
            ops,
            &self.fwd.attn[layer],
            &self.fwd.attn_scratch,
            self.fwd.scratch.wscratch,
            self.fwd.rope(layer),
            self.ring,
            self.ring_len,
            self.positions,
            x,
            out,
            t,
            start,
            self.win_lo,
            self.fwd.dims.norm_eps,
            self.core,
            self.tap,
        )
    }
}

/// `V41AttentionBlock` for batched multi-sequence decode (`block_len = 1`) and verify
/// (`block_len = k + 1`).
struct BatchAttnAdapter<'a> {
    fwd: &'a V41Forward,
    rings: &'a [DevicePtr],
    ring_len: usize,
    seq_ids: &'a [u64],
    starts: &'a [usize],
    block_len: usize,
    core: &'a dyn AttnCore,
    tap: &'a Tap,
}

impl V41AttentionBlock for BatchAttnAdapter<'_> {
    fn forward(
        &self,
        ops: &Ops,
        layer: usize,
        x: DevicePtr,
        out: DevicePtr,
        t: usize,
        _start: usize,
    ) -> Result<()> {
        ensure!(
            t == self.rings.len() * self.block_len,
            "BatchAttnAdapter: t={t} != rings.len()*block_len={}",
            self.rings.len() * self.block_len
        );
        attn_block::attention_batch_with_positions_and_ring_len(
            ops,
            &self.fwd.attn[layer],
            &self.fwd.attn_scratch,
            self.fwd.scratch.wscratch,
            self.fwd.rope(layer),
            self.rings,
            self.ring_len,
            self.seq_ids,
            self.starts,
            self.block_len,
            attn_block::BatchPositions::Preloaded,
            x,
            out,
            self.fwd.dims.norm_eps,
            self.core,
            self.tap,
        )
    }
}

/// Validates every sequence's bounds before mutating any `seq.hash`, and rolls back already-hashed
/// sequences if a later `seq.hash.forward` call returns `Err` (`K6`).
fn prepare_batch_step_hashes(
    seqs: &mut [&mut V41Seq],
    block_ids: &[u32],
    block_len: usize,
    max_seq: usize,
) -> Result<(Vec<u64>, Vec<usize>, Vec<i64>, Vec<u8>)> {
    let c = seqs.len();
    let total_t = c
        .checked_mul(block_len)
        .context("batch_step: c * block_len overflow")?;
    ensure!(
        block_ids.len() == total_t,
        "batch_step: block_ids len {} != c*block_len ({total_t})",
        block_ids.len()
    );
    let mut seq_ids = Vec::with_capacity(c);
    let mut starts = Vec::with_capacity(c);
    for seq in seqs.iter() {
        let start = seq.len;
        let end = start
            .checked_add(block_len)
            .context("batch_step: start + block_len overflow")?;
        ensure!(
            end <= max_seq,
            "batch_step: seq {} position {end} exceeds max_seq {max_seq}",
            seq.id
        );
        seq_ids.push(seq.id);
        starts.push(start);
    }

    let mut hashes = Vec::with_capacity(total_t * 2 * 24);
    let mut dead = Vec::with_capacity(total_t * N_HEAD_COLS);
    for (b, seq) in seqs.iter_mut().enumerate() {
        let start = starts[b];
        let ids_b = &block_ids[b * block_len..(b + 1) * block_len];
        match seq.hash.forward(ids_b, start, None) {
            Ok(h) => {
                hashes.extend_from_slice(&h);
                // Compute dead heads strictly per sequence so sequence b-1 never leaks into sequence b.
                dead.extend(engram_dead_heads(ids_b).into_iter().map(u8::from));
            }
            Err(err) => {
                for (prev, prev_start) in seqs.iter_mut().take(b).zip(starts.iter().take(b)) {
                    let _ = prev.hash.rollback(*prev_start);
                }
                return Err(err);
            }
        }
    }
    Ok((seq_ids, starts, hashes, dead))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::deepseek_v41_engram::hash::EngramLayout;
    use spark_runtime::gpu::mock::MockGpuBackend;

    fn test_hash_state() -> EngramHashState {
        let layout = EngramLayout::new(&[1, 14], 4, 8, 16, 1000).expect("test layout");
        let multipliers = vec![vec![3, 5, 7, 9], vec![11, 13, 15, 17]];
        let token_map = vec![0i32, 1, 2, 3, 4, 5, 6, 7];
        EngramHashState::new(layout, token_map, multipliers, 0, 8).expect("test hash state")
    }

    fn test_dims() -> V41Dims {
        V41Dims {
            hidden: 5120,
            hc: 4,
            moe_inter: 2304,
            norm_eps: 1e-6,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
            swiglu_limit: 10.0,
        }
    }

    fn test_seq(gpu: &dyn GpuBackend, id: u64, len: usize) -> V41Seq {
        let mut seq = V41Seq::new_for_prefill(gpu, &test_dims(), test_hash_state(), 64, true)
            .expect("test V41Seq");
        seq.id = id;
        if len > 0 {
            let init_ids = vec![1u32; len];
            let _ = seq.hash.forward(&init_ids, 0, None).expect("seed hash");
            seq.len = len;
        }
        seq
    }

    #[test]
    fn batch_step_hash_prep_is_atomic_on_second_seq_max_seq_or_oob_token_failure() {
        let gpu = MockGpuBackend::new();
        let mut s0 = test_seq(&gpu, 1, 2);
        let mut s1 = test_seq(&gpu, 2, 7);

        // Case 1: s1 exceeds max_seq=8 with block_len=2 -> s0.hash must stay at len=2.
        let err = prepare_batch_step_hashes(&mut [&mut s0, &mut s1], &[1, 2, 3, 4], 2, 8);
        assert!(err.is_err(), "s1 exceeding max_seq must fail");
        assert!(
            s0.hash.forward(&[1], 2, None).is_ok(),
            "s0.hash must remain unmutated at position 2 after s1 validation error"
        );
        s0.hash.rollback(2).expect("restore s0");

        // Case 2: s1 has an out-of-vocab token ID (999 >= token_map.len()=8) causing hash.forward
        // to fail AFTER s0.hash.forward succeeded -> s0.hash must be rolled back to position 2!
        let mut s2 = test_seq(&gpu, 3, 2);
        let err_tok = prepare_batch_step_hashes(&mut [&mut s0, &mut s2], &[1, 2, 999, 1], 2, 16);
        assert!(err_tok.is_err(), "out-of-vocab token on s2 must fail");
        assert!(
            s0.hash.forward(&[1], 2, None).is_ok(),
            "s0.hash must roll back to position 2 when s2.hash.forward fails"
        );
    }
}
