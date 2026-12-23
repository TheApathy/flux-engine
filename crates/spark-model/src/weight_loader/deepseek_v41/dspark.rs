// SPDX-License-Identifier: AGPL-3.0-only

//! DSpark speculative decoding for DeepSeek-V4.1 (greedy): seed, draft, verify, accept, rollback.
//!
//! Ported from the external Python reference implementation (`dspark_seed`, `dspark_draft`,
//! and the lean greedy `_decode_loop`):
//!
//! ```text
//! step(tok at pos):  draft  ids [tok, NOISE x4] through mtp.{0,1,2} (window = the drafter ring's
//!                           main positions pos-128..pos-1, plus all 5 draft kvs), head,
//!                           5 sequential Markov-bias argmaxes -> drafts d1..d5
//!                    verify [tok, d1..d5] as ONE PassKind::Verify pass (decode-size kernels,
//!                           per-row bit-identical to plain decode) -> 6 logit rows
//!                    accept a = leading argmax matches, bonus = argmax row a  (one readback)
//!                    rollback to pos + a + 1; seed the drafter ring from the verify pass's
//!                           L37-39 hiddens of rows 0..=a
//! ```
//!
//! Correctness does not depend on the drafter: every emitted token is the target model's argmax
//! at its position (verification), so spec greedy output must equal non-spec greedy output token
//! for token -- that is the end-to-end gate. The drafter's numerics only move acceptance.

use anyhow::{Context, Result, ensure};

use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::attn_block::AttnCore;
use super::attn_block::{self, HEAD_DIM, N_HEADS, Q_LORA, WINDOW};
use super::device_allocs::{DeviceAllocs, SharedGpu};
use super::forward::{PassHook, V41Forward, V41Seq};
use super::fwd::{
    BlockControl, SharedExpert, Tap, V41AttentionBlock, V41BlockWeights, V41RoutedMoe, block,
};
use super::mtp::{DSPARK_BLOCK, DSPARK_NOISE_TOKEN, DSPARK_TARGET_LAYERS};
use super::mtp_moe_decode::{MTP_LAYER0, MTP_MAX_T, MtpMoeDecode};
use super::ops::{
    BATCH_VERIFY_MAX_T, Ops, bytemuck_i32, bytemuck_u32, decode_pass, set_decode_pass, tiled_rows,
};
use crate::layers::deepseek_v41_attn::core::ATTN_MODULE;

pub const DSPARK_MODULE: &str = "dspark_decode";
/// Draft rows (= drafts per step) and verify rows.
pub const B: usize = DSPARK_BLOCK;
pub const T_VERIFY: usize = B + 1;
/// Maximum concurrent sequences supported in a single batched DSpark step (`C * B <= MTP_MAX_T = 80`
/// and `C * (k + 1) <= BATCH_VERIFY_MAX_T = 80`).
pub const MAX_BATCH_DSPARK: usize = 16;
/// Largest seed pass (the prefill replay tail).
const MAX_SEED_ROWS: usize = WINDOW;
/// Drafter window ring capacity (`256 >= MAX_SEED_ROWS (128) + WINDOW (128)`):
/// saves `23.6 MiB` default + `23.6 MiB/seq` vs full `RING = 8320`.
const DSPARK_RING: usize = 256;

fn phases_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSV41_DSPARK_PHASES").as_deref() == Ok("1"))
}

fn top2_diag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSV41_DSPARK_TOP2_DIAG").as_deref() == Ok("1"))
}

struct Kernels {
    attn_mma: KernelHandle,
    attn_mma_batch: KernelHandle,
    markov: KernelHandle,
    markov_batch: KernelHandle,
    argmax_f32: KernelHandle,
    argmax_f32_batch: KernelHandle,
    sample_softmax: KernelHandle,
    argmax_rows: KernelHandle,
    accept: KernelHandle,
}

/// Result of one spec step.
#[derive(Clone, Debug)]
pub struct StepOut {
    /// Accepted drafts (0..=B).
    pub accepted: usize,
    /// Tokens emitted this step: the accepted drafts, then the bonus token.
    pub emitted: Vec<u32>,
}

/// Per-sequence DSpark drafter window rings (`3 × [RING, 512]` bf16 = 12 MiB).
/// Freed automatically via [`Self::_allocs`] when the sequence ends or the model drops.
struct DsparkSlot {
    rings: Vec<DevicePtr>,
    _allocs: DeviceAllocs,
}

struct PendingPhase {
    seq_id: Option<u64>,
    batch: usize,
    t0: std::time::Instant,
    t1: std::time::Instant,
    t2: std::time::Instant,
}

pub struct Dspark {
    shared: SharedGpu,
    k: Kernels,
    moe: MtpMoeDecode,
    /// The three drafter blocks in the main block's weight shape (layer ids 40..42).
    bw: Vec<V41BlockWeights>,
    /// Default drafter window rings (used by standalone single-sequence callers that do not
    /// register per-sequence slots): one per block, `[RING, 512]` bf16, slot = position % RING.
    rings: Vec<DevicePtr>,
    /// Per-sequence drafter window rings keyed by `V41Seq::id`, allocated on demand so `C > 1`
    /// decode keeps every sequence's drafter ring warm for instant `C = 1` DSpark resumption.
    slot_rings: std::collections::HashMap<u64, DsparkSlot>,
    /// Draft kvs `[MTP_MAX_T, 512]` bf16 (the attention's "compressed" keys, NC = B per sequence).
    kv: DevicePtr,
    /// `[MAX_BATCH_DSPARK * B, B]` i64: every draft row sees all B draft kvs (non-causal).
    cidx: DevicePtr,
    /// `[MAX_BATCH_DSPARK]` u64 per-sequence drafter window ring pointers for `mma32h_batch`.
    batch_rings: DevicePtr,
    /// `[MAX_BATCH_DSPARK]` u64 per-sequence `kv` base pointers (`kv + b * B * HEAD_DIM * 2`).
    batch_ckvs: DevicePtr,
    /// `[MTP_MAX_T, 128]` i32 window positions (`B` rows per sequence in single or batched draft).
    wpos: DevicePtr,
    /// Seed positions `[MAX_SEED_ROWS]` i32, and the seed stages.
    seed_pos: DevicePtr,
    main_x: DevicePtr,
    seed_kv: DevicePtr,
    /// Compacted `[MM_TILE, d]` bf16 hidden states for batched draft LM head (`C * k <= 16`).
    batch_x_head: DevicePtr,
    /// Compacted `[MM_TILE, 3 * d]` bf16 accepted seed rows for batched DSpark ring seeding.
    batch_seed_tmp: DevicePtr,
    /// bf16 `[MM_TILE, V]` draft logits; fp32 `[MAX_BATCH_DSPARK, V]` Markov-biased rows;
    /// u32 ids (single: `0..=B`, batch: `C * (k + 1)`); u32 verify argmaxes `[MM_TILE]`;
    /// u32 accept result.
    draft_logits: DevicePtr,
    lg: DevicePtr,
    ids: DevicePtr,
    am: DevicePtr,
    res: DevicePtr,
    vocab: usize,
    /// fp32 `[B, V]`: the distributions the sampled drafts were drawn from (`draft_probs`).
    q: DevicePtr,
    /// The NEXT draft's sampling (temperature, B uniforms in [0,1)), consumed by `draft`;
    /// None = greedy (argmax) drafts.
    sampling: std::sync::Mutex<Option<(f32, [f32; B])>>,
    /// Per-sequence wall ms `(draft, verify+accept, commit)` for `C = 1` steps when
    /// `DSV41_DSPARK_PHASES=1`.
    pub phase_ms_by_seq: std::sync::Mutex<std::collections::HashMap<u64, Vec<[f64; 3]>>>,
    /// Shared batched wall ms `(draft, verify+accept, commit)` grouped by batch size `C` when
    /// `DSV41_DSPARK_PHASES=1`.
    pub batch_phase_ms: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<[f64; 3]>>>,
    /// In-flight timestamps of `propose_verify` / `propose_verify_batch` finalized by
    /// `commit` / `commit_batch` when `DSV41_DSPARK_PHASES=1`.
    phase_pending: std::sync::Mutex<Option<PendingPhase>>,
    /// Env-gated (`DSV41_DSPARK_TOP2_DIAG=1`) draft top-2 pairs for positions `0` and `1`.
    top2_pending: std::sync::Mutex<Vec<(u32, f32, u32, f32)>>,
    /// Cumulative `(steps, p0_t1, p0_t2, p1_n, p1_t1, p1_t2, gap_sum)` for top-2 rescue diagnostic.
    top2_stats: std::sync::Mutex<(u64, u64, u64, u64, u64, u64, f64)>,
    _allocs: DeviceAllocs,
}

impl Dspark {
    pub fn new(shared: &SharedGpu, fwd: &V41Forward, limit: f32, route_scale: f32) -> Result<Self> {
        Self::new_with_store(shared, fwd, None, limit, route_scale)
    }

    pub fn new_with_store(
        shared: &SharedGpu,
        fwd: &V41Forward,
        store: Option<&spark_runtime::weights::WeightStore>,
        limit: f32,
        route_scale: f32,
    ) -> Result<Self> {
        Self::new_with_apex(shared, fwd, store, None, None, None, limit, route_scale)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor wiring optional store, MTP-APEX dir, shared LUT, and aliased draft_logits"
    )]
    pub(crate) fn new_with_apex(
        shared: &SharedGpu,
        fwd: &V41Forward,
        store: Option<&spark_runtime::weights::WeightStore>,
        mtp_apex_dir: Option<&std::path::Path>,
        shared_lut: Option<std::sync::Arc<super::fq15_moe::SharedQtipLut>>,
        external_draft_logits: Option<DevicePtr>,
        limit: f32,
        route_scale: f32,
    ) -> Result<Self> {
        let gpu: &dyn GpuBackend = shared.as_ref();
        let w = fwd
            .dspark
            .as_ref()
            .context("DSpark: the drafter weights are not loaded (ATLAS_DSV41_DSPARK=1)")?;
        ensure!(
            fwd.dspark_seed.is_some(),
            "DSpark: the L37-39 seed buffer is not enabled"
        );
        let k = |m: &str, name: &str| {
            gpu.kernel(m, name)
                .with_context(|| format!("{m}::{name} is not in the compiled PTX"))
        };
        let k = Kernels {
            attn_mma: k(ATTN_MODULE, "dsv41_sparse_attn_mma32h")?,
            attn_mma_batch: k(ATTN_MODULE, "dsv41_sparse_attn_mma32h_batch")?,
            markov: k(DSPARK_MODULE, "dsv41_markov_bias")?,
            markov_batch: k(DSPARK_MODULE, "dsv41_markov_bias_batch")?,
            argmax_f32: k(DSPARK_MODULE, "dsv41_argmax_f32")?,
            argmax_f32_batch: k(DSPARK_MODULE, "dsv41_argmax_f32_batch")?,
            sample_softmax: k(DSPARK_MODULE, "dsv41_sample_softmax")?,
            argmax_rows: k(DSPARK_MODULE, "dsv41_argmax_rows_bf16")?,
            accept: k(DSPARK_MODULE, "dsv41_dspark_accept")?,
        };
        let moe = MtpMoeDecode::new_with_options(
            shared,
            w,
            store,
            mtp_apex_dir,
            shared_lut,
            limit,
            route_scale,
        )?;
        let bw = w
            .blocks
            .iter()
            .map(|b| V41BlockWeights {
                layer: MTP_LAYER0 + b.k,
                attn_norm: b.attn_norm,
                ffn_norm: b.ffn_norm,
                hc_attn: b.hc_attn,
                hc_ffn: b.hc_ffn,
                shared: SharedExpert {
                    w1: b.shared.w1,
                    w2: b.shared.w2,
                    w3: b.shared.w3,
                },
                engram: None,
            })
            .collect();
        let mut allocs = DeviceAllocs::owned(shared.clone());
        let mut a = |bytes: usize| -> Result<DevicePtr> {
            let p = allocs.alloc(gpu, bytes.max(256))?;
            gpu.memset(p, 0, bytes.max(256))?;
            Ok(p)
        };
        let rings = (0..w.blocks.len())
            .map(|_| a(DSPARK_RING * HEAD_DIM * 2))
            .collect::<Result<Vec<_>>>()?;
        let d = fwd.dims.hidden;
        let v = fwd.vocab;
        let draft_logits = match external_draft_logits {
            Some(ptr) => ptr,
            None => a(BATCH_VERIFY_MAX_T * v * 2)?,
        };
        let s = Self {
            shared: shared.clone(),
            k,
            moe,
            bw,
            rings,
            slot_rings: std::collections::HashMap::new(),
            kv: a(MTP_MAX_T * HEAD_DIM * 2)?,
            cidx: a(MAX_BATCH_DSPARK * B * B * 8)?,
            batch_rings: a(MAX_BATCH_DSPARK * 8)?,
            batch_ckvs: a(MAX_BATCH_DSPARK * 8)?,
            wpos: a(MTP_MAX_T * WINDOW * 4)?,
            seed_pos: a(MAX_SEED_ROWS * 4)?,
            main_x: a(tiled_rows(MAX_SEED_ROWS) * d * 2)?,
            seed_kv: a(tiled_rows(MAX_SEED_ROWS) * HEAD_DIM * 2)?,
            batch_x_head: a(BATCH_VERIFY_MAX_T * d * 2)?,
            batch_seed_tmp: a(BATCH_VERIFY_MAX_T * SEED_COLS * d * 2)?,
            draft_logits,
            lg: a(MAX_BATCH_DSPARK * v * 4)?,
            ids: a(DSPARK_IDS_CAP * 4)?,
            am: a(BATCH_VERIFY_MAX_T * 4)?,
            res: a(BATCH_VERIFY_MAX_T * 4)?,
            vocab: v,
            q: a(B * v * 4)?,
            sampling: std::sync::Mutex::new(None),
            phase_ms_by_seq: std::sync::Mutex::new(std::collections::HashMap::new()),
            batch_phase_ms: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            phase_pending: std::sync::Mutex::new(None),
            top2_pending: std::sync::Mutex::new(Vec::new()),
            top2_stats: std::sync::Mutex::new((0, 0, 0, 0, 0, 0, 0.0)),
            _allocs: DeviceAllocs::unowned(),
        };
        let cidx: Vec<u8> = (0..MAX_BATCH_DSPARK * B)
            .flat_map(|_| (0..B as i64).flat_map(|j| j.to_le_bytes()))
            .collect();
        gpu.copy_h2d(&cidx, s.cidx)?;
        let ckvs: Vec<u8> = (0..MAX_BATCH_DSPARK)
            .flat_map(|b| (s.kv.0 + (b * B * HEAD_DIM * 2) as u64).to_le_bytes())
            .collect();
        gpu.copy_h2d(&ckvs, s.batch_ckvs)?;
        Ok(Self {
            _allocs: allocs,
            ..s
        })
    }

    /// Allocate dedicated drafter window rings (`3 × [DSPARK_RING, 512]` bf16 = 0.75 MiB) for `seq_id`.
    pub fn alloc_slot(&mut self, seq_id: u64) -> Result<()> {
        ensure!(
            !self.slot_rings.contains_key(&seq_id),
            "DSpark: slot already allocated for seq_id {seq_id}"
        );
        let gpu: &dyn GpuBackend = self.shared.as_ref();
        let mut allocs = DeviceAllocs::owned(self.shared.clone());
        let ring_bytes = DSPARK_RING * HEAD_DIM * 2;
        let mut rings = Vec::with_capacity(self.bw.len());
        for _ in 0..self.bw.len() {
            let p = allocs.alloc(gpu, ring_bytes)?;
            gpu.memset(p, 0, ring_bytes)?;
            rings.push(p);
        }
        self.slot_rings.insert(
            seq_id,
            DsparkSlot {
                rings,
                _allocs: allocs,
            },
        );
        Ok(())
    }

    /// Free per-sequence drafter window rings for `seq_id` (RAII drop releases GPU memory).
    pub fn free_slot(&mut self, seq_id: u64) {
        self.slot_rings.remove(&seq_id);
    }

    fn rings_for(&self, seq_id: u64) -> &[DevicePtr] {
        self.slot_rings
            .get(&seq_id)
            .map_or(self.rings.as_slice(), |slot| slot.rings.as_slice())
    }

    /// Write the default drafter rings for main positions `start..start + rows`.
    pub fn seed(&self, ops: &Ops, fwd: &V41Forward, rows: usize, start: usize) -> Result<()> {
        self.seed_for(ops, fwd, 0, rows, start)
    }

    /// Write `seq_id`'s drafter rings for main positions `start..start + rows` from the seed rows
    /// `fwd.dspark_seed[0..rows]` (matching the external Python reference `dspark_seed`):
    /// `main_x = rmsnorm(main_proj(seed), main_norm)`; per block
    /// `kv = rope_w(rmsnorm(wkv(main_x), kv_norm)) -> ring[pos % RING]`.
    pub fn seed_for(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seq_id: u64,
        rows: usize,
        start: usize,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_SEED_ROWS).contains(&rows),
            "DSpark seed: {rows} rows"
        );
        let end = start.saturating_add(rows);
        ensure!(
            end <= fwd.freqs_w.positions,
            "DSpark seed: position {end} past RoPE table ({})",
            fwd.freqs_w.positions
        );
        let w = fwd.dspark.as_ref().context("DSpark weights")?;
        let seed = fwd.dspark_seed.context("DSpark seed buffer")?;
        let (d, eps, gpu) = (fwd.dims.hidden, fwd.dims.norm_eps, ops.gpu);
        let wscratch = fwd.scratch.wscratch;
        let wscratch_bytes = fwd.scratch.wscratch_bytes;
        let pos: Vec<i32> = (start..start + rows).map(|p| p as i32).collect();
        gpu.copy_h2d_async(bytemuck_i32(&pos), self.seed_pos, ops.stream)?;
        ops.linear_fp8_tiled_capped(
            seed,
            &w.head.main_proj,
            wscratch,
            wscratch_bytes,
            self.main_x,
            rows,
        )?;
        ops.rmsnorm(self.main_x, w.head.main_norm, self.main_x, rows, d, eps)?;
        let row = HEAD_DIM * 2;
        let rings = self.rings_for(seq_id);
        for (b, ring) in w.blocks.iter().zip(rings) {
            ops.linear_fp8_tiled(self.main_x, &b.attn.wkv, wscratch, self.seed_kv, rows)?;
            ops.rmsnorm(
                self.seed_kv,
                b.attn.kv_norm,
                self.seed_kv,
                rows,
                HEAD_DIM,
                eps,
            )?;
            ops.rope_tail(
                self.seed_kv,
                self.seed_pos,
                &fwd.freqs_w,
                rows,
                1,
                HEAD_DIM,
                false,
            )?;
            let first = start % DSPARK_RING;
            let n1 = rows.min(DSPARK_RING - first);
            gpu.copy_d2d_async(self.seed_kv, ring.offset(first * row), n1 * row, ops.stream)?;
            if n1 < rows {
                gpu.copy_d2d_async(
                    self.seed_kv.offset(n1 * row),
                    *ring,
                    (rows - n1) * row,
                    ops.stream,
                )?;
            }
        }
        Ok(())
    }

    /// Batched multi-sequence seed after `V41Forward::decode_batch`: projects `fwd.dspark_seed[0..C]`
    /// once across all `C` sequences and scatters each row `b` into `seq_ids[b]`'s drafter ring at
    /// `starts[b] % RING`, keeping every sequence ready to resume DSpark immediately when `C -> 1`.
    pub fn seed_batch(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seq_ids: &[u64],
        starts: &[usize],
    ) -> Result<()> {
        let rows = seq_ids.len();
        ensure!(
            (1..=MAX_SEED_ROWS).contains(&rows) && starts.len() == rows,
            "DSpark seed_batch: {rows} seq_ids, {} starts",
            starts.len()
        );
        let mut pos = Vec::with_capacity(rows);
        for &p in starts {
            ensure!(
                p < fwd.freqs_w.positions,
                "DSpark seed_batch: position {} past RoPE table ({})",
                p + 1,
                fwd.freqs_w.positions
            );
            pos.push(i32::try_from(p)?);
        }
        let w = fwd.dspark.as_ref().context("DSpark weights")?;
        let seed = fwd.dspark_seed.context("DSpark seed buffer")?;
        let (d, eps, gpu) = (fwd.dims.hidden, fwd.dims.norm_eps, ops.gpu);
        let wscratch = fwd.scratch.wscratch;
        let wscratch_bytes = fwd.scratch.wscratch_bytes;
        gpu.copy_h2d_async(bytemuck_i32(&pos), self.seed_pos, ops.stream)?;
        ops.linear_fp8_tiled_capped(
            seed,
            &w.head.main_proj,
            wscratch,
            wscratch_bytes,
            self.main_x,
            rows,
        )?;
        ops.rmsnorm(self.main_x, w.head.main_norm, self.main_x, rows, d, eps)?;
        let row = HEAD_DIM * 2;
        for (k, blk) in w.blocks.iter().enumerate() {
            ops.linear_fp8_tiled(self.main_x, &blk.attn.wkv, wscratch, self.seed_kv, rows)?;
            ops.rmsnorm(
                self.seed_kv,
                blk.attn.kv_norm,
                self.seed_kv,
                rows,
                HEAD_DIM,
                eps,
            )?;
            ops.rope_tail(
                self.seed_kv,
                self.seed_pos,
                &fwd.freqs_w,
                rows,
                1,
                HEAD_DIM,
                false,
            )?;
            for (b, (&sid, &start)) in seq_ids.iter().zip(starts).enumerate() {
                let ring = self.rings_for(sid)[k];
                let slot = start % DSPARK_RING;
                gpu.copy_d2d_async(
                    self.seed_kv.offset(b * row),
                    ring.offset(slot * row),
                    row,
                    ops.stream,
                )?;
            }
        }
        Ok(())
    }

    /// Batched multi-sequence seed after `V41Forward::verify_batch`: compacts each sequence `b`'s
    /// `counts[b]` accepted rows from `fwd.dspark_seed[b * block_len .. b * block_len + counts[b]]`,
    /// projects `main_proj` + `3 × wkv` ONCE across all `sum(counts) <= MM_TILE` rows, and scatters
    /// into each sequence's drafter window rings.
    pub fn seed_batch_multi(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seq_ids: &[u64],
        starts: &[usize],
        counts: &[usize],
        block_len: usize,
    ) -> Result<()> {
        let c = seq_ids.len();
        ensure!(
            c >= 1 && starts.len() == c && counts.len() == c && block_len >= 1,
            "DSpark seed_batch_multi: bad lengths c={c} starts={} counts={} block_len={block_len}",
            starts.len(),
            counts.len()
        );
        let total_rows: usize = counts.iter().sum();
        ensure!(
            (1..=BATCH_VERIFY_MAX_T).contains(&total_rows),
            "DSpark seed_batch_multi: total_rows={total_rows} outside 1..={BATCH_VERIFY_MAX_T}"
        );
        let w = fwd.dspark.as_ref().context("DSpark weights")?;
        let seed = fwd.dspark_seed.context("DSpark seed buffer")?;
        let (d, eps, gpu) = (fwd.dims.hidden, fwd.dims.norm_eps, ops.gpu);
        let seed_row_bytes = SEED_COLS * d * 2;
        let mut pos = Vec::with_capacity(total_rows);
        let mut dst_row = 0usize;
        for b in 0..c {
            let cnt = counts[b];
            ensure!(
                cnt <= block_len,
                "DSpark seed_batch_multi: seq {} count {cnt} > block_len {block_len}",
                seq_ids[b]
            );
            let end = starts[b].saturating_add(cnt);
            ensure!(
                end <= fwd.freqs_w.positions,
                "DSpark seed_batch_multi: position {end} past RoPE table ({})",
                fwd.freqs_w.positions
            );
            if cnt > 0 {
                gpu.copy_d2d_async(
                    seed.offset(b * block_len * seed_row_bytes),
                    self.batch_seed_tmp.offset(dst_row * seed_row_bytes),
                    cnt * seed_row_bytes,
                    ops.stream,
                )?;
                for j in 0..cnt {
                    pos.push(i32::try_from(starts[b] + j)?);
                }
                dst_row += cnt;
            }
        }
        let wscratch = fwd.scratch.wscratch;
        let wscratch_bytes = fwd.scratch.wscratch_bytes;
        gpu.copy_h2d_async(bytemuck_i32(&pos), self.seed_pos, ops.stream)?;
        ops.linear_fp8_tiled_capped(
            self.batch_seed_tmp,
            &w.head.main_proj,
            wscratch,
            wscratch_bytes,
            self.main_x,
            total_rows,
        )?;
        ops.rmsnorm(
            self.main_x,
            w.head.main_norm,
            self.main_x,
            total_rows,
            d,
            eps,
        )?;
        let row = HEAD_DIM * 2;
        for (blk_i, blk) in w.blocks.iter().enumerate() {
            ops.linear_fp8_tiled(
                self.main_x,
                &blk.attn.wkv,
                wscratch,
                self.seed_kv,
                total_rows,
            )?;
            ops.rmsnorm(
                self.seed_kv,
                blk.attn.kv_norm,
                self.seed_kv,
                total_rows,
                HEAD_DIM,
                eps,
            )?;
            ops.rope_tail(
                self.seed_kv,
                self.seed_pos,
                &fwd.freqs_w,
                total_rows,
                1,
                HEAD_DIM,
                false,
            )?;
            let mut src_row = 0usize;
            for b in 0..c {
                let cnt = counts[b];
                if cnt == 0 {
                    continue;
                }
                let ring = self.rings_for(seq_ids[b])[blk_i];
                let first = starts[b] % DSPARK_RING;
                let n1 = cnt.min(DSPARK_RING - first);
                gpu.copy_d2d_async(
                    self.seed_kv.offset(src_row * row),
                    ring.offset(first * row),
                    n1 * row,
                    ops.stream,
                )?;
                if n1 < cnt {
                    gpu.copy_d2d_async(
                        self.seed_kv.offset((src_row + n1) * row),
                        ring,
                        (cnt - n1) * row,
                        ops.stream,
                    )?;
                }
                src_row += cnt;
            }
        }
        Ok(())
    }

    /// SAMPLED drafts for the next [`Self::draft`] only: d_i ~ q_i = softmax(markov_logits_i / T)
    /// (matching the external Python reference `dspark_draft` at temperature > 0: no top_p on q),
    /// using `uniforms[i]` (the caller's request RNG) for draft i. The q rows are kept at
    /// [`Self::draft_probs`]. `temperature <= 0` or None = greedy drafts.
    pub fn set_draft_sampling(&self, sampling: Option<(f32, [f32; B])>) {
        *self.sampling.lock().expect("dspark sampling poisoned") = sampling.filter(|(t, u)| {
            t.is_finite()
                && *t > 1e-6
                && u.iter().all(|&x| x.is_finite() && (0.0..1.0).contains(&x))
        });
    }

    /// fp32 `[B, vocab]`: q_i of the last SAMPLED draft (undefined after a greedy draft).
    pub fn draft_probs(&self) -> DevicePtr {
        self.q
    }

    /// Draft B tokens after `tok` at position `pos` (using the default drafter ring).
    pub fn draft(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        tok: u32,
        pos: usize,
        tap: &Tap,
    ) -> Result<Vec<u32>> {
        self.draft_for(ops, fwd, 0, tok, pos, tap)
    }

    /// Draft B tokens after `tok` at position `pos` using `seq_id`'s drafter ring (holding main
    /// positions < pos). Leaves ids[0] = tok, ids[1..=B] = drafts on device; returns the drafts.
    pub fn draft_for(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seq_id: u64,
        tok: u32,
        pos: usize,
        tap: &Tap,
    ) -> Result<Vec<u32>> {
        // Consume any armed sampling config up front so an early error never leaks sampled
        // drafting into the next (possibly greedy) draft call.
        let sampling = self
            .sampling
            .lock()
            .expect("dspark sampling poisoned")
            .take();
        if sampling.is_some() {
            self.top2_pending
                .lock()
                .expect("top2_pending poisoned")
                .clear();
        }
        ensure!(pos >= 1, "DSpark draft needs at least one main position");
        let end = pos.saturating_add(B);
        ensure!(
            end <= fwd.freqs_w.positions,
            "DSpark draft: position {end} past RoPE table ({})",
            fwd.freqs_w.positions
        );
        let w = fwd.dspark.as_ref().context("DSpark weights")?;
        let (gpu, d, v) = (ops.gpu, fwd.dims.hidden, self.vocab);
        let s = &fwd.scratch;
        let mut ids = [DSPARK_NOISE_TOKEN; B];
        ids[0] = tok;
        gpu.copy_h2d_async(bytemuck_u32(&ids), fwd.ids_dev, ops.stream)?;
        gpu.copy_h2d_async(bytemuck_u32(&[tok]), self.ids, ops.stream)?;
        ops.embed_maybe_fp8(fwd.embed, fwd.embed_fp8, fwd.ids_dev, s.x, B, d)?;
        ops.hc_expand(s.x, s.h, s.pre_mix, B, d)?;
        // The main window the drafts attend to: positions pos-128 .. pos-1 (-1 below 0).
        let main_last = pos as i64 - 1;
        let row: Vec<i32> = (0..WINDOW as i64)
            .map(|j| main_last - (WINDOW as i64 - 1) + j)
            .map(|p| if p >= 0 { p as i32 } else { -1 })
            .collect();
        let wpos: Vec<i32> = (0..B).flat_map(|_| row.iter().copied()).collect();
        gpu.copy_h2d_async(bytemuck_i32(&wpos), self.wpos, ops.stream)?;
        let qpos: Vec<i32> = (pos..pos + B).map(|p| p as i32).collect();
        gpu.copy_h2d_async(bytemuck_i32(&qpos), fwd.attn_scratch.pos, ops.stream)?;
        // Drafter blocks: decode-size kernels (small-M GEMV where available), restoring the
        // previous decode_pass state on return or error.
        struct DecodePassGuard(bool);
        impl Drop for DecodePassGuard {
            fn drop(&mut self) {
                set_decode_pass(self.0);
            }
        }
        {
            let _decode_guard = DecodePassGuard(decode_pass());
            set_decode_pass(true);
            let rings = self.rings_for(seq_id);
            for (k, bw) in self.bw.iter().enumerate() {
                let attn = DraftAttention {
                    ds: self,
                    fwd,
                    ring: rings[k],
                    blk: &w.blocks[k],
                };
                block(
                    ops,
                    bw,
                    &fwd.dims,
                    s,
                    B,
                    pos,
                    &attn,
                    &self.moe as &dyn V41RoutedMoe,
                    tap,
                    BlockControl::None,
                )?;
            }
        }
        // Head: hc_pre -> mtp.2.norm -> LM head over the B rows.
        ops.hc_pre(s.h, s.pre_mix, s.x, B, d)?;
        ops.rmsnorm(s.x, w.head.norm, s.x, B, d, fwd.dims.norm_eps)?;
        ops.linear_head(s.x, fwd.head, fwd.head_fp8, self.draft_logits, B, v, d)?;
        // Markov chain: draft i+1 = argmax (or a sample at T > 0) of logits[i] + markov(ids[i]).
        for i in 0..B {
            KernelLaunch::new(gpu, self.k.markov)
                .grid([(v as u32).div_ceil(8), 1, 1])
                .block([256, 1, 1])
                .arg_ptr(self.draft_logits.offset(i * v * 2))
                .arg_ptr(w.head.markov_embed)
                .arg_ptr(w.head.markov_head)
                .arg_ptr(self.ids)
                .arg_i32(i as i32)
                .arg_ptr(self.lg)
                .arg_u32(v as u32)
                .launch(ops.stream)?;
            if top2_diag_enabled() && i < 2 && sampling.is_none() {
                gpu.synchronize(ops.stream)?;
                let mut host = vec![0u8; v * 4];
                gpu.copy_d2h(self.lg, &mut host)?;
                let (mut b1_id, mut b1_v) = (0u32, f32::NEG_INFINITY);
                let (mut b2_id, mut b2_v) = (0u32, f32::NEG_INFINITY);
                for (tok_idx, chunk) in host.chunks_exact(4).enumerate() {
                    let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if val > b1_v {
                        b2_id = b1_id;
                        b2_v = b1_v;
                        b1_id = tok_idx as u32;
                        b1_v = val;
                    } else if val > b2_v {
                        b2_id = tok_idx as u32;
                        b2_v = val;
                    }
                }
                let mut pending = self.top2_pending.lock().expect("top2_pending poisoned");
                if i == 0 {
                    pending.clear();
                }
                pending.push((b1_id, b1_v, b2_id, b2_v));
            }
            if let Some((temp, u)) = sampling {
                KernelLaunch::new(gpu, self.k.sample_softmax)
                    .grid([1, 1, 1])
                    .block([1024, 1, 1])
                    .arg_ptr(self.lg)
                    .arg_u32(v as u32)
                    .arg_f32(temp)
                    .arg_f32(u[i])
                    .arg_ptr(self.q.offset(i * v * 4))
                    .arg_ptr(self.ids)
                    .arg_i32(i as i32 + 1)
                    .launch(ops.stream)?;
            } else {
                KernelLaunch::new(gpu, self.k.argmax_f32)
                    .grid([1, 1, 1])
                    .block([1024, 1, 1])
                    .arg_ptr(self.lg)
                    .arg_u32(v as u32)
                    .arg_ptr(self.ids)
                    .arg_i32(i as i32 + 1)
                    .launch(ops.stream)?;
            }
        }
        gpu.synchronize(ops.stream)?;
        let mut out = [0u8; (B + 1) * 4];
        gpu.copy_d2h(self.ids, &mut out)?;
        Ok(out
            .chunks_exact(4)
            .skip(1)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Batched greedy DSpark draft for `C` (`2..=MAX_BATCH_DSPARK`) concurrent sequences, producing
    /// `k` drafts per sequence (`C * k <= MM_TILE`, `C * B <= MTP_MAX_T`). Runs the 3 MTP blocks
    /// ONCE across all `C * B` rows (preserving exact `B = 5` non-causal drafter context per
    /// sequence), compacts the `C * k` active hidden rows for ONE single-pass FP8 LM head call,
    /// and executes `k` batched Markov-bias + argmax steps reading `markov_head` ONCE per step.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_batch(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seq_ids: &[u64],
        toks: &[u32],
        pos_list: &[usize],
        k: usize,
        tap: &Tap,
    ) -> Result<Vec<Vec<u32>>> {
        let c = seq_ids.len();
        let total_draft =
            validate_draft_batch_shape(c, toks.len(), pos_list.len(), k, fwd.attn_scratch.max_t)?;
        let w = fwd.dspark.as_ref().context("DSpark weights")?;
        let (gpu, d, v) = (ops.gpu, fwd.dims.hidden, self.vocab);
        let s = &fwd.scratch;

        let mut embed_ids = Vec::with_capacity(total_draft);
        let mut init_ids = vec![0u32; c * (k + 1)];
        let mut wpos = Vec::with_capacity(total_draft * WINDOW);
        let mut qpos = Vec::with_capacity(total_draft);
        for b in 0..c {
            let pos = pos_list[b];
            ensure!(pos >= 1, "DSpark draft_batch: seq {} pos=0", seq_ids[b]);
            let end = pos.saturating_add(B);
            ensure!(
                end <= fwd.freqs_w.positions,
                "DSpark draft_batch: seq {} position {end} past RoPE table ({})",
                seq_ids[b],
                fwd.freqs_w.positions
            );
            embed_ids.push(toks[b]);
            embed_ids.extend(std::iter::repeat_n(DSPARK_NOISE_TOKEN, B - 1));
            init_ids[b * (k + 1)] = toks[b];
            let main_last = pos as i64 - 1;
            let row: Vec<i32> = (0..WINDOW as i64)
                .map(|j| main_last - (WINDOW as i64 - 1) + j)
                .map(|p| if p >= 0 { p as i32 } else { -1 })
                .collect();
            for _ in 0..B {
                wpos.extend_from_slice(&row);
            }
            for i in 0..B {
                qpos.push(i32::try_from(pos + i)?);
            }
        }

        gpu.copy_h2d_async(bytemuck_u32(&embed_ids), fwd.ids_dev, ops.stream)?;
        gpu.copy_h2d_async(bytemuck_u32(&init_ids), self.ids, ops.stream)?;
        gpu.copy_h2d_async(bytemuck_i32(&wpos), self.wpos, ops.stream)?;
        gpu.copy_h2d_async(bytemuck_i32(&qpos), fwd.attn_scratch.pos, ops.stream)?;
        ops.embed_maybe_fp8(fwd.embed, fwd.embed_fp8, fwd.ids_dev, s.x, total_draft, d)?;
        ops.hc_expand(s.x, s.h, s.pre_mix, total_draft, d)?;

        struct DecodePassGuard(bool);
        impl Drop for DecodePassGuard {
            fn drop(&mut self) {
                set_decode_pass(self.0);
            }
        }
        {
            let _decode_guard = DecodePassGuard(decode_pass());
            set_decode_pass(true);
            let mut blk_rings = Vec::with_capacity(c);
            for (blk_i, bw) in self.bw.iter().enumerate() {
                blk_rings.clear();
                for &sid in seq_ids {
                    blk_rings.push(self.rings_for(sid)[blk_i]);
                }
                let attn = BatchDraftAttention {
                    ds: self,
                    fwd,
                    rings: &blk_rings,
                    blk: &w.blocks[blk_i],
                };
                block(
                    ops,
                    bw,
                    &fwd.dims,
                    s,
                    total_draft,
                    0,
                    &attn,
                    &self.moe as &dyn V41RoutedMoe,
                    tap,
                    BlockControl::None,
                )?;
            }
        }

        ops.hc_pre(s.h, s.pre_mix, s.x, total_draft, d)?;
        ops.rmsnorm(s.x, w.head.norm, s.x, total_draft, d, fwd.dims.norm_eps)?;
        // Compact only the `C * k` needed draft hidden rows into `batch_x_head` so `linear_head`
        // runs ONCE across the whole batch via `fp8_head_tc_m16`.
        let hidden_row_bytes = d * 2;
        for b in 0..c {
            gpu.copy_d2d_async(
                s.x.offset(b * B * hidden_row_bytes),
                self.batch_x_head.offset(b * k * hidden_row_bytes),
                k * hidden_row_bytes,
                ops.stream,
            )?;
        }
        ops.linear_head(
            self.batch_x_head,
            fwd.head,
            fwd.head_fp8,
            self.draft_logits,
            c * k,
            v,
            d,
        )?;

        for step_i in 0..k {
            KernelLaunch::new(gpu, self.k.markov_batch)
                .grid([(v as u32).div_ceil(8), 1, 1])
                .block([256, 1, 1])
                .arg_ptr(self.draft_logits)
                .arg_ptr(w.head.markov_embed)
                .arg_ptr(w.head.markov_head)
                .arg_ptr(self.ids)
                .arg_i32(step_i as i32)
                .arg_ptr(self.lg)
                .arg_i32(c as i32)
                .arg_i32(k as i32)
                .arg_u32(v as u32)
                .launch(ops.stream)?;
            KernelLaunch::new(gpu, self.k.argmax_f32_batch)
                .grid([c as u32, 1, 1])
                .block([1024, 1, 1])
                .arg_ptr(self.lg)
                .arg_u32(v as u32)
                .arg_ptr(self.ids)
                .arg_i32(k as i32)
                .arg_i32(step_i as i32)
                .launch(ops.stream)?;
        }
        gpu.synchronize(ops.stream)?;
        let mut raw = vec![0u8; c * (k + 1) * 4];
        gpu.copy_d2h(self.ids, &mut raw)?;
        let mut out = Vec::with_capacity(c);
        for b in 0..c {
            let base = b * (k + 1);
            let mut d_b = Vec::with_capacity(k);
            for j in 0..k {
                let off = (base + 1 + j) * 4;
                d_b.push(u32::from_le_bytes([
                    raw[off],
                    raw[off + 1],
                    raw[off + 2],
                    raw[off + 3],
                ]));
            }
            out.push(d_b);
        }
        Ok(out)
    }

    /// Greedy accept over the verify logits `[k + 1, V]` bf16 against the first `k` drafts in
    /// ids[1..]. Returns (a, argmax per verify row). One readback.
    pub fn accept(&self, ops: &Ops, logits: DevicePtr, k: usize) -> Result<(usize, Vec<u32>)> {
        ensure!((1..=B).contains(&k), "DSpark accept over {k} drafts");
        let gpu = ops.gpu;
        KernelLaunch::new(gpu, self.k.argmax_rows)
            .grid([k as u32 + 1, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(logits)
            .arg_u32(self.vocab as u32)
            .arg_ptr(self.am)
            .launch(ops.stream)?;
        KernelLaunch::new(gpu, self.k.accept)
            .grid([1, 1, 1])
            .block([1, 1, 1])
            .arg_ptr(self.am)
            .arg_ptr(self.ids.offset(4))
            .arg_i32(k as i32)
            .arg_ptr(self.res)
            .launch(ops.stream)?;
        gpu.synchronize(ops.stream)?;
        let mut r = [0u8; (2 * B + 2) * 4];
        gpu.copy_d2h(self.res, &mut r)?;
        let v: Vec<u32> = r
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((v[0] as usize, v[1..=k + 1].to_vec()))
    }

    /// The first half of a step: draft B tokens after `tok` and run the verify pass over the
    /// first `k` of them, [tok, d1..dk], at position `seq.len` (k + 1 rows of logits in `logits`).
    /// Returns the k verified drafts, the greedy accept count and the argmax of every verify row.
    /// `seq` holds the k + 1 verify positions until [`Dspark::commit`] rolls it back to the
    /// accepted prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_verify(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seq: &mut V41Seq,
        tok: u32,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        main_moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
        k: usize,
    ) -> Result<(Vec<u32>, usize, Vec<u32>)> {
        ensure!(
            (1..=B).contains(&k),
            "DSpark propose_verify over {k} drafts"
        );
        let pos = seq.len;
        let t0 = std::time::Instant::now();
        let mut drafts = self.draft_for(ops, fwd, seq.id, tok, pos, tap)?;
        let t1 = std::time::Instant::now();
        drafts.truncate(k);
        let mut block_ids = Vec::with_capacity(k + 1);
        block_ids.push(tok);
        block_ids.extend_from_slice(&drafts);
        fwd.verify(ops, seq, &block_ids, hook, core, main_moe, tap, logits)?;
        let (a, am) = self.accept(ops, logits, k)?;
        if top2_diag_enabled() {
            let pending =
                std::mem::take(&mut *self.top2_pending.lock().expect("top2_pending poisoned"));
            if let Some(&(t1, v1, t2, v2)) = pending.first() {
                let mut st = self.top2_stats.lock().expect("top2_stats poisoned");
                st.0 += 1;
                let tgt0 = am[0];
                if tgt0 == t1 {
                    st.1 += 1;
                } else if tgt0 == t2 {
                    st.2 += 1;
                    st.6 += f64::from(v1 - v2);
                }
                if a >= 1
                    && am.len() > 1
                    && let Some(&(p1_t1, _, p1_t2, _)) = pending.get(1)
                {
                    st.3 += 1;
                    if am[1] == p1_t1 {
                        st.4 += 1;
                    } else if am[1] == p1_t2 {
                        st.5 += 1;
                    }
                }
                if st.0.is_multiple_of(32) {
                    tracing::info!(
                        "DSV41_TOP2_DIAG steps={} p0_t1={:.1}% p0_t2_rescue={:.1}% p0_miss_rescued={:.1}% p1_n={} p1_t1={:.1}% p1_t2_rescue={:.1}% mean_rescue_gap={:.3}",
                        st.0,
                        100.0 * st.1 as f64 / st.0 as f64,
                        100.0 * st.2 as f64 / st.0 as f64,
                        100.0 * st.2 as f64 / (st.0 - st.1).max(1) as f64,
                        st.3,
                        100.0 * st.4 as f64 / st.3.max(1) as f64,
                        100.0 * st.5 as f64 / st.3.max(1) as f64,
                        st.6 / st.2.max(1) as f64
                    );
                }
            }
        }
        if phases_enabled() {
            *self.phase_pending.lock().expect("phase poisoned") = Some(PendingPhase {
                seq_id: Some(seq.id),
                batch: 1,
                t0,
                t1,
                t2: std::time::Instant::now(),
            });
        }
        Ok((drafts, a, am))
    }

    /// The second half: keep `tok` and the first `accepted` drafts of the verify pass that
    /// started at `pos` (roll the rest back) and seed the drafter ring from their rows.
    pub fn commit(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seq: &mut V41Seq,
        pos: usize,
        accepted: usize,
        hook: &dyn PassHook,
    ) -> Result<()> {
        ensure!(accepted <= B, "DSpark commit: {accepted} > {B} drafts");
        fwd.rollback(ops, seq, pos + accepted + 1, hook)?;
        self.seed_for(ops, fwd, seq.id, accepted + 1, pos)?;
        if phases_enabled()
            && let Some(p) = self.phase_pending.lock().expect("phase poisoned").take()
        {
            ops.gpu.synchronize(ops.stream)?;
            let t3 = std::time::Instant::now();
            let ms = |x: std::time::Instant, y: std::time::Instant| (y - x).as_secs_f64() * 1e3;
            let sample = [ms(p.t0, p.t1), ms(p.t1, p.t2), ms(p.t2, t3)];
            let sid = p.seq_id.unwrap_or(seq.id);
            self.phase_ms_by_seq
                .lock()
                .expect("phase poisoned")
                .entry(sid)
                .or_default()
                .push(sample);
        }
        Ok(())
    }

    /// Batched greedy propose + verify across `C` (`2..=MAX_BATCH_DSPARK`) sequences, verifying `k`
    /// drafts per sequence (`C * (k + 1) <= MM_TILE`). Returns per-sequence `(drafts[0..k],
    /// target_argmax[0..=k])`; verify logits `[C * (k + 1), vocab]` live in `logits`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_verify_batch(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seqs: &mut [&mut V41Seq],
        toks: &[u32],
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        main_moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
        k: usize,
    ) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        let c = seqs.len();
        let block_len = k + 1;
        let total_t = c * block_len;
        ensure!(
            (2..=MAX_BATCH_DSPARK).contains(&c)
                && toks.len() == c
                && (1..=B).contains(&k)
                && total_t <= BATCH_VERIFY_MAX_T,
            "DSpark propose_verify_batch: bad shape c={c} toks={} k={k}",
            toks.len()
        );
        let seq_ids: Vec<u64> = seqs.iter().map(|s| s.id).collect();
        let pos_list: Vec<usize> = seqs.iter().map(|s| s.len).collect();
        let t0 = std::time::Instant::now();
        let drafts_per_seq = self.draft_batch(ops, fwd, &seq_ids, toks, &pos_list, k, tap)?;
        let t1 = std::time::Instant::now();
        let mut block_ids = Vec::with_capacity(total_t);
        for b in 0..c {
            block_ids.push(toks[b]);
            block_ids.extend_from_slice(&drafts_per_seq[b]);
        }
        fwd.verify_batch(
            ops, seqs, &block_ids, block_len, hook, core, main_moe, tap, logits,
        )?;
        let gpu = ops.gpu;
        KernelLaunch::new(gpu, self.k.argmax_rows)
            .grid([total_t as u32, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(logits)
            .arg_u32(self.vocab as u32)
            .arg_ptr(self.am)
            .launch(ops.stream)?;
        gpu.synchronize(ops.stream)?;
        let mut raw = vec![0u8; total_t * 4];
        gpu.copy_d2h(self.am, &mut raw)?;
        let am_all: Vec<u32> = raw
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        if phases_enabled() {
            *self.phase_pending.lock().expect("phase poisoned") = Some(PendingPhase {
                seq_id: None,
                batch: c,
                t0,
                t1,
                t2: std::time::Instant::now(),
            });
        }
        Ok(drafts_per_seq
            .into_iter()
            .enumerate()
            .map(|(b, drafts)| {
                let am = am_all[b * block_len..(b + 1) * block_len].to_vec();
                (drafts, am)
            })
            .collect())
    }

    /// Second half of a batched DSpark step: roll back each sequence `b` independently to
    /// `starts[b] + accepted[b] + 1` and seed every sequence's drafter ring in one batched pass.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_batch(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seqs: &mut [&mut V41Seq],
        starts: &[usize],
        accepted: &[usize],
        block_len: usize,
        hook: &dyn PassHook,
    ) -> Result<()> {
        let c = seqs.len();
        ensure!(
            c >= 2 && starts.len() == c && accepted.len() == c && block_len >= 2,
            "DSpark commit_batch: bad lengths c={c} starts={} accepted={} block_len={block_len}",
            starts.len(),
            accepted.len()
        );
        let mut seq_ids = Vec::with_capacity(c);
        let mut counts = Vec::with_capacity(c);
        for (seq, (&start, &acc)) in seqs.iter_mut().zip(starts.iter().zip(accepted)) {
            ensure!(
                acc < block_len,
                "DSpark commit_batch: seq {} accepted {acc} >= block_len {block_len}",
                seq.id
            );
            fwd.rollback(ops, seq, start + acc + 1, hook)?;
            seq_ids.push(seq.id);
            counts.push(acc + 1);
        }
        self.seed_batch_multi(ops, fwd, &seq_ids, starts, &counts, block_len)?;
        if phases_enabled()
            && let Some(p) = self.phase_pending.lock().expect("phase poisoned").take()
        {
            ops.gpu.synchronize(ops.stream)?;
            let t3 = std::time::Instant::now();
            let ms = |x: std::time::Instant, y: std::time::Instant| (y - x).as_secs_f64() * 1e3;
            let sample = [ms(p.t0, p.t1), ms(p.t1, p.t2), ms(p.t2, t3)];
            self.batch_phase_ms
                .lock()
                .expect("phase poisoned")
                .entry(p.batch)
                .or_default()
                .push(sample);
        }
        Ok(())
    }

    /// One greedy spec step for input token `tok` at position `seq.len`, verifying the first `k`
    /// of the B drafts (k + 1 rows; the output is greedy-exact for any k, see dspark_adapt).
    /// `logits` must hold `tiled_rows(T_VERIFY)` rows. `force_accept_all` is a NEGATIVE CONTROL ONLY (accepts every
    /// draft without verifying): its output must diverge from non-spec greedy.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        ops: &Ops,
        fwd: &V41Forward,
        seq: &mut V41Seq,
        tok: u32,
        hook: &dyn PassHook,
        core: &dyn AttnCore,
        main_moe: &dyn V41RoutedMoe,
        tap: &Tap,
        logits: DevicePtr,
        k: usize,
        force_accept_all: bool,
    ) -> Result<StepOut> {
        ensure!((1..=B).contains(&k), "DSpark step verifying {k} drafts");
        let pos = seq.len;
        let phases = phases_enabled();
        let t0 = std::time::Instant::now();
        // (propose_verify's two readbacks already synchronize after the draft and after accept)
        let drafts = self.draft_for(ops, fwd, seq.id, tok, pos, tap)?;
        let t1 = std::time::Instant::now();
        let mut block_ids = Vec::with_capacity(k + 1);
        block_ids.push(tok);
        block_ids.extend_from_slice(&drafts[..k]);
        fwd.verify(ops, seq, &block_ids, hook, core, main_moe, tap, logits)?;
        let (mut a, am) = self.accept(ops, logits, k)?;
        let t2 = std::time::Instant::now();
        if force_accept_all {
            a = k;
        }
        self.commit(ops, fwd, seq, pos, a, hook)?;
        if phases {
            ops.gpu.synchronize(ops.stream)?;
            let t3 = std::time::Instant::now();
            let ms = |x: std::time::Instant, y: std::time::Instant| (y - x).as_secs_f64() * 1e3;
            self.phase_ms_by_seq
                .lock()
                .expect("phase poisoned")
                .entry(seq.id)
                .or_default()
                .push([ms(t0, t1), ms(t1, t2), ms(t2, t3)]);
        }
        let mut emitted: Vec<u32> = drafts[..a].to_vec();
        emitted.push(am[a]);
        Ok(StepOut {
            accepted: a,
            emitted,
        })
    }
}

/// The drafter's attention for block `k` (matching the external Python reference's
/// `attention` with `mtp_extra`): q/kv at the draft positions (`freqs_w`); keys = the
/// ring's main window + all B draft kvs; no ring write.
struct DraftAttention<'a> {
    ds: &'a Dspark,
    fwd: &'a V41Forward,
    ring: DevicePtr,
    blk: &'a super::mtp::MtpBlock,
}

impl V41AttentionBlock for DraftAttention<'_> {
    fn forward(
        &self,
        ops: &Ops,
        _layer: usize,
        x: DevicePtr,
        out: DevicePtr,
        t: usize,
        _start: usize,
    ) -> Result<()> {
        ensure!(t == B, "DSpark draft attention runs over exactly {B} rows");
        let (w, s, fwd) = (&self.blk.attn, &self.fwd.attn_scratch, self.fwd);
        let (eps, wscratch, rope) = (fwd.dims.norm_eps, fwd.scratch.wscratch, &fwd.freqs_w);
        // q (s.pos already holds the draft positions)
        ops.linear_fp8_tiled(x, &w.wq_a, wscratch, s.qr, t)?;
        ops.rmsnorm(s.qr, w.q_norm, s.qr, t, Q_LORA, eps)?;
        ops.linear_fp8_tiled(s.qr, &w.wq_b, wscratch, s.q, t)?;
        ops.rope_tail(s.q, s.pos, rope, t, N_HEADS, HEAD_DIM, false)?;
        // the drafts' own kvs: NOT written to the ring
        ops.linear_fp8_tiled(x, &w.wkv, wscratch, self.ds.kv, t)?;
        ops.rmsnorm(self.ds.kv, w.kv_norm, self.ds.kv, t, HEAD_DIM, eps)?;
        ops.rope_tail(self.ds.kv, s.pos, rope, t, 1, HEAD_DIM, false)?;
        KernelLaunch::new(ops.gpu, self.ds.k.attn_mma)
            .grid([t as u32, (N_HEADS / 32) as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(s.q)
            .arg_ptr(self.ring)
            .arg_ptr(self.ds.wpos)
            .arg_ptr(self.ds.kv)
            .arg_ptr(self.ds.cidx)
            .arg_ptr(w.attn_sink)
            .arg_ptr(s.o)
            .arg_i32(t as i32)
            .arg_i32(N_HEADS as i32)
            .arg_i32(HEAD_DIM as i32)
            .arg_i32(WINDOW as i32)
            .arg_i32(B as i32)
            .arg_i32(DSPARK_RING as i32)
            .arg_i32(0)
            .arg_f32((HEAD_DIM as f32).powf(-0.5))
            .launch(ops.stream)?;
        attn_block::attn_output(ops, w, s, wscratch, rope, t, out, &Tap::off())
    }
}

/// Batched DSpark drafter attention for block `k`: projects `q`, `kv`, and `wo_a/wo_b` ONCE
/// across all `C * B` rows while attending each sequence's `B` draft rows strictly over its own
/// drafter window ring and its own `B` draft kvs.
struct BatchDraftAttention<'a> {
    ds: &'a Dspark,
    fwd: &'a V41Forward,
    rings: &'a [DevicePtr],
    blk: &'a super::mtp::MtpBlock,
}

impl V41AttentionBlock for BatchDraftAttention<'_> {
    fn forward(
        &self,
        ops: &Ops,
        _layer: usize,
        x: DevicePtr,
        out: DevicePtr,
        t: usize,
        _start: usize,
    ) -> Result<()> {
        let c = self.rings.len();
        ensure!(
            t == c * B,
            "DSpark BatchDraftAttention: t={t} != c*B={}",
            c * B
        );
        let (w, s, fwd) = (&self.blk.attn, &self.fwd.attn_scratch, self.fwd);
        let (eps, wscratch, rope) = (fwd.dims.norm_eps, fwd.scratch.wscratch, &fwd.freqs_w);
        ops.linear_fp8_tiled(x, &w.wq_a, wscratch, s.qr, t)?;
        ops.rmsnorm(s.qr, w.q_norm, s.qr, t, Q_LORA, eps)?;
        ops.linear_fp8_tiled(s.qr, &w.wq_b, wscratch, s.q, t)?;
        ops.rope_tail(s.q, s.pos, rope, t, N_HEADS, HEAD_DIM, false)?;
        ops.linear_fp8_tiled(x, &w.wkv, wscratch, self.ds.kv, t)?;
        ops.rmsnorm(self.ds.kv, w.kv_norm, self.ds.kv, t, HEAD_DIM, eps)?;
        ops.rope_tail(self.ds.kv, s.pos, rope, t, 1, HEAD_DIM, false)?;
        let mut ring_bytes = Vec::with_capacity(c * 8);
        for &ring in self.rings {
            ring_bytes.extend_from_slice(&ring.0.to_le_bytes());
        }
        ops.gpu
            .copy_h2d_async(&ring_bytes, self.ds.batch_rings, ops.stream)?;
        KernelLaunch::new(ops.gpu, self.ds.k.attn_mma_batch)
            .grid([t as u32, (N_HEADS / 32) as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(s.q)
            .arg_ptr(self.ds.batch_rings)
            .arg_ptr(self.ds.wpos)
            .arg_ptr(self.ds.batch_ckvs)
            .arg_ptr(self.ds.cidx)
            .arg_ptr(w.attn_sink)
            .arg_ptr(s.o)
            .arg_i32(t as i32)
            .arg_i32(B as i32)
            .arg_i32(N_HEADS as i32)
            .arg_i32(HEAD_DIM as i32)
            .arg_i32(WINDOW as i32)
            .arg_i32(B as i32)
            .arg_i32(DSPARK_RING as i32)
            .arg_i32(0)
            .arg_f32((HEAD_DIM as f32).powf(-0.5))
            .launch(ops.stream)?;
        attn_block::attn_output(ops, w, s, wscratch, rope, t, out, &Tap::off())
    }
}

/// Number of target-layer hidden blocks concatenated per row in `fwd.dspark_seed` (L37-39 -> 3 * hidden).
pub const SEED_COLS: usize = DSPARK_TARGET_LAYERS.len();

/// Maximum number of `u32` token slots in `Dspark::ids`: covers `c * (k + 1)` up to
/// `MAX_BATCH_DSPARK * (B + 1)` (`16 * 6 = 96`) so `draft_batch` never overflows `self.ids` (`K2`).
pub(crate) const DSPARK_IDS_CAP: usize = {
    let batch_ids = MAX_BATCH_DSPARK * (B + 1);
    let base = if BATCH_VERIFY_MAX_T > MTP_MAX_T {
        BATCH_VERIFY_MAX_T
    } else {
        MTP_MAX_T
    };
    if batch_ids > base { batch_ids } else { base }
};

/// Validates `Dspark::draft_batch` shape against `self.ids` (`DSPARK_IDS_CAP`), `batch_x_head`/
/// `draft_logits` (`BATCH_VERIFY_MAX_T`), `MTP_MAX_T`, and `fwd.attn_scratch.max_t` (`K2`).
fn validate_draft_batch_shape(
    c: usize,
    toks_len: usize,
    pos_len: usize,
    k: usize,
    fwd_max_chunk: usize,
) -> Result<usize> {
    let total_draft = c
        .checked_mul(B)
        .context("DSpark draft_batch: c * B overflow")?;
    let init_ids_len = c
        .checked_mul(k.saturating_add(1))
        .context("DSpark draft_batch: c * (k + 1) overflow")?;
    let ck = c
        .checked_mul(k)
        .context("DSpark draft_batch: c * k overflow")?;
    ensure!(
        (2..=MAX_BATCH_DSPARK).contains(&c)
            && toks_len == c
            && pos_len == c
            && (1..=B).contains(&k)
            && ck <= BATCH_VERIFY_MAX_T
            && init_ids_len <= DSPARK_IDS_CAP
            && total_draft <= MTP_MAX_T
            && total_draft <= fwd_max_chunk,
        "DSpark draft_batch: bad shape c={c} toks={toks_len} pos={pos_len} k={k} \
         (init_ids={init_ids_len}/{DSPARK_IDS_CAP}, total_draft={total_draft}/min({MTP_MAX_T},{fwd_max_chunk}))"
    );
    Ok(total_draft)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_batch_shape_covers_c16_k5_ids_and_rejects_undersized_fwd_chunk() {
        // K2: c=16, k=5 requires 16 * 6 = 96 u32s in `self.ids` (previously only 80 allocated!).
        assert_eq!(DSPARK_IDS_CAP, 96);
        assert_eq!(validate_draft_batch_shape(16, 16, 16, 5, 128).unwrap(), 80);
        // Reject when `c * B` exceeds `fwd.attn_scratch.max_t` (e.g. max_chunk = 64, c=14 -> 70 > 64).
        assert!(
            validate_draft_batch_shape(14, 14, 14, 5, 64).is_err(),
            "total_draft > fwd_max_chunk must be rejected"
        );
        // Reject c > MAX_BATCH_DSPARK or k > B or c < 2.
        assert!(validate_draft_batch_shape(17, 17, 17, 4, 256).is_err());
        assert!(validate_draft_batch_shape(2, 2, 2, B + 1, 256).is_err());
        assert!(validate_draft_batch_shape(1, 1, 1, 4, 256).is_err());
    }
}
