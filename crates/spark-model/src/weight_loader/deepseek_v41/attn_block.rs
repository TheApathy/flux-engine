// SPDX-License-Identifier: AGPL-3.0-only

//! The DeepSeek-V4.1 attention sub-layer AROUND the sparse core: query/KV projections,
//! RoPE, window-ring write, inverse RoPE, and grouped output projection (matching the
//! external Python reference `Model.attention`), delegating compression, indexing, and
//! one-pass sparse attention to [`AttnCore`] (implemented in serving by
//! `crate::layers::deepseek_v41_attn::core::Dsv41SparseCore`).
//!
//! ```text
//! qr  = rmsnorm(wq_a x, q_norm)                    [T, 1280]
//! q   = rope(wq_b qr)                              [T, 64, 512]   (tail 64 dims)
//! kv  = rope(rmsnorm(wkv x, kv_norm))              [T, 512]       -> ring[pos % RING]
//! o   = CORE(q, ring, wpos, ...)                   [T, 64, 512]   (Dsv41SparseCore)
//! o   = inverse_rope(o)
//! out = wo_b(grouped wo_a(o))                      [T, 5120]
//! ```
//!
//! RoPE table per layer: `freqs_c` (YaRN) when `compress_ratio != 0`, else `freqs_w` —
//! i.e. layers 0 and 1 use the plain table. The query, the window kv AND the inverse
//! rotation of the output all use the layer's table at the ABSOLUTE position.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightStore;

use super::fwd::Tap;
use super::ops::{Fp8Linear, MM_TILE, Ops, RopeTable, bf16_tensor, bytemuck_i32, f32_tensor, prof};

/// Window ring slots. Must exceed `WINDOW` + longest prefill chunk (8320 unlocks 1-chunk 8K prefill).
pub const RING: usize = 8320;
/// Window ring slots for decoder layers (`L21..=39`) under `PrefillMode::Replay` (`256 >= 128 + 128`).
pub const DEC_RING: usize = 256;
pub const WINDOW: usize = 128;
pub const N_HEADS: usize = 64;
pub const HEAD_DIM: usize = 512;
pub const ROPE_DIM: usize = 64;
pub const Q_LORA: usize = 1280;
pub const O_GROUPS: usize = 8;
pub const O_LORA: usize = 1024;

/// `compress_ratios` for the 40 main layers.
pub fn compress_ratio(layer: usize) -> usize {
    match layer {
        0 | 1 => 0,
        2..=19 => 2,
        _ => 1,
    }
}

pub struct V41AttnWeights {
    pub layer: usize,
    pub wq_a: Fp8Linear,
    pub q_norm: DevicePtr,
    pub wq_b: Fp8Linear,
    pub wkv: Fp8Linear,
    pub kv_norm: DevicePtr,
    /// `[O_GROUPS * O_LORA, HEAD_DIM * N_HEADS / O_GROUPS]` = [8192, 4096]; group g is rows
    /// g*1024 .. (g+1)*1024.
    pub wo_a: Fp8Linear,
    pub wo_b: Fp8Linear,
    pub attn_sink: DevicePtr,
}

impl V41AttnWeights {
    pub fn load(store: &WeightStore, layer: usize, hidden: usize) -> Result<Self> {
        Self::load_prefixed(store, &format!("layers.{layer}.attn"), layer, hidden)
    }

    /// Same tensors under another prefix (the DSpark blocks: `mtp.{k}.attn`).
    pub fn load_prefixed(
        store: &WeightStore,
        p: &str,
        layer: usize,
        hidden: usize,
    ) -> Result<Self> {
        let grp_k = HEAD_DIM * N_HEADS / O_GROUPS;
        Ok(Self {
            layer,
            wq_a: Fp8Linear::load(store, &format!("{p}.wq_a"), Q_LORA, hidden)?,
            q_norm: bf16_tensor(store, &format!("{p}.q_norm.weight"), &[Q_LORA])?,
            wq_b: Fp8Linear::load(store, &format!("{p}.wq_b"), N_HEADS * HEAD_DIM, Q_LORA)?,
            wkv: Fp8Linear::load(store, &format!("{p}.wkv"), HEAD_DIM, hidden)?,
            kv_norm: bf16_tensor(store, &format!("{p}.kv_norm.weight"), &[HEAD_DIM])?,
            wo_a: Fp8Linear::load(store, &format!("{p}.wo_a"), O_GROUPS * O_LORA, grp_k)?,
            wo_b: Fp8Linear::load(store, &format!("{p}.wo_b"), hidden, O_GROUPS * O_LORA)?,
            attn_sink: f32_tensor(store, &format!("{p}.attn_sink"), &[N_HEADS])?,
        })
    }

    pub fn largest_weight(&self) -> usize {
        [self.wq_a, self.wq_b, self.wkv, self.wo_a, self.wo_b]
            .iter()
            .map(|w| w.n * w.k)
            .max()
            .unwrap_or(0)
    }
}

/// Scratch for the attention sub-layer, sized for `max_t` tokens.
pub struct AttnScratch {
    pub max_t: usize,
    pub qr: DevicePtr,
    pub q: DevicePtr,
    pub kv: DevicePtr,
    pub o: DevicePtr,
    pub o2: DevicePtr,
    /// `[T]` i32 absolute positions.
    pub pos: DevicePtr,
    /// `[T, WINDOW]` i32 window positions, -1 = none.
    pub wpos: DevicePtr,
    allocations: Vec<DevicePtr>,
}

impl AttnScratch {
    /// The device buffers this scratch allocated (for an owner that frees them on drop).
    pub fn allocations(&self) -> &[DevicePtr] {
        &self.allocations
    }

    pub fn new(gpu: &dyn GpuBackend, max_t: usize) -> Result<Self> {
        struct AllocGuard<'a> {
            gpu: &'a dyn GpuBackend,
            ptrs: Vec<DevicePtr>,
        }
        impl AllocGuard<'_> {
            fn alloc(&mut self, bytes: usize) -> Result<DevicePtr> {
                let p = self.gpu.alloc(bytes.max(256))?;
                self.ptrs.push(p);
                Ok(p)
            }
            fn disarm(mut self) -> Vec<DevicePtr> {
                std::mem::take(&mut self.ptrs)
            }
        }
        impl Drop for AllocGuard<'_> {
            fn drop(&mut self) {
                for p in self.ptrs.drain(..).rev() {
                    if let Err(e) = self.gpu.free(p) {
                        tracing::warn!("AttnScratch::new cleanup: freeing {:#x} failed: {e}", p.0);
                    }
                }
            }
        }

        let mut guard = AllocGuard {
            gpu,
            ptrs: Vec::new(),
        };
        let t = super::ops::tiled_rows(max_t);
        let s = Self {
            max_t,
            qr: guard.alloc(t * Q_LORA * 2)?,
            q: guard.alloc(t * N_HEADS * HEAD_DIM * 2)?,
            kv: guard.alloc(t * HEAD_DIM * 2)?,
            o: guard.alloc(t * N_HEADS * HEAD_DIM * 2)?,
            o2: guard.alloc(t * O_GROUPS * O_LORA * 2)?,
            pos: guard.alloc(t * 4)?,
            wpos: guard.alloc(t * WINDOW * 4)?,
            allocations: Vec::new(),
        };
        Ok(Self {
            allocations: guard.disarm(),
            ..s
        })
    }

    pub fn free(self, gpu: &dyn GpuBackend) -> Result<()> {
        for p in self.allocations {
            gpu.free(p)?;
        }
        Ok(())
    }
}

/// What the attention lane's side receives for one layer and one pass.
pub struct CoreArgs {
    pub layer: usize,
    /// Post-`attn_norm` input `[T, hidden]` bf16 (the compressor and indexer read it).
    pub x: DevicePtr,
    /// `[T, 1280]` bf16, rmsnorm'd q_lora.
    pub qr: DevicePtr,
    /// `[T, 64, 512]` bf16, RoPE'd.
    pub q: DevicePtr,
    /// This layer's window ring `[ring_len, 512]` bf16, ALREADY holding this chunk's kv.
    pub ring: DevicePtr,
    /// Number of slots in `ring` (`<= RING`; `DEC_RING = 256` on decoder layers in replay mode).
    pub ring_len: usize,
    /// `[T, 128]` i32 absolute window positions, -1 = none.
    pub wpos: DevicePtr,
    /// First position the ring genuinely holds for this pass (0, or P-128 in the replay).
    pub win_lo: usize,
    pub sink: DevicePtr,
    pub t: usize,
    pub start: usize,
    /// `[T, 64, 512]` bf16 out, BEFORE the inverse RoPE.
    pub out: DevicePtr,
}

/// What the attention lane's side receives for one layer of a batched multi-sequence decode or
/// speculative verify pass (`C >= 2`, `block_len >= 1` contiguous tokens per sequence, total rows
/// `C * block_len <= DECODE_MAX_T`).
pub struct CoreBatchArgs<'a> {
    pub layer: usize,
    /// Post-`attn_norm` input `[C * block_len, hidden]` bf16.
    pub x: DevicePtr,
    /// `[C * block_len, 1280]` bf16, rmsnorm'd `q_lora`.
    pub qr: DevicePtr,
    /// `[C * block_len, 64, 512]` bf16, RoPE'd at per-sequence positions.
    pub q: DevicePtr,
    /// Per-sequence window rings `[ring_len, 512]` bf16 for `layer`, already holding each seq's new kv.
    pub rings: &'a [DevicePtr],
    /// Number of slots in each ring in `rings` (`<= RING`).
    pub ring_len: usize,
    /// `[C * block_len, 128]` i32 absolute window positions, -1 = none.
    pub wpos: DevicePtr,
    /// First position each ring genuinely holds for this pass (0 in decode/verify).
    pub win_lo: usize,
    pub sink: DevicePtr,
    /// Unique `V41Seq::id` for each sequence in the batch.
    pub seq_ids: &'a [u64],
    /// Starting absolute position for each sequence in the batch (`starts[b]..starts[b]+block_len`).
    pub starts: &'a [usize],
    /// Contiguous tokens per sequence (`1` for plain batched decode, `k + 1` for batched verify).
    pub block_len: usize,
    /// `[C * block_len, 64, 512]` bf16 out, BEFORE inverse RoPE.
    pub out: DevicePtr,
}

/// Sparse attention core for one layer: compress (kv-source) -> index (index-source)
/// -> sparse attention (every layer). Implemented in serving on
/// `crate::layers::deepseek_v41_attn::core::Dsv41SparseCore`; fed from a capture in
/// offline drivers.
pub trait AttnCore {
    fn run(&self, ops: &Ops, a: &CoreArgs) -> Result<()>;

    /// Batched multi-sequence decode (`C = 2..=8`, one token per sequence at independent positions).
    fn run_batch(&self, _ops: &Ops, _a: &CoreBatchArgs<'_>) -> Result<()> {
        anyhow::bail!("this attention core does not support batched multi-sequence decode")
    }

    /// Dump the core's internal state for `layer` after `run` (e.g. the index top-k) when
    /// `tap` is enabled. Default: nothing.
    fn taps(&self, _ops: &Ops, _tap: &Tap, _layer: usize, _t: usize) -> Result<()> {
        Ok(())
    }
}

/// `[T, 128]` window positions: `pos - 127 .. pos`, -1 below 0 (matching the external
/// Python reference's `_window_positions`). `win_lo` is applied by the kernel as a mask,
/// not here — this matches the reference, which taps `wpos` before masking.
pub fn window_positions(start: usize, t: usize) -> Vec<i32> {
    let mut v = Vec::with_capacity(t * WINDOW);
    for i in 0..t {
        let p = (start + i) as i64;
        for j in 0..WINDOW {
            let q = p - (WINDOW as i64 - 1) + j as i64;
            v.push(if q >= 0 { q as i32 } else { -1 });
        }
    }
    v
}

/// Whether [`attention_with_positions`] should upload `s.pos` / `s.wpos` or reuse buffers
/// already populated once at the start of a multi-layer prefill or decode pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SinglePositions {
    /// Build and upload `s.pos` and `s.wpos` for this layer call.
    Upload,
    /// `s.pos` and `s.wpos` were already uploaded via [`upload_single_positions`].
    Preloaded,
}

/// Builds and uploads single-sequence absolute positions (`s.pos`) and sliding-window indices
/// (`s.wpos`) once before a multi-layer encoder/replay/eager pass.
///
/// # Errors
/// Returns an error if `t` exceeds scratch or ring capacity, `start + t` exceeds `rope_positions`,
/// or GPU upload fails.
pub fn upload_single_positions(
    ops: &Ops,
    s: &AttnScratch,
    start: usize,
    t: usize,
    rope_positions: usize,
) -> Result<()> {
    ensure!(
        t <= s.max_t && t <= RING - WINDOW,
        "attention: chunk {t} too large"
    );
    ensure!(
        start + t <= rope_positions,
        "attention: position {} past the RoPE table",
        start + t
    );
    let pos: Vec<i32> = (start..start + t).map(|p| p as i32).collect();
    ops.gpu
        .copy_h2d_async(bytemuck_i32(&pos), s.pos, ops.stream)?;
    let wpos = window_positions(start, t);
    ops.gpu
        .copy_h2d_async(bytemuck_i32(&wpos), s.wpos, ops.stream)?;
    Ok(())
}

/// One attention sub-layer. `ring` is this sequence's ring for `w.layer`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ops: &Ops,
    w: &V41AttnWeights,
    s: &AttnScratch,
    wscratch: DevicePtr,
    rope: &RopeTable,
    ring: DevicePtr,
    x: DevicePtr,
    out: DevicePtr,
    t: usize,
    start: usize,
    win_lo: usize,
    norm_eps: f32,
    core: &dyn AttnCore,
    tap: &Tap,
) -> Result<()> {
    attention_with_positions_and_ring_len(
        ops,
        w,
        s,
        wscratch,
        rope,
        ring,
        RING,
        SinglePositions::Upload,
        x,
        out,
        t,
        start,
        win_lo,
        norm_eps,
        core,
        tap,
    )
}

/// Like [`attention`], with caller-selected position upload behavior via [`SinglePositions`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors attention with explicit SinglePositions policy"
)]
pub fn attention_with_positions(
    ops: &Ops,
    w: &V41AttnWeights,
    s: &AttnScratch,
    wscratch: DevicePtr,
    rope: &RopeTable,
    ring: DevicePtr,
    positions: SinglePositions,
    x: DevicePtr,
    out: DevicePtr,
    t: usize,
    start: usize,
    win_lo: usize,
    norm_eps: f32,
    core: &dyn AttnCore,
    tap: &Tap,
) -> Result<()> {
    attention_with_positions_and_ring_len(
        ops, w, s, wscratch, rope, ring, RING, positions, x, out, t, start, win_lo, norm_eps, core,
        tap,
    )
}

/// Like [`attention_with_positions`], parameterized by per-layer window ring capacity `ring_len`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors attention_with_positions with per-layer ring_len"
)]
pub fn attention_with_positions_and_ring_len(
    ops: &Ops,
    w: &V41AttnWeights,
    s: &AttnScratch,
    wscratch: DevicePtr,
    rope: &RopeTable,
    ring: DevicePtr,
    ring_len: usize,
    positions: SinglePositions,
    x: DevicePtr,
    out: DevicePtr,
    t: usize,
    start: usize,
    win_lo: usize,
    norm_eps: f32,
    core: &dyn AttnCore,
    tap: &Tap,
) -> Result<()> {
    ensure!(
        (WINDOW..=RING).contains(&ring_len) && t <= s.max_t && t <= ring_len - WINDOW,
        "attention: chunk {t} too large for ring_len {ring_len}"
    );
    ensure!(
        start + t <= rope.positions,
        "attention: position {} past the RoPE table",
        start + t
    );
    let l = w.layer;
    let gpu = ops.gpu;
    let dstart = super::ops::graph_start();
    if let Some(ds) = dstart {
        // Graph mode: positions from the device start (identical values, no host upload).
        ops.decode_positions(ds, s.pos, s.wpos, t, WINDOW)?;
    } else if positions == SinglePositions::Upload {
        upload_single_positions(ops, s, start, t, rope.positions)?;
    }

    // `wq_a` and `wkv` share the exact same BF16 activation `x[t, 5120]`; quantize `x` once
    // into OCP MXFP8 during prefill and reuse across both projections.
    ops.linear_fp8_pair_shared_x(x, &w.wq_a, s.qr, &w.wkv, s.kv, wscratch, t)?;
    ops.rmsnorm(s.qr, w.q_norm, s.qr, t, Q_LORA, norm_eps)?;
    tap.bf16(ops, "qr", l, s.qr, &[t, Q_LORA])?;
    ops.linear_fp8_tiled(s.qr, &w.wq_b, wscratch, s.q, t)?;
    ops.rope_tail(s.q, s.pos, rope, t, N_HEADS, HEAD_DIM, false)?;
    tap.bf16(ops, "q", l, s.q, &[t, N_HEADS, HEAD_DIM])?;

    ops.rmsnorm(s.kv, w.kv_norm, s.kv, t, HEAD_DIM, norm_eps)?;
    ops.rope_tail(s.kv, s.pos, rope, t, 1, HEAD_DIM, false)?;
    tap.bf16(ops, "kv_new", l, s.kv, &[t, HEAD_DIM])?;
    // ring[pos % ring_len] = kv — at most two contiguous runs.
    if let Some(ds) = dstart {
        ops.ring_write(s.kv, ring, ds, t, ring_len, HEAD_DIM)?;
    } else {
        let row = HEAD_DIM * 2;
        let first = start % ring_len;
        let n1 = t.min(ring_len - first);
        gpu.copy_d2d_async(s.kv, ring.offset(first * row), n1 * row, ops.stream)?;
        if n1 < t {
            gpu.copy_d2d_async(s.kv.offset(n1 * row), ring, (t - n1) * row, ops.stream)?;
        }
    }

    prof(ops, "attention/core", || {
        core.run(
            ops,
            &CoreArgs {
                layer: l,
                x,
                qr: s.qr,
                q: s.q,
                ring,
                ring_len,
                wpos: s.wpos,
                win_lo,
                sink: w.attn_sink,
                t,
                start,
                out: s.o,
            },
        )
    })?;
    if tap.enabled() {
        core.taps(ops, tap, l, t)?;
    }
    tap.bf16(
        ops,
        "attn_o_pre_inverse_rope",
        l,
        s.o,
        &[t, N_HEADS, HEAD_DIM],
    )?;
    attn_output(ops, w, s, wscratch, rope, t, out, tap)
}

/// Whether [`attention_batch_with_positions`] should upload `s.pos` / `s.wpos` or reuse buffers
/// already populated once at the start of a multi-layer batched step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchPositions {
    /// Build and upload `s.pos` and `s.wpos` for this layer call.
    Upload,
    /// `s.pos` and `s.wpos` were already uploaded via [`upload_batch_positions`].
    Preloaded,
}

/// Builds and uploads batched absolute positions (`s.pos`) and sliding-window indices (`s.wpos`)
/// once before a 40-layer batched decode/verify loop.
///
/// # Errors
/// Returns an error if any sequence position exceeds `rope_positions`, overflows `i32`, or fails
/// GPU upload.
pub fn upload_batch_positions(
    ops: &Ops,
    s: &AttnScratch,
    starts: &[usize],
    block_len: usize,
    rope_positions: usize,
) -> Result<()> {
    let total_t = starts.len() * block_len;
    ensure!(
        !starts.is_empty() && block_len >= 1 && total_t <= s.max_t && total_t <= RING - WINDOW,
        "upload_batch_positions: invalid shape batch={} block_len={block_len} total_t={total_t}",
        starts.len()
    );
    let mut pos = Vec::with_capacity(total_t);
    let mut wpos = Vec::with_capacity(total_t * WINDOW);
    for &start in starts {
        ensure!(
            start + block_len <= rope_positions,
            "attention_batch: position {} past the RoPE table ({rope_positions})",
            start + block_len,
        );
        for i in 0..block_len {
            let abs_pos = start + i;
            pos.push(i32::try_from(abs_pos)?);
            let p = abs_pos as i64;
            for j in 0..WINDOW {
                let q = p - (WINDOW as i64 - 1) + j as i64;
                wpos.push(if q >= 0 { q as i32 } else { -1 });
            }
        }
    }
    ops.gpu
        .copy_h2d_async(bytemuck_i32(&pos), s.pos, ops.stream)?;
    ops.gpu
        .copy_h2d_async(bytemuck_i32(&wpos), s.wpos, ops.stream)?;
    Ok(())
}

/// Batched multi-sequence attention sub-layer for eager decode (`block_len = 1`) and batched
/// DSpark speculative verify (`block_len = k + 1`). All dense projections (`wq_a`, `wq_b`,
/// `wkv`, grouped `wo_a`, `wo_b`) read weights once across all `C * block_len` rows.
#[allow(clippy::too_many_arguments)]
pub fn attention_batch(
    ops: &Ops,
    w: &V41AttnWeights,
    s: &AttnScratch,
    wscratch: DevicePtr,
    rope: &RopeTable,
    rings: &[DevicePtr],
    seq_ids: &[u64],
    starts: &[usize],
    block_len: usize,
    x: DevicePtr,
    out: DevicePtr,
    norm_eps: f32,
    core: &dyn AttnCore,
    tap: &Tap,
) -> Result<()> {
    attention_batch_with_positions(
        ops,
        w,
        s,
        wscratch,
        rope,
        rings,
        seq_ids,
        starts,
        block_len,
        BatchPositions::Upload,
        x,
        out,
        norm_eps,
        core,
        tap,
    )
}

/// Like [`attention_batch`], with caller-selected position upload behavior via [`BatchPositions`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors attention_batch with explicit BatchPositions policy"
)]
pub fn attention_batch_with_positions(
    ops: &Ops,
    w: &V41AttnWeights,
    s: &AttnScratch,
    wscratch: DevicePtr,
    rope: &RopeTable,
    rings: &[DevicePtr],
    seq_ids: &[u64],
    starts: &[usize],
    block_len: usize,
    positions: BatchPositions,
    x: DevicePtr,
    out: DevicePtr,
    norm_eps: f32,
    core: &dyn AttnCore,
    tap: &Tap,
) -> Result<()> {
    attention_batch_with_positions_and_ring_len(
        ops, w, s, wscratch, rope, rings, RING, seq_ids, starts, block_len, positions, x, out,
        norm_eps, core, tap,
    )
}

/// Like [`attention_batch_with_positions`], parameterized by per-layer window ring capacity `ring_len`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors attention_batch_with_positions with per-layer ring_len"
)]
pub fn attention_batch_with_positions_and_ring_len(
    ops: &Ops,
    w: &V41AttnWeights,
    s: &AttnScratch,
    wscratch: DevicePtr,
    rope: &RopeTable,
    rings: &[DevicePtr],
    ring_len: usize,
    seq_ids: &[u64],
    starts: &[usize],
    block_len: usize,
    positions: BatchPositions,
    x: DevicePtr,
    out: DevicePtr,
    norm_eps: f32,
    core: &dyn AttnCore,
    tap: &Tap,
) -> Result<()> {
    let batch = rings.len();
    ensure!(
        batch >= 1 && batch == starts.len() && batch == seq_ids.len() && block_len >= 1,
        "attention_batch: mismatched batch lengths rings={batch} starts={} seq_ids={} block_len={block_len}",
        starts.len(),
        seq_ids.len()
    );
    let total_t = batch * block_len;
    ensure!(
        (WINDOW..=RING).contains(&ring_len) && block_len <= ring_len - WINDOW && total_t <= s.max_t,
        "attention_batch: total rows {total_t} / block_len {block_len} too large for ring_len {ring_len}"
    );
    if positions == BatchPositions::Upload {
        upload_batch_positions(ops, s, starts, block_len, rope.positions)?;
    }
    let l = w.layer;
    let gpu = ops.gpu;

    ops.linear_fp8_tiled(x, &w.wq_a, wscratch, s.qr, total_t)?;
    ops.rmsnorm(s.qr, w.q_norm, s.qr, total_t, Q_LORA, norm_eps)?;
    ops.linear_fp8_tiled(s.qr, &w.wq_b, wscratch, s.q, total_t)?;
    ops.rope_tail(s.q, s.pos, rope, total_t, N_HEADS, HEAD_DIM, false)?;

    ops.linear_fp8_tiled(x, &w.wkv, wscratch, s.kv, total_t)?;
    ops.rmsnorm(s.kv, w.kv_norm, s.kv, total_t, HEAD_DIM, norm_eps)?;
    ops.rope_tail(s.kv, s.pos, rope, total_t, 1, HEAD_DIM, false)?;

    let row_bytes = HEAD_DIM * 2;
    for (b, (&ring, &start)) in rings.iter().zip(starts).enumerate() {
        let src_base = s.kv.offset(b * block_len * row_bytes);
        let first = start % ring_len;
        let n1 = block_len.min(ring_len - first);
        gpu.copy_d2d_async(
            src_base,
            ring.offset(first * row_bytes),
            n1 * row_bytes,
            ops.stream,
        )?;
        if n1 < block_len {
            gpu.copy_d2d_async(
                src_base.offset(n1 * row_bytes),
                ring,
                (block_len - n1) * row_bytes,
                ops.stream,
            )?;
        }
    }

    prof(ops, "attention/core", || {
        core.run_batch(
            ops,
            &CoreBatchArgs {
                layer: l,
                x,
                qr: s.qr,
                q: s.q,
                rings,
                ring_len,
                wpos: s.wpos,
                win_lo: 0,
                sink: w.attn_sink,
                seq_ids,
                starts,
                block_len,
                out: s.o,
            },
        )
    })?;
    attn_output(ops, w, s, wscratch, rope, total_t, out, tap)
}

/// The attention sub-layer AFTER the core: inverse RoPE of `s.o` (positions in `s.pos`), the
/// grouped `wo_a`, then `wo_b` into `out`. Shared by the main layers and the DSpark draft blocks.
#[allow(clippy::too_many_arguments)]
pub fn attn_output(
    ops: &Ops,
    w: &V41AttnWeights,
    s: &AttnScratch,
    wscratch: DevicePtr,
    rope: &RopeTable,
    t: usize,
    out: DevicePtr,
    tap: &Tap,
) -> Result<()> {
    let l = w.layer;
    ops.rope_tail(s.o, s.pos, rope, t, N_HEADS, HEAD_DIM, true)?;
    tap.bf16(
        ops,
        "attn_o_post_inverse_rope",
        l,
        s.o,
        &[t, N_HEADS, HEAD_DIM],
    )?;

    // grouped wo_a: o [T, 8, 4096] -> o2 [T, 8, 1024], group g uses wo_a rows g*1024..
    let grp_k = HEAD_DIM * N_HEADS / O_GROUPS;
    let decode = super::ops::decode_pass();
    if t == 1 && decode && ops.k.fp8_gemv_m1.is_some() {
        // One grouped fp8 GEMV: output row n reads activation group n / 1024.
        ops.fp8_gemv_m1(s.o, &w.wo_a, s.o2, O_LORA, grp_k)?;
        return ops.linear_fp8_tiled(s.o2, &w.wo_b, wscratch, out, t);
    }
    if t <= super::ops::BATCH_VERIFY_MAX_T && decode && ops.k.fp8_gemv_m8.is_some() {
        ops.fp8_gemv_rows(
            s.o,
            N_HEADS * HEAD_DIM,
            &w.wo_a,
            s.o2,
            O_GROUPS * O_LORA,
            t,
            O_LORA,
            grp_k,
        )?;
        return ops.linear_fp8_tiled(s.o2, &w.wo_b, wscratch, out, t);
    }
    // Grouped `wo_a`: on NVFP4 spine weights during prefill, convert directly NVFP4 -> MXFP8
    // per group to skip the 64 MiB BF16 dequant round-trip; otherwise dequantize once and
    // dispatch `linear_bf16_policy` / `linear_bf16_tiled` per group.
    if !ops.try_linear_nvfp4_mxfp8_grouped(
        s.o,
        N_HEADS * HEAD_DIM,
        &w.wo_a,
        s.o2,
        O_GROUPS * O_LORA,
        t,
        O_GROUPS,
        O_LORA,
        grp_k,
        wscratch,
    )? {
        prof(ops, "dense/dequant", || ops.dequant(&w.wo_a, wscratch))?;
        let grouped = |x: DevicePtr,
                       lda: usize,
                       wt: DevicePtr,
                       o: DevicePtr,
                       ldc: usize,
                       m: usize,
                       n: usize,
                       k: usize| {
            if m > MM_TILE && !super::ops::fp8_force_rowtile() {
                ops.linear_bf16_policy(x, lda, wt, o, ldc, m, n, k)
            } else {
                ops.linear_bf16_tiled(x, lda, wt, o, ldc, m, n, k)
            }
        };
        for g in 0..O_GROUPS {
            grouped(
                s.o.offset(g * grp_k * 2),
                N_HEADS * HEAD_DIM,
                wscratch.offset(g * O_LORA * grp_k * 2),
                s.o2.offset(g * O_LORA * 2),
                O_GROUPS * O_LORA,
                t,
                O_LORA,
                grp_k,
            )?;
        }
    }
    ops.linear_fp8_tiled(s.o2, &w.wo_b, wscratch, out, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Window positions: the newest slot is the query itself; below 0 is -1.
    #[test]
    fn window_positions_match_the_reference_shape() {
        let w = window_positions(0, 2);
        assert_eq!(w.len(), 2 * WINDOW);
        assert_eq!(w[WINDOW - 1], 0, "token 0 sees itself in the last slot");
        assert!(w[..WINDOW - 1].iter().all(|&p| p == -1));
        let w = window_positions(1000, 1);
        assert_eq!(w[0], 1000 - 127);
        assert_eq!(w[WINDOW - 1], 1000);
    }

    #[test]
    fn ratios_follow_the_config() {
        assert_eq!(compress_ratio(0), 0);
        assert_eq!(compress_ratio(1), 0);
        assert_eq!(compress_ratio(2), 2);
        assert_eq!(compress_ratio(19), 2);
        assert_eq!(compress_ratio(20), 1);
        assert_eq!(compress_ratio(39), 1);
    }
}
