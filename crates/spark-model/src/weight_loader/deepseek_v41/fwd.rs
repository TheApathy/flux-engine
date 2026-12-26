// SPDX-License-Identifier: AGPL-3.0-only

//! The DeepSeek-V4.1 block forward: the hyper-connection (mHC) residual stream,
//! norms, engram injection, shared expert, and combine.
//!
//! Mirrors the external Python reference's `Model.block` line for line. The key invariant is
//! the **shifted `pre`**: the attention sub-layer collapses the stream with the `pre_mix` that
//! the PREVIOUS block's FFN side produced, and the FFN sub-layer collapses with THIS block's
//! attention-side `pre`. `hc_mixes` is computed on the stream as it stands before each
//! sub-layer, but its `pre` is consumed one sub-layer later:
//!
//! ```text
//! attn_pre, attn_post, attn_comb = hc_mixes(h, hc_attn)
//! h = hc_post(attn(rmsnorm(hc_pre(h, pre_mix))),  h, attn_post, attn_comb)
//! ffn_pre,  ffn_post,  ffn_comb  = hc_mixes(h, hc_ffn)
//! h = hc_post(moe(rmsnorm(hc_pre(h, attn_pre))),  h, ffn_post,  ffn_comb)
//! pre_mix = ffn_pre
//! ```
//!
//! Using each sub-layer's own `pre` runs without error but computes a different model, so V4.1
//! keeps this shifted-`pre` wiring explicit via [`BlockControl::None`].

use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightStore;

use super::ops::{Fp8Linear, HcParams, Ops, bf16_tensor, decode_pass, prof, profile};

/// Model constants the block needs. Read from `ModelConfig` by the caller; kept as a plain
/// struct so the forward cannot silently read a field that means something else for V4.
#[derive(Clone, Copy, Debug)]
pub struct V41Dims {
    pub hidden: usize,
    pub hc: usize,
    pub moe_inter: usize,
    pub norm_eps: f32,
    pub hc_eps: f32,
    pub sinkhorn_iters: u32,
    pub swiglu_limit: f32,
}

impl V41Dims {
    pub fn from_config(c: &atlas_core::config::ModelConfig) -> Result<Self> {
        let d = Self {
            hidden: c.hidden_size,
            hc: 4,
            moe_inter: c.moe_intermediate_size,
            norm_eps: c.rms_norm_eps as f32,
            hc_eps: 1e-6,
            sinkhorn_iters: 20,
            swiglu_limit: 10.0,
        };
        ensure!(
            d.hidden == 5120 && d.moe_inter == 2304,
            "unexpected V4.1 dims {d:?}"
        );
        Ok(d)
    }
}

/// The FP8 always-on shared expert (`ffn.shared_experts.w{1,2,3}`, block-32 UE8M0).
pub struct SharedExpert {
    pub w1: Fp8Linear,
    pub w2: Fp8Linear,
    pub w3: Fp8Linear,
}

impl SharedExpert {
    pub fn load(store: &WeightStore, layer: usize, dims: &V41Dims) -> Result<Self> {
        Self::load_prefixed(store, &format!("layers.{layer}.ffn.shared_experts"), dims)
    }

    /// Same tensors under another prefix (the DSpark blocks: `mtp.{k}.ffn.shared_experts`).
    pub fn load_prefixed(store: &WeightStore, p: &str, dims: &V41Dims) -> Result<Self> {
        Ok(Self {
            w1: Fp8Linear::load(store, &format!("{p}.w1"), dims.moe_inter, dims.hidden)?,
            w2: Fp8Linear::load(store, &format!("{p}.w2"), dims.hidden, dims.moe_inter)?,
            w3: Fp8Linear::load(store, &format!("{p}.w3"), dims.moe_inter, dims.hidden)?,
        })
    }

    /// External Python reference `expert_ffn`: `out = w2(bf16(silu(clamp(w1 y)) * clamp(w3 y)))`.
    pub fn forward(
        &self,
        ops: &Ops,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
        s: &PassScratch,
        dims: &V41Dims,
    ) -> Result<()> {
        self.forward_with(ops, y, out, t, s, dims, s.wscratch)
    }

    /// [`SharedExpert::forward`] with an explicit dequant scratch (the side stream's).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with(
        &self,
        ops: &Ops,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
        s: &PassScratch,
        dims: &V41Dims,
        wscratch: DevicePtr,
    ) -> Result<()> {
        if !ops.nvfp4_shared_swiglu(y, &self.w1, &self.w3, s.act, t, dims.swiglu_limit)? {
            let n = t * dims.moe_inter;
            ops.linear_fp8_pair_shared_x(y, &self.w1, s.gate, &self.w3, s.up, wscratch, t)?;
            ops.swiglu(s.gate, s.up, s.act, n, dims.swiglu_limit)?;
        }
        ops.linear_fp8_tiled(s.act, &self.w2, wscratch, out, t)
    }
}

/// The engram projection of layers 1 and 14 (`layers.N.engram.{wkv, q_weight, k_weight}`).
/// The ~95 GB table itself is gathered by the engram lane; this is what consumes the rows.
pub struct EngramProj {
    pub wkv: Fp8Linear,
    /// `q_weight.float() * k_weight.float()`, fp32 `[hc, hidden]`, formed once at load.
    pub weight: DevicePtr,
}

pub const ENGRAM_ROW_WIDTH: usize = 24 * 256;

impl EngramProj {
    pub fn load(store: &WeightStore, layer: usize, dims: &V41Dims, ops: &Ops) -> Result<Self> {
        let p = format!("layers.{layer}.engram");
        let wkv = Fp8Linear::load(
            store,
            &format!("{p}.wkv"),
            (dims.hc + 1) * dims.hidden,
            ENGRAM_ROW_WIDTH,
        )?;
        let n = dims.hc * dims.hidden;
        let q = bf16_tensor(store, &format!("{p}.q_weight"), &[dims.hc, dims.hidden])?;
        let k = bf16_tensor(store, &format!("{p}.k_weight"), &[dims.hc, dims.hidden])?;
        let weight = ops.gpu.alloc(n * 4)?;
        if let Err(e) = ops
            .mul_bf16_to_f32(q, k, weight, n)
            .and_then(|()| ops.gpu.synchronize(ops.stream))
        {
            if let Err(fe) = ops.gpu.free(weight) {
                tracing::warn!(
                    "EngramProj::load cleanup: freeing {:#x} failed: {fe}",
                    weight.0
                );
            }
            return Err(e);
        }
        Ok(Self { wkv, weight })
    }

    /// External Python reference `engram_forward(h, rows)` with the dead-head mask applied first,
    /// in place on `h`. `rows` is f32 `[t, 24, 256]` (PRE-mask, as the gather seam returns it);
    /// `dead` is u8 `[t, 24]` or NULL for "no dead heads".
    pub fn forward(
        &self,
        ops: &Ops,
        h: DevicePtr,
        rows: DevicePtr,
        dead: DevicePtr,
        t: usize,
        s: &PassScratch,
        dims: &V41Dims,
    ) -> Result<()> {
        // Engram mutates `h` in place, invalidating any precomputed next-layer mHC `rs`.
        *s.hc_rs_valid.lock().expect("hc_rs_valid") = None;
        ops.engram_rows_bf16(rows, dead, s.engram_rows_bf16, t * ENGRAM_ROW_WIDTH)?;
        ops.linear_fp8_tiled_capped(
            s.engram_rows_bf16,
            &self.wkv,
            s.wscratch,
            s.wscratch_bytes,
            s.engram_kv,
            t,
        )?;
        ops.engram_gate(
            h,
            s.engram_kv,
            self.weight,
            t,
            dims.hc,
            dims.hidden,
            dims.norm_eps,
        )
    }
}

/// Per-layer weights of the glue this module owns.
pub struct V41BlockWeights {
    pub layer: usize,
    pub attn_norm: DevicePtr,
    pub ffn_norm: DevicePtr,
    pub hc_attn: HcParams,
    pub hc_ffn: HcParams,
    pub shared: SharedExpert,
    pub engram: Option<EngramProj>,
}

impl V41BlockWeights {
    pub fn load(store: &WeightStore, layer: usize, dims: &V41Dims, ops: &Ops) -> Result<Self> {
        let lp = format!("layers.{layer}");
        Ok(Self {
            layer,
            attn_norm: bf16_tensor(store, &format!("{lp}.attn_norm.weight"), &[dims.hidden])?,
            ffn_norm: bf16_tensor(store, &format!("{lp}.ffn_norm.weight"), &[dims.hidden])?,
            hc_attn: HcParams::load(store, &format!("{lp}.hc_attn"), dims.hc, dims.hidden)?,
            hc_ffn: HcParams::load(store, &format!("{lp}.hc_ffn"), dims.hc, dims.hidden)?,
            shared: SharedExpert::load(store, layer, dims)?,
            engram: if super::seams::ENGRAM_LAYERS.contains(&layer) {
                Some(EngramProj::load(store, layer, dims, ops)?)
            } else {
                None
            },
        })
    }
}

/// Scratch for one pass of up to `max_t` tokens. Allocated once, reused by every layer.
pub struct PassScratch {
    pub max_t: usize,
    /// The mHC stream `[T, hc, hidden]` bf16 — the model's residual. Persistent across layers.
    pub h: DevicePtr,
    /// `[T, hc]` f32 — the `pre` the next attention sub-layer collapses with.
    pub pre_mix: DevicePtr,
    pub attn_pre: DevicePtr,
    pub attn_post: DevicePtr,
    pub attn_comb: DevicePtr,
    pub ffn_pre: DevicePtr,
    pub ffn_post: DevicePtr,
    pub ffn_comb: DevicePtr,
    /// `[T, hidden]` bf16: the collapsed + normed sub-layer input.
    pub x: DevicePtr,
    /// `[T, hidden]` bf16: a sub-layer's output.
    pub y: DevicePtr,
    /// `[T, hidden]` bf16: the routed and shared expert outputs.
    pub routed: DevicePtr,
    pub shared: DevicePtr,
    /// `[T, moe_inter]` bf16.
    pub gate: DevicePtr,
    pub up: DevicePtr,
    pub act: DevicePtr,
    /// `[T, 24, 256]` f32 rows from the gather, and their bf16 `[T, 6144]` form.
    pub engram_rows: DevicePtr,
    pub engram_rows_bf16: DevicePtr,
    /// `[T, (hc+1) * hidden]` bf16.
    pub engram_kv: DevicePtr,
    /// `[T, 24]` u8 dead-head mask.
    pub engram_dead: DevicePtr,
    /// Transient bf16 copy of one FP8 weight; sized for the largest (engram wkv).
    pub wscratch: DevicePtr,
    pub wscratch_bytes: usize,
    /// Optional 80 MiB transient MXFP8 scratch (`E4M3` + `128x4` UE8M0 scales) for SM120+
    /// `cublaslt::mxfp8_gemm_block_scaled` prefill dense GEMMs (`ATLAS_DSV41_PREFILL_MXFP8`).
    pub mxfp8_scratch: Option<(DevicePtr, usize)>,
    /// The split hc_mixes' per-token partials (`ops::HC_RAW_BYTES`). Owned HERE, not by the
    /// Copy kernel table, so it is freed with the rest of the scratch.
    pub hc_raw: DevicePtr,
    /// Precomputed `[T]` f32 `rsqrt(mean(h^2)+eps)` written by `dsv41_hc_add_post_ssq` at the end
    /// of layer `L` and consumed by layer `L+1`'s `hc_gemm` on non-engram boundaries.
    pub hc_rs_next: DevicePtr,
    /// Tracks `(expected_layer, t, start)` for which `hc_rs_next` holds valid `rsqrt(mean(h^2)+eps)`.
    hc_rs_valid: Mutex<Option<(usize, usize, usize)>>,
    /// [`SHARED_OVERLAP_ENV`]: the shared expert runs on this side stream, concurrently with
    /// the routed MoE on the main stream.
    pub side: Option<SideStream>,
    allocations: Vec<DevicePtr>,
}

/// `ATLAS_DSV41_SHARED_OVERLAP=1`: prefill passes run the shared expert on a side stream,
/// overlapped with the routed MoE (same kernels, same inputs: bit-identical).
pub const SHARED_OVERLAP_ENV: &str = "ATLAS_DSV41_SHARED_OVERLAP";

/// A second stream with its own dequant scratch and cuBLASLt workspace, plus the fork/join
/// events. The stream and events live for the process (the backend has no destroy_stream).
#[derive(Clone, Copy, Debug)]
pub struct SideStream {
    pub stream: u64,
    pub fork: u64,
    pub join: u64,
    /// bf16 dequant scratch for the shared expert's weights.
    pub wscratch: DevicePtr,
}

impl PassScratch {
    /// The device buffers this scratch allocated (for an owner that frees them on drop).
    pub fn allocations(&self) -> &[DevicePtr] {
        &self.allocations
    }

    pub fn new(
        gpu: &dyn GpuBackend,
        dims: &V41Dims,
        max_t: usize,
        largest_fp8_weight: usize,
    ) -> Result<Self> {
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
                        tracing::warn!("PassScratch::new cleanup: freeing {:#x} failed: {e}", p.0);
                    }
                }
            }
        }

        let mut guard = AllocGuard {
            gpu,
            ptrs: Vec::new(),
        };
        let (d, hc) = (dims.hidden, dims.hc);
        // Every activation buffer holds whole MM_TILE tiles (see ops::tiled_rows).
        let t = super::ops::tiled_rows(max_t);
        let s = Self {
            max_t,
            h: guard.alloc(t * hc * d * 2)?,
            pre_mix: guard.alloc(t * hc * 4)?,
            attn_pre: guard.alloc(t * hc * 4)?,
            attn_post: guard.alloc(t * hc * 4)?,
            attn_comb: guard.alloc(t * hc * hc * 4)?,
            ffn_pre: guard.alloc(t * hc * 4)?,
            ffn_post: guard.alloc(t * hc * 4)?,
            ffn_comb: guard.alloc(t * hc * hc * 4)?,
            x: guard.alloc(t * d * 2)?,
            y: guard.alloc(t * d * 2)?,
            routed: guard.alloc(t * d * 2)?,
            shared: guard.alloc(t * d * 2)?,
            gate: guard.alloc(t * dims.moe_inter * 2)?,
            up: guard.alloc(t * dims.moe_inter * 2)?,
            act: guard.alloc(t * dims.moe_inter * 2)?,
            engram_rows: guard.alloc(t * ENGRAM_ROW_WIDTH * 4)?,
            engram_rows_bf16: guard.alloc(t * ENGRAM_ROW_WIDTH * 2)?,
            engram_kv: guard.alloc(t * (hc + 1) * d * 2)?,
            engram_dead: guard.alloc(t * 24)?,
            wscratch: guard.alloc(largest_fp8_weight * 2)?,
            hc_raw: guard.alloc(super::ops::HC_RAW_BYTES)?,
            hc_rs_next: guard.alloc(t * 4)?,
            hc_rs_valid: Mutex::new(None),
            wscratch_bytes: largest_fp8_weight * 2,
            mxfp8_scratch: if super::ops::prefill_mxfp8_enabled()
                && gpu.compute_capability().is_some_and(|(maj, _)| maj >= 12)
            {
                const MXFP8_SCRATCH_BYTES: usize = 80 * 1024 * 1024;
                Some((guard.alloc(MXFP8_SCRATCH_BYTES)?, MXFP8_SCRATCH_BYTES))
            } else {
                None
            },
            side: if std::env::var(SHARED_OVERLAP_ENV).as_deref() == Ok("1") {
                let stream = gpu.create_stream()?;
                spark_runtime::cublaslt::register_stream_workspace(stream)?;
                Some(SideStream {
                    stream,
                    fork: gpu.create_event()?,
                    join: gpu.create_event()?,
                    wscratch: guard.alloc(dims.moe_inter * d * 2)?,
                })
            } else {
                None
            },
            allocations: Vec::new(),
        };
        Ok(Self {
            allocations: guard.disarm(),
            ..s
        })
    }
}

/// One sub-layer's worth of attention: post-`attn_norm` x `[T, hidden]` -> `[T, hidden]`.
/// Everything from `wq_a` to `wo_b`, including the ring/compressor/indexer state updates.
pub trait V41AttentionBlock {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ops: &Ops,
        layer: usize,
        x: DevicePtr,
        out: DevicePtr,
        t: usize,
        start: usize,
    ) -> Result<()>;
}

/// The routed experts of one layer: post-`ffn_norm` y `[T, hidden]` -> routed sum `[T, hidden]`
/// bf16 (router, residency mask, top-k, CB3 experts, weighted combine). Shared expert NOT
/// included — that is [`SharedExpert`], here.
pub trait V41RoutedMoe {
    /// The token ids of the rows the NEXT pass carries (chunk ids, the replay tail's ids, or
    /// the decode token), for routing that depends on them (image rows use `gate.bias_vl`).
    fn begin_pass(&self, _token_ids: &[u32]) -> Result<()> {
        Ok(())
    }
    fn forward(
        &self,
        ops: &Ops,
        layer: usize,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
    ) -> Result<()>;
    /// Whether prompts of every length should prefill in the largest chunk there is scratch for:
    /// true for experts read from NVMe, where a layer costs the same I/O for any long chunk.
    fn wants_whole_prompt(&self) -> bool {
        false
    }
    /// What a DSpark step costs by draft count, where that is learnt while serving.
    fn step_costs(&self) -> Option<super::dspark_adapt::Costs> {
        None
    }
}

/// A deliberately WRONG wiring, for negative controls only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockControl {
    /// The reference wiring.
    None,
    /// Each sub-layer collapses with its OWN `pre` instead of the shifted `pre` from the
    /// previous sub-layer. Runs, finite, and wrong: a gate on `h` must reject it.
    OwnPre,
}

/// `Model.block`: one layer, in place on `s.h` / `s.pre_mix`.
#[allow(clippy::too_many_arguments)]
pub fn block(
    ops: &Ops,
    w: &V41BlockWeights,
    dims: &V41Dims,
    s: &PassScratch,
    t: usize,
    start: usize,
    attn: &dyn V41AttentionBlock,
    moe: &dyn V41RoutedMoe,
    tap: &Tap,
    control: BlockControl,
) -> Result<()> {
    ensure!(
        t <= s.max_t,
        "pass of {t} tokens exceeds scratch sized for {}",
        s.max_t
    );
    let (d, hc, l) = (dims.hidden, dims.hc, w.layer);
    let (eps, it, hce) = (dims.norm_eps, dims.sinkhorn_iters, dims.hc_eps);
    // Consume any precomputed `rsqrt(mean(h^2)+eps)` only when it matches this exact
    // `(layer, t, start)` boundary (clearing it unconditionally so errors never leave stale state).
    let cached_rs = {
        let mut g = s.hc_rs_valid.lock().expect("hc_rs_valid");
        match g.take() {
            Some((exp_l, exp_t, exp_start)) if exp_l == l && exp_t == t && exp_start == start => {
                Some(s.hc_rs_next)
            }
            _ => None,
        }
    };

    // ---- attention sub-layer
    let attn_side_pre = match control {
        BlockControl::None => s.pre_mix,
        BlockControl::OwnPre => s.attn_pre,
    };
    let fused = ops.hc_fused_on();
    let null = DevicePtr::NULL;
    prof(ops, "mhc+norm", || {
        if fused {
            return ops.hc_fused_with_scratch_rs(
                null,
                null,
                null,
                null,
                s.h,
                &w.hc_attn,
                s.attn_pre,
                s.attn_post,
                s.attn_comb,
                attn_side_pre,
                w.attn_norm,
                s.x,
                t,
                d,
                it,
                eps,
                hce,
                Some((s.wscratch, s.wscratch_bytes)),
                cached_rs,
            );
        }
        ops.hc_mixes(
            s.h,
            &w.hc_attn,
            s.attn_pre,
            s.attn_post,
            s.attn_comb,
            t,
            d,
            it,
            eps,
            hce,
            s.hc_raw,
        )?;
        ops.hc_pre(s.h, attn_side_pre, s.x, t, d)?;
        ops.rmsnorm(s.x, w.attn_norm, s.x, t, d, eps)
    })?;
    tap.bf16(ops, "attn_x", l, s.x, &[t, d])?;
    prof(ops, "attention", || {
        attn.forward(ops, l, s.x, s.y, t, start)
    })?;
    tap.bf16(ops, "attn_out", l, s.y, &[t, d])?;

    // ---- FFN sub-layer (collapses with THIS block's attention-side pre)
    let ffn_side_pre = match control {
        BlockControl::None => s.attn_pre,
        BlockControl::OwnPre => s.ffn_pre,
    };
    prof(ops, "mhc+norm", || {
        if fused {
            return ops.hc_fused_with_scratch(
                s.y,
                null,
                s.attn_post,
                s.attn_comb,
                s.h,
                &w.hc_ffn,
                s.ffn_pre,
                s.ffn_post,
                s.ffn_comb,
                ffn_side_pre,
                w.ffn_norm,
                s.x,
                t,
                d,
                it,
                eps,
                hce,
                Some((s.wscratch, s.wscratch_bytes)),
            );
        }
        ops.hc_post(s.y, s.h, s.attn_post, s.attn_comb, s.h, t, d)?;
        ops.hc_mixes(
            s.h, &w.hc_ffn, s.ffn_pre, s.ffn_post, s.ffn_comb, t, d, it, eps, hce, s.hc_raw,
        )?;
        ops.hc_pre(s.h, ffn_side_pre, s.x, t, d)?;
        ops.rmsnorm(s.x, w.ffn_norm, s.x, t, d, eps)
    })?;
    tap.bf16(ops, "moe_in", l, s.x, &[t, d])?;
    match s.side.filter(|_| !decode_pass() && !profile::enabled()) {
        Some(side) => {
            // Fork: the shared expert on the side stream once x is ready; join before the add.
            ops.gpu.record_event(side.fork, ops.stream)?;
            ops.gpu.stream_wait_event(side.stream, side.fork)?;
            let side_ops = Ops {
                gpu: ops.gpu,
                k: ops.k,
                stream: side.stream,
            };
            w.shared
                .forward_with(&side_ops, s.x, s.shared, t, s, dims, side.wscratch)?;
            ops.gpu.record_event(side.join, side.stream)?;
            moe.forward(ops, l, s.x, s.routed, t)?;
            ops.gpu.stream_wait_event(ops.stream, side.join)?;
        }
        None => {
            prof(ops, "moe.routed", || moe.forward(ops, l, s.x, s.routed, t))?;
            prof(ops, "moe.shared", || {
                w.shared.forward(ops, s.x, s.shared, t, s, dims)
            })?;
        }
    }
    tap.bf16(ops, "moe_routed", l, s.routed, &[t, d])?;
    tap.bf16(ops, "moe_shared", l, s.shared, &[t, d])?;
    prof(ops, "mhc+norm", || {
        if fused {
            if ops.hc_gemm_ssq_active(t, d, s.wscratch_bytes)
                && l != super::seams::CANDIDATE_SOURCE_LAYER
                && l + 1 < 40
                && !super::seams::ENGRAM_LAYERS.contains(&(l + 1))
            {
                ops.hc_add_post_ssq(
                    s.routed,
                    s.shared,
                    s.h,
                    s.ffn_post,
                    s.ffn_comb,
                    s.hc_rs_next,
                    t,
                    d,
                    eps,
                )?;
                *s.hc_rs_valid.lock().expect("hc_rs_valid") = Some((l + 1, t, start));
            } else {
                ops.hc_add_post(s.routed, s.shared, s.h, s.ffn_post, s.ffn_comb, t, d)?;
            }
        } else {
            ops.add_bf16(s.routed, s.shared, s.y, t * d)?;
            ops.hc_post(s.y, s.h, s.ffn_post, s.ffn_comb, s.h, t, d)?;
        }
        ops.gpu
            .copy_d2d_async(s.ffn_pre, s.pre_mix, t * hc * 4, ops.stream)
    })?;

    tap.bf16(ops, "h", l, s.h, &[t, hc, d])?;
    tap.f32(ops, "pre_mix", l, s.pre_mix, &[t, hc])?;
    Ok(())
}

/// Optional per-layer dumps in the oracle's file convention (`L02.attn_out.000.bin`, raw
/// little-endian, bf16 as its u16 bits). Off unless a directory is given; when on, every
/// tap SYNCHRONIZES the stream, so never time a tapped run.
pub struct Tap {
    dir: Option<PathBuf>,
    counts: Mutex<HashMap<String, usize>>,
    /// Layers to dump (empty = all).
    layers: Vec<usize>,
}

impl Tap {
    pub fn off() -> Self {
        Self {
            dir: None,
            counts: Mutex::new(HashMap::new()),
            layers: Vec::new(),
        }
    }

    pub fn to_dir(dir: PathBuf, layers: Vec<usize>) -> Result<Self> {
        std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
        Ok(Self {
            dir: Some(dir),
            counts: Mutex::new(HashMap::new()),
            layers,
        })
    }

    pub fn enabled(&self) -> bool {
        self.dir.is_some()
    }

    fn write(
        &self,
        ops: &Ops,
        name: &str,
        layer: usize,
        ptr: DevicePtr,
        bytes: usize,
    ) -> Result<()> {
        let Some(dir) = &self.dir else { return Ok(()) };
        if !self.layers.is_empty() && !self.layers.contains(&layer) {
            return Ok(());
        }
        // ATLAS_DSV41_TAP_LAYERS=0,1,40 restricts the dump to those layers.
        if let Ok(only) = std::env::var("ATLAS_DSV41_TAP_LAYERS")
            && !only
                .split(',')
                .any(|l| l.parse::<usize>().ok() == Some(layer))
        {
            return Ok(());
        }
        // ATLAS_DSV41_TAP_NAMES=h,logits_last restricts the dump to those tap names.
        if let Ok(only) = std::env::var("ATLAS_DSV41_TAP_NAMES")
            && !only.split(',').any(|n| n == name)
        {
            return Ok(());
        }
        let key = format!("L{layer:02}.{name}");
        let occ = {
            let mut c = self.counts.lock().expect("tap counts poisoned");
            let e = c.entry(key.clone()).or_insert(0);
            let o = *e;
            *e += 1;
            o
        };
        ops.gpu.synchronize(ops.stream)?;
        let mut host = vec![0u8; bytes];
        ops.gpu.copy_d2h(ptr, &mut host)?;
        let path = dir.join(format!("{key}.{occ:03}.bin"));
        std::fs::write(&path, host).with_context(|| format!("write {}", path.display()))
    }

    pub fn bf16(
        &self,
        ops: &Ops,
        name: &str,
        layer: usize,
        ptr: DevicePtr,
        shape: &[usize],
    ) -> Result<()> {
        self.write(ops, name, layer, ptr, shape.iter().product::<usize>() * 2)
    }

    pub fn f32(
        &self,
        ops: &Ops,
        name: &str,
        layer: usize,
        ptr: DevicePtr,
        shape: &[usize],
    ) -> Result<()> {
        self.write(ops, name, layer, ptr, shape.iter().product::<usize>() * 4)
    }

    pub fn bytes(
        &self,
        ops: &Ops,
        name: &str,
        layer: usize,
        ptr: DevicePtr,
        bytes: usize,
    ) -> Result<()> {
        self.write(ops, name, layer, ptr, bytes)
    }
}

/// [`final_logits_last_row`] for ALL `t` rows of the pass (DSpark verify): `logits` must hold
/// `tiled_rows(t)` rows of `[vocab]` bf16; row i is the pass's row i. Each row's arithmetic is the
/// last-row function's (per-row hc_pre/rmsnorm, one MM_TILE-row head GEMM).
#[allow(clippy::too_many_arguments)]
pub fn final_logits_rows(
    ops: &Ops,
    dims: &V41Dims,
    s: &PassScratch,
    t: usize,
    norm: DevicePtr,
    head: DevicePtr,
    vocab: usize,
    logits: DevicePtr,
) -> Result<()> {
    final_logits_rows_head(ops, dims, s, t, norm, head, None, vocab, logits)
}

#[allow(clippy::too_many_arguments)]
pub fn final_logits_rows_head(
    ops: &Ops,
    dims: &V41Dims,
    s: &PassScratch,
    t: usize,
    norm: DevicePtr,
    head: DevicePtr,
    head_fp8: Option<super::ops::Fp8HeadWeight>,
    vocab: usize,
    logits: DevicePtr,
) -> Result<()> {
    ensure!(
        t >= 1 && t <= s.max_t && t <= super::ops::BATCH_VERIFY_MAX_T,
        "final_logits_rows: bad t {t}"
    );
    let d = dims.hidden;
    ops.hc_pre(s.h, s.pre_mix, s.x, t, d)?;
    ops.rmsnorm(s.x, norm, s.x, t, d, dims.norm_eps)?;
    ops.linear_head(s.x, head, head_fp8, logits, t, vocab, d)
}

/// Output head for the LAST row of the pass: `x = hc_pre(h, pre_mix)`, `rmsnorm(x, norm)`,
/// `logits = head(x)` — bf16 GEMM (or per-row FP8 GEMV when `ATLAS_DSV41_FP8_HEAD=1`).
#[allow(clippy::too_many_arguments)]
pub fn final_logits_last_row(
    ops: &Ops,
    dims: &V41Dims,
    s: &PassScratch,
    t: usize,
    norm: DevicePtr,
    head: DevicePtr,
    vocab: usize,
    logits: DevicePtr,
) -> Result<()> {
    final_logits_last_row_head(ops, dims, s, t, norm, head, None, vocab, logits)
}

#[allow(clippy::too_many_arguments)]
pub fn final_logits_last_row_head(
    ops: &Ops,
    dims: &V41Dims,
    s: &PassScratch,
    t: usize,
    norm: DevicePtr,
    head: DevicePtr,
    head_fp8: Option<super::ops::Fp8HeadWeight>,
    vocab: usize,
    logits: DevicePtr,
) -> Result<()> {
    ensure!(t >= 1 && t <= s.max_t, "final_logits: bad t {t}");
    let (d, hc) = (dims.hidden, dims.hc);
    let h_last = s.h.offset((t - 1) * hc * d * 2);
    let pre_last = s.pre_mix.offset((t - 1) * hc * 4);
    ops.hc_pre(h_last, pre_last, s.x, 1, d)?;
    ops.rmsnorm(s.x, norm, s.x, 1, d, dims.norm_eps)?;
    ops.linear_head(s.x, head, head_fp8, logits, 1, vocab, d)
}
