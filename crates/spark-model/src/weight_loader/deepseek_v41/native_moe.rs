// SPDX-License-Identifier: AGPL-3.0-only

//! Routed MoE over the published DeepSeek-V4.1 experts ([`super::native_arena`]): all 384 of every
//! layer, at released precision, none pruned or converted.
//!
//! - **Decode and DSpark verify (`T <= 8`, [`super::native_decode`])**: route on the device, read
//!   the picks back, start the reads for the missing experts, run the resident ones meanwhile, then
//!   the arrivals.
//! - **Prefill, replay and wide batches ([`super::native_prefill`])**: route the whole chunk, then take its experts one group at
//!   a time, each with all of its rows. A chunk of a few thousand tokens uses nearly every expert
//!   of a layer, so the bytes read per layer are the same for 2,000 tokens and 8,000: the caller
//!   should pass the largest chunk it can ([`crate::model::dsv41`] does).
//!
//! While a layer is computed, the experts the next one will probably need are read already
//! ([`super::native_guess`]).
//!
//! Output does not depend on what happened to be resident: a row's arithmetic is the same whichever
//! group its expert is computed in, and the picks of a token are always summed in the same order.

use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kernel_args::KernelLaunch;

use super::device_allocs::{DeviceAllocs, SharedGpu};
use super::dspark::B;
use super::dspark_adapt::{Costs, StepCostFit};
use super::fwd::V41RoutedMoe;
use super::moe_decode::MAX_DECODE_T;
use super::moe_forward::{ROUTER_EXPERTS, RouterF32};
use super::native_arena::{NativeExpertArena, Want};
use super::native_scratch::{GEMV_WARPS, HIDDEN, INTER, Kernels, LayerRouter, Scratch};
use super::ops::Ops;
use super::routing::image_rows;

/// Decode passes between two activity reports.
const REPORT_EVERY: u64 = 512;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(super) struct State {
    pub arena: NativeExpertArena,
    pub s: Scratch,
    /// Rows of the pass [`V41RoutedMoe::begin_pass`] announced.
    pub pass_rows: usize,
    /// Experts held for the layer that should come next.
    pub ahead: (usize, Vec<usize>),
    decode_passes: u64,
    /// When the last pass was announced, and whether it was a decode pass.
    began: Option<(Instant, bool)>,
    pass_cost: StepCostFit,
}

pub struct NativeRoutedMoe {
    pub(super) gpu: SharedGpu,
    pub(super) k: Kernels,
    pub(super) routers: Vec<LayerRouter>,
    pub(super) swiglu_limit: f32,
    pub(super) route_scale: f32,
    state: Mutex<State>,
    _allocs: DeviceAllocs,
}

impl NativeRoutedMoe {
    /// `routers[l]` is layer `l`'s; `max_t` the longest pass. Allocates its scratch before the
    /// arena takes what memory is left.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        shared: SharedGpu,
        config: &ModelConfig,
        model_dir: &Path,
        routers: &[RouterF32],
        swiglu_limit: f32,
        route_scale: f32,
        max_t: usize,
        sequences: usize,
    ) -> Result<Self> {
        let layers = routers.len();
        Self::with_arena(
            shared.clone(),
            config,
            routers,
            swiglu_limit,
            route_scale,
            max_t,
            || NativeExpertArena::load(model_dir, layers, sequences, &shared),
        )
    }

    /// As [`Self::load`] with the caller's arena (gates that need a chosen cache size).
    pub fn with_arena(
        shared: SharedGpu,
        config: &ModelConfig,
        routers: &[RouterF32],
        swiglu_limit: f32,
        route_scale: f32,
        max_t: usize,
        arena: impl FnOnce() -> Result<NativeExpertArena>,
    ) -> Result<Self> {
        ensure!(
            config.hidden_size == HIDDEN && config.moe_intermediate_size == INTER,
            "native FP4 experts are {HIDDEN} x {INTER}, the config says {} x {}",
            config.hidden_size,
            config.moe_intermediate_size
        );
        ensure!(swiglu_limit > 0.0, "swiglu_limit must be positive");
        let max_t = max_t.max(MAX_DECODE_T);
        let gpu = shared.as_ref();
        let k = Kernels::load(gpu)?;
        let mut allocs = DeviceAllocs::owned(shared.clone());
        let layer_routers = routers
            .iter()
            .enumerate()
            .map(|(l, r)| {
                LayerRouter::load(gpu, &mut allocs, r).with_context(|| format!("layer {l}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let s = Scratch::new(gpu, &mut allocs, max_t)?;
        let arena = arena()?;
        Ok(Self {
            k,
            routers: layer_routers,
            swiglu_limit,
            route_scale,
            state: Mutex::new(State {
                arena,
                s,
                pass_rows: 0,
                ahead: (0, Vec::new()),
                decode_passes: 0,
                began: None,
                pass_cost: StepCostFit::default(),
            }),
            _allocs: allocs,
            gpu: shared,
        })
    }

    /// Hold the experts `ids`, waiting for the GPU to finish with slots if none is free.
    pub(super) fn hold(&self, a: &mut NativeExpertArena, ids: &[usize], stream: u64) -> Result<()> {
        for &id in ids {
            if !a.hold(id, Want::Now)? {
                self.gpu.synchronize(stream)?;
                a.synced();
                ensure!(
                    a.hold(id, Want::Now)?,
                    "no routed-expert slot is free among {}",
                    a.slots()
                );
            }
        }
        Ok(())
    }

    /// Launch `layer`'s router on the `t` rows at `y`: the `k` best experts of each and their route
    /// weights, best first.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn route(
        &self,
        s: &Scratch,
        layer: usize,
        y: DevicePtr,
        t: usize,
        k: usize,
        picks: DevicePtr,
        weights: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let r = self
            .routers
            .get(layer)
            .with_context(|| format!("no router for layer {layer}"))?;
        let gpu = self.gpu.as_ref();
        KernelLaunch::new(gpu, self.k.router)
            .grid([
                (ROUTER_EXPERTS / GEMV_WARPS) as u32,
                t.div_ceil(8) as u32,
                1,
            ])
            .block([32 * GEMV_WARPS as u32, 1, 1])
            .arg_ptr(y)
            .arg_ptr(r.gate)
            .arg_ptr(s.logits)
            .arg_i32(t as i32)
            .launch(stream)?;
        KernelLaunch::new(gpu, self.k.route_topk)
            .grid([t as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(s.logits)
            .arg_ptr(r.bias)
            .arg_ptr(r.bias_vl)
            .arg_ptr(s.image.dev())
            .arg_ptr(s.all_routable)
            .arg_ptr(picks)
            .arg_ptr(weights)
            .arg_u32(k as u32)
            .arg_f32(self.route_scale)
            .launch(stream)
    }

    /// Every [`REPORT_EVERY`] decode passes, what serving from NVMe costs.
    fn report(st: &mut State) {
        st.decode_passes += 1;
        if st.decode_passes.is_multiple_of(REPORT_EVERY) {
            let s = st.arena.take_stats();
            let n = REPORT_EVERY as f64;
            let costs = st.pass_cost.costs();
            tracing::info!(
                "native experts, last {REPORT_EVERY} decode passes: {:.1}% in memory, {:.1} reads, \
                 {:.1} read-aheads ({:.0}% used) and {:.1} ms waiting per pass; a pass of 2 rows \
                 costs {:.0} ms, one of 6 {:.0} ms",
                100.0 * s.hits as f64 / (s.hits + s.misses).max(1) as f64,
                s.misses as f64 / n,
                s.ahead as f64 / n,
                100.0 * s.ahead_used as f64 / s.ahead.max(1) as f64,
                s.waited.as_secs_f64() * 1e3 / n,
                costs.verify[0],
                costs.verify[B - 1],
            );
        }
    }
}

impl V41RoutedMoe for NativeRoutedMoe {
    fn begin_pass(&self, token_ids: &[u32]) -> Result<()> {
        let st = &mut *lock(&self.state);
        ensure!(
            token_ids.len() <= st.s.max_t,
            "a pass of {} rows; scratch holds {}",
            token_ids.len(),
            st.s.max_t
        );
        // From one decode pass to the next is a whole step: draft, verify and commit.
        let decode = super::ops::decode_pass();
        let before = st.began.replace((Instant::now(), decode));
        if let (Some((at, true)), true) = (before, decode) {
            st.pass_cost.observe(st.pass_rows, at.elapsed());
        }
        st.pass_rows = token_ids.len();
        if decode {
            st.arena.cache().advance(token_ids.len());
            Self::report(st);
        }
        // Only routing kernels read these, and every earlier pass has waited for its own.
        let ids: Vec<i64> = token_ids.iter().map(|&id| i64::from(id)).collect();
        for (dst, image) in st.s.image.slice().iter_mut().zip(image_rows(&ids)) {
            *dst = u8::from(image);
        }
        Ok(())
    }

    fn forward(
        &self,
        ops: &Ops,
        layer: usize,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
    ) -> Result<()> {
        ensure!(t > 0, "an empty pass");
        let st = &mut *lock(&self.state);
        // By kind of pass, not by rows: a prompt's rows must not depend on how it was chunked.
        let done = if super::ops::decode_pass() || super::ops::replay_pass() {
            self.forward_few(st, layer, y, out, t, ops.stream)
        } else {
            self.forward_wide(st, layer, y, out, t, ops.stream)
        };
        done.inspect_err(|_| st.arena.release_all())
    }

    fn wants_whole_prompt(&self) -> bool {
        true
    }

    fn step_costs(&self) -> Option<Costs> {
        Some(lock(&self.state).pass_cost.costs())
    }
}
