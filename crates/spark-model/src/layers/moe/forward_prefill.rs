// SPDX-License-Identifier: AGPL-3.0-only

//! MoeLayer::forward_prefill.

use super::*;

/// Environment override for dual-stream shared+routed MoE prefill overlap.
/// When unset, defaults to enabled on high-SM discrete GPUs
/// (`active_sm_count() >= 64` and `active_device_is_integrated() == Some(false)`)
/// and disabled on integrated UMA parts like 48-SM GB10 (where dual-stream
/// contention worsens LPDDR5X bandwidth). Explicit `"0"`/`"false"`/`"off"`
/// disables it everywhere; `"1"`/`"true"`/`"on"` forces it on.
const PREFILL_SHARED_OVERLAP_ENV: &str = "ATLAS_MOE_PREFILL_OVERLAP";
const PREFILL_SHARED_OVERLAP_MIN_SMS: u32 = 64;

#[must_use]
fn resolve_prefill_shared_overlap(
    raw: Option<&str>,
    sm_count: u32,
    is_integrated: Option<bool>,
) -> bool {
    match raw.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => {
            false
        }
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            true
        }
        _ => sm_count >= PREFILL_SHARED_OVERLAP_MIN_SMS && is_integrated == Some(false),
    }
}

#[must_use]
fn prefill_shared_overlap_enabled() -> bool {
    static RAW: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let raw = RAW.get_or_init(|| std::env::var(PREFILL_SHARED_OVERLAP_ENV).ok());
    resolve_prefill_shared_overlap(
        raw.as_deref(),
        atlas_core::device::active_sm_count(),
        atlas_core::device::active_device_is_integrated(),
    )
}

/// Ensures an overlapped `run_shared_expert_prefill` launch on `prefill_stream`
/// is joined back onto `stream` via `event_b` even if an intermediate routed
/// step fails early before step 8.
struct PrefillOverlapJoinGuard<'a> {
    gpu: &'a dyn GpuBackend,
    stream: u64,
    prefill_stream: u64,
    event_b: u64,
    armed: bool,
}

impl<'a> PrefillOverlapJoinGuard<'a> {
    fn new(gpu: &'a dyn GpuBackend, stream: u64, prefill_stream: u64, event_b: u64) -> Self {
        Self {
            gpu,
            stream,
            prefill_stream,
            event_b,
            armed: false,
        }
    }

    fn arm(&mut self) {
        self.armed = true;
    }

    fn join(&mut self) -> Result<()> {
        if self.armed {
            self.armed = false;
            self.gpu.stream_wait_event(self.stream, self.event_b)?;
        }
        Ok(())
    }
}

impl Drop for PrefillOverlapJoinGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            if let Err(err) = self.gpu.stream_wait_event(self.stream, self.event_b) {
                tracing::error!(
                    "PrefillOverlapJoinGuard::drop stream_wait_event failed (falling back to synchronize): {err:#}"
                );
                if let Err(sync_err) = self.gpu.synchronize(self.prefill_stream) {
                    tracing::error!(
                        "PrefillOverlapJoinGuard::drop fallback synchronize(prefill_stream) failed: {sync_err:#}"
                    );
                }
            }
        }
    }
}

pub(super) fn router_bf16_tk64_selected(rows: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ON.get_or_init(|| {
        std::env::var("ATLAS_QWEN4_ROUTER_BF16_TK64")
            .ok()
            .as_deref()
            == Some("1")
    });
    router_bf16_tk64_eligible(enabled, rows)
}

fn router_bf16_tk64_eligible(enabled: bool, rows: usize) -> bool {
    enabled && rows >= 32
}

fn validate_router_bf16_tk64(
    rows: usize,
    hidden: usize,
    experts: usize,
    bf16: bool,
    kernel: KernelHandle,
) -> Result<()> {
    anyhow::ensure!(
        bf16 && hidden == 2560
            && experts == 512
            && (32..=1_048_560).contains(&rows)
            && kernel.0 != 0,
        "ATLAS_QWEN4_ROUTER_BF16_TK64=1 requires a resident BF16 router, H2560/E512, 32<=M<=1048560 (grid.y<=65535) and loaded dense_gemm_bf16_tk64 (M={rows}, H={hidden}, E={experts}, bf16={bf16}, kernel_loaded={})",
        kernel.0 != 0
    );
    Ok(())
}

thread_local! {
    static LAST_UPMIX_W4A4_HIDDEN: std::cell::Cell<usize> = const { std::cell::Cell::new(2560) };
}

pub(crate) fn note_upmix_w4a4_ready(
    input: DevicePtr,
    req: &crate::layers::qwen4_hyper::prefill_fused::UpmixW4a4Request,
) {
    super::qwen4_prefill_compact::qwen4_moe_w4a4::note_w4a4_xq(input, req.rows, req.w4_in_base);
    if !req.shared_gate.is_null() && !req.ss_out.is_null() {
        super::qwen4_compact_ops::note_gate_scalars(input, req.shared_gate, req.rows, req.ss_out);
    }
    if !req.a8_out.is_null() && !req.a8_scale_out.is_null() {
        let hidden = LAST_UPMIX_W4A4_HIDDEN.with(std::cell::Cell::get);
        crate::layers::qwen4_fast_proj::note_prequant_fp8_act(input, req.rows, hidden, req.stream);
    }
}

impl MoeLayer {
    /// Builds a zero-BF16-roundtrip MoE boundary request for `hc_bm64_mxfp8_w4a4_gate`
    /// when every downstream MoE consumer (shared W4A4, FP8 router, routed W4A4 gateup,
    /// and shared gate sigmoid) consumes the pre-quantized outputs directly without
    /// reading BF16 `mixed`.
    pub(crate) fn prefill_upmix_w4a4_request(
        &self,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<Option<crate::layers::qwen4_hyper::prefill_fused::UpmixW4a4Request>> {
        use super::qwen4_prefill_compact::qwen4_moe_w4a4 as w4a4;
        if !crate::layers::qwen4_hyper::prefill_fused::mhc_w4a4_gate_enabled()
            || !crate::layers::qwen4_hyper::prefill_fused::mhc_bm64_mxfp8_enabled()
            || self.active_loop_lora().is_some()
        {
            return Ok(None);
        }
        let Some(shape) = super::qwen4_prefill_compact::shape_from_config(ctx.config) else {
            return Ok(None);
        };
        let h = ctx.config.hidden_size;
        let shared_inter = ctx.config.shared_expert_intermediate_size;
        let min_w4a4_rows = w4a4::w4a4_min_prefill_rows()?;
        if shared_inter == 0
            || rows < min_w4a4_rows
            || rows < 1024
            || self.fp8_gate_weight_ptrs.is_some()
            || self.has_qtip_prefill()
            || self.pre_expert_norm.is_some()
            || self.weights.router_pre_norm.is_some()
            || self.gate_nvfp4.is_none()
            || !super::qwen4_prefill_compact::request_active(self.qwen4_compact.is_some())
            || !super::qwen4_shared_v7::selected()
            || !super::qwen4_shared_v7::w4a8_selected()
            || !w4a4::shared_w4a4_enabled()
            || prefill_shared_overlap_enabled()
            || super::dump::enabled()
            || crate::layers::qwen4_oracle::root().is_some()
            || crate::layers::deterministic_batch::deterministic_batch_policy_or_disabled()
                .is_enabled()
            || (ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1))
            || crate::layers::qwen4_fakequant::current()?.moe_shared_v7
            || crate::layers::qwen4_prefill_native::shared::lookup(
                self.weights.shared_expert_gate.weight,
            )
            .is_some()
            || !crate::layers::qwen4_fast_proj::fp8_tensor_scales()
            || router_bf16_tk64_selected(rows)
            || crate::layers::qwen4_prefill_native::router_bf16(self.weights.gate.weight)
            || super::qwen4_router_bf16::selected().is_ok_and(|v| v)
            || crate::model::qwen4_prefill_engagement::slot_r2_active_for(rows)
            || std::env::var_os("ATLAS_QWEN4_ORACLE_DUMP").is_some()
            || std::env::var("ATLAS_QWEN4_PREFILL_NATIVE").ok().as_deref() == Some("1")
        {
            return Ok(None);
        }
        let w4a4_mode = super::qwen4_prefill_compact::w4a4_mode()?;
        if !w4a4_mode.is_enabled() {
            return Ok(None);
        }
        if w4a4::w4a4_protected_boundary()?.is_protected(
            self.qwen4_compact.map(|c| c.layer_idx),
            Some(ctx.config.num_hidden_layers),
        ) {
            return Ok(None);
        }
        let Some(wide) = self.qwen4_compact.and_then(|c| c.wide) else {
            return Ok(None);
        };
        if wide.w4a4_v32.is_none_or(|k| k.down_bf16_gated.is_none()) {
            return Ok(None);
        }
        let sizes = ctx.buffers.sizes();
        let Ok(w4_layout) = w4a4::W4a4ScratchLayout::for_shape(
            rows,
            shape,
            w4a4_mode,
            sizes.expert_up_out,
            sizes.expert_gate_out,
        ) else {
            return Ok(None);
        };
        if sizes.moe_gate_scalars < rows * 4 {
            return Ok(None);
        }
        let v32_has_router = wide
            .w4a4_v32
            .is_some_and(|k| k.router_w4a4_gemm.is_some() || k.router_w4a4_topk_256_k8.is_some());
        let use_router_w4a4 = crate::layers::qwen4_fast_proj::nvfp4::router_w4a4_enabled()
            && (crate::layers::qwen4_fast_proj::nvfp4::router_w4a4_ready(ctx.gpu)
                || v32_has_router)
            && ctx.config.num_experts.is_multiple_of(128)
            && h.is_multiple_of(128);
        let (a8_out, a8_scale_out) = if use_router_w4a4 {
            (DevicePtr::NULL, DevicePtr::NULL)
        } else {
            let Some(pair) =
                crate::layers::qwen4_fast_proj::reserve_prequant_fp8_act_direct(ctx.gpu, rows, h)?
            else {
                return Ok(None);
            };
            pair
        };
        LAST_UPMIX_W4A4_HIDDEN.with(|c| c.set(h));
        let w4_in_base = ctx.buffers.expert_up_out();
        let (w4_xq, w4_xs, w4_xscale2) = w4_layout.input_ptrs(w4_in_base);
        Ok(Some(
            crate::layers::qwen4_hyper::prefill_fused::UpmixW4a4Request {
                w4_in_base,
                w4_xq,
                w4_xs,
                w4_xscale2,
                a8_out,
                a8_scale_out,
                shared_gate: self.weights.shared_expert_gate.weight,
                ss_out: ctx.buffers.moe_gate_scalars(),
                rows,
                stream,
            },
        ))
    }

    /// N-token prefill via grouped GEMM: sort-by-expert → tensor-core GEMM per expert.
    ///
    /// Each expert's weight matrix is loaded once (not per-token), cutting LPDDR5X
    /// reads from ~6 GB (GEMV) to ~150 MB (grouped GEMM) at N=1024.
    ///
    /// Pipeline: gate → topK → sort → grouped gate/up GEMM → SiLU → grouped down GEMM
    ///           → unpermute + weighted reduce → shared expert blend.
    /// Shared expert uses standard w4a16_gemm (single-expert, M=N_tokens).
    #[allow(unused_assignments)]
    pub fn forward_prefill(
        &self,
        input: DevicePtr, // [num_tokens, H] BF16 — normed MoE input
        num_tokens: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        super::dump::dump_moe_calib_input(
            ctx.gpu,
            stream,
            input,
            num_tokens,
            ctx.config.hidden_size,
            ctx.config.num_hidden_layers,
        )?;
        // Small-batch optimization (M <= 16):
        // Bypass the 8-stage padding and launch overhead of grouped GEMM (~260 µs floor)
        // for single-token decode, speculative verify (2 <= M <= 16), and 1-token tail crops.
        let frankenstein_decode = std::env::var("ATLAS_FRANKENSTEIN_DECODE_VIA_PREFILL")
            .ok()
            .as_deref()
            == Some("1");
        let prefill_native_or_r2 =
            crate::layers::qwen4_prefill_native::router_bf16(self.weights.gate.weight)
                || crate::layers::qwen4_prefill_native::shared::lookup(
                    self.weights.shared_expert_gate.weight,
                )
                .is_some()
                || crate::model::qwen4_prefill_engagement::slot_r2_active_for(num_tokens);
        let ep_multi_gpu =
            ctx.config.ep_world_size > 1 && ctx.comm.as_ref().is_some_and(|c| c.world_size() > 1);
        match trait_decode::decide_small_batch_prefill_with_policy(
            num_tokens,
            frankenstein_decode,
            prefill_native_or_r2,
            ep_multi_gpu,
            self.t_lanes_rows_route(),
            self.gate_nvfp4.is_some(),
            crate::layers::deterministic_batch::deterministic_batch_policy_or_disabled(),
        ) {
            trait_decode::SmallBatchPrefillAction::ScalarDecodeM1 => {
                self.forward(input, ctx, stream)?;
                return Ok(());
            }
            trait_decode::SmallBatchPrefillAction::ExactRows => {
                return self.forward_qwen4_exact(input, num_tokens, ctx, stream);
            }
            trait_decode::SmallBatchPrefillAction::GroupedPrefill => {}
        }

        let native_router_bf16 =
            crate::layers::qwen4_prefill_native::router_bf16(self.weights.gate.weight);
        let router_tk64 = router_bf16_tk64_selected(num_tokens);
        if router_tk64 {
            let bf16_router_resident = self.fp8_gate_weight_ptrs.is_none()
                && !self.weights.gate.weight.is_null()
                && (native_router_bf16 || (self.gate_fp8.is_none() && self.gate_nvfp4.is_none()));
            validate_router_bf16_tk64(
                num_tokens,
                ctx.config.hidden_size,
                ctx.config.num_experts,
                bf16_router_resident,
                self.router_bf16_tk64,
            )?;
        }

        // Full native FP8 models (both routed and shared experts in FP8): use
        // `forward_prefill_fp8` for long prefills (>64 tokens), else per-token GEMV.
        // Hybrid Qwen4 FP8 models (FP8 routed + BF16/NVFP4 shared, `fp8_shared_expert == None`)
        // stay on the Qwen4 prefill pipeline below and dispatch routed FP8 grouped GEMM there.
        if self.fp8_gate_weight_ptrs.is_some() && self.fp8_shared_expert.is_some() {
            if self.moe_fp8_grouped_gemm_k.0 != 0 && num_tokens > 64 {
                return self.forward_prefill_fp8(input, num_tokens, ctx, stream);
            }
            return self.forward_batched(input, num_tokens, ctx, stream);
        }

        // Lazy down_proj transpose: synchronous on the compute stream.
        // Overlapping this transpose on a secondary stream regressed cold TTFT
        // on GB10 due to SM contention, so synchronous execution is used.
        let _t_xpose = if ctx.profile && self.down_t_scratch_packed.is_some() {
            ctx.gpu.synchronize(stream)?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        self.transpose_down_into_scratch(ctx, stream)?;
        if let Some(t0) = _t_xpose {
            ctx.gpu.synchronize(stream)?;
            tracing::info!(
                "  MoE prefill [lazy_transpose_down] N={}: {}µs",
                num_tokens,
                t0.elapsed().as_micros(),
            );
        }

        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.moe_intermediate_size as u32;
        let shared_inter = ctx.config.shared_expert_intermediate_size as u32;
        let num_experts = ctx.config.num_experts as u32;
        let top_k = ctx.config.num_experts_per_tok as u32;
        let n = num_tokens as u32;
        let total_expanded = n * top_k;

        // Profile helper macro
        #[allow(unused_macros)]
        macro_rules! prof {
            ($label:expr) => {
                if ctx.profile {
                    ctx.gpu.synchronize(stream)?;
                    let _t = std::time::Instant::now();
                    tracing::info!("  MoE prefill [{}] N={}", $label, num_tokens);
                }
            };
        }
        #[allow(unused_assignments)]
        let mut t0 = if ctx.profile {
            ctx.gpu.synchronize(stream)?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        macro_rules! prof_step {
            ($label:expr) => {
                spark_runtime::cublaslt::stage_timer::mark($label, stream);
                if let Some(t) = t0.take() {
                    ctx.gpu.synchronize(stream)?;
                    let elapsed = t.elapsed().as_micros();
                    tracing::info!("  MoE prefill [{}] N={}: {}µs", $label, num_tokens, elapsed);
                    t0 = Some(std::time::Instant::now());
                }
            };
        }

        // ── Shared expert on secondary stream (overlaps with routed path) ──
        // Shared expert only reads `input` and writes to separate buffers
        // (ssm_deinterleaved, ssm_qkvz, attn_output) — no data conflict
        // with the routed expert path.  In profile mode, run sequentially
        // on the default stream for accurate per-step timing.
        //
        // Skip entirely when shared_inter == 0 (models without a shared expert,
        // e.g. Qwen3-VL-30B which has no shared_expert_intermediate_size).
        // Launching kernels with N=0 produces CUDA_ERROR_INVALID_VALUE (grid.x=0).
        let has_shared = shared_inter > 0;
        let overlap_eligible = has_shared
            && !ctx.profile
            && !ctx.graph_capture
            && self.pre_expert_norm.is_none()
            && self.prefill_stream != 0
            && self.prefill_stream != stream
            && self.event_a != 0
            && self.event_b != 0
            && prefill_shared_overlap_enabled();
        let mut use_overlap = false;
        let mut overlap_join_guard =
            PrefillOverlapJoinGuard::new(ctx.gpu, stream, self.prefill_stream, self.event_b);

        // A shared W4A8 dispatch below may leave this layer's MXFP8 x (and router FP8 act) for this layer only.
        // Preserve pre-quantized W4A4 + FP8 router + shared-gate state when `hc_bm64_mxfp8_w4a4_gate`
        // just produced all three directly from Phase-2 SMEM for this exact input.
        if !super::qwen4_prefill_compact::qwen4_moe_w4a4::w4a4_xq_ready(
            input,
            num_tokens,
            ctx.buffers.expert_up_out(),
        ) {
            super::qwen4_compact_ops::forget_xq();
        }
        if !crate::layers::qwen4_fast_proj::has_prequant_fp8_act(
            input, num_tokens, h as usize, stream,
        ) {
            crate::layers::qwen4_fast_proj::clear_prequant_fp8_act();
        }
        super::qwen4_prefill_compact::qwen4_moe_w4a4::direct_accum_reset();
        crate::layers::qwen4_hyper::pending::reset_shared_out_mxfp8();
        let qwen4_compact_active =
            super::qwen4_prefill_compact::request_active(self.qwen4_compact.is_some());
        let is_ep_prefill_early =
            ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1);
        if has_shared
            && qwen4_compact_active
            && !self.has_qtip_prefill()
            && !self.has_fp8_routed()
            && !is_ep_prefill_early
            && !super::dump::enabled()
            && self.pre_expert_norm.is_none()
            && crate::layers::qwen4_oracle::root().is_none()
            && let Some(c_shape) = super::qwen4_compact_contract::Qwen4MoeShape::from_moe_dims(
                h as usize,
                inter as usize,
                num_experts as usize,
                top_k as usize,
            )
            && let Some(n_group_tiles) =
                super::qwen4_prefill_compact::qwen4_moe_w4a4::direct_accum_n_group_tiles()?
            && let Ok(w4a4_mode) = super::qwen4_prefill_compact::w4a4_mode()
            && w4a4_mode.uses_w4a4_down()
            && !crate::layers::deterministic_batch::deterministic_batch_policy_or_disabled()
                .is_enabled()
            && num_tokens >= super::qwen4_prefill_compact::qwen4_moe_w4a4::w4a4_min_prefill_rows()?
            && !super::qwen4_prefill_compact::qwen4_moe_w4a4::w4a4_protected_boundary()?
                .is_protected(
                    self.qwen4_compact.map(|c| c.layer_idx),
                    Some(ctx.config.num_hidden_layers),
                )
            && self
                .qwen4_compact
                .and_then(|c| c.wide)
                .and_then(|w| w.w4a4_v32)
                .is_some_and(|k| k.has_direct_accum())
        {
            let moe_out = ctx.buffers.moe_output();
            if !moe_out.is_null() && moe_out.0.is_multiple_of(16) {
                let eff_ng = if super::qwen4_prefill_compact::qwen4_moe_w4a4::direct_accum_fka_mode(
                )
                    == super::qwen4_prefill_compact::qwen4_moe_w4a4::DirectAccumFkaMode::Auto
                {
                    super::qwen4_prefill_compact::qwen4_moe_w4a4::adaptive_fka_n_group_tiles_for_shape(
                            num_tokens,
                            c_shape,
                        )
                } else {
                    n_group_tiles
                };
                super::qwen4_prefill_compact::qwen4_moe_w4a4::arm_direct_accum(
                    moe_out, num_tokens, eff_ng,
                );
            }
        }
        // RAII guard for Wave-17 full shared-W4A8 overlap: arms `AfterRouted` deferral across
        // `run_routed_grouped_gemm` and guarantees any side-stream `shared_w4a8` event is joined
        // back onto `stream` before `shared_out` (`attn_output`) is consumed or on any early
        // error / unwind exit.
        let shared_overlap_guard = super::qwen4_shared_v7::SharedOverlapJoinGuard::enter(ctx.gpu);
        let mut deferred_shared_w4a8 = None;
        if has_shared {
            if self.active_loop_lora().is_none()
                && let Some(native) = crate::layers::qwen4_prefill_native::shared::lookup(
                    self.weights.shared_expert_gate.weight,
                )
            {
                // ATLAS_QWEN4_PREFILL_NATIVE=1: exact-MXFP8 BF16 shared expert (decode keeps NVFP4).
                use crate::layers::qwen4_prefill_native::shared as native_shared;
                native_shared::refuse_conflict(
                    crate::layers::qwen4_fakequant::current()?.moe_shared_v7,
                )?;
                let scratch = native_shared::Scratch {
                    gate_out: ctx.buffers.ssm_deinterleaved(),
                    up_out: ctx.buffers.ssm_qkvz(),
                    down_out: ctx.buffers.attn_output(),
                };
                native_shared::run(
                    ctx.gpu,
                    &native,
                    self.moe_act_mul,
                    input,
                    num_tokens,
                    scratch,
                    stream,
                )?;
            } else if qwen4_compact_active
                && !self.has_qtip_prefill()
                && !self.has_fp8_routed()
                && self.active_loop_lora().is_none()
                && (super::qwen4_shared_v7::selected()
                    || crate::layers::qwen4_fakequant::current()?.moe_shared_v7)
            {
                // Default-off: the shared expert through the V7 routed kernels.
                deferred_shared_w4a8 =
                    self.run_qwen4_shared_v7_prefill(input, num_tokens, ctx, stream)?;
            } else {
                use_overlap = overlap_eligible && self.active_loop_lora().is_none();
                let aux = if use_overlap {
                    self.prefill_stream
                } else {
                    stream
                };
                self.run_shared_expert_prefill(
                    input,
                    n,
                    h,
                    shared_inter,
                    aux,
                    stream,
                    use_overlap,
                    ctx,
                )?;
                if use_overlap {
                    overlap_join_guard.arm();
                }
            }
        }
        prof_step!("shared_expert");

        // ── Routed expert path on default stream ──

        // Gemma-4 router pre-norm (no-op for other models).
        let router_in = self.router_input(input, n, h, ctx, stream)?;
        super::dump::dump_gate_input(ctx.gpu, stream, router_in, n, h)?;
        // 1. Gate GEMM: [N, H] × [H, num_experts] → [N, num_experts]
        let gate_logits = ctx.buffers.gate_logits();
        let scratch = ctx.buffers.scratch();
        let indices_dev = scratch;
        let weights_dev = scratch.offset(total_expanded as usize * 4);
        let mut router_topk_fused = false;
        if router_tk64 {
            use spark_runtime::kernel_args::KernelLaunch;
            KernelLaunch::new(ctx.gpu, self.router_bf16_tk64)
                .grid([num_experts.div_ceil(16), n.div_ceil(16), 1])
                .block([16, 16, 1])
                .arg_ptr(router_in)
                .arg_ptr(self.weights.gate.weight)
                .arg_ptr(gate_logits)
                .arg_u32(n)
                .arg_u32(num_experts)
                .arg_u32(h)
                .launch(stream)?;
            if native_router_bf16 {
                crate::layers::qwen4_prefill_native::note_call(
                    crate::layers::qwen4_prefill_native::Module::Router,
                    "bf16_dense_gemm_tk64",
                    num_tokens,
                    num_experts as usize,
                    h as usize,
                    1.0,
                );
            }
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| {
                tracing::info!(
                    "ENGAGED ATLAS_QWEN4_ROUTER_BF16_TK64: BF16 router prefill H2560/E512 M>=32"
                );
            });
        } else if native_router_bf16 {
            // ATLAS_QWEN4_PREFILL_NATIVE=1: the shipped BF16 router (decode keeps NVFP4).
            anyhow::ensure!(
                !self.weights.gate.weight.is_null(),
                "ATLAS_QWEN4_PREFILL_NATIVE BF16 router was released"
            );
            crate::layers::qwen4_prefill_native::router_dense_gemm(
                ctx.gpu,
                self.dense_gemm,
                router_in,
                &self.weights.gate,
                gate_logits,
                n,
                num_experts,
                h,
                stream,
            )?;
        } else if num_tokens >= 1024
            && let Some(ref nvfp4) = self.gate_nvfp4
            && crate::layers::qwen4_fast_proj::nvfp4::router_w4a4_enabled()
            && (crate::layers::qwen4_fast_proj::nvfp4::router_w4a4_ready(ctx.gpu)
                || self
                    .qwen4_compact
                    .and_then(|c| c.wide)
                    .and_then(|w| w.w4a4_v32)
                    .is_some_and(|k| {
                        k.router_w4a4_gemm.is_some() || k.router_w4a4_topk_256_k8.is_some()
                    }))
            && (num_experts as usize).is_multiple_of(128)
            && (h as usize).is_multiple_of(128)
            && super::qwen4_prefill_compact::qwen4_moe_w4a4::w4a4_xq_ready(
                router_in,
                num_tokens,
                ctx.buffers.expert_up_out(),
            )
            && let Ok(w4_mode) = super::qwen4_prefill_compact::w4a4_mode()
            && let Ok(w4_layout) =
                super::qwen4_prefill_compact::qwen4_moe_w4a4::W4a4ScratchLayout::for_shape(
                    num_tokens,
                    super::qwen4_prefill_compact::shape_from_config(ctx.config)
                        .unwrap_or(super::qwen4_compact_contract::Qwen4MoeShape::FLASH_NEXT),
                    w4_mode,
                    ctx.buffers.sizes().expert_up_out,
                    ctx.buffers.sizes().expert_gate_out,
                )
        {
            use super::qwen4_prefill_compact::qwen4_moe_w4a4 as w4a4;
            let (w4_xq, w4_xs, w4_xscale2) = w4_layout.input_ptrs(ctx.buffers.expert_up_out());
            let v32_k = self
                .qwen4_compact
                .and_then(|c| c.wide)
                .and_then(|w| w.w4a4_v32);
            if num_experts == 256
                && self.active_loop_lora().is_none()
                && self.correction_bias_dev.is_none()
                && !super::dump::enabled()
                && (atlas_core::device::active_sm_count() > 64 || num_tokens >= 3072)
                && let Some(ref v32_rtr) = v32_k
                && w4a4::try_launch_router_w4a4_topk_256_k8(
                    ctx.gpu,
                    v32_rtr,
                    w4_xq,
                    w4_xs,
                    w4_xscale2,
                    nvfp4.weight,
                    nvfp4.weight_scale,
                    nvfp4.weight_scale_2,
                    indices_dev,
                    weights_dev,
                    num_tokens,
                    num_experts,
                    top_k,
                    ctx.config.norm_topk_prob,
                    h as usize,
                    stream,
                )?
            {
                router_topk_fused = true;
            } else if self.active_loop_lora().is_none()
                && self.correction_bias_dev.is_none()
                && !super::dump::enabled()
                && crate::layers::qwen4_fast_proj::nvfp4::try_launch_router_w4a4_topk_512_k10(
                    ctx.gpu,
                    w4_xq,
                    w4_xs,
                    w4_xscale2,
                    nvfp4,
                    indices_dev,
                    weights_dev,
                    num_tokens,
                    num_experts as usize,
                    h as usize,
                    top_k,
                    ctx.config.norm_topk_prob,
                    stream,
                )?
            {
                router_topk_fused = true;
            } else if num_experts == 256
                && let Some(ref v32_rtr) = v32_k
                && w4a4::try_launch_router_w4a4_gemm_v32(
                    ctx.gpu,
                    v32_rtr,
                    w4_xq,
                    w4_xs,
                    w4_xscale2,
                    nvfp4.weight,
                    nvfp4.weight_scale,
                    nvfp4.weight_scale_2,
                    gate_logits,
                    num_tokens,
                    num_experts as usize,
                    h as usize,
                    stream,
                )?
            {
            } else {
                crate::layers::qwen4_fast_proj::nvfp4::launch_router_w4a4_gemm(
                    ctx.gpu,
                    w4_xq,
                    w4_xs,
                    w4_xscale2,
                    nvfp4,
                    gate_logits,
                    num_tokens,
                    num_experts as usize,
                    h as usize,
                    stream,
                )?;
            }
        } else if num_tokens >= 1024
            && crate::layers::qwen4_fast_proj::fp8_tensor_scales()
            && let Some(ref nvfp4) = self.gate_nvfp4
        {
            let _router_pad_guard = crate::layers::qwen4_fast_proj::PadRowsGuard::enter(
                ctx.buffers
                    .sizes()
                    .gate_logits
                    .checked_div(num_experts as usize * 2)
                    .unwrap_or(0),
            );
            crate::layers::qwen4_fast_proj::fp8_gemm_ex(
                ctx.gpu,
                router_in,
                nvfp4,
                gate_logits,
                num_tokens,
                num_experts as usize,
                h as usize,
                num_experts as usize,
                Some((0, 0)),
                stream,
            )?;
        } else if let Some(fp8) = self.gate_fp8 {
            ops::fp8_gemm_n128(
                ctx.gpu,
                self.fp8_gemm_k,
                router_in,
                fp8,
                gate_logits,
                n,
                num_experts,
                h,
                stream,
            )?;
        } else if let Some(ref nvfp4) = self.gate_nvfp4 {
            if !super::qwen4_router_pipe::try_launch_router_gemm(
                ctx.gpu,
                router_in,
                nvfp4,
                gate_logits,
                n,
                num_experts,
                h,
                stream,
            )? {
                ops::w4a16_gemm(
                    ctx.gpu,
                    self.w4a16_gemm,
                    router_in,
                    nvfp4,
                    gate_logits,
                    n,
                    num_experts,
                    h,
                    stream,
                )?;
            }
        } else {
            anyhow::ensure!(
                !self.weights.gate.weight.is_null(),
                "MoE BF16 router was released (ATLAS_QWEN4_DENSE_DEDUP); this route needs the NVFP4 router"
            );
            ops::dense_gemm(
                ctx.gpu,
                self.dense_gemm,
                router_in,
                &self.weights.gate,
                gate_logits,
                n,
                num_experts,
                h,
                stream,
            )?;
        }
        crate::layers::qwen4_fast_proj::clear_prequant_fp8_act();
        if !router_topk_fused {
            if let Some(lora) = self.active_loop_lora() {
                lora.add_router(router_in, gate_logits, n as usize, stream)?;
            }
            super::dump::dump_gate_logits(ctx.gpu, stream, gate_logits, n, num_experts)?;
        }
        prof_step!("gate_gemm");
        if let Some(deferred) = deferred_shared_w4a8.take() {
            self.fork_qwen4_shared_w4a8_overlap(deferred, ctx.gpu, stream)?;
        }

        // 2. Batched topK dispatch. DeepSeek-V3 / MiniMax-M2 use sigmoid
        //    + correction bias (detected via `correction_bias_dev`);
        //    every other model takes the softmax path (no behavior
        //    change — this is additive).
        if !router_topk_fused {
            if let Some(bias) = self.correction_bias_dev {
                ops::moe_topk_sigmoid_batched(
                    ctx.gpu,
                    self.moe_topk_sigmoid_batched_k,
                    gate_logits,
                    bias,
                    indices_dev,
                    weights_dev,
                    num_experts,
                    top_k,
                    ctx.config.norm_topk_prob,
                    1.0,
                    n,
                    stream,
                )?;
            } else if !super::qwen4_topk_warp::try_launch(
                ctx.gpu,
                gate_logits,
                indices_dev,
                weights_dev,
                num_experts,
                top_k,
                ctx.config.norm_topk_prob,
                n,
                stream,
            )? {
                // ATLAS_QWEN4_PREFILL_MOE_TOPK_WARP (default off) takes the branch above with the
                // bit-identical warp-per-token twin; this is the shipping block-per-token kernel.
                ops::moe_topk_softmax_batched(
                    ctx.gpu,
                    self.moe_topk_batched,
                    gate_logits,
                    indices_dev,
                    weights_dev,
                    num_experts,
                    top_k,
                    ctx.config.norm_topk_prob,
                    n,
                    stream,
                )?;
            }
        }
        super::dump::dump_expert_ids(ctx.gpu, stream, indices_dev, weights_dev, n, top_k)?;
        prof_step!("topk");

        let is_ep_prefill_early =
            ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1);
        if is_ep_prefill_early {
            let (ep_start, ep_end) = ctx.config.local_expert_range();
            super::qwen4_compact_ops::launch_ep_mask_remote_weights(
                ctx.gpu,
                indices_dev,
                weights_dev,
                ep_start,
                ep_end,
                total_expanded,
                stream,
            )?;
        }

        // Standalone QTIP prefill (all lengths: fuses `prerot_and_buckets` + `pf64_8w` +
        // `reduce_slots8_blend_bf16`, skipping `moe_sort_by_expert` and the extra `moe_batched_blend`
        // read-modify-write!) and large native-FP8 routed prefill chunks (`rows > single_shot_cap`,
        // e.g. 16K wide chunks) so `expert_down_out` never overflows.
        let chunked_routed_mode = if let Some(qtip) = self.qtip_prefill()
            && self.pre_expert_norm.is_none()
            && !super::dump::enabled()
        {
            Some(Ok(qtip))
        } else if self.has_fp8_routed()
            && num_tokens > self.fp8_prefill_single_shot_cap(ctx)
            && self.pre_expert_norm.is_none()
        {
            Some(Err(()))
        } else {
            None
        };
        if let Some(mode) = chunked_routed_mode {
            let output = ctx.buffers.moe_output();
            let shared_down_out = ctx.buffers.attn_output();
            let is_ep_prefill =
                ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1);
            let gate_w = self.weights.shared_expert_gate.weight;
            // Always drain any stale `GATE_SCALARS_READY` entry, but only forward precomputed
            // gate scalars into QTIP's `reduce_slots8_blend_gatepre_bf16` when explicitly opted in
            // via `ATLAS_QWEN4_QTIP_PREFILL_GATEPRE=1` so existing recipes that set
            // `ATLAS_QWEN4_PREFILL_MHC_GATEPRE=1` never change numerics silently (#0394).
            let qtip_gatepre_opt_in =
                mode.is_ok() && super::qtip_backend::qtip_prefill_gatepre_enabled()?;
            let drained_gate_scalars =
                super::qwen4_compact_ops::take_gate_scalars(input, gate_w, num_tokens);
            let mut precomputed_gate_scalars = if qtip_gatepre_opt_in {
                drained_gate_scalars
            } else {
                DevicePtr::NULL
            };
            // On QTIP prefill, `qwen4_compact_ops` does not run, so any `gate_scalars`
            // precomputed by `upmix_roof` / `prefill_fused` (`ATLAS_QWEN4_PREFILL_MHC_GATEPRE=1`)
            // remain in `MXFP8_READY`. When `ATLAS_QWEN4_QTIP_PREFILL_GATEPRE=1` is enabled,
            // consume that exact matching record here so `reduce_slots8_blend_gatepre_bf16`
            // reuses the precomputed gate scalars without re-reading `[num_tokens, H]` BF16
            // `normed` from DRAM.
            let h_usize = ctx.config.hidden_size;
            if qtip_gatepre_opt_in
                && precomputed_gate_scalars.is_null()
                && ctx.buffers.sizes().expert_up_out >= num_tokens * (h_usize + h_usize / 32)
            {
                let xq = ctx.buffers.expert_up_out();
                let xs = xq.offset(num_tokens * h_usize);
                let ss_ptr = ctx.buffers.moe_gate_scalars();
                if let Some(pre) = crate::layers::qwen4_hyper::prefill_fused::take_prequant_mxfp8(
                    input, xq, xs, num_tokens, stream,
                ) && pre.has_gate_scalars(gate_w, ss_ptr)
                {
                    precomputed_gate_scalars = ss_ptr;
                }
            }
            let qtip_fused_blend = if mode.is_ok()
                && has_shared
                && !is_ep_prefill
                && !shared_down_out.is_null()
                && shared_down_out.0.is_multiple_of(16)
                && input.0.is_multiple_of(16)
                && output.0.is_multiple_of(16)
                && (gate_w.is_null() || gate_w.0.is_multiple_of(16))
            {
                if use_overlap {
                    overlap_join_guard.join()?;
                }
                super::qtip_backend::QtipPrefillSharedBlend::from_gate(
                    shared_down_out,
                    gate_w,
                    Some(precomputed_gate_scalars),
                )
            } else {
                super::qtip_backend::QtipPrefillSharedBlend::None
            };
            let routed_res = match mode {
                Ok(qtip) => self.forward_qtip_prefill_chunked(
                    &qtip,
                    input,
                    indices_dev,
                    weights_dev,
                    output,
                    qtip_fused_blend,
                    num_tokens,
                    ctx,
                    stream,
                ),
                Err(()) => self.forward_fp8_prefill_chunked(
                    input,
                    indices_dev,
                    weights_dev,
                    output,
                    num_tokens,
                    ctx,
                    stream,
                ),
            };
            let join_res = shared_overlap_guard.join();
            routed_res?;
            join_res?;
            let _ = crate::layers::qwen4_hyper::pending::take_shared_out_mxfp8(
                shared_down_out,
                num_tokens,
            );
            if has_shared && !is_ep_prefill && !qtip_fused_blend.is_fused() {
                if use_overlap {
                    overlap_join_guard.join()?;
                }
                ops::moe_batched_blend(
                    ctx.gpu,
                    self.moe_batched_blend,
                    output,
                    shared_down_out,
                    input,
                    self.weights.shared_expert_gate.weight,
                    h,
                    n,
                    stream,
                )?;
            }
            if is_ep_prefill && let Some(comm) = ctx.comm {
                if ctx.graph_capture {
                    comm.all_reduce(output.0, num_tokens * h as usize * 2)?;
                } else {
                    comm.all_reduce_async(output.0, num_tokens * h as usize * 2, stream)?;
                }
                if has_shared {
                    if use_overlap {
                        overlap_join_guard.join()?;
                    }
                    ops::moe_batched_blend(
                        ctx.gpu,
                        self.moe_batched_blend,
                        output,
                        shared_down_out,
                        input,
                        self.weights.shared_expert_gate.weight,
                        h,
                        n,
                        stream,
                    )?;
                }
            }
            return Ok(());
        }

        // 3. Sort tokens by expert → L2-optimized ordering.
        let te = total_expanded as usize;
        let ne = num_experts as usize;
        let sorted_token_ids = gate_logits;
        let sorted_expert_ids = gate_logits.offset(te * 4);
        let expert_offsets = gate_logits.offset(te * 4 * 2);
        let perm_off = super::forward_k5::token_to_perm_offset_for_context(
            ctx,
            num_tokens,
            crate::layers::qwen4_hyper::prefill_inject::selection()?.gatepre,
        );
        let token_to_perm = gate_logits.offset(perm_off);
        if is_ep_prefill_early
            || self.has_fq4_routed()
            || self.has_qtip_prefill()
            || self.has_fp8_routed()
            || super::dump::enabled()
            || !super::qwen4_router_pipe::fused_sort_plan_active(
                qwen4_compact_active,
                self.qwen4_compact,
                num_tokens,
            )?
        {
            ops::moe_sort_by_expert(
                ctx.gpu,
                self.moe_sort_by_expert,
                indices_dev,
                sorted_token_ids,
                sorted_expert_ids,
                expert_offsets,
                token_to_perm,
                total_expanded,
                num_experts,
                top_k,
                stream,
            )?;
        }
        prof_step!("sort");

        // 3.5. Pre-expert norm: norm the input for expert dispatch (Gemma-4 26B).
        // Router already used the raw input for routing; now norm for experts.
        // IMPORTANT: write to scratch (ssm_deinterleaved), NOT in-place — `input` is
        // the residual and must be preserved for the subsequent residual add.
        let expert_input = if let Some(ref norm_w) = self.pre_expert_norm {
            let need_bytes = num_tokens
                .checked_mul(h as usize)
                .and_then(|elems| elems.checked_mul(2))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "MoE pre_expert_norm buffer size overflow (M={num_tokens}, H={h})"
                    )
                })?;
            anyhow::ensure!(
                need_bytes <= ctx.buffers.sizes().ssm_deinterleaved,
                "MoE pre_expert_norm needs {need_bytes} B (M={num_tokens}, H={h}) but ssm_deinterleaved is only {} B",
                ctx.buffers.sizes().ssm_deinterleaved,
            );
            let normed_buf = ctx.buffers.ssm_deinterleaved();
            let n_tokens = num_tokens as u32;
            let eps = ctx.config.rms_norm_eps as f32;
            ops::rms_norm(
                ctx.gpu,
                self.pre_expert_norm_k,
                input,
                norm_w,
                normed_buf,
                n_tokens,
                h,
                eps,
                stream,
            )?;
            normed_buf
        } else {
            input
        };
        prof_step!("pre_expert_norm");

        super::qwen4_prefill_compact::qwen4_moe_w4a4::attach_direct_accum_routing(
            token_to_perm,
            weights_dev,
        );
        // 4-6. Routed grouped-GEMM phase (grid sizing → grouped gate+up
        // GEMM → SiLU → grouped down GEMM). Hoisted to forward_prefill_routed.rs
        // to keep this file under the 500 LoC cap; behavior identical.
        let routed_result = self.run_routed_grouped_gemm(
            expert_input,
            expert_offsets,
            sorted_token_ids,
            n,
            h,
            inter,
            num_experts,
            top_k,
            num_tokens,
            ne,
            &mut t0,
            ctx,
            stream,
        );
        // Join any deferred side-stream `shared_w4a8` launch back onto `stream` before
        // `shared_out` (`attn_output`) is consumed, deferred into `PendingInject::combine`,
        // or dropped on a routed error.
        let join_result = shared_overlap_guard.join();
        routed_result?;
        join_result?;
        let (direct_accum_incomplete, direct_accum_done) =
            super::qwen4_prefill_compact::qwen4_moe_w4a4::finish_direct_accum();
        anyhow::ensure!(
            !direct_accum_incomplete,
            "v32_w4a4 direct-accum: shared_expert seeded moe_output but routed DOWN did not execute direct-accum"
        );
        if direct_accum_done {
            let _ = super::qwen4_compact_ops::take_gate_scalars(
                input,
                self.weights.shared_expert_gate.weight,
                num_tokens,
            );
            return Ok(());
        }
        let expert_down_out = ctx.buffers.expert_down_out();
        // ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8: this dispatch may have written
        // payload + scales, optionally followed by one packed residual-u32 per
        // MX32 group. Carry that explicit ABI through both combine paths.
        let slot_storage = super::qwen4_compact_ops::take_slot_storage();
        let slot_layout = super::qwen4_prefill_compact::slot_layout_for_hidden(
            n as usize * top_k as usize,
            h as usize,
            slot_storage,
        )?;
        let slot_scales = slot_layout
            .scales_offset
            .map_or(spark_runtime::gpu::DevicePtr::NULL, |offset| {
                expert_down_out.offset(offset)
            });
        let slot_corrections = slot_layout
            .corrections_offset
            .map_or(spark_runtime::gpu::DevicePtr::NULL, |offset| {
                expert_down_out.offset(offset)
            });

        // A Qwen4 MLP hyperconnection may take the output combine (steps 7-8)
        // into its next preparation (ATLAS_QWEN4_PREFILL_MHC_FUSED=combine).
        let is_ep_prefill =
            ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1);
        let gate_scalars = if crate::layers::qwen4_hyper::prefill_inject::selection()?.gatepre {
            super::qwen4_compact_ops::take_gate_scalars(
                input,
                self.weights.shared_expert_gate.weight,
                num_tokens,
            )
        } else {
            spark_runtime::gpu::DevicePtr::NULL
        };
        let shared_down_out = ctx.buffers.attn_output();
        let shared_mxfp8 = slot_storage.is_mxfp4()
            && crate::layers::qwen4_hyper::pending::take_shared_out_mxfp8(
                shared_down_out,
                num_tokens,
            );
        let moe_combine = crate::layers::qwen4_hyper::pending::MoeCombine {
            slot_scales,
            slot_corrections,
            expert_out: expert_down_out,
            token_to_perm,
            topk_weights: weights_dev,
            shared_out: shared_down_out,
            gate_input: input,
            shared_gate: self.weights.shared_expert_gate.weight,
            gate_scalars,
            topk: top_k,
            mxfp4: slot_storage.is_mxfp4(),
            shared_mxfp8,
        };
        if has_shared
            && !is_ep_prefill
            && !use_overlap
            && !super::dump::enabled()
            && crate::layers::qwen4_hyper::pending::record_combine(moe_combine)
        {
            return Ok(());
        }

        // 7 + 8. Unpermute + weighted reduce + shared expert blend.
        let output = ctx.buffers.moe_output();
        if slot_storage.is_mxfp4() {
            crate::layers::qwen4_hyper::pending::materialize_combine(
                &moe_combine,
                output,
                n as usize,
                ctx.gpu,
                stream,
            )?;
            return Ok(());
        }
        let fused_unpermute_blend = has_shared
            && !is_ep_prefill
            && !use_overlap
            && !super::dump::enabled()
            && slot_storage.is_mxfp8()
            && !slot_storage.has_corrections()
            && !gate_scalars.is_null()
            && matches!((h, top_k), (2560, 10) | (2048, 8))
            && n > 0;
        let ran_fused_unpermute_blend = if fused_unpermute_blend
            && let Some(k) = self
                .qwen4_compact
                .and_then(|c| c.wide)
                .and_then(|w| w.unpermute_blend_mxfp8)
        {
            super::qwen4_compact_ops::launch_unpermute_reduce_blend_mxfp8_bf16(
                super::qwen4_compact_ops::UnpermuteBlendArgs {
                    gpu: ctx.gpu,
                    legacy_kernel: k,
                    slot_q: expert_down_out,
                    slot_s: slot_scales,
                    shared_out: ctx.buffers.attn_output(),
                    ss_ptr: gate_scalars,
                    output,
                    token_to_perm,
                    topk_weights: weights_dev,
                    hidden: h,
                    rows: n as usize,
                    top_k,
                    routed_status: spark_runtime::gpu::DevicePtr::NULL,
                    shared_status: spark_runtime::gpu::DevicePtr::NULL,
                    sticky_err: spark_runtime::gpu::DevicePtr::NULL,
                    stream,
                },
            )?;
            true
        } else {
            false
        };
        if !ran_fused_unpermute_blend && slot_storage.is_mxfp8() {
            let unpermute = anyhow::Context::context(
                self.qwen4_compact
                    .and_then(|k| k.wide)
                    .and_then(|w| w.unpermute_mxfp8),
                "MXFP8 slot rows without the MXFP8 unpermute kernel",
            )?;
            if slot_storage.has_corrections() {
                crate::model::qwen4_prefill_engagement::preflight_slot_r2(
                    crate::model::qwen4_prefill_engagement::MoeSlotR2Consumer::Direct,
                    num_tokens,
                )?;
            }
            let launch = spark_runtime::kernel_args::KernelLaunch::new(ctx.gpu, unpermute)
                .grid([n, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(expert_down_out)
                .arg_ptr(slot_scales);
            let launch = if slot_storage.has_corrections() {
                launch.arg_ptr(slot_corrections)
            } else {
                launch
            };
            launch
                .arg_ptr(output)
                .arg_ptr(token_to_perm)
                .arg_ptr(weights_dev)
                .arg_u32(h)
                .arg_u32(n)
                .arg_u32(top_k)
                .launch(stream)?;
            if slot_storage.has_corrections() {
                crate::model::qwen4_prefill_engagement::commit_slot_r2(
                    crate::model::qwen4_prefill_engagement::MoeSlotR2Consumer::Direct,
                );
            }
        } else if !ran_fused_unpermute_blend {
            ops::moe_unpermute_reduce_indexed(
                ctx.gpu,
                self.moe_unpermute_reduce,
                expert_down_out,
                output,
                token_to_perm,
                weights_dev,
                h,
                n,
                top_k,
                stream,
            )?;
        }

        // 8. Blend shared expert: output += sigmoid(dot(input, gate)) * shared
        // Skip when has_shared == false (no shared expert in this model config)
        // or when the fused v17 unpermute+blend kernel already blended using gate_scalars.
        // EP fix: defer shared expert blend until AFTER all-reduce to avoid doubling.
        if has_shared && !is_ep_prefill && !ran_fused_unpermute_blend {
            let shared_down_out = ctx.buffers.attn_output();
            if use_overlap {
                overlap_join_guard.join()?;
            }
            super::dump::dump_routed_only(ctx.gpu, stream, output, n, h)?;
            super::dump::dump_shared_out(ctx.gpu, stream, shared_down_out, n, h)?;
            super::dump::dump_shared_gate(
                ctx.gpu,
                stream,
                input,
                self.weights.shared_expert_gate.weight,
                n,
                h,
            )?;
            ops::moe_batched_blend(
                ctx.gpu,
                self.moe_batched_blend,
                output,
                shared_down_out,
                input,
                self.weights.shared_expert_gate.weight,
                h,
                n,
                stream,
            )?;
        }
        super::dump::dump_moe_out(ctx.gpu, stream, output, n, h)?;
        prof_step!("unpermute_blend");

        // EP all-reduce
        if ctx.config.ep_world_size > 1
            && let Some(comm) = ctx.comm
            && comm.world_size() > 1
        {
            let _t0 = if ctx.profile {
                ctx.gpu.synchronize(stream)?;
                Some(std::time::Instant::now())
            } else {
                None
            };
            if ctx.graph_capture {
                comm.all_reduce(output.0, num_tokens * h as usize * 2)?;
            } else {
                comm.all_reduce_async(output.0, num_tokens * h as usize * 2, stream)?;
            }
            if let Some(t0) = _t0 {
                ctx.gpu.synchronize(stream)?;
                tracing::info!(
                    "  EP allreduce (moe out) N={}: {}µs",
                    num_tokens,
                    t0.elapsed().as_micros(),
                );
            }
            // Add shared expert ONCE after all-reduce (prevents EP doubling)
            if has_shared {
                let shared_down_out = ctx.buffers.attn_output();
                if use_overlap {
                    overlap_join_guard.join()?;
                }
                ops::moe_batched_blend(
                    ctx.gpu,
                    self.moe_batched_blend,
                    output,
                    shared_down_out,
                    input,
                    self.weights.shared_expert_gate.weight,
                    h,
                    n,
                    stream,
                )?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod router_tk64_tests {
    use super::{KernelHandle, router_bf16_tk64_eligible, validate_router_bf16_tk64};

    #[test]
    fn small_tail_uses_incumbent_route() {
        assert!(!router_bf16_tk64_eligible(true, 1));
        assert!(!router_bf16_tk64_eligible(true, 31));
        assert!(router_bf16_tk64_eligible(true, 32));
        assert!(!router_bf16_tk64_eligible(false, 8192));
    }

    #[test]
    fn accepts_minimum_and_ragged_token_counts() {
        for rows in [32, 33, 4096, 8192] {
            assert!(validate_router_bf16_tk64(rows, 2560, 512, true, KernelHandle(1)).is_ok());
        }
    }

    #[test]
    fn enforces_cuda_grid_y_limit() {
        assert!(validate_router_bf16_tk64(1_048_560, 2560, 512, true, KernelHandle(1)).is_ok());
        assert!(validate_router_bf16_tk64(1_048_561, 2560, 512, true, KernelHandle(1)).is_err());
    }

    #[test]
    fn refuses_incompatible_route_shape_or_missing_kernel() {
        for (rows, hidden, experts, bf16, kernel) in [
            (31, 2560, 512, true, 1),
            (32, 2048, 512, true, 1),
            (32, 2560, 256, true, 1),
            (32, 2560, 512, false, 1),
            (32, 2560, 512, true, 0),
        ] {
            assert!(
                validate_router_bf16_tk64(rows, hidden, experts, bf16, KernelHandle(kernel))
                    .is_err()
            );
        }
        if let Some(rows) = (u32::MAX as usize).checked_add(1) {
            assert!(validate_router_bf16_tk64(rows, 2560, 512, true, KernelHandle(1)).is_err());
        }
    }

    #[test]
    fn prefill_shared_overlap_enables_on_high_sm_discrete_and_respects_overrides() {
        use super::resolve_prefill_shared_overlap;

        // GB10 (48 SMs, integrated) and unset unit-test state stay disabled.
        assert!(!resolve_prefill_shared_overlap(None, 48, Some(true)));
        assert!(!resolve_prefill_shared_overlap(None, 48, None));
        assert!(!resolve_prefill_shared_overlap(None, 128, Some(true)));
        assert!(!resolve_prefill_shared_overlap(None, 128, None));
        assert!(!resolve_prefill_shared_overlap(None, 48, Some(false)));

        // Discrete GPUs with >= 64 SMs enable dual-stream shared+routed overlap by default.
        for sm in [64u32, 110, 170, 188] {
            assert!(
                resolve_prefill_shared_overlap(None, sm, Some(false)),
                "discrete sm={sm} should default enabled"
            );
            assert!(
                !resolve_prefill_shared_overlap(Some("0"), sm, Some(false)),
                "explicit =0 must disable on sm={sm}"
            );
            assert!(
                !resolve_prefill_shared_overlap(Some("off"), sm, Some(false)),
                "explicit =off must disable on sm={sm}"
            );
        }

        // Explicit =1 overrides even on 48-SM integrated devices.
        assert!(resolve_prefill_shared_overlap(Some("1"), 48, Some(true)));
    }
}
