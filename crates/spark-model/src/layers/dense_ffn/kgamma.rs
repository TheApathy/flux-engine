// SPDX-License-Identifier: AGPL-3.0-only

//! Speculative K-gamma / multi-sequence batched verification forward passes for `DenseFfnLayer`.

use anyhow::{Context, Result, bail};
use spark_runtime::gpu::DevicePtr;

use super::layer::{DenseFfnLayer, FfnActivation};
use super::policy::{
    ExactFfnDispatch, ExactFfnMaterializedAvailability, ExactFfnMaterializedRoute,
    ExactFfnPhysicalRoute, FFN_KGAMMA_AUTO_TC_SM_THRESHOLD, FFN_KGAMMA_WIDE_MAX_ROWS, FfnTcPolicy,
    exact_ffn_auto_kgamma_applicable, exact_ffn_dispatch, exact_ffn_lowreg_gate_up_m16_enabled,
    exact_ffn_materialized_route_with_policy, exact_ffn_physical_route_with_policy,
    exact_ffn_row_offsets, exact_ffn_split_m8_enabled, exact_ffn_tc_override,
    ffn_tc_active_for_rows, ffn_tc_policy, kgamma_fused_gateup_active, kgamma_m32_allowed,
    kgamma_m128_active, kgamma_wide_active, w3_kgamma_applicable, w3_kgamma_applicable_with_policy,
};
#[cfg(feature = "cuda")]
use super::policy::{kgamma_cublaslt_min_m, kgamma_cublaslt_opt_in};
use super::sm120_coalesced::{
    sm120_coalesced_m16_env_enabled, sm120_coalesced_max_m, try_coalesced_nvfp4_sm120_small_m,
    try_coalesced_nvfp4_sm120_small_m_gateup_silu,
};
use crate::layer::ForwardContext;
use crate::layers::ops;

impl DenseFfnLayer {
    fn measure_exact_kgamma_inputs(
        &self,
        input: DevicePtr,
        gate_out: DevicePtr,
        up_out: DevicePtr,
        ctx: &ForwardContext,
        hidden: u32,
        intermediate: u32,
        stream: u64,
    ) -> Result<()> {
        if !self.sparsity_measure_active() || ctx.graph_capture {
            return Ok(());
        }

        let (hist_g, count_g, hist_d, count_d, meas_silu) =
            self.ensure_sparsity_meas(ctx.gpu, intermediate as usize)?;
        self.measure_sparsity_site(ctx, input, hist_g, count_g, hidden, stream)?;
        ops::silu_mul(
            ctx.gpu,
            self.act_mul,
            gate_out,
            up_out,
            meas_silu,
            intermediate,
            stream,
        )?;
        self.measure_sparsity_site(ctx, meas_silu, hist_d, count_d, intermediate, stream)?;
        self.maybe_dump_sparsity(ctx, "dense_ffn_kgamma_exact", stream)
    }

    fn forward_kgamma_exact_split_m8_down(
        &self,
        ctx: &ForwardContext,
        hidden: u32,
        intermediate: u32,
        stream: u64,
    ) -> Result<()> {
        const GROUP_ROWS: u32 = 8;
        let preactivation = ctx.buffers.ssm_conv_out_f32();
        let output = ctx.buffers.moe_output();

        for first_row in [0, GROUP_ROWS] {
            let offsets = exact_ffn_row_offsets(first_row, hidden, intermediate)
                .ok_or_else(|| anyhow::anyhow!("exact FFN M8 down row-offset overflow"))?;
            ops::w4a16_gemv_f32_input_exact(
                ctx.gpu,
                self.exact_ffn_kernels,
                preactivation.offset(offsets.preactivation),
                &self.weights.down_proj,
                output.offset(offsets.output),
                GROUP_ROWS,
                hidden,
                intermediate,
                stream,
            )?;
        }
        Ok(())
    }

    fn forward_kgamma_exact_lowreg_gate_up_m16(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        hidden: u32,
        intermediate: u32,
        stream: u64,
    ) -> Result<()> {
        const ROWS: u32 = 16;
        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();
        let preactivation = ctx.buffers.ssm_conv_out_f32();

        ops::w4a16_gemv_gate_exact_m16_lowreg(
            ctx.gpu,
            self.exact_ffn_lowreg_m16,
            input,
            &self.weights.gate_proj,
            gate_out,
            ROWS,
            intermediate,
            hidden,
            stream,
        )?;
        ops::w4a16_gemv_up_exact_m16_lowreg(
            ctx.gpu,
            self.exact_ffn_lowreg_m16,
            input,
            &self.weights.up_proj,
            up_out,
            ROWS,
            intermediate,
            hidden,
            stream,
        )?;
        self.measure_exact_kgamma_inputs(
            input,
            gate_out,
            up_out,
            ctx,
            hidden,
            intermediate,
            stream,
        )?;
        ops::w4a16_gate_up_materialize_f32_m16(
            ctx.gpu,
            self.exact_ffn_lowreg_m16,
            gate_out,
            up_out,
            preactivation,
            ROWS,
            intermediate,
            stream,
        )?;
        self.forward_kgamma_exact_split_m8_down(ctx, hidden, intermediate, stream)?;
        if self.down_proj_eym.is_some() {
            let act_elems = ROWS.checked_mul(intermediate).ok_or_else(|| {
                anyhow::anyhow!(
                    "dense_ffn exact M16 EYM activation element overflow ({ROWS} * {intermediate})"
                )
            })?;
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                act_elems,
                stream,
            )?;
            self.apply_down_proj_eym(
                ctx.gpu,
                gate_out,
                ctx.buffers.moe_output(),
                ROWS as usize,
                stream,
            )?;
        }
        Ok(())
    }

    fn forward_kgamma_exact_split_m8(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        hidden: u32,
        intermediate: u32,
        stream: u64,
    ) -> Result<()> {
        const GROUP_ROWS: u32 = 8;
        if ops::exact_ffn_lowreg_m16_route(
            2 * GROUP_ROWS,
            exact_ffn_lowreg_gate_up_m16_enabled(),
            self.exact_ffn_lowreg_m16,
        ) == Some(ops::ExactFfnLowregM16Route::Lowreg)
        {
            return self.forward_kgamma_exact_lowreg_gate_up_m16(
                input,
                ctx,
                hidden,
                intermediate,
                stream,
            );
        }
        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();
        let preactivation = ctx.buffers.ssm_conv_out_f32();
        let output = ctx.buffers.moe_output();

        for first_row in [0, GROUP_ROWS] {
            let offsets = exact_ffn_row_offsets(first_row, hidden, intermediate)
                .ok_or_else(|| anyhow::anyhow!("exact FFN M8 row-offset overflow"))?;
            let input_group = input.offset(offsets.input);
            let gate_group = gate_out.offset(offsets.gate_up);
            let up_group = up_out.offset(offsets.gate_up);
            let preactivation_group = preactivation.offset(offsets.preactivation);
            let output_group = output.offset(offsets.output);

            ops::w4a16_gemv_dual_exact(
                ctx.gpu,
                self.exact_ffn_kernels,
                input_group,
                &self.weights.gate_proj,
                gate_group,
                &self.weights.up_proj,
                up_group,
                GROUP_ROWS,
                intermediate,
                hidden,
                stream,
            )?;
            self.measure_exact_kgamma_inputs(
                input_group,
                gate_group,
                up_group,
                ctx,
                hidden,
                intermediate,
                stream,
            )?;
            ops::w4a16_gemv_dual_silu_f32_exact(
                ctx.gpu,
                self.exact_ffn_kernels,
                gate_group,
                up_group,
                preactivation_group,
                GROUP_ROWS,
                intermediate,
                stream,
            )?;
            ops::w4a16_gemv_f32_input_exact(
                ctx.gpu,
                self.exact_ffn_kernels,
                preactivation_group,
                &self.weights.down_proj,
                output_group,
                GROUP_ROWS,
                hidden,
                intermediate,
                stream,
            )?;
            if self.down_proj_eym.is_some() {
                let act_elems = GROUP_ROWS.checked_mul(intermediate).ok_or_else(|| {
                    anyhow::anyhow!(
                        "dense_ffn exact M8 EYM activation element overflow ({GROUP_ROWS} * {intermediate})"
                    )
                })?;
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_group,
                    up_group,
                    gate_group,
                    act_elems,
                    stream,
                )?;
                self.apply_down_proj_eym(
                    ctx.gpu,
                    gate_group,
                    output_group,
                    GROUP_ROWS as usize,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    fn forward_kgamma_exact(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        let hidden = ctx.config.hidden_size as u32;
        let intermediate = ctx.config.intermediate_size as u32;
        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        if exact_ffn_physical_route_with_policy(
            rows,
            intermediate,
            exact_ffn_split_m8_enabled(),
            self.exact_ffn_kernels
                .tier_is_complete(ops::ExactFfnTier::M8),
            self.exact_ffn_kernels.materialized_m8_is_complete(),
            ctx.buffers.sizes().ssm_conv_out_f32,
            crate::layers::deterministic_batch::deterministic_batch_policy_or_disabled(),
        ) == ExactFfnPhysicalRoute::SplitM8x2
        {
            return self.forward_kgamma_exact_split_m8(input, ctx, hidden, intermediate, stream);
        }

        // Attention/SSM has completed before FFN on this stream, so its FP32
        // recurrence workspace is dead until the next layer. Reuse it only
        // when the arena's authoritative byte capacity covers every row.
        let route = exact_ffn_materialized_route_with_policy(
            rows,
            intermediate,
            ExactFfnMaterializedAvailability {
                m8_dual_silu: self.exact_ffn_kernels.dual_silu_f32_m8_is_present(),
                m8_f32_down: self.exact_ffn_kernels.f32_input_m8_is_present(),
                m17_dual_silu: self.exact_ffn_kernels.dual_silu_f32_m17_is_present(),
                m17_f32_down: self.exact_ffn_kernels.f32_input_m17_is_present(),
                // The fused stage does not expose gate/up tensors required by
                // sparsity diagnostics or EYM spike input materialization; retain
                // the split exact route then.
                m17_fused_dual_silu: self.exact_ffn_kernels.fused_materialized_m17_is_present()
                    && (!self.sparsity_measure_active() || ctx.graph_capture)
                    && self.down_proj_eym.is_none(),
            },
            ctx.buffers.sizes().ssm_conv_out_f32,
            crate::layers::deterministic_batch::deterministic_batch_policy()?,
        );

        let preactivation_f32 = ctx.buffers.ssm_conv_out_f32();
        match route {
            ExactFfnMaterializedRoute::FusedM17 => {
                ops::w4a16_gemv_dual_materialize_f32_exact_m17(
                    ctx.gpu,
                    self.exact_ffn_kernels,
                    input,
                    &self.weights.gate_proj,
                    &self.weights.up_proj,
                    preactivation_f32,
                    rows,
                    intermediate,
                    hidden,
                    stream,
                )?;
            }
            ExactFfnMaterializedRoute::Split | ExactFfnMaterializedRoute::Inline => {
                ops::w4a16_gemv_dual_exact(
                    ctx.gpu,
                    self.exact_ffn_kernels,
                    input,
                    &self.weights.gate_proj,
                    gate_out,
                    &self.weights.up_proj,
                    up_out,
                    rows,
                    intermediate,
                    hidden,
                    stream,
                )?;
                self.measure_exact_kgamma_inputs(
                    input,
                    gate_out,
                    up_out,
                    ctx,
                    hidden,
                    intermediate,
                    stream,
                )?;
            }
        }

        match route {
            ExactFfnMaterializedRoute::Split => ops::w4a16_gemv_dual_silu_f32_exact(
                ctx.gpu,
                self.exact_ffn_kernels,
                gate_out,
                up_out,
                preactivation_f32,
                rows,
                intermediate,
                stream,
            )?,
            ExactFfnMaterializedRoute::Inline => {
                let output = ctx.buffers.moe_output();
                ops::w4a16_gemv_silu_input_exact(
                    ctx.gpu,
                    self.exact_ffn_kernels,
                    gate_out,
                    up_out,
                    &self.weights.down_proj,
                    output,
                    rows,
                    hidden,
                    intermediate,
                    stream,
                )?;
                if self.down_proj_eym.is_some() {
                    let act_elems = rows.checked_mul(intermediate).ok_or_else(|| {
                        anyhow::anyhow!(
                            "dense_ffn exact inline EYM activation element overflow ({rows} * {intermediate})"
                        )
                    })?;
                    ops::silu_mul(
                        ctx.gpu,
                        self.act_mul,
                        gate_out,
                        up_out,
                        gate_out,
                        act_elems,
                        stream,
                    )?;
                    self.apply_down_proj_eym(ctx.gpu, gate_out, output, rows as usize, stream)?;
                }
                return Ok(());
            }
            ExactFfnMaterializedRoute::FusedM17 => {}
        }
        let output = ctx.buffers.moe_output();
        ops::w4a16_gemv_f32_input_exact(
            ctx.gpu,
            self.exact_ffn_kernels,
            preactivation_f32,
            &self.weights.down_proj,
            output,
            rows,
            hidden,
            intermediate,
            stream,
        )?;
        if self.down_proj_eym.is_some() {
            let act_elems = rows.checked_mul(intermediate).ok_or_else(|| {
                anyhow::anyhow!(
                    "dense_ffn exact split EYM activation element overflow ({rows} * {intermediate})"
                )
            })?;
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                act_elems,
                stream,
            )?;
            self.apply_down_proj_eym(ctx.gpu, gate_out, output, rows as usize, stream)?;
        }
        Ok(())
    }

    fn forward_kgamma_k1_rows(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        let hidden = ctx.config.hidden_size as u32;
        let intermediate = ctx.config.intermediate_size as u32;
        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();
        let output = ctx.buffers.moe_output();

        for row in 0..rows as usize {
            let input_row = input.offset(row * hidden as usize * 2);
            let gate_row = gate_out.offset(row * intermediate as usize * 2);
            let up_row = up_out.offset(row * intermediate as usize * 2);
            let output_row = output.offset(row * hidden as usize * 2);
            ops::w4a16_decode_gemv_dual(
                ctx.gpu,
                self.w4a16_gemv_dual,
                self.w4a16_gemv_dual_sw,
                self.gemv_sw,
                input_row,
                &self.weights.gate_proj,
                gate_row,
                &self.weights.up_proj,
                up_row,
                intermediate,
                hidden,
                stream,
            )?;
            if self.down_proj_eym.is_none() {
                ops::w4a16_decode_gemv_silu_input(
                    ctx.gpu,
                    self.w4a16_gemv_silu_input,
                    self.w4a16_gemv_silu_input_sw,
                    self.gemv_sw,
                    gate_row,
                    up_row,
                    &self.weights.down_proj,
                    output_row,
                    hidden,
                    intermediate,
                    stream,
                )?;
            } else {
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_row,
                    up_row,
                    gate_row,
                    intermediate,
                    stream,
                )?;
                ops::w4a16_decode_gemv(
                    ctx.gpu,
                    self.w4a16_gemv,
                    self.w4a16_gemv_sw,
                    self.gemv_sw,
                    gate_row,
                    &self.weights.down_proj,
                    output_row,
                    hidden,
                    intermediate,
                    stream,
                )?;
                self.apply_down_proj_eym(ctx.gpu, gate_row, output_row, 1, stream)?;
            }
        }

        self.measure_exact_kgamma_inputs(input, gate_out, up_out, ctx, hidden, intermediate, stream)
    }

    /// Deterministic per-row fallback for `forward_kgamma` under
    /// `ATLAS_DETERMINISTIC_BATCH=1` when the batched exact W4+SiLU tier is
    /// ineligible (BF16, W3, GeLU, `n > 32`, or missing exact handles).
    /// Executes the exact same single-token `M=1` kernels as `decode.rs::forward`
    /// for every row `0..rows`, writing directly to `output[row]`.
    fn forward_kgamma_deterministic_per_row(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref tans_w) = self.tans_bf16_weights {
            if self.tans_bf16_gemv_k.0 != 0 {
                let _ = self.forward_tans_bf16_rows(input, rows as usize, tans_w, ctx, stream)?;
                return Ok(());
            }
            if self.bf16_weights.is_none() {
                bail!(
                    "DenseFfnLayer has tANS-BF16 weights without raw BF16 fallback, but tans_bf16_gemv_bf16 kernel is not loaded (rows={rows})"
                );
            }
        }
        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.intermediate_size as u32;
        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();
        let output = ctx.buffers.moe_output();

        for row in 0..rows as usize {
            let input_row = input.offset(row * h as usize * 2);
            let output_row = output.offset(row * h as usize * 2);
            if let Some(ref bf16w) = self.bf16_weights {
                ops::dense_gemv(
                    ctx.gpu,
                    self.dense_gemv_bf16_k,
                    input_row,
                    &bf16w.gate_proj,
                    gate_out,
                    inter,
                    h,
                    stream,
                )?;
                ops::dense_gemv(
                    ctx.gpu,
                    self.dense_gemv_bf16_k,
                    input_row,
                    &bf16w.up_proj,
                    up_out,
                    inter,
                    h,
                    stream,
                )?;
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_out,
                    up_out,
                    gate_out,
                    inter,
                    stream,
                )?;
                ops::dense_gemv(
                    ctx.gpu,
                    self.dense_gemv_bf16_k,
                    gate_out,
                    &bf16w.down_proj,
                    output_row,
                    h,
                    inter,
                    stream,
                )?;
                self.apply_down_proj_eym(ctx.gpu, gate_out, output_row, 1, stream)?;
                continue;
            }
            if self.has_w3_gemv()
                && let Some(ref w3) = self.w3_weights
            {
                ops::w3a16_gemv_dual(
                    ctx.gpu,
                    self.w3a16_gemv_dual_k,
                    input_row,
                    &w3.gate_proj,
                    gate_out,
                    &w3.up_proj,
                    up_out,
                    inter,
                    h,
                    stream,
                )?;
                ops::w3a16_gemv_silu_input(
                    ctx.gpu,
                    self.w3a16_gemv_silu_input_k,
                    gate_out,
                    up_out,
                    &w3.down_proj,
                    output_row,
                    h,
                    inter,
                    stream,
                )?;
                if self.down_proj_eym.is_some() {
                    ops::silu_mul(
                        ctx.gpu,
                        self.act_mul,
                        gate_out,
                        up_out,
                        gate_out,
                        inter,
                        stream,
                    )?;
                    self.apply_down_proj_eym(ctx.gpu, gate_out, output_row, 1, stream)?;
                }
                continue;
            }
            ops::w4a16_decode_gemv_dual(
                ctx.gpu,
                self.w4a16_gemv_dual,
                self.w4a16_gemv_dual_sw,
                self.gemv_sw,
                input_row,
                &self.weights.gate_proj,
                gate_out,
                &self.weights.up_proj,
                up_out,
                inter,
                h,
                stream,
            )?;
            match self.activation {
                FfnActivation::SiLU if self.down_proj_eym.is_none() => {
                    ops::w4a16_decode_gemv_silu_input(
                        ctx.gpu,
                        self.w4a16_gemv_silu_input,
                        self.w4a16_gemv_silu_input_sw,
                        self.gemv_sw,
                        gate_out,
                        up_out,
                        &self.weights.down_proj,
                        output_row,
                        h,
                        inter,
                        stream,
                    )?;
                }
                FfnActivation::SiLU | FfnActivation::GeLU => {
                    ops::silu_mul(
                        ctx.gpu,
                        self.act_mul,
                        gate_out,
                        up_out,
                        gate_out,
                        inter,
                        stream,
                    )?;
                    ops::w4a16_decode_gemv(
                        ctx.gpu,
                        self.w4a16_gemv,
                        self.w4a16_gemv_sw,
                        self.gemv_sw,
                        gate_out,
                        &self.weights.down_proj,
                        output_row,
                        h,
                        inter,
                        stream,
                    )?;
                    self.apply_down_proj_eym(ctx.gpu, gate_out, output_row, 1, stream)?;
                }
            }
        }
        Ok(())
    }

    /// K=γ verify batch (DFlash γ ≥ 16, typical n=17 with γ=16).
    ///
    /// Replaces the per-token loop that calls `forward()` n times (n=γ+1).
    /// Each `forward()` call runs 2 M=1 GEMVs that re-read 134 MB of NVFP4
    /// FFN weights from LPDDR5X; per-step this costs `64 layers × 17 tokens
    /// × 134 MB = 145 GB` of redundant weight bandwidth.
    ///
    /// This path issues 3 `w4a16_gemm` calls with M=n. The standard
    /// (non-transposed) NVFP4 GEMM has M_TILE=64; M=17 fits inside a single
    /// CTA-row with some accumulator waste but loads the weight tile once
    /// per layer instead of n times. Expected: ~64 × 134 MB = 8.6 GB per
    /// step, an ~18× reduction in FFN-loop bandwidth.
    ///
    /// Sequence: gate_proj (GEMM M=n) → up_proj (GEMM M=n) → silu_mul
    /// (n × intermediate) → down_proj (GEMM M=n).
    /// W4+SiLU rows 2..=32 instead use exact dynamic-M dual and fused-down
    /// GEMVs that preserve K1 accumulation order. If either selected-tier
    /// symbol is missing, every row runs through the ordinary K1 kernels;
    /// BF16, W3, GELU, and rows above 32 retain their existing routes.
    ///
    /// Reuses `ctx.buffers.expert_gate_out` / `expert_up_out` /
    /// `moe_output`, which are sized for `max_batch_tokens × intermediate`
    /// (always ≥ n, see `buffers/sizes.rs`).
    ///
    /// Output is written to `ctx.buffers.moe_output()`; callers downstream
    /// already consume from there (see `ms_phase_ffn` for the n==3 branch
    /// which is the contract this matches at higher n).
    ///
    /// When `ATLAS_FFN_M16_TRANSPOSED` is active (default ON unless `=0`) and
    /// the loader installed transposed (`nvfp4_t`) FFN weights via
    /// `set_transposed_weights`, this path dispatches gate/up/down through
    /// `w4a16_gemm_t_m16` (M_TILE=16, near-zero MMA accumulator waste at
    /// M ≤ 32). Otherwise the
    /// non-transposed `w4a16_gemm` (M_TILE=64) is used as the fallback —
    /// layout-compatible with the standard HuggingFace `[N, K/2]` weights
    /// but discards ~73% of accumulator writes at M=17. The transposed
    /// fast path is the K=γ verify analogue of the existing SSM `qkvz` /
    /// `out_proj` and DFlash drafter routings.
    /// BF16-weight fallback is not supported on this path (Gemma-4 dense
    /// has no MTP / DFlash, so n is always 1 there).
    /// Opt-in (`ATLAS_W4A4_DECODE_SK3=1`, default OFF) 48-SM roofline W4A4
    /// decode/verify GEMM route (`w4a4_gemm_m16_sk3_sm120` +
    /// `reduce_w4a4_sk3_bf16_sm120`) for `M in 1..=16`.
    ///
    /// Preserves bit-exact `W=1 == W=8 == W=16` and `B=1 == B=4/8` invariance
    /// by using row-independent activation scaling (checkpoint scale or `1.0`,
    /// never batch-dependent absmax) and an `M`-independent `split_k` factor
    /// (`3` on `<= 64`-SM GB10). Returns `Ok(false)` immediately when disabled
    /// or when any precondition is not met, leaving the baseline 100% unchanged.
    #[allow(clippy::too_many_arguments)]
    fn try_forward_kgamma_w4a4_sk3(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        n: u32,
        h: u32,
        inter: u32,
        gate_out: DevicePtr,
        up_out: DevicePtr,
        stream: u64,
    ) -> Result<bool> {
        self.try_forward_kgamma_w4a4_sk3_with_policy(
            input,
            ctx,
            n,
            h,
            inter,
            gate_out,
            up_out,
            stream,
            ops::w4a4_decode_sk3_policy_fail_closed(),
            ops::w4a4_decode_sk3_process_disabled_latch(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_forward_kgamma_w4a4_sk3_with_policy(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        n: u32,
        h: u32,
        inter: u32,
        gate_out: DevicePtr,
        up_out: DevicePtr,
        stream: u64,
        policy: ops::W4a4DecodeSk3Policy,
        process_disabled: &std::sync::atomic::AtomicBool,
    ) -> Result<bool> {
        let output = ctx.buffers.moe_output();
        if crate::layers::deterministic_batch::deterministic_batch_enabled()
            || policy != ops::W4a4DecodeSk3Policy::Enabled
            || process_disabled.load(std::sync::atomic::Ordering::Acquire)
            || n == 0
            || n > ops::W4A4_DECODE_SK3_MAX_M
        {
            return Ok(false);
        }

        let capturing = ctx.graph_capture || ctx.gpu.stream_is_capturing(stream);
        // Consume ONLY the stored load-time route decision so capture and eager
        // can never diverge on static eligibility or lazy buffer allocation.
        match self.w4a4_decode_sk3_route {
            ops::W4a4DecodeSk3LayerRoute::Disabled
            | ops::W4a4DecodeSk3LayerRoute::Ineligible(_) => return Ok(false),
            ops::W4a4DecodeSk3LayerRoute::Unprepared => {
                bail!(
                    "ATLAS_W4A4_DECODE_SK3=1 reached unprepared DenseFfnLayer \
                     (rows={n}, capturing={capturing}); call \
                     DenseFfnLayer::prepare_w4a4_decode_sk3_at_load at model load — \
                     refusing silent W4A16 fallback"
                );
            }
            ops::W4a4DecodeSk3LayerRoute::Prepared => {}
        }

        if !ops::w4a4_decode_sk3_runtime_buffers_ok(input, gate_out, up_out, output) {
            bail!(
                "ATLAS_W4A4_DECODE_SK3=1 invalid runtime activation/output pointers \
                 (rows={n}, capturing={capturing}); refusing silent W4A16 fallback"
            );
        }

        let a_scale2_gu = self
            .e2m1_checkpoint_scales
            .map(|s| s.gate_up)
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(1.0);
        let a_scale2_down = self
            .e2m1_checkpoint_scales
            .map(|s| s.down)
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(1.0);
        let scale2_gate = a_scale2_gu * self.weights.gate_proj.weight_scale_2;
        let scale2_up = a_scale2_gu * self.weights.up_proj.weight_scale_2;
        let scale2_down = a_scale2_down * self.weights.down_proj.weight_scale_2;

        let kernels = ops::cached_w4a4_decode_sk3_kernels(ctx.gpu);
        if !kernels.is_ready() {
            bail!(
                "ATLAS_W4A4_DECODE_SK3=1 kernels missing on prepared layer \
                 (rows={n}, capturing={capturing}); refusing silent W4A16 fallback"
            );
        }

        let sm_count = atlas_core::device::active_sm_count();
        let split_k_gu = ops::default_w4a4_decode_split_k(sm_count, h);
        let split_k_down = ops::default_w4a4_decode_split_k(sm_count, inter);
        let plan_gu = ops::plan_w4a4_decode_sk3(n, inter, h, split_k_gu)?;
        let plan_down = ops::plan_w4a4_decode_sk3(n, h, inter, split_k_down)?;

        let req_ws_bytes = plan_gu.workspace_bytes.max(plan_down.workspace_bytes);
        // Never allocate lazily at runtime: both capture and eager paths must
        // consume load-time preallocated workspace/scratch so an eager step can
        // never flip subsequent CUDA graph captures from W4A16 to W4A4.
        let (ws_ptr, ws_bytes) = if req_ws_bytes == 0 {
            (DevicePtr::NULL, 0)
        } else if ctx.buffers.sizes().ssm_conv_out_f32 >= req_ws_bytes
            && !ctx.buffers.ssm_conv_out_f32().is_null()
            && ctx.buffers.ssm_conv_out_f32().0.is_multiple_of(4)
        {
            (
                ctx.buffers.ssm_conv_out_f32(),
                ctx.buffers.sizes().ssm_conv_out_f32,
            )
        } else {
            let Some(ws) = ops::ensure_w4a4_decode_sk3_workspace(
                ctx.gpu,
                stream,
                req_ws_bytes,
                ops::W4a4WorkspaceAllocPolicy::CaptureNoAlloc,
            )?
            else {
                bail!(
                    "ATLAS_W4A4_DECODE_SK3=1 missing load-time split-K workspace \
                     (rows={n}, req_bytes={req_ws_bytes}, capturing={capturing}); \
                     call DenseFfnLayer::prepare_w4a4_decode_sk3_at_load at model load — \
                     refusing silent W4A16 fallback"
                );
            };
            ws
        };
        if req_ws_bytes > 0
            && (ws_ptr.is_null() || !ws_ptr.0.is_multiple_of(4) || ws_bytes < req_ws_bytes)
        {
            bail!(
                "ATLAS_W4A4_DECODE_SK3=1 split-K workspace invalid/undersized \
                 (rows={n}, req_bytes={req_ws_bytes}, ws_bytes={ws_bytes}, capturing={capturing}); \
                 refusing silent W4A16 fallback"
            );
        }

        // Use the load-time preallocated per-(gpu, stream) decode scratch on
        // BOTH capture and eager paths (allow_alloc = false). A missing scratch
        // buffer is a hard error, never a silent fallback to W4A16.
        let req_k = (h.max(inter)) as usize;
        let Some((a_packed, a_scale, _, _)) = super::cublaslt_proj::ensure_decode_ffn_e2m1_scratch(
            ctx.gpu, stream, n as usize, req_k, 0, false,
        )?
        else {
            bail!(
                "ATLAS_W4A4_DECODE_SK3=1 missing load-time decode E2M1 activation scratch \
                 (rows={n}, req_k={req_k}, capturing={capturing}); \
                 call DenseFfnLayer::prepare_w4a4_decode_sk3_at_load at model load — \
                 refusing silent W4A16 fallback"
            );
        };
        if !ops::w4a4_decode_sk3_activation_scratch_ok(a_packed, a_scale) {
            bail!(
                "ATLAS_W4A4_DECODE_SK3=1 decode E2M1 activation scratch misaligned/null \
                 (rows={n}, req_k={req_k}, capturing={capturing}); \
                 refusing silent W4A16 fallback"
            );
        }

        // Quantize shared [n, H] BF16 input ONCE with row-independent scale2.
        ops::quantize_bf16_to_nvfp4(
            ctx.gpu,
            self.nvfp4_quantize_k,
            input,
            a_packed,
            a_scale,
            a_scale2_gu,
            n,
            h,
            stream,
        )?;
        crate::kprof!(ctx.gpu, stream, "ffn_gate_w4a4_sk3_kgamma", {
            ops::w4a4_decode_roofline_gemm(
                ctx.gpu,
                kernels,
                &plan_gu,
                a_packed,
                a_scale,
                &self.weights.gate_proj,
                ws_ptr,
                ws_bytes,
                gate_out,
                scale2_gate,
                stream,
            )?;
            anyhow::Result::<()>::Ok(())
        })?;
        crate::kprof!(ctx.gpu, stream, "ffn_up_w4a4_sk3_kgamma", {
            ops::w4a4_decode_roofline_gemm(
                ctx.gpu,
                kernels,
                &plan_gu,
                a_packed,
                a_scale,
                &self.weights.up_proj,
                ws_ptr,
                ws_bytes,
                up_out,
                scale2_up,
                stream,
            )?;
            anyhow::Result::<()>::Ok(())
        })?;
        crate::kprof!(ctx.gpu, stream, "ffn_silu_mul_w4a4_sk3_kgamma", {
            let act_elems = n.checked_mul(inter).ok_or_else(|| {
                anyhow::anyhow!("dense_ffn kgamma activation element overflow ({n} * {inter})")
            })?;
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                act_elems,
                stream,
            )?;
            anyhow::Result::<()>::Ok(())
        })?;

        ops::quantize_bf16_to_nvfp4(
            ctx.gpu,
            self.nvfp4_quantize_k,
            gate_out,
            a_packed,
            a_scale,
            a_scale2_down,
            n,
            inter,
            stream,
        )?;
        crate::kprof!(ctx.gpu, stream, "ffn_down_w4a4_sk3_kgamma", {
            ops::w4a4_decode_roofline_gemm(
                ctx.gpu,
                kernels,
                &plan_down,
                a_packed,
                a_scale,
                &self.weights.down_proj,
                ws_ptr,
                ws_bytes,
                output,
                scale2_down,
                stream,
            )?;
            anyhow::Result::<()>::Ok(())
        })?;
        self.apply_down_proj_eym(ctx.gpu, gate_out, output, n as usize, stream)?;

        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                rows = n,
                split_k_gu,
                split_k_down,
                sm_count,
                graph_capture = capturing,
                "FFN_KGAMMA_W4A4_DECODE_SK3_ENGAGED"
            );
        });
        Ok(true)
    }

    pub fn forward_kgamma(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        n: u32,
        stream: u64,
    ) -> Result<()> {
        let det_batch = crate::layers::deterministic_batch::deterministic_batch_policy()?;
        debug_assert!(
            n > 1
                || self.has_tans_bf16()
                || self.decode_tc_parity_route()
                || ops::w4a4_decode_sk3_enabled(),
            "forward_kgamma is for batched verify; use forward() at n=1"
        );
        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.intermediate_size as u32;

        // Lossless tANS-BF16 batched decode / verify dispatch (`M_TILE=4` fused dual + SiLU-down).
        // Per-row FP32 accumulation order is bit-exact with single-token `forward()`, so this also
        // satisfies `ATLAS_DETERMINISTIC_BATCH=1` without falling back to serial per-row launches.
        if let Some(ref tans_w) = self.tans_bf16_weights {
            if self.tans_bf16_gemv_k.0 != 0 {
                let _ = self.forward_tans_bf16_rows(input, n as usize, tans_w, ctx, stream)?;
                return Ok(());
            }
            if self.bf16_weights.is_none() {
                bail!(
                    "DenseFfnLayer has tANS-BF16 weights without raw BF16 fallback, but tans_bf16_gemv_bf16 kernel is not loaded (rows={n})"
                );
            }
        }

        // Decode/verify-only Hadamard-64 QTIP dense FFN sidecar (`M <= 64`).
        if !det_batch.is_enabled()
            && self.activation == FfnActivation::SiLU
            && self.down_proj_eym.is_none()
            && (1..=super::qtip_sidecar::QTIP_DENSE_MAX_M).contains(&n)
            && let Some(ref qtip) = self.qtip_sidecar
        {
            return qtip.forward(ctx.gpu, input, ctx.buffers.moe_output(), n, stream);
        }

        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        if self.try_forward_kgamma_w4a4_sk3(input, ctx, n, h, inter, gate_out, up_out, stream)? {
            return Ok(());
        }

        let exact_w4_silu_eligible = self.exact_kgamma_internal_eligible(n);
        let exact_tier_present = matches!(
            self.exact_ffn_kernels.route_for_rows(n),
            Some(ops::ExactFfnRoute::Exact(_))
        );
        match exact_ffn_dispatch(n, exact_w4_silu_eligible, exact_tier_present) {
            ExactFfnDispatch::Batched => {
                return self.forward_kgamma_exact(input, ctx, n, stream);
            }
            ExactFfnDispatch::PerRowK1 => {
                return self.forward_kgamma_k1_rows(input, ctx, n, stream);
            }
            ExactFfnDispatch::Existing => {
                if det_batch.is_enabled() {
                    return self.forward_kgamma_deterministic_per_row(input, ctx, n, stream);
                }
            }
        }

        if w3_kgamma_applicable(
            n,
            self.activation == FfnActivation::SiLU,
            self.has_w3_gemm(),
        ) && w3_kgamma_applicable_with_policy(
            n,
            self.activation == FfnActivation::SiLU,
            self.has_w3_gemm(),
            det_batch,
        ) {
            let w3 = self
                .w3_weights_t
                .as_ref()
                .context("W3 K-gamma route selected without transposed weights")?;
            crate::kprof!(ctx.gpu, stream, "ffn_gate_w3_kgamma", {
                ops::w3a16_gemm_n64_m32(
                    ctx.gpu,
                    self.w3a16_gemm_t_m32_n64_k,
                    input,
                    &w3.gate_proj,
                    gate_out,
                    n,
                    inter,
                    h,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
            crate::kprof!(ctx.gpu, stream, "ffn_up_w3_kgamma", {
                ops::w3a16_gemm_n64_m32(
                    ctx.gpu,
                    self.w3a16_gemm_t_m32_n64_k,
                    input,
                    &w3.up_proj,
                    up_out,
                    n,
                    inter,
                    h,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
            crate::kprof!(ctx.gpu, stream, "ffn_silu_mul_w3_kgamma", {
                let act_elems = n.checked_mul(inter).ok_or_else(|| {
                    anyhow::anyhow!(
                        "dense_ffn w3 kgamma activation element overflow ({n} * {inter})"
                    )
                })?;
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_out,
                    up_out,
                    gate_out,
                    act_elems,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
            let output = ctx.buffers.moe_output();
            crate::kprof!(ctx.gpu, stream, "ffn_down_w3_kgamma", {
                ops::w3a16_gemm_n64_m32(
                    ctx.gpu,
                    self.w3a16_gemm_t_m32_n64_k,
                    gate_out,
                    &w3.down_proj,
                    output,
                    n,
                    h,
                    inter,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
            self.apply_down_proj_eym(ctx.gpu, gate_out, output, n as usize, stream)?;
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| {
                tracing::info!(
                    "ENGAGED W3 FFN K-gamma: approximate ghost/quality-gated target route"
                );
            });
            return Ok(());
        }

        // Route through M_TILE=16 + transposed weights when:
        //   - ATLAS_FFN_M16_TRANSPOSED=1 OR ATLAS_TC_NVFP4_M16=1
        //   - the loader installed transposed copies of all 3 FFN projections
        //   - the `w4a16_gemm_t_m16` kernel symbol is present (try_kernel)
        //   - n ≤ 32 (the kernel's intended small-M window)
        // The combined gate matches the SSM `qkvz` / drafter pattern.
        // WIDE window (SASS audit 2026-07-08): at c>=2 batched verify,
        // M = 17c exceeds 32 and this whole transposed family used to
        // disengage — silent fallback to legacy `w4a16_gemm` (no cp.async,
        // scalar LDG.U8, ~4x sector overfetch, issue-capped ~47% of DRAM
        // BW): the measured cause of the concurrency ceiling. Route
        // 32 < n <= 256 through `w4a16_gemm_t_m128` (y-tiled; at M=136 two
        // weight reads still beat legacy's 3 sweeps x overfetch). Requires
        // the m128 kernel — the m16 kernel's small-M window is NOT widened.
        let kgamma_m128_on = kgamma_m128_active();
        let kgamma_wide_on = kgamma_wide_active();
        let wide_m128 = n as usize > crate::layers::TC_VERIFY_MAX_ROWS
            && n <= FFN_KGAMMA_WIDE_MAX_ROWS
            && kgamma_wide_on
            && kgamma_m128_on
            && self.w4a16_gemm_t_m128.0 != 0
            && (crate::layers::ffn_m16_transposed_enabled()
                || crate::layers::tc_nvfp4_m16_enabled())
            && self.has_transposed_ffn();
        // On wide discrete Blackwell GPUs (`sm_count > 64`) for small/medium-M
        // (`n <= sm120_coalesced_max_m()`, up to 64 rows: `C=1..64` multi-seq
        // and `C=1..8` DFlash2 verify), prefer single-launch BF16xBF16 MMA
        // intra-CTA warp-split-K fused `gate+up+silu` + `down_proj` directly on
        // row-major NVFP4 weights (zero activation quantize, zero absmax/alpha
        // launches, zero transposed-weight dependency, full 188-SM 600W saturation).
        // Always skipped on GB10 (`sm_count <= 64`).
        let sm120_max_m = sm120_coalesced_max_m();
        if (n as usize) <= sm120_max_m
            && self.activation == FfnActivation::SiLU
            && !self.weights.gate_proj.is_null()
            && !self.weights.up_proj.is_null()
            && !self.weights.down_proj.is_null()
            && crate::kprof!(ctx.gpu, stream, "ffn_gateup_fused_kgamma", {
                try_coalesced_nvfp4_sm120_small_m_gateup_silu(
                    ctx.gpu,
                    input,
                    &self.weights.gate_proj,
                    &self.weights.up_proj,
                    gate_out,
                    n,
                    inter,
                    h,
                    sm120_max_m,
                    stream,
                )
            })?
        {
            let output = ctx.buffers.moe_output();
            let down_ok = crate::kprof!(ctx.gpu, stream, "ffn_down_kgamma", {
                try_coalesced_nvfp4_sm120_small_m(
                    ctx.gpu,
                    gate_out,
                    &self.weights.down_proj,
                    output,
                    n,
                    h,
                    inter,
                    sm120_max_m,
                    stream,
                )
            })?;
            if down_ok {
                self.apply_down_proj_eym(ctx.gpu, gate_out, output, n as usize, stream)?;
                return Ok(());
            }
            // Fallback if down_proj kernel symbol was absent (rare).
            ops::w4a16_gemm(
                ctx.gpu,
                self.w4a16_gemm,
                gate_out,
                &self.weights.down_proj,
                output,
                n,
                h,
                inter,
                stream,
            )?;
            self.apply_down_proj_eym(ctx.gpu, gate_out, output, n as usize, stream)?;
            return Ok(());
        }

        // Native cuBLASLt NVFP4 (`VEC16_UE4M3`) for wide M >= 32 (both eager
        // and inside captured multi-seq CUDA graphs once warmed on step 1) when
        // enabled (`ATLAS_FFN_KGAMMA_CUBLASLT=1`, auto-ON on `sm_count > 64`,
        // default-OFF on GB10) or when transposed `w4a16_gemm_t_m128` is
        // unavailable (e.g. SM103). Uses a per-(gpu, stream) decode scratch so
        // it never collides with prefill's stream-bound `e2m1_scratch`.
        #[cfg(feature = "cuda")]
        if n >= kgamma_cublaslt_min_m()
            && (kgamma_cublaslt_opt_in(ctx.gpu) || !wide_m128)
            && self.try_forward_cublaslt_nvfp4_kgamma(
                input, n, h, inter, gate_out, up_out, ctx, stream,
            )?
        {
            return Ok(());
        }
        let m16_path = (n as usize <= crate::layers::TC_VERIFY_MAX_ROWS
            && (crate::layers::ffn_m16_transposed_enabled()
                || crate::layers::tc_nvfp4_m16_enabled())
            && self.has_transposed_ffn())
            || wide_m128;
        // m128 upgrade of the m16 path: ONE M-tile at n ≤ 128 → single
        // weight read (m16 re-reads B per 16-row tile: 2× traffic at
        // n=17 on a memory-bound GEMM). See ffn_kgamma_m128_enabled.
        //
        // FAIL-CLOSED GUARD (2026-08-19): ATLAS_FFN_KGAMMA_M128=0 selects
        // the M_TILE=16-only route (`w4a16_gemm_t_m16`, 2 M-tile rows at
        // n=17). That route is NON-DETERMINISTIC in this binary — three
        // identical 1,500-token MinHeap requests returned three different
        // completions (513/1500/1500 tokens, three distinct SHAs). The
        // m128/m32 route is deterministic (verified: 3/3 identical,
        // 41.7 tok/s). Fail closed: when the transposed m16 family would
        // otherwise be the only route, force the deterministic m128/m32
        // path regardless of the flag and warn once.
        let m128_forced = m16_path && !kgamma_m128_on && self.w4a16_gemm_t_m128.0 != 0;
        if m128_forced {
            static FORCED: std::sync::Once = std::sync::Once::new();
            FORCED.call_once(|| {
                tracing::warn!(
                    "ATLAS_FFN_KGAMMA_M128=0 requests the M_TILE=16 verify FFN route, \
                     which is NON-DETERMINISTIC in this binary — forcing the \
                     deterministic m128/m32 route instead (fail-closed)."
                );
            });
        }
        let m128_path =
            (m16_path && kgamma_m128_on && self.w4a16_gemm_t_m128.0 != 0) || m128_forced;
        if crate::layers::ffn_kgamma_m128_enabled() && self.w4a16_gemm_t_m128.0 == 0 {
            static WARNED: std::sync::Once = std::sync::Once::new();
            crate::layers::warn_kernel_fallback(
                &WARNED,
                "ATLAS_FFN_KGAMMA_M128=1",
                "w4a16_gemm_t_m128",
                "the K=γ verify FFN stays on the M_TILE=64 path, and every knob \
                 downstream of m128_path (ATLAS_FFN_KGAMMA_M32, \
                 ATLAS_FFN_GATEUP_SPLITK, ATLAS_FFN_FUSED_GATEUP) is disabled with it",
            );
        }
        // m32_n64: single B read AND full SM occupancy — strictly better
        // than m128 at n ≤ 32 when the kernel symbol is present. The n<=32
        // bound keeps the WIDE window off m32/fused/split-K variants (their
        // M_TILE=32 shapes don't cover wide M).
        // ATLAS_FFN_KGAMMA_M32=0 opts out for bisection.
        let m32_path = m128_path
            && n as usize <= crate::layers::TC_VERIFY_MAX_ROWS
            && self.w4a16_gemm_t_m32_n64.0 != 0
            && kgamma_m32_allowed();

        // gate_proj GEMM: [n, H] → [n, inter]
        // Split-K [M=n, N=inter, K=h] when ATLAS_FFN_GATEUP_SPLITK is set —
        // slices K across gridDim.z into the shared FP32 workspace (lossless,
        // token-exact). Falls through to the single-slice m32_n64 path below.
        let gateup_splitk = crate::layers::ffn_gateup_splitk();
        let gateup_ws = if gateup_splitk > 0 {
            *self.splitk_workspace.lock().unwrap()
        } else {
            None
        };
        let gateup_splitk_ok = m32_path
            && gateup_splitk > 0
            && self.w4a16_gemm_t_m32_n64_splitk.0 != 0
            && self.reduce_splitk_k.0 != 0
            && gateup_ws.is_some();

        // FUSED gate+up+silu (ATLAS_FFN_FUSED_GATEUP=1 or auto on >64-SM GPUs):
        // one launch reads the shared [n,H] input once, streams both transposed
        // weights, and writes silu(gate)*up into `gate_out` (the same buffer
        // moe_silu_mul targets) — replacing the gate GEMM + up GEMM + silu_mul
        // below. Superseded by explicit ATLAS_FFN_GATEUP_SPLITK when active. Requires the m32 transposed path,
        // SiLU activation, and a fused kernel symbol; byte-exact with unfused.
        let fused_gateup_on = kgamma_fused_gateup_active();
        let fused_gateup = m32_path
            && !gateup_splitk_ok
            && self.activation == FfnActivation::SiLU
            && fused_gateup_on
            && self.w4a16_gemm_t_m32_n64_gateup_silu.0 != 0;
        if fused_gateup_on
            && crate::layers::ffn_fused_gateup_enabled()
            && self.w4a16_gemm_t_m32_n64_gateup_silu.0 == 0
        {
            static WARNED: std::sync::Once = std::sync::Once::new();
            crate::layers::warn_kernel_fallback(
                &WARNED,
                "ATLAS_FFN_FUSED_GATEUP=1",
                "w4a16_gemm_t_m32_n64_gateup_silu",
                "gate/up stay on two separate GEMMs plus a silu_mul launch",
            );
        }
        if matches!(ffn_tc_policy(), FfnTcPolicy::Auto)
            && atlas_core::device::active_sm_count() > FFN_KGAMMA_AUTO_TC_SM_THRESHOLD
            && (m32_path || wide_m128)
        {
            static SM120_TC_LOGGED: std::sync::Once = std::sync::Once::new();
            SM120_TC_LOGGED.call_once(|| {
                tracing::info!(
                    rows = n,
                    m32_path,
                    fused_gateup,
                    wide_m128,
                    graph_capture = ctx.graph_capture,
                    sm_count = atlas_core::device::active_sm_count(),
                    "FFN_KGAMMA_SM120_TC_ENGAGED"
                );
            });
        }
        if fused_gateup {
            // On wide discrete GPUs (`sm_count > 64`) at small `M <= 16`, prefer the
            // coalesced 4-way warp-split-K BF16xBF16 MMA fused gate+up+silu kernel
            // (`w4a16_gemm_coalesced_v2_n16_sk4_m16_gateup_silu`, 1,088 CTAs at
            // `N=17408`): reads A once, streams row-major 128-bit NVFP4 weights with
            // `L2::evict_first`, eliminates M_TILE=32 waste and FP8 activation clipping.
            // Always skipped on GB10 (`sm_count <= 64`).
            let coalesced_gateup_done = n <= 16
                && !self.weights.gate_proj.is_null()
                && !self.weights.up_proj.is_null()
                && crate::kprof!(ctx.gpu, stream, "ffn_gateup_fused_kgamma", {
                    try_coalesced_nvfp4_sm120_small_m_gateup_silu(
                        ctx.gpu,
                        input,
                        &self.weights.gate_proj,
                        &self.weights.up_proj,
                        gate_out,
                        n,
                        inter,
                        h,
                        16,
                        stream,
                    )
                })?;
            if coalesced_gateup_done {
                // Dispatched via SM120 BF16xBF16 MMA coalesced warp-split-K fused gate+up+silu.
            } else {
                let gt = self.gate_proj_t.as_ref().unwrap();
                let ut = self.up_proj_t.as_ref().unwrap();
                // Kernel selection priority (highest first, all 0-ULP byte-exact):
                //   ATLAS_GATEUP_N32    → n32_pipe_k64 (544 CTAs on N=17408, auto >128 SMs)
                //   ATLAS_GATEUP_K64    → n64_pipe_k64 (K_STEP=64, reg-dequant, auto >64 SMs)
                //   ATLAS_DEQUANT_PIPE  → n64_pipe     (K_STEP=32, reg-dequant, auto >64 SMs)
                //   default             → n64 staged   (smem_B_fp8 staging)
                if crate::layers::gateup_n32_enabled()
                    && self.w4a16_gemm_t_m32_n32_gateup_silu_pipe_k64.0 != 0
                    && h.is_multiple_of(64)
                    && inter.is_multiple_of(32)
                {
                    crate::kprof!(ctx.gpu, stream, "ffn_gateup_fused_kgamma", {
                        ops::w4a16_gemm_n32_m32_gateup_silu(
                            ctx.gpu,
                            self.w4a16_gemm_t_m32_n32_gateup_silu_pipe_k64,
                            input,
                            gt,
                            ut,
                            gate_out,
                            n,
                            inter,
                            h,
                            stream,
                        )?;
                        anyhow::Result::<()>::Ok(())
                    })?;
                } else {
                    let fused_kernel = if crate::layers::gateup_k64_enabled()
                        && self.w4a16_gemm_t_m32_n64_gateup_silu_pipe_k64.0 != 0
                        && h.is_multiple_of(64)
                    // K must be divisible by 64
                    {
                        self.w4a16_gemm_t_m32_n64_gateup_silu_pipe_k64
                    } else if crate::layers::dequant_pipe_enabled()
                        && self.w4a16_gemm_t_m32_n64_gateup_silu_pipe.0 != 0
                    {
                        self.w4a16_gemm_t_m32_n64_gateup_silu_pipe
                    } else {
                        self.w4a16_gemm_t_m32_n64_gateup_silu
                    };
                    crate::kprof!(ctx.gpu, stream, "ffn_gateup_fused_kgamma", {
                        ops::w4a16_gemm_n64_m32_gateup_silu(
                            ctx.gpu,
                            fused_kernel,
                            input,
                            gt,
                            ut,
                            gate_out,
                            n,
                            inter,
                            h,
                            stream,
                        )?;
                        anyhow::Result::<()>::Ok(())
                    })?;
                }
            }
        } else {
            crate::kprof!(ctx.gpu, stream, "ffn_gate_kgamma", {
                if gateup_splitk_ok {
                    let gt = self.gate_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n64_m32_splitk(
                        ctx.gpu,
                        self.w4a16_gemm_t_m32_n64_splitk,
                        self.reduce_splitk_k,
                        input,
                        gt,
                        gate_out,
                        gateup_ws.unwrap(),
                        n,
                        inter,
                        h,
                        inter, // ldb == N for tightly-packed T-weight
                        gateup_splitk,
                        stream,
                    )?;
                } else if m32_path {
                    let gt = self.gate_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n64_m32(
                        ctx.gpu,
                        self.w4a16_gemm_t_m32_n64,
                        input,
                        gt,
                        gate_out,
                        n,
                        inter,
                        h,
                        stream,
                    )?;
                } else if m128_path {
                    let gt = self.gate_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n128_m128(
                        ctx.gpu,
                        self.w4a16_gemm_t_m128,
                        input,
                        gt,
                        gate_out,
                        n,
                        inter,
                        h,
                        stream,
                    )?;
                } else if m16_path {
                    let gt = self.gate_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n128_m16(
                        ctx.gpu,
                        self.w4a16_gemm_t_m16,
                        input,
                        gt,
                        gate_out,
                        n,
                        inter,
                        h,
                        stream,
                    )?;
                } else {
                    ops::w4a16_gemm(
                        ctx.gpu,
                        self.w4a16_gemm,
                        input,
                        &self.weights.gate_proj,
                        gate_out,
                        n,
                        inter,
                        h,
                        stream,
                    )?;
                }
                anyhow::Result::<()>::Ok(())
            })?;

            // up_proj GEMM: [n, H] → [n, inter]. Same split-K treatment as gate;
            // reuses the shared workspace (gate's reduce already consumed it).
            crate::kprof!(ctx.gpu, stream, "ffn_up_kgamma", {
                if gateup_splitk_ok {
                    let ut = self.up_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n64_m32_splitk(
                        ctx.gpu,
                        self.w4a16_gemm_t_m32_n64_splitk,
                        self.reduce_splitk_k,
                        input,
                        ut,
                        up_out,
                        gateup_ws.unwrap(),
                        n,
                        inter,
                        h,
                        inter, // ldb == N for tightly-packed T-weight
                        gateup_splitk,
                        stream,
                    )?;
                } else if m32_path {
                    let ut = self.up_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n64_m32(
                        ctx.gpu,
                        self.w4a16_gemm_t_m32_n64,
                        input,
                        ut,
                        up_out,
                        n,
                        inter,
                        h,
                        stream,
                    )?;
                } else if m128_path {
                    let ut = self.up_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n128_m128(
                        ctx.gpu,
                        self.w4a16_gemm_t_m128,
                        input,
                        ut,
                        up_out,
                        n,
                        inter,
                        h,
                        stream,
                    )?;
                } else if m16_path {
                    let ut = self.up_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n128_m16(
                        ctx.gpu,
                        self.w4a16_gemm_t_m16,
                        input,
                        ut,
                        up_out,
                        n,
                        inter,
                        h,
                        stream,
                    )?;
                } else {
                    ops::w4a16_gemm(
                        ctx.gpu,
                        self.w4a16_gemm,
                        input,
                        &self.weights.up_proj,
                        up_out,
                        n,
                        inter,
                        h,
                        stream,
                    )?;
                }
                anyhow::Result::<()>::Ok(())
            })?;

            // activation(gate) * up for n tokens
            crate::kprof!(ctx.gpu, stream, "ffn_silu_mul_kgamma", {
                let act_elems = n.checked_mul(inter).ok_or_else(|| {
                    anyhow::anyhow!("dense_ffn kgamma activation element overflow ({n} * {inter})")
                })?;
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_out,
                    up_out,
                    gate_out,
                    act_elems,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
        } // end !fused_gateup

        // FFN activation-sparsity MEASUREMENT (ATLAS_MEASURE_FFN_SPARSITY).
        // This is the K=γ verify FFN — the path DFlash decode ACTUALLY uses
        // (forward() M=1 is not hit per decode step). Row 0 of the [n, *]
        // buffers is a representative decode activation. `input` is the
        // gate/up input (K=hidden); `gate_out` now holds silu(gate)*up, the
        // down_proj input (K=intermediate) — no recompute needed here (unlike
        // forward(), which consumes gate_out in its fused path). PURE READER:
        // measures row 0 into dedicated accumulators, never mutates the token
        // stream. Skipped under graph capture (lazy alloc illegal mid-capture)
        // → run with ATLAS_DFLASH_DEBUG_NO_GRAPH=1 to observe eager decode.
        if self.sparsity_measure_active() && !ctx.graph_capture {
            let (hist_g, count_g, hist_d, count_d, _meas) =
                self.ensure_sparsity_meas(ctx.gpu, inter as usize)?;
            self.measure_sparsity_site(ctx, input, hist_g, count_g, h, stream)?;
            self.measure_sparsity_site(ctx, gate_out, hist_d, count_d, inter, stream)?;
            self.maybe_dump_sparsity(ctx, "dense_ffn_kgamma", stream)?;
        }

        // down_proj GEMM: [n, inter] → [n, H]
        let output = ctx.buffers.moe_output();
        crate::kprof!(ctx.gpu, stream, "ffn_down_kgamma", {
            // On wide discrete GPUs (`sm_count > 64`) at small `M <= 16`, route
            // `down_proj` directly through intra-CTA warp-split-K BF16xBF16 MMA
            // (`w4a16_gemm_coalesced_{v2_}n16_sk4_m16`, 320 CTAs at `H=5120`):
            // eliminates global FP32 Split-K partial traffic, eliminates the
            // `reduce_splitk_f32_to_bf16` launch across all 64 layers, removes
            // unscaled FP8 E4M3 activation clipping, and halves wasted M-tile
            // rows vs M32. Always skipped on GB10 (`<= 64` SMs).
            let coalesced_done = m32_path
                && n <= 16
                && !self.weights.down_proj.is_null()
                && try_coalesced_nvfp4_sm120_small_m(
                    ctx.gpu,
                    gate_out,
                    &self.weights.down_proj,
                    output,
                    n,
                    h,
                    inter,
                    16,
                    stream,
                )?;
            if !coalesced_done {
                // Split-K down_proj: [M=n, N=h, K=inter]. The single-slice
                // m32_n64 kernel is occupancy-starved here (N=h=5120 → 80 CTAs
                // vs gate/up's 256 at N=inter=16384) and grinds a long K-loop.
                // Split-K multiplies CTAs by `splits` into an FP32 workspace,
                // then reduces → BF16. Gated by ATLAS_FFN_DOWN_SPLITK; falls
                // through to the single-slice path when disabled or unallocated.
                let splitk = crate::layers::ffn_down_splitk();
                let ws = if splitk > 0 {
                    *self.splitk_workspace.lock().unwrap()
                } else {
                    None
                };
                if let (true, Some(ws)) = (
                    m32_path
                        && splitk > 0
                        && self.w4a16_gemm_t_m32_n64_splitk.0 != 0
                        && self.reduce_splitk_k.0 != 0,
                    ws,
                ) {
                    let dt = self.down_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n64_m32_splitk(
                        ctx.gpu,
                        self.w4a16_gemm_t_m32_n64_splitk,
                        self.reduce_splitk_k,
                        gate_out,
                        dt,
                        output,
                        ws,
                        n,
                        h,
                        inter,
                        h, // ldb == N for tightly-packed T-weight
                        splitk,
                        stream,
                    )?;
                } else if m32_path {
                    let dt = self.down_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n64_m32(
                        ctx.gpu,
                        self.w4a16_gemm_t_m32_n64,
                        gate_out,
                        dt,
                        output,
                        n,
                        h,
                        inter,
                        stream,
                    )?;
                } else if m128_path {
                    let dt = self.down_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n128_m128(
                        ctx.gpu,
                        self.w4a16_gemm_t_m128,
                        gate_out,
                        dt,
                        output,
                        n,
                        h,
                        inter,
                        stream,
                    )?;
                } else if m16_path {
                    let dt = self.down_proj_t.as_ref().unwrap();
                    ops::w4a16_gemm_n128_m16(
                        ctx.gpu,
                        self.w4a16_gemm_t_m16,
                        gate_out,
                        dt,
                        output,
                        n,
                        h,
                        inter,
                        stream,
                    )?;
                } else {
                    ops::w4a16_gemm(
                        ctx.gpu,
                        self.w4a16_gemm,
                        gate_out,
                        &self.weights.down_proj,
                        output,
                        n,
                        h,
                        inter,
                        stream,
                    )?;
                }
            }
            anyhow::Result::<()>::Ok(())
        })?;
        self.apply_down_proj_eym(ctx.gpu, gate_out, output, n as usize, stream)?;

        Ok(())
    }

    /// Internal exact-scalar eligibility inside `forward_kgamma`: stays true
    /// for `rows in 2..=32` on GB10 (`<= 64` SMs) or when `ATLAS_FFN_TC=0`, and
    /// yields to batched tensor-core kernels for `rows >= 4` on `> 64`-SM GPUs.
    fn exact_kgamma_internal_eligible(&self, rows: u32) -> bool {
        !ffn_tc_active_for_rows(rows)
            && exact_ffn_auto_kgamma_applicable(
                rows,
                self.bf16_weights.is_none()
                    && self.tans_bf16_weights.is_none()
                    && !self.has_w3_gemm()
                    && self.activation == FfnActivation::SiLU,
            )
    }

    /// True when a `> 64`-SM GPU should auto-route `rows in 4..=256` into
    /// batched tensor-core `forward_kgamma` (even when `ATLAS_FFN_KGAMMA_M16`
    /// is unset), preventing attention layers from falling back to a per-token
    /// `ffn.forward()` loop at `C = 16..64`. Always `false` on GB10 (`<= 64` SMs)
    /// and whenever `ATLAS_FFN_TC=0`.
    fn sm120_auto_tc_kgamma_ready(&self, rows: u32) -> bool {
        if atlas_core::device::active_sm_count() <= FFN_KGAMMA_AUTO_TC_SM_THRESHOLD
            || !ffn_tc_active_for_rows(rows)
            || rows < crate::layers::TC_VERIFY_MIN_ROWS as u32
            || rows > FFN_KGAMMA_WIDE_MAX_ROWS
            || self.bf16_weights.is_some()
            || self.tans_bf16_weights.is_some()
            || self.has_w3_gemm()
            || self.activation != FfnActivation::SiLU
        {
            return false;
        }
        if (rows as usize) <= sm120_coalesced_max_m()
            && sm120_coalesced_m16_env_enabled()
            && !self.weights.gate_proj.is_null()
            && !self.weights.up_proj.is_null()
            && !self.weights.down_proj.is_null()
        {
            return true;
        }
        if rows as usize <= crate::layers::TC_VERIFY_MAX_ROWS {
            self.has_transposed_ffn() && self.w4a16_gemm_t_m128.0 != 0
        } else {
            self.wide_kgamma_ready(rows)
        }
    }

    /// Whether `forward_kgamma` should service `rows` without requiring an
    /// explicit `ATLAS_FFN_KGAMMA_M16=1` opt-in.
    ///
    /// On GB10 (`<= 64` SMs) this is strictly the exact W4+SiLU dispatcher for
    /// `rows in 2..=32` (plus lossless `tANS-BF16` for `rows in 1..=32`). On
    /// `> 64`-SM GPUs (unless `ATLAS_FFN_TC=0`) this also admits `rows in 4..=256`
    /// when the transposed tensor-core FFN kernels are ready so `M = 4, 8, 16, 32, 64`
    /// never fall back to per-token loops.
    pub fn exact_kgamma_applicable(&self, rows: u32) -> bool {
        if self.has_tans_bf16() && (1..=32).contains(&rows) {
            return true;
        }
        if self.qtip_sidecar.is_some()
            && self.down_proj_eym.is_none()
            && self.activation == FfnActivation::SiLU
            && (2..=super::qtip_sidecar::QTIP_DENSE_MAX_M).contains(&rows)
        {
            return true;
        }
        self.exact_kgamma_internal_eligible(rows) || self.sm120_auto_tc_kgamma_ready(rows)
    }

    /// Whether single-token decode should run `forward_kgamma(n = 1)` so it
    /// shares the K=γ verify's tensor-core FFN route
    /// (`ATLAS_DECODE_TC_PARITY=1`). Engages only when verify itself is on
    /// that route: `ATLAS_FFN_TC=1` bypasses the exact dispatcher and
    /// `ATLAS_FFN_KGAMMA_M16=1` sends verify rows through `forward_kgamma`.
    pub fn decode_tc_parity_route(&self) -> bool {
        crate::layers::decode_tc_parity_enabled()
            && exact_ffn_tc_override()
            && crate::layers::ffn_kgamma_m16_enabled()
            && self.bf16_weights.is_none()
            && self.tans_bf16_weights.is_none()
            && !self.has_w3_gemm()
            && self.activation == FfnActivation::SiLU
            && self.has_transposed_ffn()
    }
}

#[cfg(test)]
mod w4a4_decode_sk3_route_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use atlas_core::config::{LayerType, ModelConfig};
    use spark_runtime::buffers::BufferArena;
    use spark_runtime::gpu::mock::MockGpuBackend;
    use spark_runtime::gpu::{GpuBackend, KernelHandle};

    use super::*;
    use crate::layers::dense_ffn::DenseFfnWeights;
    use crate::layers::dense_ffn::qtip_sidecar::{
        DenseFfnQtipKernels, DenseFfnQtipScratch, DenseFfnQtipSidecar,
    };
    use crate::weight_map::QuantizedWeight;
    use crate::weight_map::eym_sidecar::{EymSpikeScratch, EymSpikeWeights};

    /// Allocate a permanently unique mock GPU address so process-wide
    /// `(gpu_id, stream)` workspace and decode-E2M1 scratch caches never suffer
    /// stack-address reuse collisions across single- or multi-threaded test runs.
    fn fresh_gpu() -> &'static MockGpuBackend {
        Box::leak(Box::new(MockGpuBackend::new()))
    }

    fn test_config(h: usize, inter: usize) -> ModelConfig {
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "qwen3_next".to_string();
        cfg.hidden_size = h;
        cfg.intermediate_size = inter;
        cfg.moe_intermediate_size = inter;
        cfg.vocab_size = 128;
        cfg.num_hidden_layers = 1;
        cfg.layer_types = vec![LayerType::FullAttention];
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 32;
        cfg.hc_count = 0;
        cfg.hc_mult = 0;
        cfg
    }

    fn alloc_nvfp4_weight(gpu: &MockGpuBackend, n: usize, k: usize) -> QuantizedWeight {
        QuantizedWeight {
            weight: gpu.alloc((n * k) / 2).expect("alloc packed weight"),
            weight_scale: gpu.alloc((n * k) / 16).expect("alloc weight scale"),
            weight_scale_2: 1.0,
            input_scale: DevicePtr::NULL,
        }
    }

    fn make_layer(gpu: &MockGpuBackend, h: usize, inter: usize) -> DenseFfnLayer {
        let weights = DenseFfnWeights {
            gate_proj: alloc_nvfp4_weight(gpu, inter, h),
            up_proj: alloc_nvfp4_weight(gpu, inter, h),
            down_proj: alloc_nvfp4_weight(gpu, h, inter),
        };
        DenseFfnLayer::new(weights, gpu).expect("construct mock DenseFfnLayer")
    }

    fn make_mock_qtip_sidecar(gpu: &MockGpuBackend, h: u32, inter: u32) -> DenseFfnQtipSidecar {
        let p = gpu.alloc(256).expect("alloc mock qtip buf");
        DenseFfnQtipSidecar {
            w13_q: p,
            w13_rs: p,
            w2_q: p,
            w2_rs: p,
            bits_x2: 6,
            hidden: h,
            inter,
            scratch: Arc::new(DenseFfnQtipScratch {
                x_had_h2: p,
                x_sc: p,
                inter_bf16: p,
                inter_had_h2: p,
                inter_sc: p,
                d_lut256: p,
                max_m: super::super::qtip_sidecar::QTIP_DENSE_MAX_M,
            }),
            kernels: DenseFfnQtipKernels {
                prerot: KernelHandle(1),
                stage1: [KernelHandle(2); 4],
                stage2: [KernelHandle(3); 4],
            },
        }
    }

    fn make_mock_eym(
        gpu: &MockGpuBackend,
        h: usize,
        inter: usize,
    ) -> (EymSpikeWeights, Arc<EymSpikeScratch>) {
        let rank = 4usize;
        let spike = EymSpikeWeights {
            u: gpu.alloc(h * rank * 2).expect("alloc eym u"),
            vt: gpu.alloc(rank * inter * 2).expect("alloc eym vt"),
            n: h,
            k: inter,
            rank,
        };
        let scratch = Arc::new(EymSpikeScratch::new(gpu, 16, rank).expect("eym scratch"));
        (spike, scratch)
    }

    fn make_ctx<'a>(
        gpu: &'a MockGpuBackend,
        buffers: &'a BufferArena,
        config: &'a ModelConfig,
        graph_capture: bool,
    ) -> ForwardContext<'a> {
        ForwardContext {
            buffers,
            gpu,
            config,
            attn_metadata: None,
            profile: false,
            comm: None,
            graph_capture,
            ddtree_parent_ids_dev: None,
            tree_aware_attn: None,
            ssm_multi_seq_ptr_table_override: None,
            self_spec_sparse_draft: None,
            ffn_defer: None,
        }
    }

    #[test]
    fn bug6_w4a4_sk3_route_invariant_across_n1_n8_n16_before_after_eager_and_capture() {
        let h = 128usize;
        let inter = 256usize;
        let gpu = fresh_gpu();
        let cfg = test_config(h, inter);
        let buffers = BufferArena::new(&cfg, 32, 64, 16, 2, gpu).expect("buffers");
        let mut layer = make_layer(gpu, h, inter);
        let process_disabled = AtomicBool::new(false);

        assert_eq!(
            layer.prepare_w4a4_decode_sk3_at_load_with_policy(
                gpu,
                h as u32,
                inter as u32,
                ops::W4a4DecodeSk3Policy::Enabled,
                &process_disabled,
            ),
            ops::W4a4DecodeSk3LayerRoute::Prepared,
            "load-time SK3 preparation must succeed on valid NVFP4 SiLU layer"
        );
        assert_eq!(
            layer.w4a4_decode_sk3_route(),
            ops::W4a4DecodeSk3LayerRoute::Prepared
        );
        assert!(!process_disabled.load(Ordering::Acquire));

        let input = buffers.norm_output();
        let gate_out = buffers.expert_gate_out();
        let up_out = buffers.expert_up_out();
        let stream = gpu.default_stream();

        let probe = |n: u32, graph_capture: bool| {
            let ctx = make_ctx(gpu, &buffers, &cfg, graph_capture);
            layer
                .try_forward_kgamma_w4a4_sk3_with_policy(
                    input,
                    &ctx,
                    n,
                    h as u32,
                    inter as u32,
                    gate_out,
                    up_out,
                    stream,
                    ops::W4a4DecodeSk3Policy::Enabled,
                    &process_disabled,
                )
                .expect("prepared SK3 call must not error")
        };

        // Before any eager n=16 step: capture and eager take the identical SK3 route for n=1, 8, 16.
        let before_capture = [probe(1, true), probe(8, true), probe(16, true)];
        let before_eager = [probe(1, false), probe(8, false), probe(16, false)];
        assert_eq!(before_capture, [true, true, true]);
        assert_eq!(before_capture, before_eager);

        // Run an eager n=16 step (mirroring batched DFlash warmup) and re-check all shapes.
        assert!(probe(16, false));
        let after_capture = [probe(1, true), probe(8, true), probe(16, true)];
        let after_eager = [probe(1, false), probe(8, false), probe(16, false)];
        assert_eq!(
            after_capture, before_capture,
            "capture routes for n=1, 8, 16 must not change after an eager n=16 step"
        );
        assert_eq!(
            after_eager, before_eager,
            "eager routes for n=1, 8, 16 must remain identical to capture"
        );
    }

    #[test]
    fn bug6_w4a4_sk3_load_alloc_failure_disables_sk3_for_whole_process() {
        let h = 128usize;
        let inter = 256usize;
        let gpu = fresh_gpu();
        let cfg = test_config(h, inter);
        let buffers = BufferArena::new(&cfg, 32, 64, 16, 2, gpu).expect("buffers");
        let mut layer0 = make_layer(gpu, h, inter);
        let mut layer1 = make_layer(gpu, h, inter);
        let process_disabled = AtomicBool::new(false);

        // Force load-time scratch allocation failure on layer0.
        gpu.fail_alloc_after(0);
        assert_eq!(
            layer0.prepare_w4a4_decode_sk3_at_load_with_policy(
                gpu,
                h as u32,
                inter as u32,
                ops::W4a4DecodeSk3Policy::Enabled,
                &process_disabled,
            ),
            ops::W4a4DecodeSk3LayerRoute::Disabled,
            "load-time allocation failure must record Disabled"
        );
        assert!(
            process_disabled.load(Ordering::Acquire),
            "load-time allocation failure must disable SK3 for the whole process"
        );

        // Even once GPU allocations succeed again, layer1 stays disabled with zero allocs.
        gpu.fail_alloc_after(usize::MAX);
        let allocs_before = gpu.alloc_count();
        assert_eq!(
            layer1.prepare_w4a4_decode_sk3_at_load_with_policy(
                gpu,
                h as u32,
                inter as u32,
                ops::W4a4DecodeSk3Policy::Enabled,
                &process_disabled,
            ),
            ops::W4a4DecodeSk3LayerRoute::Disabled
        );
        assert_eq!(gpu.alloc_count(), allocs_before);

        // Both layers take W4A16 (Ok(false)) identically for n=1, 8, 16 in capture and eager.
        let input = buffers.norm_output();
        let gate_out = buffers.expert_gate_out();
        let up_out = buffers.expert_up_out();
        let stream = gpu.default_stream();
        for layer in [&layer0, &layer1] {
            for capturing in [true, false] {
                for n in [1u32, 8, 16] {
                    let ctx = make_ctx(gpu, &buffers, &cfg, capturing);
                    let used = layer
                        .try_forward_kgamma_w4a4_sk3_with_policy(
                            input,
                            &ctx,
                            n,
                            h as u32,
                            inter as u32,
                            gate_out,
                            up_out,
                            stream,
                            ops::W4a4DecodeSk3Policy::Enabled,
                            &process_disabled,
                        )
                        .expect("process-disabled SK3 must cleanly fall through to W4A16");
                    assert!(
                        !used,
                        "disabled SK3 must stay on W4A16 (n={n}, cap={capturing})"
                    );
                }
            }
        }
    }

    #[test]
    fn bug6_w4a4_sk3_missing_scratch_at_capture_or_eager_errors_never_silent_fallback() {
        // Use h=256, inter=512 (split_k >= 2 so req_ws_bytes >= 4096 B even at n=1)
        // and zero SSM heads (ssm_conv_out_f32 = 256 B) so Part B exercises the
        // split-K workspace lookup path before Part C exercises the E2M1 scratch guard.
        let h = 256usize;
        let inter = 512usize;
        let gpu = fresh_gpu();
        let mut cfg = test_config(h, inter);
        cfg.linear_num_key_heads = 0;
        cfg.linear_num_value_heads = 0;
        let buffers = BufferArena::new(&cfg, 32, 64, 16, 2, gpu).expect("buffers");
        let mut layer = make_layer(gpu, h, inter);
        let process_disabled = AtomicBool::new(false);

        let sm_count = atlas_core::device::active_sm_count();
        let min_ws_bytes = ops::plan_w4a4_decode_sk3(
            1,
            inter as u32,
            h as u32,
            ops::default_w4a4_decode_split_k(sm_count, h as u32),
        )
        .expect("plan n=1")
        .workspace_bytes;
        assert!(
            min_ws_bytes > buffers.sizes().ssm_conv_out_f32,
            "test shape must require dedicated split-K workspace ({min_ws_bytes} <= {})",
            buffers.sizes().ssm_conv_out_f32
        );

        let input = buffers.norm_output();
        let gate_out = buffers.expert_gate_out();
        let up_out = buffers.expert_up_out();
        let stream = gpu.default_stream();

        // Part A: An unprepared layer (loader forgot `prepare_w4a4_decode_sk3_at_load`)
        // must fail closed in both capture and eager, never silently falling back to W4A16.
        for (n, capturing) in [(1u32, true), (8, true), (16, false)] {
            let ctx = make_ctx(gpu, &buffers, &cfg, capturing);
            let err = layer
                .try_forward_kgamma_w4a4_sk3_with_policy(
                    input,
                    &ctx,
                    n,
                    h as u32,
                    inter as u32,
                    gate_out,
                    up_out,
                    stream,
                    ops::W4a4DecodeSk3Policy::Enabled,
                    &process_disabled,
                )
                .expect_err("unprepared SK3 layer must error instead of silent W4A16 fallback");
            assert!(
                err.to_string().contains("unprepared DenseFfnLayer")
                    && err.to_string().contains("refusing silent W4A16 fallback"),
                "unexpected error for n={n} capturing={capturing}: {err:#}"
            );
        }

        // Part B: Even when marked `Prepared`, missing load-time split-K workspace
        // on this fresh GPU must error on both capture AND eager (kills bail->Ok(false)).
        layer.w4a4_decode_sk3_route = ops::W4a4DecodeSk3LayerRoute::Prepared;
        for (n, capturing) in [(1u32, true), (8, true), (16, false), (1, true)] {
            let ctx = make_ctx(gpu, &buffers, &cfg, capturing);
            let err = layer
                .try_forward_kgamma_w4a4_sk3_with_policy(
                    input,
                    &ctx,
                    n,
                    h as u32,
                    inter as u32,
                    gate_out,
                    up_out,
                    stream,
                    ops::W4a4DecodeSk3Policy::Enabled,
                    &process_disabled,
                )
                .expect_err(
                    "missing load-time SK3 workspace must error instead of silent W4A16 fallback",
                );
            assert!(
                err.to_string()
                    .contains("missing load-time split-K workspace")
                    && err.to_string().contains("refusing silent W4A16 fallback"),
                "unexpected error for n={n} capturing={capturing}: {err:#}"
            );
        }

        // Part C: Preallocate ONLY the split-K workspace (leaving E2M1 activation
        // scratch missing) to verify BOTH capture and eager bail instead of lazily
        // allocating (kills allow_alloc=!capturing AND bail->Ok(false)).
        let sm_count = atlas_core::device::active_sm_count();
        let ws_bytes = ops::max_w4a4_decode_sk3_workspace_bytes(sm_count, h as u32, inter as u32)
            .expect("workspace bytes");
        let _ = ops::ensure_w4a4_decode_sk3_workspace(
            gpu,
            stream,
            ws_bytes,
            ops::W4a4WorkspaceAllocPolicy::AllowAlloc,
        )
        .expect("alloc workspace only");
        for (n, capturing) in [(1u32, true), (16, false), (8, true)] {
            let ctx = make_ctx(gpu, &buffers, &cfg, capturing);
            let err = layer
                .try_forward_kgamma_w4a4_sk3_with_policy(
                    input,
                    &ctx,
                    n,
                    h as u32,
                    inter as u32,
                    gate_out,
                    up_out,
                    stream,
                    ops::W4a4DecodeSk3Policy::Enabled,
                    &process_disabled,
                )
                .expect_err("missing load-time E2M1 scratch must error");
            assert!(
                err.to_string()
                    .contains("missing load-time decode E2M1 activation scratch")
                    && err.to_string().contains("refusing silent W4A16 fallback"),
                "unexpected error for n={n} capturing={capturing}: {err:#}"
            );
        }
    }

    #[test]
    fn bug6_w4a4_sk3_disabled_policy_allocates_zero_and_stays_w4a16() {
        let h = 128usize;
        let inter = 256usize;
        let gpu = fresh_gpu();
        let cfg = test_config(h, inter);
        let buffers = BufferArena::new(&cfg, 32, 64, 16, 2, gpu).expect("buffers");
        let mut layer = make_layer(gpu, h, inter);
        let process_disabled = AtomicBool::new(false);

        let allocs_before = gpu.alloc_count();
        assert_eq!(
            layer.prepare_w4a4_decode_sk3_at_load_with_policy(
                gpu,
                h as u32,
                inter as u32,
                ops::W4a4DecodeSk3Policy::Disabled,
                &process_disabled,
            ),
            ops::W4a4DecodeSk3LayerRoute::Disabled
        );
        assert_eq!(
            gpu.alloc_count(),
            allocs_before,
            "Disabled SK3 policy must allocate zero GPU bytes"
        );
        let input = buffers.norm_output();
        let gate_out = buffers.expert_gate_out();
        let up_out = buffers.expert_up_out();
        let stream = gpu.default_stream();
        for capturing in [true, false] {
            for n in [1u32, 8, 16] {
                let ctx = make_ctx(gpu, &buffers, &cfg, capturing);
                assert!(
                    !layer
                        .try_forward_kgamma_w4a4_sk3_with_policy(
                            input,
                            &ctx,
                            n,
                            h as u32,
                            inter as u32,
                            gate_out,
                            up_out,
                            stream,
                            ops::W4a4DecodeSk3Policy::Disabled,
                            &process_disabled,
                        )
                        .expect("Disabled SK3 must not error")
                );
            }
        }
    }

    #[test]
    fn bug6_w4a4_sk3_stored_load_decision_matches_qtip_and_eym_parity() {
        let h = 128usize;
        let inter = 256usize;
        let gpu = fresh_gpu();
        let cfg = test_config(h, inter);
        let buffers = BufferArena::new(&cfg, 32, 64, 16, 2, gpu).expect("buffers");
        let process_disabled = AtomicBool::new(false);

        // Case 1: QTIP sidecar without down_proj_eym -> QTIP owns n=1..=64, so
        // load marks SK3 Ineligible("qtip_sidecar") with zero SK3 allocs and
        // runtime reads the stored decision identically in capture & eager.
        let mut qtip_only = make_layer(gpu, h, inter);
        qtip_only.set_qtip_sidecar(make_mock_qtip_sidecar(gpu, h as u32, inter as u32));
        let allocs_before = gpu.alloc_count();
        assert_eq!(
            qtip_only.prepare_w4a4_decode_sk3_at_load_with_policy(
                gpu,
                h as u32,
                inter as u32,
                ops::W4a4DecodeSk3Policy::Enabled,
                &process_disabled,
            ),
            ops::W4a4DecodeSk3LayerRoute::Ineligible("qtip_sidecar")
        );
        assert_eq!(gpu.alloc_count(), allocs_before);

        let input = buffers.norm_output();
        let gate_out = buffers.expert_gate_out();
        let up_out = buffers.expert_up_out();
        let stream = gpu.default_stream();
        for capturing in [true, false] {
            for n in [1u32, 8, 16] {
                let ctx = make_ctx(gpu, &buffers, &cfg, capturing);
                assert!(
                    !qtip_only
                        .try_forward_kgamma_w4a4_sk3_with_policy(
                            input,
                            &ctx,
                            n,
                            h as u32,
                            inter as u32,
                            gate_out,
                            up_out,
                            stream,
                            ops::W4a4DecodeSk3Policy::Enabled,
                            &process_disabled,
                        )
                        .expect("ineligible qtip-only layer must not error")
                );
            }
        }

        // Case 2: QTIP sidecar WITH down_proj_eym -> forward_kgamma skips QTIP,
        // so load prepares SK3 (`Prepared`) and runtime takes SK3 identically in
        // capture and eager (zero load/runtime eligibility divergence).
        let mut qtip_plus_eym = make_layer(gpu, h, inter);
        qtip_plus_eym.set_qtip_sidecar(make_mock_qtip_sidecar(gpu, h as u32, inter as u32));
        let (spike, eym_scratch) = make_mock_eym(gpu, h, inter);
        qtip_plus_eym.set_down_proj_eym(spike, eym_scratch);
        assert_eq!(
            qtip_plus_eym.prepare_w4a4_decode_sk3_at_load_with_policy(
                gpu,
                h as u32,
                inter as u32,
                ops::W4a4DecodeSk3Policy::Enabled,
                &process_disabled,
            ),
            ops::W4a4DecodeSk3LayerRoute::Prepared
        );
        for capturing in [true, false] {
            for n in [1u32, 8, 16] {
                let ctx = make_ctx(gpu, &buffers, &cfg, capturing);
                assert!(
                    qtip_plus_eym
                        .try_forward_kgamma_w4a4_sk3_with_policy(
                            input,
                            &ctx,
                            n,
                            h as u32,
                            inter as u32,
                            gate_out,
                            up_out,
                            stream,
                            ops::W4a4DecodeSk3Policy::Enabled,
                            &process_disabled,
                        )
                        .expect("prepared qtip+eym layer must take SK3 without error")
                );
            }
        }
    }

    #[test]
    fn bug6_w4a4_sk3_loaders_call_prepare_at_load() {
        let loaders = [
            (
                "weight_loader/qwen35_dense/ffn.rs",
                include_str!("../../weight_loader/qwen35_dense/ffn.rs"),
            ),
            (
                "weight_loader/muse_glimmer.rs",
                include_str!("../../weight_loader/muse_glimmer.rs"),
            ),
            (
                "weight_loader/qwen35/load_layers.rs",
                include_str!("../../weight_loader/qwen35/load_layers.rs"),
            ),
        ];
        for (name, src) in loaders {
            assert!(
                src.contains(".prepare_w4a4_decode_sk3_at_load("),
                "{name} must invoke prepare_w4a4_decode_sk3_at_load at model load time"
            );
            assert!(
                src.contains("w4a4_sk3_summary") && src.contains(".log_summary("),
                "{name} must emit one W4A4_DECODE_SK3_ROUTE load summary line"
            );
        }
    }
}
