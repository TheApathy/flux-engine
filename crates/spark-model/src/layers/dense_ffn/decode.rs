// SPDX-License-Identifier: AGPL-3.0-only

//! Single-token (K=1) and small fixed-width (K=2, K=3) decode forward passes for `DenseFfnLayer`.

use anyhow::{Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, KernelHandle};

use super::layer::{DenseFfnLayer, DenseFfnWeightsBf16, DenseFfnWeightsTansBf16, FfnActivation};
use crate::layer::ForwardContext;
use crate::layers::{ffn_dual_tuned_enabled, ops};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bf16SmallBatchRoute {
    NotBf16,
    PerRowGemv,
    BatchedGemm,
    MissingKernels,
}

#[inline]
fn select_bf16_small_batch_route(
    has_bf16_weights: bool,
    gemv_k: KernelHandle,
    gemm_k: KernelHandle,
) -> Bf16SmallBatchRoute {
    if !has_bf16_weights {
        return Bf16SmallBatchRoute::NotBf16;
    }
    if gemv_k.0 != 0 {
        Bf16SmallBatchRoute::PerRowGemv
    } else if gemm_k.0 != 0 {
        Bf16SmallBatchRoute::BatchedGemm
    } else {
        Bf16SmallBatchRoute::MissingKernels
    }
}

impl DenseFfnLayer {
    /// Single-token decode: 2-3 kernel launches depending on activation.
    /// SiLU: dual GEMV + SiLU-fused down GEMV (2 launches).
    /// GELU: dual GEMV + gelu_mul + down GEMV (3 launches, no fused GELU down kernel).
    pub fn forward(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<DevicePtr> {
        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.intermediate_size as u32;

        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        // Lossless tANS-BF16 decode dispatch (opt-in; zero overhead when None).
        if let Some(ref tans_w) = self.tans_bf16_weights {
            if self.tans_bf16_gemv_k.0 != 0 {
                return self.forward_tans_bf16_rows(input, 1, tans_w, ctx, stream);
            }
            if self.bf16_weights.is_none() {
                bail!(
                    "DenseFfnLayer has tANS-BF16 weights without raw BF16 fallback, but tans_bf16_gemv_bf16 kernel is not loaded"
                );
            }
        }

        // BF16 dispatch: per-projection GEMV via `dense_gemv_bf16`. We
        // don't have a fused dual-BF16-GEMV kernel today; two sequential
        // launches are still BF16-precision-correct and only ~10% slower
        // than the fused w4a16 path on Gemma-4-31B (the cost is dominated
        // by the bigger BF16 weight reads, not launch overhead).
        if let Some(ref bf16w) = self.bf16_weights {
            ops::dense_gemv(
                ctx.gpu,
                self.dense_gemv_bf16_k,
                input,
                &bf16w.gate_proj,
                gate_out,
                inter,
                h,
                stream,
            )?;
            ops::dense_gemv(
                ctx.gpu,
                self.dense_gemv_bf16_k,
                input,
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
            let output = ctx.buffers.moe_output();
            ops::dense_gemv(
                ctx.gpu,
                self.dense_gemv_bf16_k,
                gate_out,
                &bf16w.down_proj,
                output,
                h,
                inter,
                stream,
            )?;
            self.apply_down_proj_eym(ctx.gpu, gate_out, output, 1, stream)?;
            return Ok(output);
        }

        // Decode-only Hadamard-64 QTIP dense FFN sidecar (`ATLAS_DENSE_FFN_QTIP_DIR`).
        if self.activation == FfnActivation::SiLU
            && self.down_proj_eym.is_none()
            && let Some(ref qtip) = self.qtip_sidecar
        {
            let output = ctx.buffers.moe_output();
            qtip.forward(ctx.gpu, input, output, 1, stream)?;
            return Ok(output);
        }

        // W3 (3-bit) single-token decode GEMV path when W3 weights and kernels
        // are installed on this SiLU layer (`ATLAS_FFN_W3_LAYERS`).
        if self.has_w3_gemv()
            && let Some(ref w3) = self.w3_weights
        {
            crate::kprof!(ctx.gpu, stream, "ffn_gate_up_dual_w3_m1", {
                ops::w3a16_gemv_dual(
                    ctx.gpu,
                    self.w3a16_gemv_dual_k,
                    input,
                    &w3.gate_proj,
                    gate_out,
                    &w3.up_proj,
                    up_out,
                    inter,
                    h,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
            if self.sparsity_measure_active() && !ctx.graph_capture {
                let (hist_g, count_g, hist_d, count_d, meas_silu) =
                    self.ensure_sparsity_meas(ctx.gpu, inter as usize)?;
                self.measure_sparsity_site(ctx, input, hist_g, count_g, h, stream)?;
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_out,
                    up_out,
                    meas_silu,
                    inter,
                    stream,
                )?;
                self.measure_sparsity_site(ctx, meas_silu, hist_d, count_d, inter, stream)?;
                self.maybe_dump_sparsity(ctx, "dense_ffn", stream)?;
            }
            let output = ctx.buffers.moe_output();
            crate::kprof!(ctx.gpu, stream, "ffn_down_silu_w3_m1", {
                ops::w3a16_gemv_silu_input(
                    ctx.gpu,
                    self.w3a16_gemv_silu_input_k,
                    gate_out,
                    up_out,
                    &w3.down_proj,
                    output,
                    h,
                    inter,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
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
                self.apply_down_proj_eym(ctx.gpu, gate_out, output, 1, stream)?;
            }
            return Ok(output);
        }

        // Fused gate_proj + up_proj: [1, H] → [1, inter] × 2
        crate::kprof!(ctx.gpu, stream, "ffn_gate_up_dual_m1", {
            ops::w4a16_decode_gemv_dual(
                ctx.gpu,
                self.w4a16_gemv_dual,
                self.w4a16_gemv_dual_sw,
                self.gemv_sw,
                input,
                &self.weights.gate_proj,
                gate_out,
                &self.weights.up_proj,
                up_out,
                inter,
                h,
                stream,
            )?;
            anyhow::Result::<()>::Ok(())
        })?;

        // ── FFN activation-sparsity MEASUREMENT (observer, default-off) ──
        // Runs ONLY when ATLAS_MEASURE_FFN_SPARSITY=1 and the kernel symbol is
        // present. Pure reader: measures `input` (gate/up in, K=hidden) and a
        // freshly-recomputed `silu(gate)*up` copy (down in, K=inter) into
        // dedicated counter buffers. It never touches `input`, `gate_out`,
        // `up_out`, or `output`, so the token stream stays byte-identical
        // whether the gate is on or off (deterministic greedy token parity preserved).
        //
        // Skipped under CUDA graph capture: the observer lazily `gpu.alloc`s its
        // counter buffers on first use, which is illegal mid-capture. The
        // measurement run is intended for eager decode (the operator sets the
        // gate for a measurement window); skipping graphed steps only omits a
        // subset of rows from the average and never perturbs the token stream.
        if self.sparsity_measure_active() && !ctx.graph_capture {
            let (hist_g, count_g, hist_d, count_d, meas_silu) =
                self.ensure_sparsity_meas(ctx.gpu, inter as usize)?;
            // Site 0: gate/up input (residual stream, K=hidden).
            self.measure_sparsity_site(ctx, input, hist_g, count_g, h, stream)?;
            // Site 1: down input = silu(gate)*up (K=intermediate). Recompute
            // into the observer's OWN scratch so gate_out/up_out (read by the
            // fused down GEMV below) are untouched.
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                meas_silu,
                inter,
                stream,
            )?;
            self.measure_sparsity_site(ctx, meas_silu, hist_d, count_d, inter, stream)?;
            self.maybe_dump_sparsity(ctx, "dense_ffn", stream)?;
        }

        let output = ctx.buffers.moe_output();
        match self.activation {
            FfnActivation::SiLU if self.down_proj_eym.is_none() => {
                // Fused SiLU(gate)*up + down_proj: [1, inter] → [1, H]
                crate::kprof!(ctx.gpu, stream, "ffn_down_silu_m1", {
                    ops::w4a16_decode_gemv_silu_input(
                        ctx.gpu,
                        self.w4a16_gemv_silu_input,
                        self.w4a16_gemv_silu_input_sw,
                        self.gemv_sw,
                        gate_out,
                        up_out,
                        &self.weights.down_proj,
                        output,
                        h,
                        inter,
                        stream,
                    )?;
                    anyhow::Result::<()>::Ok(())
                })?;
            }
            FfnActivation::SiLU => {
                // EYM spike requires materialized BF16 act = SiLU(gate)*up → gate_out.
                crate::kprof!(ctx.gpu, stream, "ffn_silu_mul_m1", {
                    ops::silu_mul(
                        ctx.gpu,
                        self.act_mul,
                        gate_out,
                        up_out,
                        gate_out,
                        inter,
                        stream,
                    )?;
                    anyhow::Result::<()>::Ok(())
                })?;
                crate::kprof!(ctx.gpu, stream, "ffn_down_m1", {
                    ops::w4a16_decode_gemv(
                        ctx.gpu,
                        self.w4a16_gemv,
                        self.w4a16_gemv_sw,
                        self.gemv_sw,
                        gate_out,
                        &self.weights.down_proj,
                        output,
                        h,
                        inter,
                        stream,
                    )?;
                    anyhow::Result::<()>::Ok(())
                })?;
                self.apply_down_proj_eym(ctx.gpu, gate_out, output, 1, stream)?;
            }
            FfnActivation::GeLU => {
                // GELU(gate)*up → gate_out, then down_proj GEMV
                crate::kprof!(ctx.gpu, stream, "ffn_gelu_mul_m1", {
                    ops::silu_mul(
                        ctx.gpu,
                        self.act_mul,
                        gate_out,
                        up_out,
                        gate_out,
                        inter,
                        stream,
                    )?;
                    anyhow::Result::<()>::Ok(())
                })?;
                crate::kprof!(ctx.gpu, stream, "ffn_down_m1", {
                    ops::w4a16_decode_gemv(
                        ctx.gpu,
                        self.w4a16_gemv,
                        self.w4a16_gemv_sw,
                        self.gemv_sw,
                        gate_out,
                        &self.weights.down_proj,
                        output,
                        h,
                        inter,
                        stream,
                    )?;
                    anyhow::Result::<()>::Ok(())
                })?;
                self.apply_down_proj_eym(ctx.gpu, gate_out, output, 1, stream)?;
            }
        }

        Ok(output)
    }

    /// BF16 small-batch (`rows` in `{2, 3}`) dispatch matching `forward()` and
    /// `forward_kgamma()` so `ATLAS_GEMMA4_BF16_MLP=1` never silently falls
    /// through to NVFP4 (or NULL-derefs unset quantized weights) during
    /// continuous-batching `decode_multi_seq` (`B = 2, 3`).
    fn forward_bf16_small_batch(
        &self,
        input: DevicePtr,
        rows: u32,
        bf16w: &DenseFfnWeightsBf16,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.intermediate_size as u32;
        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();
        let output = ctx.buffers.moe_output();

        match select_bf16_small_batch_route(true, self.dense_gemv_bf16_k, self.dense_gemm_bf16_k) {
            Bf16SmallBatchRoute::PerRowGemv => {
                let row_bytes = (h as usize) * 2;
                for row in 0..rows as usize {
                    let input_row = input.offset(row * row_bytes);
                    let output_row = output.offset(row * row_bytes);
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
                }
                Ok(())
            }
            Bf16SmallBatchRoute::BatchedGemm => {
                let act_elems = rows.checked_mul(inter).ok_or_else(|| {
                    anyhow::anyhow!("dense_ffn BF16 small-batch element overflow")
                })?;
                ops::dense_gemm(
                    ctx.gpu,
                    self.dense_gemm_bf16_k,
                    input,
                    &bf16w.gate_proj,
                    gate_out,
                    rows,
                    inter,
                    h,
                    stream,
                )?;
                ops::dense_gemm(
                    ctx.gpu,
                    self.dense_gemm_bf16_k,
                    input,
                    &bf16w.up_proj,
                    up_out,
                    rows,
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
                    act_elems,
                    stream,
                )?;
                ops::dense_gemm(
                    ctx.gpu,
                    self.dense_gemm_bf16_k,
                    gate_out,
                    &bf16w.down_proj,
                    output,
                    rows,
                    h,
                    inter,
                    stream,
                )?;
                self.apply_down_proj_eym(ctx.gpu, gate_out, output, rows as usize, stream)?;
                Ok(())
            }
            Bf16SmallBatchRoute::MissingKernels | Bf16SmallBatchRoute::NotBf16 => {
                bail!(
                    "DenseFfnLayer BF16 weights installed but neither dense_gemv_bf16 nor dense_gemm_bf16 kernel is loaded (rows={rows})"
                );
            }
        }
    }

    /// Unified lossless `tANS-BF16` dispatch for `rows >= 1` (`forward`, `forward_k2`,
    /// `forward_k3`, `forward_kgamma`, and deterministic/small-M `forward_prefill`).
    ///
    /// Uses fused `tans_bf16_gemv_dual_bf16` (gate + up, `M_TILE=4`) and fused
    /// `tans_bf16_gemv_silu_input_bf16` (SiLU + down, `M_TILE=4`, when `SiLU` and no EYM sidecar)
    /// whenever the kernel symbols are present, falling back seamlessly to
    /// `tans_bf16_gemv_bf16_mtile4` (`rows > 1`) or `tans_bf16_gemv_bf16`.
    pub(super) fn forward_tans_bf16_rows(
        &self,
        input: DevicePtr,
        rows: usize,
        tans_w: &DenseFfnWeightsTansBf16,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<DevicePtr> {
        ensure!(rows > 0, "DenseFfnLayer tANS-BF16 rows must be > 0");
        let rows_u32 = u32::try_from(rows)
            .map_err(|_| anyhow::anyhow!("dense_ffn tANS-BF16 rows ({rows}) exceeds u32"))?;
        let h_usize = ctx.config.hidden_size;
        let inter_usize = ctx.config.intermediate_size;
        let inter = u32::try_from(inter_usize)
            .map_err(|_| anyhow::anyhow!("dense_ffn intermediate_size exceeds u32"))?;
        ensure!(
            tans_w.gate_proj.n == inter_usize
                && tans_w.gate_proj.k == h_usize
                && tans_w.up_proj.n == inter_usize
                && tans_w.up_proj.k == h_usize
                && tans_w.down_proj.n == h_usize
                && tans_w.down_proj.k == inter_usize,
            "DenseFfnLayer tANS-BF16 weight shape mismatch for hidden={h_usize}, inter={inter_usize}"
        );
        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();
        let output = ctx.buffers.moe_output();

        // 1. gate_proj + up_proj: prefer fused dual M_TILE=4 -> mtile4 (rows > 1) -> base batched.
        if self.tans_bf16_gemv_dual_k.0 != 0 {
            tans_w.gemv_dual_gate_up_bf16(
                ctx.gpu,
                self.tans_bf16_gemv_dual_k,
                input,
                gate_out,
                up_out,
                rows,
                stream,
            )?;
        } else if rows > 1 && self.tans_bf16_gemv_mtile4_k.0 != 0 {
            tans_w.gate_proj.gemv_bf16_mtile4(
                ctx.gpu,
                self.tans_bf16_gemv_mtile4_k,
                input,
                gate_out,
                rows,
                stream,
            )?;
            tans_w.up_proj.gemv_bf16_mtile4(
                ctx.gpu,
                self.tans_bf16_gemv_mtile4_k,
                input,
                up_out,
                rows,
                stream,
            )?;
        } else {
            tans_w.gate_proj.gemv_bf16_batched(
                ctx.gpu,
                self.tans_bf16_gemv_k,
                input,
                gate_out,
                rows,
                stream,
            )?;
            tans_w.up_proj.gemv_bf16_batched(
                ctx.gpu,
                self.tans_bf16_gemv_k,
                input,
                up_out,
                rows,
                stream,
            )?;
        }

        // 2. activation + down_proj: fuse SiLU into down GEMV when SiLU & no EYM sidecar.
        if self.activation == FfnActivation::SiLU
            && self.down_proj_eym.is_none()
            && self.tans_bf16_gemv_silu_input_k.0 != 0
        {
            tans_w.down_proj.gemv_silu_input_bf16(
                ctx.gpu,
                self.tans_bf16_gemv_silu_input_k,
                gate_out,
                up_out,
                output,
                rows,
                stream,
            )?;
            return Ok(output);
        }

        let act_elems = rows_u32
            .checked_mul(inter)
            .ok_or_else(|| anyhow::anyhow!("dense_ffn tANS-BF16 activation element overflow"))?;
        ops::silu_mul(
            ctx.gpu,
            self.act_mul,
            gate_out,
            up_out,
            gate_out,
            act_elems,
            stream,
        )?;
        if rows > 1 && self.tans_bf16_gemv_mtile4_k.0 != 0 {
            tans_w.down_proj.gemv_bf16_mtile4(
                ctx.gpu,
                self.tans_bf16_gemv_mtile4_k,
                gate_out,
                output,
                rows,
                stream,
            )?;
        } else {
            tans_w.down_proj.gemv_bf16_batched(
                ctx.gpu,
                self.tans_bf16_gemv_k,
                gate_out,
                output,
                rows,
                stream,
            )?;
        }
        self.apply_down_proj_eym(ctx.gpu, gate_out, output, rows, stream)?;
        Ok(output)
    }

    /// K=2 speculative: batched GEMV for 2 tokens.
    /// 3 launches: dual batch2 (gate+up) + silu_mul + batch2 (down).
    pub fn forward_k2(&self, input: DevicePtr, ctx: &ForwardContext, stream: u64) -> Result<()> {
        if let Some(ref tans_w) = self.tans_bf16_weights {
            if self.tans_bf16_gemv_k.0 != 0 {
                let _ = self.forward_tans_bf16_rows(input, 2, tans_w, ctx, stream)?;
                return Ok(());
            }
            if self.bf16_weights.is_none() {
                bail!(
                    "DenseFfnLayer has tANS-BF16 weights without raw BF16 fallback, but tans_bf16_gemv_bf16 kernel is not loaded (rows=2)"
                );
            }
        }
        if let Some(ref bf16w) = self.bf16_weights {
            return self.forward_bf16_small_batch(input, 2, bf16w, ctx, stream);
        }
        if self.activation == FfnActivation::SiLU
            && self.down_proj_eym.is_none()
            && let Some(ref qtip) = self.qtip_sidecar
        {
            return qtip.forward(ctx.gpu, input, ctx.buffers.moe_output(), 2, stream);
        }
        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.intermediate_size as u32;

        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        // Fused gate+up for 2 tokens
        ops::w4a16_gemv_dual_batch2(
            ctx.gpu,
            self.w4a16_gemv_dual_batch2,
            input,
            &self.weights.gate_proj,
            gate_out,
            &self.weights.up_proj,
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
            2 * inter,
            stream,
        )?;
        let output = ctx.buffers.moe_output();
        ops::w4a16_gemv_batch2(
            ctx.gpu,
            self.w4a16_gemv_batch2,
            gate_out,
            &self.weights.down_proj,
            output,
            h,
            inter,
            stream,
        )?;
        self.apply_down_proj_eym(ctx.gpu, gate_out, output, 2, stream)?;

        Ok(())
    }

    /// K=3 speculative: batched GEMV for 3 tokens.
    /// 3 launches: dual batch3 (gate+up) + silu_mul + batch3 (down).
    pub fn forward_k3(&self, input: DevicePtr, ctx: &ForwardContext, stream: u64) -> Result<()> {
        if let Some(ref tans_w) = self.tans_bf16_weights {
            if self.tans_bf16_gemv_k.0 != 0 {
                let _ = self.forward_tans_bf16_rows(input, 3, tans_w, ctx, stream)?;
                return Ok(());
            }
            if self.bf16_weights.is_none() {
                bail!(
                    "DenseFfnLayer has tANS-BF16 weights without raw BF16 fallback, but tans_bf16_gemv_bf16 kernel is not loaded (rows=3)"
                );
            }
        }
        if let Some(ref bf16w) = self.bf16_weights {
            return self.forward_bf16_small_batch(input, 3, bf16w, ctx, stream);
        }
        if self.activation == FfnActivation::SiLU
            && self.down_proj_eym.is_none()
            && let Some(ref qtip) = self.qtip_sidecar
        {
            return qtip.forward(ctx.gpu, input, ctx.buffers.moe_output(), 3, stream);
        }
        // Tensor-core M=3 fast path (ATLAS_TC_NVFP4_K3=1):
        //
        // Routes through `w4a16_gemm_t_m16_n64` (small-M, N_TILE=64) for
        // gate / up / down. Dispatches 3 GEMM launches (gate, up, down)
        // instead of the GEMV path's 3 launches (dual gate+up, silu, down)
        // but each GEMM runs on tensor cores via m16n8k32 e4m3 MMA.
        //
        // The first attempt (routing to `forward_kgamma(n=3)` which used
        // `w4a16_gemm_t_m16` with N_TILE=128) measured −23% mean tok/s
        // on Qwen3.6-27B because the 136-CTA grid under-saturated GB10's
        // 48 SMs (~2.8 CTAs/SM).
        // The N_TILE=64 variant fields 272 CTAs/projection (~5.7 CTAs/SM)
        // at half the per-CTA work — designed to keep the tensor-core
        // pipeline fed at M=3.
        //
        // Bounds: requires transposed weights + the n64 kernel symbol
        // loaded; falls through to the GEMV path otherwise.
        if crate::layers::tc_nvfp4_k3_enabled()
            && self.has_transposed_ffn()
            && self.w4a16_gemm_t_m16_n64.0 != 0
        {
            let h = ctx.config.hidden_size as u32;
            let inter = ctx.config.intermediate_size as u32;
            let gate_out_buf = ctx.buffers.expert_gate_out();
            let up_out_buf = ctx.buffers.expert_up_out();
            let gt = self.gate_proj_t.as_ref().unwrap();
            let ut = self.up_proj_t.as_ref().unwrap();
            let dt = self.down_proj_t.as_ref().unwrap();

            crate::kprof!(ctx.gpu, stream, "ffn_gate_up_dual_batch3", {
                ops::w4a16_gemm_n64_m16(
                    ctx.gpu,
                    self.w4a16_gemm_t_m16_n64,
                    input,
                    gt,
                    gate_out_buf,
                    3,
                    inter,
                    h,
                    stream,
                )?;
                ops::w4a16_gemm_n64_m16(
                    ctx.gpu,
                    self.w4a16_gemm_t_m16_n64,
                    input,
                    ut,
                    up_out_buf,
                    3,
                    inter,
                    h,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
            crate::kprof!(ctx.gpu, stream, "ffn_silu_mul", {
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_out_buf,
                    up_out_buf,
                    gate_out_buf,
                    3 * inter,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
            let output = ctx.buffers.moe_output();
            crate::kprof!(ctx.gpu, stream, "ffn_down_batch3", {
                ops::w4a16_gemm_n64_m16(
                    ctx.gpu,
                    self.w4a16_gemm_t_m16_n64,
                    gate_out_buf,
                    dt,
                    output,
                    3,
                    h,
                    inter,
                    stream,
                )?;
                anyhow::Result::<()>::Ok(())
            })?;
            self.apply_down_proj_eym(ctx.gpu, gate_out_buf, output, 3, stream)?;
            return Ok(());
        }

        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.intermediate_size as u32;

        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        // Fused gate+up for 3 tokens. Tuned variant (gated by
        // `ATLAS_FFN_DUAL_TUNED=1`) fuses both projections into the SAME CTA
        // so the 3-token activation vector is loaded once per CTA instead of
        // twice. Falls back to the baseline kernel when the env var is unset
        // OR the tuned kernel symbol was not present in the loaded cache.
        let use_tuned = ffn_dual_tuned_enabled() && self.w4a16_gemv_dual_batch3_tuned.0 != 0;
        let dual_kernel = if use_tuned {
            self.w4a16_gemv_dual_batch3_tuned
        } else {
            self.w4a16_gemv_dual_batch3
        };
        crate::kprof!(ctx.gpu, stream, "ffn_gate_up_dual_batch3", {
            if use_tuned {
                ops::w4a16_gemv_dual_batch3_tuned(
                    ctx.gpu,
                    dual_kernel,
                    input,
                    &self.weights.gate_proj,
                    gate_out,
                    &self.weights.up_proj,
                    up_out,
                    inter,
                    h,
                    stream,
                )?;
            } else {
                ops::w4a16_gemv_dual_batch3(
                    ctx.gpu,
                    dual_kernel,
                    input,
                    &self.weights.gate_proj,
                    gate_out,
                    &self.weights.up_proj,
                    up_out,
                    inter,
                    h,
                    stream,
                )?;
            }
            anyhow::Result::<()>::Ok(())
        })?;
        crate::kprof!(ctx.gpu, stream, "ffn_silu_mul", {
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                3 * inter,
                stream,
            )?;
            anyhow::Result::<()>::Ok(())
        })?;
        let output = ctx.buffers.moe_output();
        crate::kprof!(ctx.gpu, stream, "ffn_down_batch3", {
            ops::w4a16_gemv_batch3(
                ctx.gpu,
                self.w4a16_gemv_batch3,
                gate_out,
                &self.weights.down_proj,
                output,
                h,
                inter,
                stream,
            )?;
            anyhow::Result::<()>::Ok(())
        })?;
        self.apply_down_proj_eym(ctx.gpu, gate_out, output, 3, stream)?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_small_batch_route_never_falls_through_to_nvfp4() {
        assert_eq!(
            select_bf16_small_batch_route(false, KernelHandle(1), KernelHandle(2)),
            Bf16SmallBatchRoute::NotBf16
        );
        assert_eq!(
            select_bf16_small_batch_route(true, KernelHandle(1), KernelHandle(2)),
            Bf16SmallBatchRoute::PerRowGemv
        );
        assert_eq!(
            select_bf16_small_batch_route(true, KernelHandle(0), KernelHandle(2)),
            Bf16SmallBatchRoute::BatchedGemm
        );
        assert_eq!(
            select_bf16_small_batch_route(true, KernelHandle(0), KernelHandle(0)),
            Bf16SmallBatchRoute::MissingKernels
        );
    }

    #[test]
    fn down_proj_eym_keeps_default_fused_decode_and_materializes_act_when_attached() {
        use std::collections::HashMap;
        use std::ffi::c_void;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Mutex};

        use atlas_core::config::ModelConfig;
        use spark_runtime::gpu::mock::MockGpuBackend;
        use spark_runtime::gpu::{GpuBackend, KernelArg};

        use crate::layers::dense_ffn::DenseFfnWeights;
        use crate::weight_map::QuantizedWeight;
        use crate::weight_map::eym_sidecar::{
            EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_U_ADD_KERNEL, EYM_SPIKE_VT_PROJ_KERNEL,
            EymSpikeScratch, EymSpikeWeights,
        };
        use spark_runtime::buffers::BufferArena;

        struct TraceGpu {
            inner: MockGpuBackend,
            names: Mutex<HashMap<u64, (String, String)>>,
            handles: Mutex<HashMap<(String, String), u64>>,
            next_id: AtomicU64,
            launched: Mutex<Vec<(String, String, [u32; 3], Vec<DevicePtr>)>>,
        }

        impl TraceGpu {
            fn new() -> Self {
                Self {
                    inner: MockGpuBackend::new(),
                    names: Mutex::new(HashMap::new()),
                    handles: Mutex::new(HashMap::new()),
                    next_id: AtomicU64::new(1),
                    launched: Mutex::new(Vec::new()),
                }
            }
            fn take_launched(&self) -> Vec<(String, String, [u32; 3], Vec<DevicePtr>)> {
                std::mem::take(&mut *self.launched.lock().expect("launched lock"))
            }
        }

        impl GpuBackend for TraceGpu {
            fn alloc(&self, bytes: usize) -> Result<DevicePtr> {
                self.inner.alloc(bytes)
            }
            fn alloc_managed(&self, bytes: usize) -> Result<DevicePtr> {
                self.inner.alloc_managed(bytes)
            }
            fn free(&self, ptr: DevicePtr) -> Result<()> {
                self.inner.free(ptr)
            }
            fn copy_h2d(&self, src: &[u8], dst: DevicePtr) -> Result<()> {
                self.inner.copy_h2d(src, dst)
            }
            fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8]) -> Result<()> {
                self.inner.copy_d2h(src, dst)
            }
            fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, bytes: usize) -> Result<()> {
                self.inner.copy_d2d(src, dst, bytes)
            }
            fn launch(
                &self,
                func: KernelHandle,
                grid: [u32; 3],
                block: [u32; 3],
                shared_mem: u32,
                stream: u64,
                params: &mut [*mut c_void],
            ) -> Result<()> {
                self.inner
                    .launch(func, grid, block, shared_mem, stream, params)
            }
            fn launch_typed(
                &self,
                func: KernelHandle,
                grid: [u32; 3],
                block: [u32; 3],
                shared_mem: u32,
                stream: u64,
                args: &[KernelArg<'_>],
            ) -> Result<()> {
                let (m, f) = self
                    .names
                    .lock()
                    .expect("names lock")
                    .get(&func.0)
                    .cloned()
                    .unwrap_or_else(|| ("unknown".to_owned(), "unknown".to_owned()));
                let ptrs = args
                    .iter()
                    .filter_map(|a| match a {
                        KernelArg::Buffer(p) => Some(*p),
                        KernelArg::Bytes(_) => None,
                    })
                    .collect();
                self.launched
                    .lock()
                    .expect("launched lock")
                    .push((m, f, grid, ptrs));
                self.inner
                    .launch_typed(func, grid, block, shared_mem, stream, args)
            }
            fn synchronize(&self, stream: u64) -> Result<()> {
                self.inner.synchronize(stream)
            }
            fn default_stream(&self) -> u64 {
                self.inner.default_stream()
            }
            fn kernel(&self, module: &str, func_name: &str) -> Result<KernelHandle> {
                let key = (module.to_owned(), func_name.to_owned());
                let mut handles = self.handles.lock().expect("handles lock");
                let id = *handles.entry(key.clone()).or_insert_with(|| {
                    let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                    self.names.lock().expect("names lock").insert(id, key);
                    id
                });
                Ok(KernelHandle(id))
            }
            fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> Result<()> {
                self.inner.memset(ptr, value, bytes)
            }
            fn memset_async(
                &self,
                ptr: DevicePtr,
                value: u8,
                bytes: usize,
                stream: u64,
            ) -> Result<()> {
                self.inner.memset_async(ptr, value, bytes, stream)
            }
            fn total_memory(&self) -> Result<usize> {
                self.inner.total_memory()
            }
            fn free_memory(&self) -> Result<usize> {
                self.inner.free_memory()
            }
        }

        let gpu = TraceGpu::new();
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 128;
        cfg.num_attention_heads = 2;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 32;
        cfg.num_experts = 0;
        let buffers = BufferArena::new(&cfg, 8, 64, 16, 1, &gpu).expect("arena");
        let ctx = ForwardContext {
            buffers: &buffers,
            gpu: &gpu,
            config: &cfg,
            attn_metadata: None,
            profile: false,
            comm: None,
            graph_capture: false,
            ddtree_parent_ids_dev: None,
            tree_aware_attn: None,
            ssm_multi_seq_ptr_table_override: None,
            self_spec_sparse_draft: None,
            ffn_defer: None,
        };

        let mk_weight = || QuantizedWeight {
            weight: gpu.alloc(1024).expect("w"),
            weight_scale: gpu.alloc(256).expect("ws"),
            weight_scale_2: 1.0,
            input_scale: DevicePtr::NULL,
        };
        let mut layer = DenseFfnLayer::new_with_activation(
            DenseFfnWeights {
                gate_proj: mk_weight(),
                up_proj: mk_weight(),
                down_proj: mk_weight(),
            },
            FfnActivation::SiLU,
            &gpu,
        )
        .expect("layer");
        let input = gpu.alloc(8 * cfg.hidden_size * 2).expect("input");

        // 1. Default OFF: fused decode path, 0 EYM launches.
        let _ = layer.forward(input, &ctx, 0).expect("default decode");
        let off_launches = gpu.take_launched();
        assert_eq!(off_launches.len(), 2, "expected fused 2-launch M=1 SiLU");
        assert!(off_launches[1].1.starts_with("w4a16_gemv_silu_input"));
        assert!(
            !off_launches
                .iter()
                .any(|(m, ..)| m == EYM_SPIKE_KERNEL_MODULE)
        );

        // 2. Attach down_proj EYM spike (rank=4, scratch max_m=4).
        let scratch = Arc::new(EymSpikeScratch::new(&gpu, 4, 4).expect("scratch"));
        let spike = EymSpikeWeights {
            u: gpu.alloc(cfg.hidden_size * 4 * 2).expect("u"),
            vt: gpu.alloc(4 * cfg.intermediate_size * 2).expect("vt"),
            n: cfg.hidden_size,
            k: cfg.intermediate_size,
            rank: 4,
        };
        layer.set_down_proj_eym(spike, Arc::clone(&scratch));

        // M=1 SiLU decode must materialize act_buf via moe_silu_mul, run non-fused down GEMV,
        // and launch both EYM kernels on (gate_out, moe_output).
        let out = layer.forward(input, &ctx, 0).expect("eym decode");
        assert_eq!(out, buffers.moe_output());
        let on_launches = gpu.take_launched();
        assert_eq!(on_launches.len(), 5);
        assert_eq!(on_launches[1].1, "moe_silu_mul");
        assert!(on_launches[2].1.starts_with("w4a16_gemv"));
        assert!(!on_launches[2].1.contains("silu_input"));
        assert_eq!(on_launches[3].0, EYM_SPIKE_KERNEL_MODULE);
        assert_eq!(on_launches[3].1, EYM_SPIKE_VT_PROJ_KERNEL);
        assert_eq!(on_launches[3].2, [4, 1, 1]);
        assert_eq!(on_launches[3].3[0], buffers.expert_gate_out());
        assert_eq!(on_launches[4].0, EYM_SPIKE_KERNEL_MODULE);
        assert_eq!(on_launches[4].1, EYM_SPIKE_U_ADD_KERNEL);
        assert_eq!(on_launches[4].3[2], buffers.moe_output());

        // 3. Prefill with M=6 > scratch.max_m=4 chunks EYM into 2 strips (4 + 2).
        layer
            .forward_prefill(input, 6, &ctx, 0)
            .expect("eym prefill");
        let prefill_launches = gpu.take_launched();
        let eym_launches: Vec<_> = prefill_launches
            .iter()
            .filter(|(m, ..)| m == EYM_SPIKE_KERNEL_MODULE)
            .collect();
        assert_eq!(
            eym_launches.len(),
            4,
            "6 rows / max_m=4 -> 2 strips * 2 kernels"
        );
        assert_eq!(eym_launches[0].2, [4, 4, 1]);
        assert_eq!(eym_launches[1].2, [1, 4, 1]);
        assert_eq!(eym_launches[2].2, [4, 2, 1]);
        assert_eq!(eym_launches[3].2, [1, 2, 1]);
    }
}
