// SPDX-License-Identifier: AGPL-3.0-only

//! KDA attention for the 34 gated-delta-net layers.
//!
//! Transcribed from the reference graph's `build_kda_layer`
//! (`llama.cpp` `src/models/glm5next.cpp`), which is the port oracle:
//!
//! ```text
//! q,k,v  = causal_conv1d(W_{q,k,v} x, ssm_{q,k,v}_conv)
//! g      = gate_lower_bound * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias))
//! beta   = sigmoid(W_beta x)
//! q,k    = l2_norm(q), l2_norm(k)              (inside the recurrence kernel)
//! out    = recurrent_delta_net(q, k, v, g, beta, state)
//! o_gate = g_b(g_a(x))
//! out    = rms_norm(out, ssm_norm) * sigmoid(o_gate)      (SIGMOID, not SiLU)
//! cur    = W_o out
//! ```
//!
//! # Staging and persistent updates
//!
//! By default this runs the **staging** half of a KDA layer: `state.prime`
//! copies persistent recurrent state into [`Glm53KdaScratchState`], the
//! recurrence mutates scratch in place, and persistent state advances only on
//! commit. Two explicit EXL3 paths bypass priming:
//!
//! * `ATLAS_GLM53_KDA_OOP=1`: for `rows == 1` (committed decode walk),
//!   `launch_oop` reads and mutates `state.persistent()` in place (the caller
//!   skips the recurrent commit copy); for `2..=8` rows, `launch_oop` reads
//!   `state.persistent()` and writes staged scratch.
//! * `ATLAS_GLM53_PREFIX_COMMIT=1`: chains `launch_oop` from
//!   `state.persistent()` into per-row prefix snapshots and staged scratch.
//!
//! Similarly, the short convolution normally stages its carry, except under
//! `exact_wide` prefill where `stage_exl3_rows` copies conv state directly
//! into `conv.persistent_state_f32`.
//!
//! # Cost
//!
//! Nine matmuls (each a quantize plus a matmul), the two-kernel conv stage, and
//! four elementwise ops. The 4 MiB prime copy per layer dominates: 136 MiB of
//! device-to-device traffic per token across all 34 layers. That is the price of
//! never letting a rejected step touch persistent state; see
//! [`Glm53KdaScratchState::prime`].

use crate::model::glm53::oracle_dump::t;

/// `ATLAS_GLM53_KDA_CONV_FUSED`:
/// - `Some(true)` (`"1"`): force fused conv on both small-M (`<= 8`) and layer-major prefill.
/// - `Some(false)` (`"0"`): explicitly disable fused conv and use the legacy split + D2D path.
/// - `None` (unset): enable fused conv+save on small-M (`1..=8`) EXL3 verify/decode,
///   preserving legacy prefill gating for `rows > 8`.
fn glm53_kda_conv_fused_opt() -> anyhow::Result<Option<bool>> {
    use std::sync::OnceLock;
    static ON: OnceLock<std::result::Result<Option<bool>, String>> = OnceLock::new();
    ON.get_or_init(|| match std::env::var("ATLAS_GLM53_KDA_CONV_FUSED") {
        Ok(v) if v == "1" => Ok(Some(true)),
        Ok(v) if v == "0" => Ok(Some(false)),
        Ok(other) => Err(format!(
            "ATLAS_GLM53_KDA_CONV_FUSED must be 0 or 1, got {other:?}"
        )),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(format!("ATLAS_GLM53_KDA_CONV_FUSED: {e}")),
    })
    .clone()
    .map_err(anyhow::Error::msg)
}
use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::gguf::GgmlType;

use crate::layers::ops::{
    GLM53_EXL3_MAX_WIDE_ROWS, GgmlIqBuffer, GgmlIqMmqKernels, Glm53Exl3Buffer, Glm53Exl3Projection,
    Glm53Exl3ProjectionBuffers, Glm53Exl3ProjectionScratch, Glm53KdaBetaBuffers, Glm53KdaBetaPlan,
    Glm53KdaConvBuffers, Glm53KdaConvFusedSaveBuffers, Glm53KdaConvKernel, Glm53KdaConvPlan,
    Glm53KdaDecodeBuffers, Glm53KdaDecodeKernel, Glm53KdaDecodePlan, Glm53KdaFagabetaBuffers,
    Glm53KdaFbForgetBuffers, Glm53KdaForgetBuffers, Glm53KdaForgetPlan, Glm53KdaGbGatedNormBuffers,
    Glm53KdaKernels, Glm53KdaNormBuffers, Glm53KdaNormPlan, Glm53KdaPrefillBuffers,
    Glm53KdaPrefillKernel, Glm53KdaPrefillPlan, Glm53KdaQkvBuffers, glm53_exact_verify_active,
    glm53_exact_wide_prefill_active, glm53_layer_major_prefill_active,
};
use crate::weight_loader::{
    Glm53Exl3KdaWeights, Glm53Exl3NativeDtype, Glm53GgufMatrix, Glm53KdaWeights,
};

use super::kda_state_binding::Glm53KdaScratchState;
use super::walk_scratch::Glm53KdaScratchBuffers;

const HEADS: u32 = 64;
const HEAD_DIM: u32 = 128;
const QKV_DIM: u32 = HEADS * HEAD_DIM;
const HIDDEN: u32 = 4_096;
const LOW_RANK: u32 = 128;
const CONV_KERNEL: u32 = 4;

/// Nine matmuls at two kernels each, the two-kernel conv stage, and the forget
/// gate, beta, recurrence and gated norm.
pub const GLM53_KDA_KERNEL_LAUNCHES: u32 = 9 * 2 + 2 + 4;

/// Combined EXL3 QKV and output each use three launches, the five native BF16
/// projections use cuBLASLt once each, followed by conv and four elementwise
/// stages.
pub const GLM53_EXL3_KDA_KERNEL_LAUNCHES: u32 = 2 * 3 + 5 + 2 + 4;

/// `ATLAS_GLM53_KDA_OOP=1` (default off, read once): run the KDA recurrence
/// out of place from persistent state instead of priming a scratch copy per
/// layer. Strictly `1` enables it; anything else is off.
pub(crate) fn kda_oop_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| kda_oop_from(std::env::var("ATLAS_GLM53_KDA_OOP").ok().as_deref()))
}

pub(crate) fn kda_oop_from(value: Option<&str>) -> bool {
    value == Some("1")
}

/// The transactional convolution state for one layer.
///
/// Both halves are supplied: the op reads persistent, writes staged, and
/// publishes a receipt. Unlike the recurrence, the conv kernel never mutates
/// persistent state, so there is no in-place hazard to guard against here.
#[derive(Debug, Clone, Copy)]
pub struct Glm53KdaConvSlots {
    pub persistent_state_f32: GgmlIqBuffer,
    pub staged_state_f32: GgmlIqBuffer,
    pub published_ends_u32: GgmlIqBuffer,
    pub published_nonces_u64: GgmlIqBuffer,
    pub logical_lengths_u32: GgmlIqBuffer,
}

/// Typed handles for one KDA layer.
pub struct Glm53KdaAttentionKernels {
    q2_k: GgmlIqMmqKernels,
    q3_k: GgmlIqMmqKernels,
    q4_k: GgmlIqMmqKernels,
    q5_k: GgmlIqMmqKernels,
    q6_k: GgmlIqMmqKernels,
    q8_0: GgmlIqMmqKernels,
    iq2_xxs: GgmlIqMmqKernels,
    iq2_xs: GgmlIqMmqKernels,
    iq2_s: GgmlIqMmqKernels,
    iq3_xxs: GgmlIqMmqKernels,
    iq3_s: GgmlIqMmqKernels,
    iq4_xs: GgmlIqMmqKernels,
    kda: Glm53KdaKernels,
    conv: Glm53KdaConvKernel,
    decode: Glm53KdaDecodeKernel,
    prefill: Glm53KdaPrefillKernel,
}

impl Glm53KdaAttentionKernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        Ok(Self {
            q2_k: GgmlIqMmqKernels::load(gpu, GgmlType::Q2_K)?,
            q3_k: GgmlIqMmqKernels::load(gpu, GgmlType::Q3_K)?,
            q4_k: GgmlIqMmqKernels::load(gpu, GgmlType::Q4_K)?,
            q5_k: GgmlIqMmqKernels::load(gpu, GgmlType::Q5_K)?,
            q6_k: GgmlIqMmqKernels::load(gpu, GgmlType::Q6_K)?,
            q8_0: GgmlIqMmqKernels::load(gpu, GgmlType::Q8_0)?,
            iq2_xxs: GgmlIqMmqKernels::load(gpu, GgmlType::IQ2_XXS)?,
            iq2_xs: GgmlIqMmqKernels::load(gpu, GgmlType::IQ2_XS)?,
            iq2_s: GgmlIqMmqKernels::load(gpu, GgmlType::IQ2_S)?,
            iq3_xxs: GgmlIqMmqKernels::load(gpu, GgmlType::IQ3_XXS)?,
            iq3_s: GgmlIqMmqKernels::load(gpu, GgmlType::IQ3_S)?,
            iq4_xs: GgmlIqMmqKernels::load(gpu, GgmlType::IQ4_XS)?,
            kda: Glm53KdaKernels::load(gpu)?,
            conv: Glm53KdaConvKernel::load(gpu)?,
            decode: Glm53KdaDecodeKernel::load(gpu)?,
            prefill: Glm53KdaPrefillKernel::load(gpu)?,
        })
    }

    fn mmq(&self, kind: GgmlType) -> Result<&GgmlIqMmqKernels> {
        Ok(match kind {
            GgmlType::Q2_K => &self.q2_k,
            GgmlType::Q3_K => &self.q3_k,
            GgmlType::Q4_K => &self.q4_k,
            GgmlType::Q5_K => &self.q5_k,
            GgmlType::Q6_K => &self.q6_k,
            GgmlType::Q8_0 => &self.q8_0,
            GgmlType::IQ2_XXS => &self.iq2_xxs,
            GgmlType::IQ2_XS => &self.iq2_xs,
            GgmlType::IQ2_S => &self.iq2_s,
            GgmlType::IQ3_XXS => &self.iq3_xxs,
            GgmlType::IQ3_S => &self.iq3_s,
            GgmlType::IQ4_XS => &self.iq4_xs,
            _ => bail!("GLM KDA matrix has no typed IQ-MMQ kernel"),
        })
    }

    fn linear(
        &self,
        gpu: &dyn GpuBackend,
        matrix: &Glm53GgufMatrix,
        input: GgmlIqBuffer,
        q8: GgmlIqBuffer,
        output: GgmlIqBuffer,
        stream: u64,
    ) -> Result<()> {
        let plan = matrix.plan(1)?;
        ensure!(
            q8.bytes >= plan.activation_bytes,
            "GLM KDA Q8 scratch is {} bytes, needs {}",
            q8.bytes,
            plan.activation_bytes
        );
        self.mmq(matrix.kind())?.launch(
            gpu,
            plan,
            input.ptr,
            matrix.buffer(),
            GgmlIqBuffer {
                ptr: q8.ptr,
                bytes: plan.activation_bytes,
            },
            output,
            stream,
        )
    }

    fn f32_buffer(ptr: DevicePtr, bytes: usize) -> GgmlIqBuffer {
        GgmlIqBuffer { ptr, bytes }
    }

    fn linear_exl3(
        &self,
        gpu: &dyn GpuBackend,
        projection: Glm53Exl3Projection<'_>,
        input: GgmlIqBuffer,
        output: GgmlIqBuffer,
        scratch: Glm53Exl3ProjectionScratch,
        stream: u64,
    ) -> Result<()> {
        self.linear_exl3_rows(gpu, 1, projection, input, output, scratch, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_exl3_rows(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        projection: Glm53Exl3Projection<'_>,
        input: GgmlIqBuffer,
        output: GgmlIqBuffer,
        scratch: Glm53Exl3ProjectionScratch,
        stream: u64,
    ) -> Result<()> {
        let plan = projection.plan(rows)?;
        projection.launch(
            gpu,
            plan,
            Glm53Exl3ProjectionBuffers {
                input_bf16: exl3_buffer(input),
                output_bf16: exl3_buffer(output),
                scratch,
            },
            stream,
        )
    }

    /// Stage one KDA layer.
    ///
    /// `position` is the token's absolute position and `capacity` the sequence
    /// capacity; together they define the convolution's transactional extent.
    /// `nonce` must be the walk's transaction nonce and non-zero.
    #[allow(clippy::too_many_arguments)]
    pub fn stage(
        &self,
        gpu: &dyn GpuBackend,
        weights: &Glm53KdaWeights,
        input: GgmlIqBuffer,
        buffers: Glm53KdaScratchBuffers,
        state: &Glm53KdaScratchState,
        conv: Glm53KdaConvSlots,
        position: u32,
        capacity: u32,
        nonce: u64,
        output: GgmlIqBuffer,
        stream: u64,
    ) -> Result<u32> {
        self.validate_shapes(weights)?;

        // The recurrence mutates its state in place, so scratch must start as a
        // copy of the last committed state.
        state.prime(gpu, stream)?;

        // q, k, v projections, then the transactional short convolution.
        for (matrix, destination) in [
            (&weights.q, buffers.q_proj_bf16),
            (&weights.k, buffers.k_proj_bf16),
            (&weights.v, buffers.v_proj_bf16),
        ] {
            self.linear(
                gpu,
                matrix,
                input,
                buffers.q8_activation,
                destination,
                stream,
            )?;
        }

        let conv_plan = Glm53KdaConvPlan::new(
            1,
            1,
            capacity,
            position,
            position
                .checked_add(1)
                .context("GLM KDA conv position overflow")?,
            HEADS,
            HEAD_DIM,
            CONV_KERNEL,
            nonce,
        )?;
        self.conv.launch_stage(
            gpu,
            conv_plan,
            Glm53KdaConvBuffers {
                q_input_bf16: buffers.q_proj_bf16,
                k_input_bf16: buffers.k_proj_bf16,
                v_input_bf16: buffers.v_proj_bf16,
                q_weight_f32: Self::f32_buffer(weights.conv_q.ptr(), weights.conv_q.bytes()),
                k_weight_f32: Self::f32_buffer(weights.conv_k.ptr(), weights.conv_k.bytes()),
                v_weight_f32: Self::f32_buffer(weights.conv_v.ptr(), weights.conv_v.bytes()),
                persistent_state_f32: conv.persistent_state_f32,
                staged_state_f32: conv.staged_state_f32,
                q_output_bf16: buffers.q_conv_bf16,
                k_output_bf16: buffers.k_conv_bf16,
                v_output_bf16: buffers.v_conv_bf16,
                published_ends_u32: conv.published_ends_u32,
                published_nonces_u64: conv.published_nonces_u64,
                logical_lengths_u32: conv.logical_lengths_u32,
            },
            stream,
        )?;

        // Forget gate: the low-rank f_a/f_b stack, then the fused decay.
        self.linear(
            gpu,
            &weights.f_a,
            input,
            buffers.q8_activation,
            buffers.f_a_bf16,
            stream,
        )?;
        self.linear(
            gpu,
            &weights.f_b,
            buffers.f_a_bf16,
            buffers.q8_activation,
            buffers.f_b_bf16,
            stream,
        )?;
        self.kda.forget_gate(
            gpu,
            Glm53KdaForgetPlan::new(1, HEADS, HEAD_DIM)?,
            Glm53KdaForgetBuffers {
                projected_bf16: buffers.f_b_bf16,
                dt_bias_f32: Self::f32_buffer(weights.dt_bias.ptr(), weights.dt_bias.bytes()),
                a_log_f32: Self::f32_buffer(weights.a.ptr(), weights.a.bytes()),
                output_f32: buffers.log_decay_f32,
            },
            stream,
        )?;

        // Beta: one projection, then a per-head sigmoid.
        self.linear(
            gpu,
            &weights.beta,
            input,
            buffers.q8_activation,
            buffers.beta_proj_bf16,
            stream,
        )?;
        self.kda.beta(
            gpu,
            Glm53KdaBetaPlan::new(1, HEADS)?,
            Glm53KdaBetaBuffers {
                projected_bf16: buffers.beta_proj_bf16,
                output_bf16: buffers.beta_bf16,
            },
            stream,
        )?;

        // The recurrence. `state.buffer()` is the only buffer this may mutate.
        self.decode.launch(
            gpu,
            Glm53KdaDecodePlan::new(1, HEADS, HEAD_DIM, HEAD_DIM)?,
            Glm53KdaDecodeBuffers {
                state_f32: state.buffer(),
                query_bf16: buffers.q_conv_bf16,
                key_bf16: buffers.k_conv_bf16,
                value_bf16: buffers.v_conv_bf16,
                log_decay_f32: buffers.log_decay_f32,
                beta_bf16: buffers.beta_bf16,
                output_bf16: buffers.recurrent_out_bf16,
            },
            stream,
        )?;
        {
            // Bring-up diagnostic (ATLAS_GLM53_DUMP_DIR): KDA intermediates, so a
            // wrong attention output can be attributed to conv, gate, beta or the
            // recurrence itself rather than guessed. Mirrors the DSA dump.
            // Compare against a llama-eval-callback trace: kda_{q,k,v}_conv-N,
            // kda_gate-N (log_decay), kda_beta-N, new_state-N, attn_output-N.
            use std::sync::atomic::{AtomicU32, Ordering};
            static KDA_CALLS: AtomicU32 = AtomicU32::new(0);
            let call = KDA_CALLS.fetch_add(1, Ordering::Relaxed);
            // 34 KDA layers per token; DSA sits at every layer%4==3, so the
            // i-th KDA layer is i + i/3.
            let i = call % 34;
            let layer = i + i / 3;
            super::walk_dump::Glm53WalkDump::from_env().write(
                gpu,
                stream,
                position,
                &format!("kda-layer{layer}"),
                &[
                    (
                        "q_conv",
                        buffers.q_conv_bf16,
                        super::walk_dump::Glm53DumpDtype::Bf16,
                    ),
                    (
                        "k_conv",
                        buffers.k_conv_bf16,
                        super::walk_dump::Glm53DumpDtype::Bf16,
                    ),
                    (
                        "v_conv",
                        buffers.v_conv_bf16,
                        super::walk_dump::Glm53DumpDtype::Bf16,
                    ),
                    (
                        "log_decay_f32",
                        buffers.log_decay_f32,
                        super::walk_dump::Glm53DumpDtype::F32,
                    ),
                    (
                        "beta",
                        buffers.beta_bf16,
                        super::walk_dump::Glm53DumpDtype::Bf16,
                    ),
                    (
                        "state_f32",
                        state.buffer(),
                        super::walk_dump::Glm53DumpDtype::F32,
                    ),
                    (
                        "recurrent_out",
                        buffers.recurrent_out_bf16,
                        super::walk_dump::Glm53DumpDtype::Bf16,
                    ),
                ],
            )?;
        }

        // Output gate, gated RMS norm, output projection.
        self.linear(
            gpu,
            &weights.g_a,
            input,
            buffers.q8_activation,
            buffers.g_a_bf16,
            stream,
        )?;
        self.linear(
            gpu,
            &weights.g_b,
            buffers.g_a_bf16,
            buffers.q8_activation,
            buffers.g_b_bf16,
            stream,
        )?;
        self.kda.gated_norm(
            gpu,
            Glm53KdaNormPlan::new(1, HEADS, HEAD_DIM)?,
            Glm53KdaNormBuffers {
                input_bf16: buffers.recurrent_out_bf16,
                weight_f32: Self::f32_buffer(weights.norm.ptr(), weights.norm.bytes()),
                gate_bf16: buffers.g_b_bf16,
                output_bf16: buffers.gated_bf16,
            },
            stream,
        )?;
        // W_o writes the layer's block output, which is the walk's `hidden_a`
        // (not `hidden_b` -- that is the FFN site's). The mHC fold owns it.
        self.linear(
            gpu,
            &weights.output,
            buffers.gated_bf16,
            buffers.q8_activation,
            output,
            stream,
        )?;
        {
            // Bring-up diagnostic: post-recurrence chain. The recurrence itself
            // matches llama.cpp exactly (all 7 intermediates within 1%), so a
            // wrong block output has to come from the output gate, the gated
            // RMS norm, or W_o. Compare: norm-0, kda_normed_gated-0, kda_out-0.
            use std::sync::atomic::{AtomicU32, Ordering};
            static KDA_OUT_CALLS: AtomicU32 = AtomicU32::new(0);
            let call = KDA_OUT_CALLS.fetch_add(1, Ordering::Relaxed);
            let i = call % 34;
            let layer = i + i / 3;
            super::walk_dump::Glm53WalkDump::from_env().write(
                gpu,
                stream,
                position,
                &format!("kdaout-layer{layer}"),
                &[
                    (
                        "g_a",
                        buffers.g_a_bf16,
                        super::walk_dump::Glm53DumpDtype::Bf16,
                    ),
                    (
                        "g_b",
                        buffers.g_b_bf16,
                        super::walk_dump::Glm53DumpDtype::Bf16,
                    ),
                    (
                        "gated",
                        buffers.gated_bf16,
                        super::walk_dump::Glm53DumpDtype::Bf16,
                    ),
                    ("out", output, super::walk_dump::Glm53DumpDtype::Bf16),
                ],
            )?;
        }

        Ok(GLM53_KDA_KERNEL_LAUNCHES)
    }

    /// Stage one KDA layer from the pinned EXL3 target checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_exl3(
        &self,
        gpu: &dyn GpuBackend,
        weights: &Glm53Exl3KdaWeights,
        input: GgmlIqBuffer,
        buffers: Glm53KdaScratchBuffers,
        projection_scratch: Glm53Exl3ProjectionScratch,
        state: &Glm53KdaScratchState,
        conv: Glm53KdaConvSlots,
        position: u32,
        capacity: u32,
        nonce: u64,
        output: GgmlIqBuffer,
        stream: u64,
    ) -> Result<u32> {
        self.stage_exl3_rows(
            gpu,
            1,
            weights,
            input,
            buffers,
            projection_scratch,
            state,
            conv,
            position,
            capacity,
            nonce,
            output,
            None,
            stream,
        )
    }

    /// Stage or execute an EXL3 KDA chunk in one layer-major pass.
    ///
    /// By default the recurrence mutates staged scratch (`state.buffer()`),
    /// leaving persistent state for the caller's commit step. Under
    /// `ATLAS_GLM53_KDA_OOP=1`, a 1-row walk mutates `state.persistent()` in
    /// place via `launch_oop` while 2..=8 rows read `state.persistent()` into
    /// staged scratch; under `exact_wide` prefill, conv carry is copied
    /// directly into `conv.persistent_state_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_exl3_rows(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        weights: &Glm53Exl3KdaWeights,
        input: GgmlIqBuffer,
        buffers: Glm53KdaScratchBuffers,
        projection_scratch: Glm53Exl3ProjectionScratch,
        state: &Glm53KdaScratchState,
        conv: Glm53KdaConvSlots,
        position: u32,
        capacity: u32,
        nonce: u64,
        output: GgmlIqBuffer,
        prefix: Option<super::prefix_commit::PrefixCommitBuffers>,
        stream: u64,
    ) -> Result<u32> {
        let max_rows = if glm53_layer_major_prefill_active() {
            u32::try_from(GLM53_EXL3_MAX_WIDE_ROWS)?
        } else {
            8
        };
        ensure!(
            (1..=max_rows).contains(&rows),
            "GLM EXL3 KDA rows must be 1..={max_rows}"
        );
        self.validate_exl3_shapes(weights)?;
        // ATLAS_GLM53_PREFIX_COMMIT=1 inside an exact verify: chain the one-row
        // recurrence over the rows, keeping the state after each row in its
        // snapshot (the last row keeps writing staged). Reads persistent
        // directly, so no prime copy either.
        let prefix_rows = prefix.filter(|_| (2..=8).contains(&rows) && glm53_exact_verify_active());
        // ATLAS_GLM53_KDA_OOP=1: the recurrence reads persistent state directly
        // instead of priming a scratch copy first. rows == 1 is the committed
        // one-row walk and advances persistent state in place (its caller
        // skips the recurrent commit copy); rows 2..=8 write the staged scratch
        // from persistent, keeping the speculative stage/commit protocol.
        let oop = kda_oop_enabled() && rows <= 8;
        Self::prime_exl3_state_if_needed(gpu, oop, prefix_rows.is_some(), state, stream)?;

        let qkv = buffers.combined_qkv_bf16;
        self.linear_exl3_rows(
            gpu,
            rows,
            Glm53Exl3Projection::Compressed(&weights.qkv),
            input,
            qkv,
            projection_scratch,
            stream,
        )?;
        let conv_fused_opt = glm53_kda_conv_fused_opt()?;
        let exact_wide = rows > 1 && glm53_exact_wide_prefill_active();
        let batch_exact_carry = exact_wide
            && std::env::var("ATLAS_GLM53_EXACT_WIDE_KDA_BATCH_COPY").as_deref() == Ok("1");
        let small_m_fused_conv = rows <= 8 && !exact_wide && conv_fused_opt != Some(false);
        if small_m_fused_conv {
            // Preserve the exact transactional plan validation before launching.
            Glm53KdaConvPlan::new(
                1,
                rows,
                capacity,
                position,
                position
                    .checked_add(rows)
                    .context("GLM KDA conv position overflow")?,
                HEADS,
                HEAD_DIM,
                CONV_KERNEL,
                nonce,
            )?;
            let saved_inputs = match prefix_rows {
                Some(prefix) => Some([
                    prefix.conv_input(state.ordinal(), 0, rows as usize)?,
                    prefix.conv_input(state.ordinal(), 1, rows as usize)?,
                    prefix.conv_input(state.ordinal(), 2, rows as usize)?,
                ]),
                None => None,
            };
            self.decode.launch_conv_fused_save(
                gpu,
                rows,
                Glm53KdaConvFusedSaveBuffers {
                    combined_qkv_bf16: qkv,
                    conv_weight_f32: native_buffer(&weights.conv),
                    persistent_state_f32: conv.persistent_state_f32,
                    staged_state_f32: conv.staged_state_f32,
                    q_output_bf16: buffers.q_conv_bf16,
                    k_output_bf16: buffers.k_conv_bf16,
                    v_output_bf16: buffers.v_conv_bf16,
                    saved_inputs,
                },
                stream,
            )?;
        } else {
            let conv_fused =
                rows > 1 && conv_fused_opt == Some(true) && glm53_layer_major_prefill_active();
            if rows > 1 && !conv_fused {
                self.kda.split_qkv(
                    gpu,
                    rows,
                    Glm53KdaQkvBuffers {
                        combined_bf16: qkv,
                        query_bf16: buffers.q_proj_bf16,
                        key_bf16: buffers.k_proj_bf16,
                        value_bf16: buffers.v_proj_bf16,
                    },
                    stream,
                )?;
            }

            if let Some(prefix) = prefix_rows {
                // Keep this layer's conv inputs: the verify scratch is shared by
                // every KDA layer, and a prefix commit re-stages the conv shift
                // register from them.
                for (plane, source) in [
                    buffers.q_proj_bf16,
                    buffers.k_proj_bf16,
                    buffers.v_proj_bf16,
                ]
                .into_iter()
                .enumerate()
                {
                    let saved = prefix.conv_input(state.ordinal(), plane, rows as usize)?;
                    ensure!(
                        source.bytes == saved.bytes,
                        "GLM prefix-commit conv input extent drift"
                    );
                    gpu.copy_d2d_async(source.ptr, saved.ptr, saved.bytes, stream)?;
                }
            }
            let conv_weights = split_conv(&weights.conv)?;
            if exact_wide && !batch_exact_carry {
                let slice = |buffer: GgmlIqBuffer, row: usize| -> Result<GgmlIqBuffer> {
                    ensure!(
                        buffer.bytes == rows as usize * 16_384,
                        "GLM exact-wide-prefill KDA conv buffer extent drift"
                    );
                    Ok(GgmlIqBuffer {
                        ptr: buffer.ptr.offset(row * 16_384),
                        bytes: 16_384,
                    })
                };
                for row in 0..rows as usize {
                    let row_position = position
                        .checked_add(u32::try_from(row)?)
                        .context("GLM exact-wide-prefill KDA conv position overflow")?;
                    self.conv.launch_stage(
                        gpu,
                        Glm53KdaConvPlan::new(
                            1,
                            1,
                            capacity,
                            row_position,
                            row_position + 1,
                            HEADS,
                            HEAD_DIM,
                            CONV_KERNEL,
                            nonce,
                        )?,
                        Glm53KdaConvBuffers {
                            q_input_bf16: slice(buffers.q_proj_bf16, row)?,
                            k_input_bf16: slice(buffers.k_proj_bf16, row)?,
                            v_input_bf16: slice(buffers.v_proj_bf16, row)?,
                            q_weight_f32: conv_weights[0],
                            k_weight_f32: conv_weights[1],
                            v_weight_f32: conv_weights[2],
                            persistent_state_f32: conv.persistent_state_f32,
                            staged_state_f32: conv.staged_state_f32,
                            q_output_bf16: slice(buffers.q_conv_bf16, row)?,
                            k_output_bf16: slice(buffers.k_conv_bf16, row)?,
                            v_output_bf16: slice(buffers.v_conv_bf16, row)?,
                            published_ends_u32: conv.published_ends_u32,
                            published_nonces_u64: conv.published_nonces_u64,
                            logical_lengths_u32: conv.logical_lengths_u32,
                        },
                        stream,
                    )?;
                    gpu.copy_d2d_async(
                        conv.staged_state_f32.ptr,
                        conv.persistent_state_f32.ptr,
                        conv.staged_state_f32.bytes,
                        stream,
                    )?;
                }
            } else if conv_fused {
                self.conv.launch_stage_combined(
                    gpu,
                    Glm53KdaConvPlan::new(
                        1,
                        rows,
                        capacity,
                        position,
                        position
                            .checked_add(rows)
                            .context("GLM KDA conv position overflow")?,
                        HEADS,
                        HEAD_DIM,
                        CONV_KERNEL,
                        nonce,
                    )?,
                    qkv,
                    Glm53KdaConvBuffers {
                        q_input_bf16: buffers.q_proj_bf16,
                        k_input_bf16: buffers.k_proj_bf16,
                        v_input_bf16: buffers.v_proj_bf16,
                        q_weight_f32: conv_weights[0],
                        k_weight_f32: conv_weights[1],
                        v_weight_f32: conv_weights[2],
                        persistent_state_f32: conv.persistent_state_f32,
                        staged_state_f32: conv.staged_state_f32,
                        q_output_bf16: buffers.q_conv_bf16,
                        k_output_bf16: buffers.k_conv_bf16,
                        v_output_bf16: buffers.v_conv_bf16,
                        published_ends_u32: conv.published_ends_u32,
                        published_nonces_u64: conv.published_nonces_u64,
                        logical_lengths_u32: conv.logical_lengths_u32,
                    },
                    stream,
                )?;
                if batch_exact_carry {
                    gpu.copy_d2d_async(
                        conv.staged_state_f32.ptr,
                        conv.persistent_state_f32.ptr,
                        conv.staged_state_f32.bytes,
                        stream,
                    )?;
                }
            } else {
                self.conv.launch_stage(
                    gpu,
                    Glm53KdaConvPlan::new(
                        1,
                        rows,
                        capacity,
                        position,
                        position
                            .checked_add(rows)
                            .context("GLM KDA conv position overflow")?,
                        HEADS,
                        HEAD_DIM,
                        CONV_KERNEL,
                        nonce,
                    )?,
                    Glm53KdaConvBuffers {
                        q_input_bf16: buffers.q_proj_bf16,
                        k_input_bf16: buffers.k_proj_bf16,
                        v_input_bf16: buffers.v_proj_bf16,
                        q_weight_f32: conv_weights[0],
                        k_weight_f32: conv_weights[1],
                        v_weight_f32: conv_weights[2],
                        persistent_state_f32: conv.persistent_state_f32,
                        staged_state_f32: conv.staged_state_f32,
                        q_output_bf16: buffers.q_conv_bf16,
                        k_output_bf16: buffers.k_conv_bf16,
                        v_output_bf16: buffers.v_conv_bf16,
                        published_ends_u32: conv.published_ends_u32,
                        published_nonces_u64: conv.published_nonces_u64,
                        logical_lengths_u32: conv.logical_lengths_u32,
                    },
                    stream,
                )?;
                if batch_exact_carry {
                    gpu.copy_d2d_async(
                        conv.staged_state_f32.ptr,
                        conv.persistent_state_f32.ptr,
                        conv.staged_state_f32.bytes,
                        stream,
                    )?;
                }
            }
        }

        let fused_small_m_bf16 = can_fuse_small_m_bf16(rows, input, weights);
        if fused_small_m_bf16 {
            self.decode.launch_bf16_fagabeta(
                gpu,
                rows,
                Glm53KdaFagabetaBuffers {
                    input_bf16: input,
                    w_fa_bf16: native_buffer(&weights.f_a),
                    w_ga_bf16: native_buffer(&weights.g_a),
                    w_beta_bf16: native_buffer(&weights.beta),
                    out_fa_bf16: buffers.f_a_bf16,
                    out_ga_bf16: buffers.g_a_bf16,
                    out_beta_bf16: buffers.beta_bf16,
                },
                stream,
            )?;
            self.decode.launch_bf16_fb_forget(
                gpu,
                rows,
                Glm53KdaFbForgetBuffers {
                    fa_bf16: buffers.f_a_bf16,
                    w_fb_bf16: native_buffer(&weights.f_b),
                    dt_bias_f32: native_buffer(&weights.dt_bias),
                    a_log_f32: native_buffer(&weights.a_log),
                    log_decay_f32: buffers.log_decay_f32,
                },
                stream,
            )?;
        } else {
            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.f_a),
                input,
                buffers.f_a_bf16,
                projection_scratch,
                stream,
            )?;
            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.f_b),
                buffers.f_a_bf16,
                buffers.f_b_bf16,
                projection_scratch,
                stream,
            )?;
            self.kda.forget_gate(
                gpu,
                Glm53KdaForgetPlan::new(rows, HEADS, HEAD_DIM)?,
                Glm53KdaForgetBuffers {
                    projected_bf16: buffers.f_b_bf16,
                    dt_bias_f32: native_buffer(&weights.dt_bias),
                    a_log_f32: native_buffer(&weights.a_log),
                    output_f32: buffers.log_decay_f32,
                },
                stream,
            )?;

            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.beta),
                input,
                buffers.beta_proj_bf16,
                projection_scratch,
                stream,
            )?;
            self.kda.beta(
                gpu,
                Glm53KdaBetaPlan::new(rows, HEADS)?,
                Glm53KdaBetaBuffers {
                    projected_bf16: buffers.beta_proj_bf16,
                    output_bf16: buffers.beta_bf16,
                },
                stream,
            )?;
        }

        if rows == 1 {
            self.launch_exl3_decode_recurrence(gpu, oop, state, buffers, stream)?;
        } else {
            let prefill_plan = Glm53KdaPrefillPlan::new(1, rows, HEADS, HEAD_DIM, HEAD_DIM)?;
            let prefill_buffers = Glm53KdaPrefillBuffers {
                state_f32: state.buffer(),
                query_bf16: buffers.q_conv_bf16,
                key_bf16: buffers.k_conv_bf16,
                value_bf16: buffers.v_conv_bf16,
                log_decay_f32: buffers.log_decay_f32,
                beta_bf16: buffers.beta_bf16,
                output_bf16: buffers.recurrent_out_bf16,
            };
            let state_pre_ptr = if oop || prefix_rows.is_some() {
                state.persistent().ptr
            } else {
                prefill_buffers.state_f32.ptr
            };
            // Kernel oracle: the recurrence overwrites `state_f32` in place, so
            // the pre-state must be captured BEFORE the launch and the
            // post-state after it.
            crate::model::glm53::oracle_dump::dump_site(
                gpu,
                stream,
                "kda_recurrence_in",
                &[
                    t(
                        "state_pre",
                        state_pre_ptr,
                        prefill_plan.state_bytes,
                        "f32",
                        &[64, 128, 128],
                    ),
                    t(
                        "query",
                        prefill_buffers.query_bf16.ptr,
                        prefill_plan.vector_bytes,
                        "bf16",
                        &[rows as usize, 64, 128],
                    ),
                    t(
                        "key",
                        prefill_buffers.key_bf16.ptr,
                        prefill_plan.vector_bytes,
                        "bf16",
                        &[rows as usize, 64, 128],
                    ),
                    t(
                        "value",
                        prefill_buffers.value_bf16.ptr,
                        prefill_plan.vector_bytes,
                        "bf16",
                        &[rows as usize, 64, 128],
                    ),
                    t(
                        "log_decay",
                        prefill_buffers.log_decay_f32.ptr,
                        prefill_plan.decay_bytes,
                        "f32",
                        &[rows as usize, 64, 128],
                    ),
                    t(
                        "beta",
                        prefill_buffers.beta_bf16.ptr,
                        prefill_plan.beta_bytes,
                        "bf16",
                        &[rows as usize, 64],
                    ),
                ],
                &[
                    ("batch", "1".into()),
                    ("tokens", rows.to_string()),
                    ("heads", "64".into()),
                    ("key_dim", "128".into()),
                    ("value_dim", "128".into()),
                    ("l2_epsilon", "1.0e-6".into()),
                ],
            )?;
            if let Some(prefix) = prefix_rows {
                let snapshots = prefix.kda_rows_contiguous(state.ordinal(), rows as usize - 1)?;
                self.decode.launch_prefix_commit_bf16(
                    gpu,
                    rows,
                    state.persistent(),
                    state.buffer(),
                    snapshots,
                    buffers.q_conv_bf16,
                    buffers.k_conv_bf16,
                    buffers.v_conv_bf16,
                    buffers.log_decay_f32,
                    buffers.beta_bf16,
                    buffers.recurrent_out_bf16,
                    stream,
                )?;
            } else if oop {
                self.prefill.launch_oop(
                    gpu,
                    prefill_plan,
                    state.persistent(),
                    prefill_buffers,
                    stream,
                )?;
            } else if rows > 8 && glm53_layer_major_prefill_active() {
                self.prefill.launch_register_resident(
                    gpu,
                    prefill_plan,
                    prefill_buffers,
                    stream,
                )?;
            } else {
                self.prefill
                    .launch(gpu, prefill_plan, prefill_buffers, stream)?;
            }
            crate::model::glm53::oracle_dump::dump_site(
                gpu,
                stream,
                "kda_recurrence_out",
                &[
                    t(
                        "output",
                        prefill_buffers.output_bf16.ptr,
                        prefill_plan.vector_bytes,
                        "bf16",
                        &[rows as usize, 64, 128],
                    ),
                    t(
                        "state_post",
                        prefill_buffers.state_f32.ptr,
                        prefill_plan.state_bytes,
                        "f32",
                        &[64, 128, 128],
                    ),
                ],
                &[("tokens", rows.to_string())],
            )?;
        }

        if fused_small_m_bf16 {
            self.decode.launch_bf16_gb_gated_norm(
                gpu,
                rows,
                Glm53KdaGbGatedNormBuffers {
                    ga_bf16: buffers.g_a_bf16,
                    w_gb_bf16: native_buffer(&weights.g_b),
                    recurrent_out_bf16: buffers.recurrent_out_bf16,
                    norm_weight_f32: native_buffer(&weights.norm),
                    gated_bf16: buffers.gated_bf16,
                },
                stream,
            )?;
        } else {
            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.g_a),
                input,
                buffers.g_a_bf16,
                projection_scratch,
                stream,
            )?;
            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.g_b),
                buffers.g_a_bf16,
                buffers.g_b_bf16,
                projection_scratch,
                stream,
            )?;
            self.kda.gated_norm(
                gpu,
                Glm53KdaNormPlan::new(rows, HEADS, HEAD_DIM)?,
                Glm53KdaNormBuffers {
                    input_bf16: buffers.recurrent_out_bf16,
                    weight_f32: native_buffer(&weights.norm),
                    gate_bf16: buffers.g_b_bf16,
                    output_bf16: buffers.gated_bf16,
                },
                stream,
            )?;
        }
        self.linear_exl3_rows(
            gpu,
            rows,
            Glm53Exl3Projection::Compressed(&weights.output),
            buffers.gated_bf16,
            output,
            projection_scratch,
            stream,
        )?;
        Ok(GLM53_EXL3_KDA_KERNEL_LAUNCHES)
    }

    /// Execute one EXL3/FQ4 KDA layer across `B = 2..=8` independent decode
    /// sequences: stateless projections and elementwise stages run batched at
    /// `M = B`, while each sequence's causal convolution and recurrent state
    /// advance and commit independently on its own slot buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_exl3_batched_decode(
        &self,
        gpu: &dyn GpuBackend,
        weights: &Glm53Exl3KdaWeights,
        input: GgmlIqBuffer,
        buffers: Glm53KdaScratchBuffers,
        projection_scratch: Glm53Exl3ProjectionScratch,
        states: &[Glm53KdaScratchState],
        convs: &[Glm53KdaConvSlots],
        positions: &[u32],
        capacity: u32,
        nonces: &[u64],
        output: GgmlIqBuffer,
        stream: u64,
    ) -> Result<u32> {
        let batch = states.len();
        ensure!(
            (2..=8).contains(&batch)
                && convs.len() == batch
                && positions.len() == batch
                && nonces.len() == batch,
            "GLM EXL3 batched decode KDA expects 2..=8 matched sequence slots"
        );
        let rows = u32::try_from(batch)?;
        self.validate_exl3_shapes(weights)?;

        let qkv = buffers.combined_qkv_bf16;
        self.linear_exl3_rows(
            gpu,
            rows,
            Glm53Exl3Projection::Compressed(&weights.qkv),
            input,
            qkv,
            projection_scratch,
            stream,
        )?;

        let fused_small_m_bf16 = can_fuse_small_m_bf16(rows, input, weights);
        if fused_small_m_bf16 {
            self.decode.launch_bf16_fagabeta(
                gpu,
                rows,
                Glm53KdaFagabetaBuffers {
                    input_bf16: input,
                    w_fa_bf16: native_buffer(&weights.f_a),
                    w_ga_bf16: native_buffer(&weights.g_a),
                    w_beta_bf16: native_buffer(&weights.beta),
                    out_fa_bf16: buffers.f_a_bf16,
                    out_ga_bf16: buffers.g_a_bf16,
                    out_beta_bf16: buffers.beta_bf16,
                },
                stream,
            )?;
            self.decode.launch_bf16_fb_forget(
                gpu,
                rows,
                Glm53KdaFbForgetBuffers {
                    fa_bf16: buffers.f_a_bf16,
                    w_fb_bf16: native_buffer(&weights.f_b),
                    dt_bias_f32: native_buffer(&weights.dt_bias),
                    a_log_f32: native_buffer(&weights.a_log),
                    log_decay_f32: buffers.log_decay_f32,
                },
                stream,
            )?;
        } else {
            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.f_a),
                input,
                buffers.f_a_bf16,
                projection_scratch,
                stream,
            )?;
            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.f_b),
                buffers.f_a_bf16,
                buffers.f_b_bf16,
                projection_scratch,
                stream,
            )?;
            self.kda.forget_gate(
                gpu,
                Glm53KdaForgetPlan::new(rows, HEADS, HEAD_DIM)?,
                Glm53KdaForgetBuffers {
                    projected_bf16: buffers.f_b_bf16,
                    dt_bias_f32: native_buffer(&weights.dt_bias),
                    a_log_f32: native_buffer(&weights.a_log),
                    output_f32: buffers.log_decay_f32,
                },
                stream,
            )?;
            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.beta),
                input,
                buffers.beta_proj_bf16,
                projection_scratch,
                stream,
            )?;
            self.kda.beta(
                gpu,
                Glm53KdaBetaPlan::new(rows, HEADS)?,
                Glm53KdaBetaBuffers {
                    projected_bf16: buffers.beta_proj_bf16,
                    output_bf16: buffers.beta_bf16,
                },
                stream,
            )?;
        }

        let conv_fused_opt = glm53_kda_conv_fused_opt()?;
        let use_fused_conv = conv_fused_opt != Some(false);
        let conv_weights = if use_fused_conv {
            None
        } else {
            self.kda.split_qkv(
                gpu,
                rows,
                Glm53KdaQkvBuffers {
                    combined_bf16: qkv,
                    query_bf16: buffers.q_proj_bf16,
                    key_bf16: buffers.k_proj_bf16,
                    value_bf16: buffers.v_proj_bf16,
                },
                stream,
            )?;
            Some(split_conv(&weights.conv)?)
        };

        let slice = |buffer: GgmlIqBuffer, row: usize, row_bytes: usize| -> Result<GgmlIqBuffer> {
            ensure!(
                buffer.bytes == batch * row_bytes,
                "GLM EXL3 batched decode KDA buffer extent drift"
            );
            Ok(GgmlIqBuffer {
                ptr: buffer.ptr.offset(row * row_bytes),
                bytes: row_bytes,
            })
        };
        let oop = kda_oop_enabled();
        let decode_plan = Glm53KdaDecodePlan::new(1, HEADS, HEAD_DIM, HEAD_DIM)?;

        for row in 0..batch {
            let conv = convs[row];
            let state = &states[row];
            let pos = positions[row];
            let nonce = nonces[row];
            let conv_plan = Glm53KdaConvPlan::new(
                1,
                1,
                capacity,
                pos,
                pos.checked_add(1)
                    .context("GLM batched decode KDA conv position overflow")?,
                HEADS,
                HEAD_DIM,
                CONV_KERNEL,
                nonce,
            )?;
            let q_conv_row = slice(buffers.q_conv_bf16, row, 16_384)?;
            let k_conv_row = slice(buffers.k_conv_bf16, row, 16_384)?;
            let v_conv_row = slice(buffers.v_conv_bf16, row, 16_384)?;
            if use_fused_conv {
                self.decode.launch_conv_fused_save(
                    gpu,
                    1,
                    Glm53KdaConvFusedSaveBuffers {
                        combined_qkv_bf16: slice(qkv, row, 3 * 16_384)?,
                        conv_weight_f32: native_buffer(&weights.conv),
                        persistent_state_f32: conv.persistent_state_f32,
                        staged_state_f32: conv.staged_state_f32,
                        q_output_bf16: q_conv_row,
                        k_output_bf16: k_conv_row,
                        v_output_bf16: v_conv_row,
                        saved_inputs: None,
                    },
                    stream,
                )?;
            } else {
                let cw = conv_weights.expect("unfused conv weights loaded");
                self.conv.launch_stage(
                    gpu,
                    conv_plan,
                    Glm53KdaConvBuffers {
                        q_input_bf16: slice(buffers.q_proj_bf16, row, 16_384)?,
                        k_input_bf16: slice(buffers.k_proj_bf16, row, 16_384)?,
                        v_input_bf16: slice(buffers.v_proj_bf16, row, 16_384)?,
                        q_weight_f32: cw[0],
                        k_weight_f32: cw[1],
                        v_weight_f32: cw[2],
                        persistent_state_f32: conv.persistent_state_f32,
                        staged_state_f32: conv.staged_state_f32,
                        q_output_bf16: q_conv_row,
                        k_output_bf16: k_conv_row,
                        v_output_bf16: v_conv_row,
                        published_ends_u32: conv.published_ends_u32,
                        published_nonces_u64: conv.published_nonces_u64,
                        logical_lengths_u32: conv.logical_lengths_u32,
                    },
                    stream,
                )?;
            }
            gpu.copy_d2d_async(
                conv.staged_state_f32.ptr,
                conv.persistent_state_f32.ptr,
                conv.staged_state_f32.bytes,
                stream,
            )?;

            let log_decay_row = slice(buffers.log_decay_f32, row, 32_768)?;
            let beta_row = slice(buffers.beta_bf16, row, 128)?;
            let recurrent_out_row = slice(buffers.recurrent_out_bf16, row, 16_384)?;
            let decode_buffers = |state_f32: GgmlIqBuffer| Glm53KdaDecodeBuffers {
                state_f32,
                query_bf16: q_conv_row,
                key_bf16: k_conv_row,
                value_bf16: v_conv_row,
                log_decay_f32: log_decay_row,
                beta_bf16: beta_row,
                output_bf16: recurrent_out_row,
            };
            if oop {
                self.decode.launch_oop(
                    gpu,
                    decode_plan,
                    state.persistent(),
                    decode_buffers(state.persistent()),
                    stream,
                )?;
            } else {
                state.prime(gpu, stream)?;
                self.decode
                    .launch(gpu, decode_plan, decode_buffers(state.buffer()), stream)?;
                gpu.copy_d2d_async(
                    state.buffer().ptr,
                    state.persistent().ptr,
                    state.buffer().bytes,
                    stream,
                )?;
            }
        }

        if fused_small_m_bf16 {
            self.decode.launch_bf16_gb_gated_norm(
                gpu,
                rows,
                Glm53KdaGbGatedNormBuffers {
                    ga_bf16: buffers.g_a_bf16,
                    w_gb_bf16: native_buffer(&weights.g_b),
                    recurrent_out_bf16: buffers.recurrent_out_bf16,
                    norm_weight_f32: native_buffer(&weights.norm),
                    gated_bf16: buffers.gated_bf16,
                },
                stream,
            )?;
        } else {
            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.g_a),
                input,
                buffers.g_a_bf16,
                projection_scratch,
                stream,
            )?;
            self.linear_exl3_rows(
                gpu,
                rows,
                Glm53Exl3Projection::NativeBf16(&weights.g_b),
                buffers.g_a_bf16,
                buffers.g_b_bf16,
                projection_scratch,
                stream,
            )?;
            self.kda.gated_norm(
                gpu,
                Glm53KdaNormPlan::new(rows, HEADS, HEAD_DIM)?,
                Glm53KdaNormBuffers {
                    input_bf16: buffers.recurrent_out_bf16,
                    weight_f32: native_buffer(&weights.norm),
                    gate_bf16: buffers.g_b_bf16,
                    output_bf16: buffers.gated_bf16,
                },
                stream,
            )?;
        }
        self.linear_exl3_rows(
            gpu,
            rows,
            Glm53Exl3Projection::Compressed(&weights.output),
            buffers.gated_bf16,
            output,
            projection_scratch,
            stream,
        )?;
        Ok(GLM53_EXL3_KDA_KERNEL_LAUNCHES)
    }

    /// Restores a BF16 KDA prefix-commit snapshot into the persistent FP32 state.
    pub(super) fn restore_kda_snapshot_bf16(
        &self,
        gpu: &dyn GpuBackend,
        snapshot_bf16: GgmlIqBuffer,
        persistent_f32: GgmlIqBuffer,
        stream: u64,
    ) -> Result<()> {
        self.decode
            .launch_restore_bf16_to_f32(gpu, snapshot_bf16, persistent_f32, stream)
    }

    /// Prefix commit: recompute the conv shift register after the first
    /// `rows` rows of the staged chunk from persistent state, then commit it.
    /// Conv output rows never depend on later rows, so this is the state the
    /// one-row walk would have left after those rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn restage_conv_prefix(
        &self,
        gpu: &dyn GpuBackend,
        weights: &Glm53Exl3KdaWeights,
        buffers: Glm53KdaScratchBuffers,
        saved_inputs: [GgmlIqBuffer; 3],
        total_rows: u32,
        rows: u32,
        conv: Glm53KdaConvSlots,
        position: u32,
        capacity: u32,
        nonce: u64,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            (1..total_rows).contains(&rows) && total_rows <= 8,
            "GLM prefix-commit conv re-stage needs a proper prefix of 2..=8 rows"
        );
        let _ = split_conv(&weights.conv)?;
        for buffer in [
            buffers.q_conv_bf16,
            buffers.k_conv_bf16,
            buffers.v_conv_bf16,
        ] {
            ensure!(
                buffer.bytes == total_rows as usize * 16_384,
                "GLM prefix-commit conv buffer extent drift"
            );
        }
        Glm53KdaConvPlan::new(
            1,
            rows,
            capacity,
            position,
            position
                .checked_add(rows)
                .context("GLM prefix-commit conv position overflow")?,
            HEADS,
            HEAD_DIM,
            CONV_KERNEL,
            nonce,
        )?;
        self.decode.launch_conv_advance_state(
            gpu,
            rows,
            saved_inputs,
            conv.persistent_state_f32,
            stream,
        )
    }

    fn validate_exl3_shapes(&self, weights: &Glm53Exl3KdaWeights) -> Result<()> {
        for (name, matrix, inner, columns) in [
            ("qkv", &weights.qkv, HIDDEN, 3 * QKV_DIM),
            ("output", &weights.output, QKV_DIM, HIDDEN),
        ] {
            ensure!(
                matrix.size_k() == inner && matrix.size_n() == columns,
                "GLM EXL3 KDA {name} is [{}, {}], expected [{inner}, {columns}]",
                matrix.size_k(),
                matrix.size_n()
            );
        }
        for (name, tensor, shape, dtype) in [
            (
                "a_log",
                &weights.a_log,
                &[HEADS as u64][..],
                Glm53Exl3NativeDtype::F32,
            ),
            (
                "beta",
                &weights.beta,
                &[HEADS as u64, HIDDEN as u64][..],
                Glm53Exl3NativeDtype::Bf16,
            ),
            (
                "conv",
                &weights.conv,
                &[(3 * QKV_DIM) as u64, 1, CONV_KERNEL as u64][..],
                Glm53Exl3NativeDtype::F32,
            ),
            (
                "dt_bias",
                &weights.dt_bias,
                &[QKV_DIM as u64][..],
                Glm53Exl3NativeDtype::F32,
            ),
            (
                "f_a",
                &weights.f_a,
                &[LOW_RANK as u64, HIDDEN as u64][..],
                Glm53Exl3NativeDtype::Bf16,
            ),
            (
                "f_b",
                &weights.f_b,
                &[QKV_DIM as u64, LOW_RANK as u64][..],
                Glm53Exl3NativeDtype::Bf16,
            ),
            (
                "g_a",
                &weights.g_a,
                &[LOW_RANK as u64, HIDDEN as u64][..],
                Glm53Exl3NativeDtype::Bf16,
            ),
            (
                "g_b",
                &weights.g_b,
                &[QKV_DIM as u64, LOW_RANK as u64][..],
                Glm53Exl3NativeDtype::Bf16,
            ),
            (
                "norm",
                &weights.norm,
                &[HEAD_DIM as u64][..],
                Glm53Exl3NativeDtype::F32,
            ),
        ] {
            ensure!(
                tensor.dtype() == dtype && tensor.shape() == shape,
                "GLM EXL3 KDA {name} dtype/shape drift"
            );
        }
        Ok(())
    }

    /// Every projection's shape is pinned rather than inferred: a checkpoint
    /// that disagrees must fail here, not run a recurrence over the wrong
    /// geometry and emit fluent, wrong output.
    fn validate_shapes(&self, weights: &Glm53KdaWeights) -> Result<()> {
        for (name, matrix, inner, columns) in [
            ("attn_q", &weights.q, HIDDEN, QKV_DIM),
            ("attn_k", &weights.k, HIDDEN, QKV_DIM),
            ("attn_v", &weights.v, HIDDEN, QKV_DIM),
            ("attn_output", &weights.output, QKV_DIM, HIDDEN),
            ("ssm_f_a", &weights.f_a, HIDDEN, LOW_RANK),
            ("ssm_f_b", &weights.f_b, LOW_RANK, QKV_DIM),
            ("ssm_g_a", &weights.g_a, HIDDEN, LOW_RANK),
            ("ssm_g_b", &weights.g_b, LOW_RANK, QKV_DIM),
            ("ssm_beta", &weights.beta, HIDDEN, HEADS),
        ] {
            ensure!(
                matrix.inner() == inner && matrix.columns() == columns,
                "GLM KDA {name} is [{}, {}], expected [{inner}, {columns}]",
                matrix.inner(),
                matrix.columns()
            );
        }
        for (name, elements, expected) in [
            ("ssm_a", weights.a.elements(), HEADS as usize),
            ("ssm_dt.bias", weights.dt_bias.elements(), QKV_DIM as usize),
            ("ssm_norm", weights.norm.elements(), HEAD_DIM as usize),
        ] {
            ensure!(
                elements == expected,
                "GLM KDA {name} has {elements} F32 elements, expected {expected}"
            );
        }
        Ok(())
    }

    fn prime_exl3_state_if_needed(
        gpu: &dyn GpuBackend,
        oop: bool,
        has_prefix_rows: bool,
        state: &Glm53KdaScratchState,
        stream: u64,
    ) -> Result<()> {
        if !oop && !has_prefix_rows {
            state.prime(gpu, stream)?;
        }
        Ok(())
    }

    fn launch_exl3_decode_recurrence(
        &self,
        gpu: &dyn GpuBackend,
        oop: bool,
        state: &Glm53KdaScratchState,
        buffers: Glm53KdaScratchBuffers,
        stream: u64,
    ) -> Result<()> {
        let decode_plan = Glm53KdaDecodePlan::new(1, HEADS, HEAD_DIM, HEAD_DIM)?;
        let decode_buffers = |state_f32: GgmlIqBuffer| Glm53KdaDecodeBuffers {
            state_f32,
            query_bf16: buffers.q_conv_bf16,
            key_bf16: buffers.k_conv_bf16,
            value_bf16: buffers.v_conv_bf16,
            log_decay_f32: buffers.log_decay_f32,
            beta_bf16: buffers.beta_bf16,
            output_bf16: buffers.recurrent_out_bf16,
        };
        if oop {
            // Committed one-row walk: persistent advances in place.
            self.decode.launch_oop(
                gpu,
                decode_plan,
                state.persistent(),
                decode_buffers(state.persistent()),
                stream,
            )
        } else {
            self.decode
                .launch(gpu, decode_plan, decode_buffers(state.buffer()), stream)
        }
    }
}

fn can_fuse_small_m_bf16(rows: u32, input: GgmlIqBuffer, weights: &Glm53Exl3KdaWeights) -> bool {
    (1..=8).contains(&rows)
        && input.ptr.0.is_multiple_of(16)
        && weights.f_a.ptr().0.is_multiple_of(16)
        && weights.g_a.ptr().0.is_multiple_of(16)
        && weights.beta.ptr().0.is_multiple_of(16)
        && weights.f_b.ptr().0.is_multiple_of(8)
        && weights.g_b.ptr().0.is_multiple_of(8)
}

fn exl3_buffer(buffer: GgmlIqBuffer) -> Glm53Exl3Buffer {
    Glm53Exl3Buffer {
        ptr: buffer.ptr,
        bytes: buffer.bytes,
    }
}

fn native_buffer(tensor: &crate::weight_loader::Glm53Exl3NativeTensor) -> GgmlIqBuffer {
    GgmlIqBuffer {
        ptr: tensor.ptr(),
        bytes: tensor.bytes(),
    }
}

fn split_conv(tensor: &crate::weight_loader::Glm53Exl3NativeTensor) -> Result<[GgmlIqBuffer; 3]> {
    ensure!(
        tensor.dtype() == Glm53Exl3NativeDtype::F32
            && tensor.shape() == [(3 * QKV_DIM) as u64, 1, CONV_KERNEL as u64],
        "GLM EXL3 KDA combined conv dtype/shape drift"
    );
    let bytes = QKV_DIM as usize * CONV_KERNEL as usize * size_of::<f32>();
    ensure!(
        tensor.bytes() == 3 * bytes,
        "GLM EXL3 KDA conv extent drift"
    );
    Ok(std::array::from_fn(|index| GgmlIqBuffer {
        ptr: DevicePtr(tensor.ptr().0 + (index * bytes) as u64),
        bytes,
    }))
}

#[cfg(test)]
#[path = "kda_attention_tests.rs"]
mod tests;
