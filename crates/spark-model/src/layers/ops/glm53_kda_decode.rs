// SPDX-License-Identifier: AGPL-3.0-only

use anyhow::{Context, Result, bail};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::GgmlIqBuffer;

const HEADS: u32 = 64;
const HEAD_DIM: u32 = 128;
const QKV_DIM: u32 = HEADS * HEAD_DIM;
const HIDDEN: u32 = 4_096;
const LOW_RANK: u32 = 128;
const CONV_STREAMS: u32 = 3;
const CONV_KERNEL: u32 = 4;
const THREADS: u32 = 128;
const L2_EPS: f32 = 1.0e-6;
const NORM_EPS: f32 = 1.0e-5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm53KdaDecodePlan {
    pub batch: u32,
    pub groups: u32,
    pub vector_bytes: usize,
    pub decay_bytes: usize,
    pub beta_bytes: usize,
    pub state_bytes: usize,
}

impl Glm53KdaDecodePlan {
    pub fn new(batch: u32, heads: u32, key_dim: u32, value_dim: u32) -> Result<Self> {
        if batch == 0 {
            bail!("GLM KDA decode requires at least one sequence");
        }
        if heads != HEADS || key_dim != HEAD_DIM || value_dim != HEAD_DIM {
            bail!("GLM KDA decode requires exact 64 heads x K128 x V128");
        }
        let groups = batch
            .checked_mul(heads)
            .context("GLM KDA decode CUDA grid overflow")?;
        let vectors = usize::try_from(groups)?
            .checked_mul(usize::try_from(key_dim)?)
            .context("GLM KDA decode vector element overflow")?;
        let states = vectors
            .checked_mul(usize::try_from(value_dim)?)
            .context("GLM KDA decode state element overflow")?;
        Ok(Self {
            batch,
            groups,
            vector_bytes: vectors
                .checked_mul(2)
                .context("GLM KDA decode vector byte overflow")?,
            decay_bytes: vectors
                .checked_mul(4)
                .context("GLM KDA decode decay byte overflow")?,
            beta_bytes: usize::try_from(groups)?
                .checked_mul(2)
                .context("GLM KDA decode beta byte overflow")?,
            state_bytes: states
                .checked_mul(4)
                .context("GLM KDA decode state byte overflow")?,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Glm53KdaDecodeBuffers {
    pub state_f32: GgmlIqBuffer,
    pub query_bf16: GgmlIqBuffer,
    pub key_bf16: GgmlIqBuffer,
    pub value_bf16: GgmlIqBuffer,
    pub log_decay_f32: GgmlIqBuffer,
    pub beta_bf16: GgmlIqBuffer,
    pub output_bf16: GgmlIqBuffer,
}

/// Buffers for the fused KDA short-conv stage with optional prefix-commit plane saving.
#[derive(Debug, Clone, Copy)]
pub struct Glm53KdaConvFusedSaveBuffers {
    pub combined_qkv_bf16: GgmlIqBuffer,
    pub conv_weight_f32: GgmlIqBuffer,
    pub persistent_state_f32: GgmlIqBuffer,
    pub staged_state_f32: GgmlIqBuffer,
    pub q_output_bf16: GgmlIqBuffer,
    pub k_output_bf16: GgmlIqBuffer,
    pub v_output_bf16: GgmlIqBuffer,
    pub saved_inputs: Option<[GgmlIqBuffer; 3]>,
}

/// Buffers for the fused small-M KDA `f_a`, `g_a`, and `beta + sigmoid` BF16 projection.
#[derive(Debug, Clone, Copy)]
pub struct Glm53KdaFagabetaBuffers {
    pub input_bf16: GgmlIqBuffer,
    pub w_fa_bf16: GgmlIqBuffer,
    pub w_ga_bf16: GgmlIqBuffer,
    pub w_beta_bf16: GgmlIqBuffer,
    pub out_fa_bf16: GgmlIqBuffer,
    pub out_ga_bf16: GgmlIqBuffer,
    pub out_beta_bf16: GgmlIqBuffer,
}

/// Buffers for the fused small-M KDA `f_b + forget_gate` BF16 projection.
#[derive(Debug, Clone, Copy)]
pub struct Glm53KdaFbForgetBuffers {
    pub fa_bf16: GgmlIqBuffer,
    pub w_fb_bf16: GgmlIqBuffer,
    pub dt_bias_f32: GgmlIqBuffer,
    pub a_log_f32: GgmlIqBuffer,
    pub log_decay_f32: GgmlIqBuffer,
}

/// Buffers for the fused small-M KDA `g_b + gated_rms_norm` BF16 projection.
#[derive(Debug, Clone, Copy)]
pub struct Glm53KdaGbGatedNormBuffers {
    pub ga_bf16: GgmlIqBuffer,
    pub w_gb_bf16: GgmlIqBuffer,
    pub recurrent_out_bf16: GgmlIqBuffer,
    pub norm_weight_f32: GgmlIqBuffer,
    pub gated_bf16: GgmlIqBuffer,
}

pub struct Glm53KdaDecodeKernel {
    decode: KernelHandle,
    decode_oop: KernelHandle,
    prefix_commit_bf16: KernelHandle,
    restore_bf16_to_f32: KernelHandle,
    conv_fused_save: KernelHandle,
    conv_advance_state: KernelHandle,
    bf16_fagabeta: [KernelHandle; 3],
    bf16_fb_forget: [KernelHandle; 3],
    bf16_gb_gated_norm: [KernelHandle; 3],
}

impl Glm53KdaDecodeKernel {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        Ok(Self {
            decode: gpu.kernel("glm53_kda", "atlas_glm53_kda_decode")?,
            decode_oop: gpu.kernel("glm53_kda", "atlas_glm53_kda_decode_oop")?,
            prefix_commit_bf16: gpu.kernel("glm53_kda", "atlas_glm53_kda_prefix_commit_bf16")?,
            restore_bf16_to_f32: gpu.kernel("glm53_kda", "atlas_glm53_kda_restore_bf16_to_f32")?,
            conv_fused_save: gpu.kernel("glm53_kda", "atlas_glm53_kda_conv_fused_save")?,
            conv_advance_state: gpu.kernel("glm53_kda", "atlas_glm53_kda_conv_advance_state")?,
            bf16_fagabeta: [
                gpu.kernel("glm53_kda", "atlas_glm53_kda_bf16_fagabeta_m1")?,
                gpu.kernel("glm53_kda", "atlas_glm53_kda_bf16_fagabeta_m5")?,
                gpu.kernel("glm53_kda", "atlas_glm53_kda_bf16_fagabeta_m8")?,
            ],
            bf16_fb_forget: [
                gpu.kernel("glm53_kda", "atlas_glm53_kda_bf16_fb_forget_m1")?,
                gpu.kernel("glm53_kda", "atlas_glm53_kda_bf16_fb_forget_m5")?,
                gpu.kernel("glm53_kda", "atlas_glm53_kda_bf16_fb_forget_m8")?,
            ],
            bf16_gb_gated_norm: [
                gpu.kernel("glm53_kda", "atlas_glm53_kda_bf16_gb_gated_norm_m1")?,
                gpu.kernel("glm53_kda", "atlas_glm53_kda_bf16_gb_gated_norm_m5")?,
                gpu.kernel("glm53_kda", "atlas_glm53_kda_bf16_gb_gated_norm_m8")?,
            ],
        })
    }

    /// Fused EXL3 KDA short-conv stage reading `[rows, 3, 8192]` directly and optionally
    /// saving raw BF16 q/k/v planes into prefix-commit buffers in the same kernel launch.
    pub fn launch_conv_fused_save(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        buffers: Glm53KdaConvFusedSaveBuffers,
        stream: u64,
    ) -> Result<()> {
        if !(1..=8_192).contains(&rows) {
            bail!("GLM KDA fused conv-save expects 1..=8192 rows, got {rows}");
        }
        let plane_bytes = usize::try_from(rows)? * (QKV_DIM as usize) * 2;
        let combined_bytes = plane_bytes * (CONV_STREAMS as usize);
        let state_bytes = (CONV_STREAMS as usize) * (QKV_DIM as usize) * (CONV_KERNEL as usize) * 4;
        for (label, buf, expected) in [
            (
                "combined_qkv_bf16",
                buffers.combined_qkv_bf16,
                combined_bytes,
            ),
            ("conv_weight_f32", buffers.conv_weight_f32, state_bytes),
            (
                "persistent_state_f32",
                buffers.persistent_state_f32,
                state_bytes,
            ),
            ("staged_state_f32", buffers.staged_state_f32, state_bytes),
            ("q_output_bf16", buffers.q_output_bf16, plane_bytes),
            ("k_output_bf16", buffers.k_output_bf16, plane_bytes),
            ("v_output_bf16", buffers.v_output_bf16, plane_bytes),
        ] {
            if buf.ptr == DevicePtr::NULL || buf.bytes != expected {
                bail!("GLM KDA fused conv-save {label} buffer is null or has wrong extent");
            }
        }
        let [q_save, k_save, v_save] = match buffers.saved_inputs {
            Some(saved) => {
                for (plane, buf) in saved.iter().enumerate() {
                    if buf.ptr == DevicePtr::NULL || buf.bytes != plane_bytes {
                        bail!(
                            "GLM KDA fused conv-save saved plane {plane} is null or has wrong extent"
                        );
                    }
                }
                [saved[0].ptr, saved[1].ptr, saved[2].ptr]
            }
            None => [DevicePtr::NULL; 3],
        };
        KernelLaunch::new(gpu, self.conv_fused_save)
            .grid([QKV_DIM / 256, CONV_STREAMS, 1])
            .block([256, 1, 1])
            .arg_ptr(buffers.combined_qkv_bf16.ptr)
            .arg_ptr(buffers.conv_weight_f32.ptr)
            .arg_ptr(buffers.persistent_state_f32.ptr)
            .arg_ptr(buffers.staged_state_f32.ptr)
            .arg_ptr(buffers.q_output_bf16.ptr)
            .arg_ptr(buffers.k_output_bf16.ptr)
            .arg_ptr(buffers.v_output_bf16.ptr)
            .arg_ptr(q_save)
            .arg_ptr(k_save)
            .arg_ptr(v_save)
            .arg_u32(rows)
            .launch(stream)
    }

    /// Prefix-commit in-place conv shift-register advance from saved raw q/k/v planes.
    pub fn launch_conv_advance_state(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        saved_inputs: [GgmlIqBuffer; 3],
        persistent_state_f32: GgmlIqBuffer,
        stream: u64,
    ) -> Result<()> {
        if !(1..=8).contains(&rows) {
            bail!("GLM KDA conv advance expects 1..=8 rows, got {rows}");
        }
        let plane_bytes = usize::try_from(rows)? * (QKV_DIM as usize) * 2;
        let state_bytes = (CONV_STREAMS as usize) * (QKV_DIM as usize) * (CONV_KERNEL as usize) * 4;
        for (plane, buf) in saved_inputs.iter().enumerate() {
            if buf.ptr == DevicePtr::NULL || buf.bytes != plane_bytes {
                bail!("GLM KDA conv advance saved plane {plane} is null or has wrong extent");
            }
        }
        if persistent_state_f32.ptr == DevicePtr::NULL || persistent_state_f32.bytes != state_bytes
        {
            bail!("GLM KDA conv advance persistent state is null or has wrong extent");
        }
        KernelLaunch::new(gpu, self.conv_advance_state)
            .grid([QKV_DIM / 256, CONV_STREAMS, 1])
            .block([256, 1, 1])
            .arg_ptr(saved_inputs[0].ptr)
            .arg_ptr(saved_inputs[1].ptr)
            .arg_ptr(saved_inputs[2].ptr)
            .arg_ptr(persistent_state_f32.ptr)
            .arg_u32(rows)
            .launch(stream)
    }

    /// Fused small-M (`1..=8`) BF16 projections for `f_a`, `g_a`, and `beta + sigmoid`.
    pub fn launch_bf16_fagabeta(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        buffers: Glm53KdaFagabetaBuffers,
        stream: u64,
    ) -> Result<()> {
        if !(1..=8).contains(&rows) {
            bail!("GLM KDA fused f_a/g_a/beta expects 1..=8 rows, got {rows}");
        }
        let rows_usize = rows as usize;
        for (label, buf, expected, align) in [
            (
                "input_bf16",
                buffers.input_bf16,
                rows_usize * (HIDDEN as usize) * 2,
                16u64,
            ),
            (
                "w_fa_bf16",
                buffers.w_fa_bf16,
                (LOW_RANK as usize) * (HIDDEN as usize) * 2,
                16,
            ),
            (
                "w_ga_bf16",
                buffers.w_ga_bf16,
                (LOW_RANK as usize) * (HIDDEN as usize) * 2,
                16,
            ),
            (
                "w_beta_bf16",
                buffers.w_beta_bf16,
                (HEADS as usize) * (HIDDEN as usize) * 2,
                16,
            ),
            (
                "out_fa_bf16",
                buffers.out_fa_bf16,
                rows_usize * (LOW_RANK as usize) * 2,
                2,
            ),
            (
                "out_ga_bf16",
                buffers.out_ga_bf16,
                rows_usize * (LOW_RANK as usize) * 2,
                2,
            ),
            (
                "out_beta_bf16",
                buffers.out_beta_bf16,
                rows_usize * (HEADS as usize) * 2,
                2,
            ),
        ] {
            if buf.ptr == DevicePtr::NULL
                || buf.bytes != expected
                || !buf.ptr.0.is_multiple_of(align)
            {
                bail!(
                    "GLM KDA fused f_a/g_a/beta {label} buffer has invalid pointer, alignment, or extent"
                );
            }
        }
        let kernel = self.bf16_fagabeta[small_m_bucket(rows)];
        KernelLaunch::new(gpu, kernel)
            .grid([LOW_RANK + LOW_RANK + HEADS, 1, 1])
            .block([THREADS, 1, 1])
            .arg_ptr(buffers.input_bf16.ptr)
            .arg_ptr(buffers.w_fa_bf16.ptr)
            .arg_ptr(buffers.w_ga_bf16.ptr)
            .arg_ptr(buffers.w_beta_bf16.ptr)
            .arg_ptr(buffers.out_fa_bf16.ptr)
            .arg_ptr(buffers.out_ga_bf16.ptr)
            .arg_ptr(buffers.out_beta_bf16.ptr)
            .arg_u32(rows)
            .launch(stream)
    }

    /// Fused small-M (`1..=8`) BF16 projection `f_b` + `forget_gate` -> `log_decay_f32`.
    pub fn launch_bf16_fb_forget(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        buffers: Glm53KdaFbForgetBuffers,
        stream: u64,
    ) -> Result<()> {
        if !(1..=8).contains(&rows) {
            bail!("GLM KDA fused f_b+forget expects 1..=8 rows, got {rows}");
        }
        let rows_usize = rows as usize;
        for (label, buf, expected, align) in [
            (
                "fa_bf16",
                buffers.fa_bf16,
                rows_usize * (LOW_RANK as usize) * 2,
                2u64,
            ),
            (
                "w_fb_bf16",
                buffers.w_fb_bf16,
                (QKV_DIM as usize) * (LOW_RANK as usize) * 2,
                8,
            ),
            (
                "dt_bias_f32",
                buffers.dt_bias_f32,
                (QKV_DIM as usize) * 4,
                4,
            ),
            ("a_log_f32", buffers.a_log_f32, (HEADS as usize) * 4, 4),
            (
                "log_decay_f32",
                buffers.log_decay_f32,
                rows_usize * (QKV_DIM as usize) * 4,
                4,
            ),
        ] {
            if buf.ptr == DevicePtr::NULL
                || buf.bytes != expected
                || !buf.ptr.0.is_multiple_of(align)
            {
                bail!(
                    "GLM KDA fused f_b+forget {label} buffer has invalid pointer, alignment, or extent"
                );
            }
        }
        let kernel = self.bf16_fb_forget[small_m_bucket(rows)];
        KernelLaunch::new(gpu, kernel)
            .grid([QKV_DIM / 8, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(buffers.fa_bf16.ptr)
            .arg_ptr(buffers.w_fb_bf16.ptr)
            .arg_ptr(buffers.dt_bias_f32.ptr)
            .arg_ptr(buffers.a_log_f32.ptr)
            .arg_ptr(buffers.log_decay_f32.ptr)
            .arg_u32(rows)
            .launch(stream)
    }

    /// Fused small-M (`1..=8`) BF16 projection `g_b` + strict-F32 gated RMSNorm.
    pub fn launch_bf16_gb_gated_norm(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        buffers: Glm53KdaGbGatedNormBuffers,
        stream: u64,
    ) -> Result<()> {
        if !(1..=8).contains(&rows) {
            bail!("GLM KDA fused g_b+gated_norm expects 1..=8 rows, got {rows}");
        }
        let rows_usize = rows as usize;
        for (label, buf, expected, align) in [
            (
                "ga_bf16",
                buffers.ga_bf16,
                rows_usize * (LOW_RANK as usize) * 2,
                2u64,
            ),
            (
                "w_gb_bf16",
                buffers.w_gb_bf16,
                (QKV_DIM as usize) * (LOW_RANK as usize) * 2,
                8,
            ),
            (
                "recurrent_out_bf16",
                buffers.recurrent_out_bf16,
                rows_usize * (QKV_DIM as usize) * 2,
                2,
            ),
            (
                "norm_weight_f32",
                buffers.norm_weight_f32,
                (HEAD_DIM as usize) * 4,
                4,
            ),
            (
                "gated_bf16",
                buffers.gated_bf16,
                rows_usize * (QKV_DIM as usize) * 2,
                2,
            ),
        ] {
            if buf.ptr == DevicePtr::NULL
                || buf.bytes != expected
                || !buf.ptr.0.is_multiple_of(align)
            {
                bail!(
                    "GLM KDA fused g_b+gated_norm {label} buffer has invalid pointer, alignment, or extent"
                );
            }
        }
        let kernel = self.bf16_gb_gated_norm[small_m_bucket(rows)];
        KernelLaunch::new(gpu, kernel)
            .grid([HEADS, 4, 1])
            .block([THREADS, 1, 1])
            .arg_ptr(buffers.ga_bf16.ptr)
            .arg_ptr(buffers.w_gb_bf16.ptr)
            .arg_ptr(buffers.recurrent_out_bf16.ptr)
            .arg_ptr(buffers.norm_weight_f32.ptr)
            .arg_ptr(buffers.gated_bf16.ptr)
            .arg_u32(rows)
            .arg_f32(NORM_EPS)
            .launch(stream)
    }

    /// Fused multi-row register-resident recurrence for speculative prefix-commit:
    /// reads `state_in` once, advances `rows` tokens in registers, streams intermediate
    /// prefix snapshots in BF16, and writes the final FP32 state to `state_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_prefix_commit_bf16(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        state_in: GgmlIqBuffer,
        state_out: GgmlIqBuffer,
        snapshots_bf16: GgmlIqBuffer,
        query_bf16: GgmlIqBuffer,
        key_bf16: GgmlIqBuffer,
        value_bf16: GgmlIqBuffer,
        log_decay_f32: GgmlIqBuffer,
        beta_bf16: GgmlIqBuffer,
        output_bf16: GgmlIqBuffer,
        stream: u64,
    ) -> Result<()> {
        let rows_usize = rows as usize;
        if !(2..=8).contains(&rows) {
            bail!("GLM KDA fused prefix-commit expects 2..=8 rows, got {rows}");
        }
        let state_f32_bytes = (HEADS as usize) * (HEAD_DIM as usize) * (HEAD_DIM as usize) * 4;
        let snap_bf16_bytes =
            (rows_usize - 1) * (HEADS as usize) * (HEAD_DIM as usize) * (HEAD_DIM as usize) * 2;
        let vec_bytes = rows_usize * (HEADS as usize) * (HEAD_DIM as usize) * 2;
        let decay_bytes = rows_usize * (HEADS as usize) * (HEAD_DIM as usize) * 4;
        let beta_bytes = rows_usize * (HEADS as usize) * 2;
        for (label, buf, expected) in [
            ("state_in", state_in, state_f32_bytes),
            ("state_out", state_out, state_f32_bytes),
            ("snapshots_bf16", snapshots_bf16, snap_bf16_bytes),
            ("query_bf16", query_bf16, vec_bytes),
            ("key_bf16", key_bf16, vec_bytes),
            ("value_bf16", value_bf16, vec_bytes),
            ("log_decay_f32", log_decay_f32, decay_bytes),
            ("beta_bf16", beta_bf16, beta_bytes),
            ("output_bf16", output_bf16, vec_bytes),
        ] {
            if buf.ptr == DevicePtr::NULL || buf.bytes != expected {
                bail!("GLM KDA fused prefix-commit {label} buffer is null or has wrong extent");
            }
        }
        KernelLaunch::new(gpu, self.prefix_commit_bf16)
            .grid([HEADS, 4, 1])
            .block([THREADS, 1, 1])
            .arg_ptr(state_in.ptr)
            .arg_ptr(state_out.ptr)
            .arg_ptr(snapshots_bf16.ptr)
            .arg_ptr(query_bf16.ptr)
            .arg_ptr(key_bf16.ptr)
            .arg_ptr(value_bf16.ptr)
            .arg_ptr(log_decay_f32.ptr)
            .arg_ptr(beta_bf16.ptr)
            .arg_ptr(output_bf16.ptr)
            .arg_u32(rows)
            .arg_f32(L2_EPS)
            .launch(stream)
    }

    /// Restores a BF16 KDA prefix-commit snapshot back into the FP32 persistent state.
    pub fn launch_restore_bf16_to_f32(
        &self,
        gpu: &dyn GpuBackend,
        src_bf16: GgmlIqBuffer,
        dst_f32: GgmlIqBuffer,
        stream: u64,
    ) -> Result<()> {
        let num_elems = (HEADS as usize) * (HEAD_DIM as usize) * (HEAD_DIM as usize);
        if src_bf16.ptr == DevicePtr::NULL || src_bf16.bytes != num_elems * 2 {
            bail!("GLM KDA BF16 snapshot source is null or has wrong extent");
        }
        if dst_f32.ptr == DevicePtr::NULL || dst_f32.bytes != num_elems * 4 {
            bail!("GLM KDA FP32 state destination is null or has wrong extent");
        }
        KernelLaunch::new(gpu, self.restore_bf16_to_f32)
            .grid([256, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(src_bf16.ptr)
            .arg_ptr(dst_f32.ptr)
            .arg_u32(num_elems as u32)
            .launch(stream)
    }

    /// Out-of-place recurrence: read `state_in`, write `buffers.state_f32`.
    /// `state_in == buffers.state_f32` runs in place. Same arithmetic as
    /// [`Self::launch`]; only the source pointer differs.
    pub fn launch_oop(
        &self,
        gpu: &dyn GpuBackend,
        plan: Glm53KdaDecodePlan,
        state_in: GgmlIqBuffer,
        buffers: Glm53KdaDecodeBuffers,
        stream: u64,
    ) -> Result<()> {
        validate_buffers(plan, buffers)?;
        if state_in.bytes != plan.state_bytes || state_in.ptr == DevicePtr::NULL {
            bail!("GLM KDA decode state_in buffer is null or has the wrong extent");
        }
        KernelLaunch::new(gpu, self.decode_oop)
            .grid([plan.groups, 1, 1])
            .block([THREADS, 1, 1])
            .arg_ptr(state_in.ptr)
            .arg_ptr(buffers.state_f32.ptr)
            .arg_ptr(buffers.query_bf16.ptr)
            .arg_ptr(buffers.key_bf16.ptr)
            .arg_ptr(buffers.value_bf16.ptr)
            .arg_ptr(buffers.log_decay_f32.ptr)
            .arg_ptr(buffers.beta_bf16.ptr)
            .arg_ptr(buffers.output_bf16.ptr)
            .arg_u32(plan.batch)
            .arg_u32(HEADS)
            .arg_u32(HEAD_DIM)
            .arg_u32(HEAD_DIM)
            .arg_f32(L2_EPS)
            .launch(stream)
    }

    pub fn launch(
        &self,
        gpu: &dyn GpuBackend,
        plan: Glm53KdaDecodePlan,
        buffers: Glm53KdaDecodeBuffers,
        stream: u64,
    ) -> Result<()> {
        validate_buffers(plan, buffers)?;
        KernelLaunch::new(gpu, self.decode)
            .grid([plan.groups, 1, 1])
            .block([THREADS, 1, 1])
            .arg_ptr(buffers.state_f32.ptr)
            .arg_ptr(buffers.query_bf16.ptr)
            .arg_ptr(buffers.key_bf16.ptr)
            .arg_ptr(buffers.value_bf16.ptr)
            .arg_ptr(buffers.log_decay_f32.ptr)
            .arg_ptr(buffers.beta_bf16.ptr)
            .arg_ptr(buffers.output_bf16.ptr)
            .arg_u32(plan.batch)
            .arg_u32(HEADS)
            .arg_u32(HEAD_DIM)
            .arg_u32(HEAD_DIM)
            .arg_f32(L2_EPS)
            .launch(stream)
    }
}

fn small_m_bucket(rows: u32) -> usize {
    match rows {
        1 => 0,
        2..=5 => 1,
        _ => 2,
    }
}

fn validate_buffers(plan: Glm53KdaDecodePlan, buffers: Glm53KdaDecodeBuffers) -> Result<()> {
    let named = [
        ("state", buffers.state_f32, plan.state_bytes),
        ("query", buffers.query_bf16, plan.vector_bytes),
        ("key", buffers.key_bf16, plan.vector_bytes),
        ("value", buffers.value_bf16, plan.vector_bytes),
        ("log decay", buffers.log_decay_f32, plan.decay_bytes),
        ("beta", buffers.beta_bf16, plan.beta_bytes),
        ("output", buffers.output_bf16, plan.vector_bytes),
    ];
    // Sized from the table it mirrors, never a literal: a hand-written
    // length silently goes out of bounds the moment the table grows.
    let mut ranges = Vec::with_capacity(named.len());
    for (name, buffer, expected) in named.iter().copied() {
        if buffer.bytes != expected || buffer.ptr == DevicePtr::NULL {
            bail!("GLM KDA decode {name} buffer is null or has the wrong extent");
        }
        let end = buffer
            .ptr
            .0
            .checked_add(u64::try_from(buffer.bytes)?)
            .with_context(|| format!("GLM KDA decode {name} address overflow"))?;
        ranges.push((buffer.ptr.0, end));
    }
    for left in 0..ranges.len() {
        for right in left + 1..ranges.len() {
            if ranges[left].0 < ranges[right].1 && ranges[right].0 < ranges[left].1 {
                bail!("GLM KDA decode device buffers overlap");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use spark_runtime::gpu::mock::MockGpuBackend;

    use super::*;

    fn reference(mut state: [f32; 4], log_decay: [f32; 2]) -> ([f32; 2], [f32; 4]) {
        let query = [0.5f32, -1.0];
        let key = [1.5f32, 0.25];
        let value = [0.75f32, -0.5];
        let q_norm = (query.iter().map(|x| x * x).sum::<f32>() + L2_EPS).sqrt();
        let k_norm = (key.iter().map(|x| x * x).sum::<f32>() + L2_EPS).sqrt();
        let query = query.map(|x| x / q_norm * (2.0f32).sqrt().recip());
        let key = key.map(|x| x / k_norm);
        let decay = log_decay.map(f32::exp);
        for row in 0..2 {
            for column in 0..2 {
                state[row * 2 + column] *= decay[row];
            }
        }
        let mut memory = [0.0f32; 2];
        for column in 0..2 {
            memory[column] = state[column] * key[0] + state[2 + column] * key[1];
        }
        let delta = [
            (value[0] - memory[0]) * 0.625,
            (value[1] - memory[1]) * 0.625,
        ];
        for row in 0..2 {
            for column in 0..2 {
                state[row * 2 + column] += key[row] * delta[column];
            }
        }
        let output = [
            state[0] * query[0] + state[2] * query[1],
            state[1] * query[0] + state[3] * query[1],
        ];
        (output, state)
    }

    #[test]
    fn exact_decode_geometry_and_vector_decay_are_pinned() {
        let plan = Glm53KdaDecodePlan::new(2, 64, 128, 128).unwrap();
        assert_eq!(plan.groups, 128);
        assert_eq!(plan.vector_bytes, 2 * 64 * 128 * 2);
        assert_eq!(plan.decay_bytes, 2 * 64 * 128 * 4);
        assert_eq!(plan.beta_bytes, 2 * 64 * 2);
        assert_eq!(plan.state_bytes, 2 * 64 * 128 * 128 * 4);
        assert!(Glm53KdaDecodePlan::new(0, 64, 128, 128).is_err());
        assert!(Glm53KdaDecodePlan::new(1, 64, 64, 128).is_err());

        let state = [1.0, 2.0, 3.0, 4.0];
        let vector_decay = reference(state, [0.5f32.ln(), 0.25f32.ln()]);
        let scalar_decay = reference(state, [0.5f32.ln(), 0.5f32.ln()]);
        assert_ne!(vector_decay, scalar_decay);
    }

    #[test]
    fn launch_rejects_alias_before_effect() {
        let gpu = MockGpuBackend::new();
        let kernel = Glm53KdaDecodeKernel::load(&gpu).unwrap();
        let plan = Glm53KdaDecodePlan::new(1, 64, 128, 128).unwrap();
        let at = |ptr, bytes| GgmlIqBuffer {
            ptr: DevicePtr(ptr),
            bytes,
        };
        let valid = Glm53KdaDecodeBuffers {
            state_f32: at(0x10_0000, plan.state_bytes),
            query_bf16: at(0x60_0000, plan.vector_bytes),
            key_bf16: at(0x70_0000, plan.vector_bytes),
            value_bf16: at(0x80_0000, plan.vector_bytes),
            log_decay_f32: at(0x90_0000, plan.decay_bytes),
            beta_bf16: at(0xa0_0000, plan.beta_bytes),
            output_bf16: at(0xb0_0000, plan.vector_bytes),
        };
        assert!(
            kernel
                .launch(
                    &gpu,
                    plan,
                    Glm53KdaDecodeBuffers {
                        output_bf16: valid.query_bf16,
                        ..valid
                    },
                    0,
                )
                .is_err()
        );
        assert_eq!(gpu.launch_count(), 0);
        kernel.launch(&gpu, plan, valid, 0).unwrap();
        assert_eq!(gpu.launch_count(), 1);
    }

    const KDA_CUDA: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../kernels/gb10/glm5.3-flash/iq3/glm53_kda.cu"
    ));

    fn oop_fixture(
        gpu: &MockGpuBackend,
    ) -> (Glm53KdaDecodePlan, GgmlIqBuffer, Glm53KdaDecodeBuffers) {
        let plan = Glm53KdaDecodePlan::new(1, HEADS, HEAD_DIM, HEAD_DIM).unwrap();
        let at = |bytes: usize| GgmlIqBuffer {
            ptr: gpu.alloc(bytes).unwrap(),
            bytes,
        };
        let buffers = Glm53KdaDecodeBuffers {
            state_f32: at(plan.state_bytes),
            query_bf16: at(plan.vector_bytes),
            key_bf16: at(plan.vector_bytes),
            value_bf16: at(plan.vector_bytes),
            log_decay_f32: at(plan.decay_bytes),
            beta_bf16: at(plan.beta_bytes),
            output_bf16: at(plan.vector_bytes),
        };
        (plan, at(plan.state_bytes), buffers)
    }

    #[test]
    fn out_of_place_decode_launches_once_and_refuses_a_short_source() {
        let gpu = MockGpuBackend::new();
        let kernel = Glm53KdaDecodeKernel::load(&gpu).unwrap();
        let (plan, state_in, buffers) = oop_fixture(&gpu);
        kernel.launch_oop(&gpu, plan, state_in, buffers, 7).unwrap();
        assert_eq!(gpu.launch_count(), 1);
        // In place (source == destination) is admitted: the one-row walk uses it.
        kernel
            .launch_oop(&gpu, plan, buffers.state_f32, buffers, 7)
            .unwrap();
        assert_eq!(gpu.launch_count(), 2);
        let short = GgmlIqBuffer {
            ptr: state_in.ptr,
            bytes: state_in.bytes - 4,
        };
        assert!(kernel.launch_oop(&gpu, plan, short, buffers, 7).is_err());
        let null = GgmlIqBuffer {
            ptr: DevicePtr::NULL,
            bytes: state_in.bytes,
        };
        assert!(kernel.launch_oop(&gpu, plan, null, buffers, 7).is_err());
        assert_eq!(gpu.launch_count(), 2);
    }

    #[test]
    fn out_of_place_decode_kernel_reads_source_once_and_admits_aliasing() {
        let body = KDA_CUDA
            .split("atlas_glm53_kda_decode_oop(")
            .nth(1)
            .expect("out-of-place decode kernel present")
            .split("extern \"C\"")
            .next()
            .unwrap();
        assert!(body.starts_with("\n        const float * state_in,\n        float * state_out,"));
        assert!(!body.contains("__restrict__ state"));
        assert!(body.contains("const float decayed = state_in[index] * decay[at];"));
        assert!(body.contains("state_out[index] = decayed;"));
        assert!(body.contains("const float updated = state_out[index] + k_values[at] * delta;"));
        assert!(!body.contains("state[index]"));
        // Same normalization, decay and update expressions as the in-place kernel.
        let in_place = KDA_CUDA
            .split("atlas_glm53_kda_decode(")
            .nth(1)
            .unwrap()
            .split("extern \"C\"")
            .next()
            .unwrap();
        for expression in [
            "(q_values[column] / q_norm) * (1.0f / sqrtf(128.0f))",
            "k_values[column] = k_values[column] / k_norm;",
            "(__bfloat162float(value[vector_base + column]) - memory) * beta_value;",
            "output[vector_base + column] = __float2bfloat16_rn(result);",
        ] {
            assert!(in_place.contains(expression) && body.contains(expression));
        }
    }

    #[test]
    fn fused_conv_save_and_advance_validate_before_launch() {
        let gpu = MockGpuBackend::new();
        let kernel = Glm53KdaDecodeKernel::load(&gpu).unwrap();
        let aligned = |bytes: usize| {
            let ptr = gpu.alloc(bytes + 16).unwrap();
            GgmlIqBuffer {
                ptr: DevicePtr((ptr.0 + 15) & !15),
                bytes,
            }
        };
        let rows = 5u32;
        let plane = rows as usize * QKV_DIM as usize * 2;
        let state = (CONV_STREAMS as usize) * (QKV_DIM as usize) * (CONV_KERNEL as usize) * 4;
        let saved = [aligned(plane), aligned(plane), aligned(plane)];
        let conv_bufs = Glm53KdaConvFusedSaveBuffers {
            combined_qkv_bf16: aligned(3 * plane),
            conv_weight_f32: aligned(state),
            persistent_state_f32: aligned(state),
            staged_state_f32: aligned(state),
            q_output_bf16: aligned(plane),
            k_output_bf16: aligned(plane),
            v_output_bf16: aligned(plane),
            saved_inputs: Some(saved),
        };
        assert!(
            kernel
                .launch_conv_fused_save(&gpu, 0, conv_bufs, 7)
                .is_err()
        );
        assert!(
            kernel
                .launch_conv_fused_save(
                    &gpu,
                    rows,
                    Glm53KdaConvFusedSaveBuffers {
                        combined_qkv_bf16: GgmlIqBuffer {
                            ptr: conv_bufs.combined_qkv_bf16.ptr,
                            bytes: 3 * plane - 2,
                        },
                        ..conv_bufs
                    },
                    7,
                )
                .is_err()
        );
        assert_eq!(gpu.launch_count(), 0);
        kernel
            .launch_conv_fused_save(&gpu, rows, conv_bufs, 7)
            .unwrap();
        kernel
            .launch_conv_fused_save(
                &gpu,
                rows,
                Glm53KdaConvFusedSaveBuffers {
                    saved_inputs: None,
                    ..conv_bufs
                },
                7,
            )
            .unwrap();
        kernel
            .launch_conv_advance_state(&gpu, rows, saved, conv_bufs.persistent_state_f32, 7)
            .unwrap();
        assert_eq!(gpu.launch_count(), 3);
        assert!(
            kernel
                .launch_conv_advance_state(&gpu, 9, saved, conv_bufs.persistent_state_f32, 7)
                .is_err()
        );
        assert_eq!(gpu.launch_count(), 3);
    }

    #[test]
    fn fused_small_m_bf16_kda_launchers_validate_alignment_and_bucket_rows() {
        let gpu = MockGpuBackend::new();
        let kernel = Glm53KdaDecodeKernel::load(&gpu).unwrap();
        let aligned = |bytes: usize| {
            let ptr = gpu.alloc(bytes + 16).unwrap();
            GgmlIqBuffer {
                ptr: DevicePtr((ptr.0 + 15) & !15),
                bytes,
            }
        };
        for rows in [1u32, 5, 8] {
            let r = rows as usize;
            let fagabeta = Glm53KdaFagabetaBuffers {
                input_bf16: aligned(r * HIDDEN as usize * 2),
                w_fa_bf16: aligned(LOW_RANK as usize * HIDDEN as usize * 2),
                w_ga_bf16: aligned(LOW_RANK as usize * HIDDEN as usize * 2),
                w_beta_bf16: aligned(HEADS as usize * HIDDEN as usize * 2),
                out_fa_bf16: aligned(r * LOW_RANK as usize * 2),
                out_ga_bf16: aligned(r * LOW_RANK as usize * 2),
                out_beta_bf16: aligned(r * HEADS as usize * 2),
            };
            // Misaligned input is refused before launch.
            assert!(
                kernel
                    .launch_bf16_fagabeta(
                        &gpu,
                        rows,
                        Glm53KdaFagabetaBuffers {
                            input_bf16: GgmlIqBuffer {
                                ptr: DevicePtr(fagabeta.input_bf16.ptr.0 + 2),
                                bytes: fagabeta.input_bf16.bytes,
                            },
                            ..fagabeta
                        },
                        7,
                    )
                    .is_err()
            );
            kernel
                .launch_bf16_fagabeta(&gpu, rows, fagabeta, 7)
                .unwrap();

            let fb_forget = Glm53KdaFbForgetBuffers {
                fa_bf16: fagabeta.out_fa_bf16,
                w_fb_bf16: aligned(QKV_DIM as usize * LOW_RANK as usize * 2),
                dt_bias_f32: aligned(QKV_DIM as usize * 4),
                a_log_f32: aligned(HEADS as usize * 4),
                log_decay_f32: aligned(r * QKV_DIM as usize * 4),
            };
            kernel
                .launch_bf16_fb_forget(&gpu, rows, fb_forget, 7)
                .unwrap();

            let gb_norm = Glm53KdaGbGatedNormBuffers {
                ga_bf16: fagabeta.out_ga_bf16,
                w_gb_bf16: aligned(QKV_DIM as usize * LOW_RANK as usize * 2),
                recurrent_out_bf16: aligned(r * QKV_DIM as usize * 2),
                norm_weight_f32: aligned(HEAD_DIM as usize * 4),
                gated_bf16: aligned(r * QKV_DIM as usize * 2),
            };
            kernel
                .launch_bf16_gb_gated_norm(&gpu, rows, gb_norm, 7)
                .unwrap();
        }
        assert_eq!(gpu.launch_count(), 9);
    }
}
