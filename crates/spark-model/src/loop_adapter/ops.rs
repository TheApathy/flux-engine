// SPDX-License-Identifier: AGPL-3.0-only

//! Low-rank LoRA FFI bindings and per-component methods around `csrc/loop_adapter_ops.cu`
//! for `Looped-Qwen3.8-Flash-Next` (`Issue #18`).

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::DevicePtr;

pub use super::ops_structural::{
    run_cross_pass_mixer, run_dflash_bridge, run_loop_cd_hidden, run_loop_cd_logits,
    run_workspace_entry,
};
use super::{AttnPassLora, MoePassLora, PassLoraPair, SsmPassLora};

#[cfg(atlas_loop_ops)]
unsafe extern "C" {
    fn atlas_loop_proj_down_f32(
        x_bf16: *const core::ffi::c_void,
        a_f32: *const f32,
        tmp_f32: *mut f32,
        rows: u32,
        k_dim: u32,
        rank: u32,
        in_stride: u32,
        stream: u64,
    ) -> i32;

    fn atlas_loop_proj_up_add_bf16(
        tmp_f32: *const f32,
        b_f32: *const f32,
        out_bf16: *mut core::ffi::c_void,
        rows: u32,
        out_dim: u32,
        rank: u32,
        out_stride: u32,
        alpha: f32,
        stream: u64,
    ) -> i32;
}

#[cfg(atlas_loop_ops)]
pub(super) fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        bail!("{op} failed with CUDA runtime error {code}");
    }
}

fn check_tmp_capacity(rows: usize, rank: usize, tmp_f32_elems: usize, op: &str) -> Result<()> {
    let needed = rows
        .checked_mul(rank)
        .with_context(|| format!("{op}: rows={rows} * rank={rank} overflow"))?;
    ensure!(
        needed <= tmp_f32_elems,
        "{op}: rows*rank ({needed}) exceeds tmp_rank_f32 capacity ({tmp_f32_elems})"
    );
    Ok(())
}

/// Launch `out[rows, out_stride] += alpha * ((x[rows, in_stride] @ a^T) @ b^T)`.
///
/// # Errors
/// Fails if device pointers are null, dimensions are zero/overflow `u32`, CUDA is
/// unavailable, or the launch returns an error.
#[allow(clippy::too_many_arguments)]
pub fn launch_low_rank_add(
    x_bf16: DevicePtr,
    a_f32: DevicePtr,
    b_f32: DevicePtr,
    tmp_f32: DevicePtr,
    out_bf16: DevicePtr,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    in_stride: usize,
    out_stride: usize,
    alpha: f32,
    stream: u64,
) -> Result<()> {
    ensure!(
        alpha.is_finite(),
        "launch_low_rank_add received non-finite alpha={alpha}"
    );
    if rows == 0 || alpha == 0.0 {
        return Ok(());
    }
    ensure!(
        !x_bf16.is_null()
            && !a_f32.is_null()
            && !b_f32.is_null()
            && !tmp_f32.is_null()
            && !out_bf16.is_null(),
        "launch_low_rank_add received null device pointer"
    );
    ensure!(
        in_dim > 0 && out_dim > 0 && rank > 0,
        "launch_low_rank_add requires positive dimensions (in_dim={in_dim}, out_dim={out_dim}, rank={rank})"
    );
    ensure!(
        in_stride >= in_dim && out_stride >= out_dim,
        "launch_low_rank_add stride smaller than dim (in_stride={in_stride} < {in_dim} or out_stride={out_stride} < {out_dim})"
    );
    let rows_u32 = u32::try_from(rows).context("launch_low_rank_add rows exceeds u32")?;
    ensure!(
        rows_u32 <= 65_535,
        "launch_low_rank_add rows={rows_u32} exceeds CUDA gridDim.y limit 65535"
    );
    let in_dim_u32 = u32::try_from(in_dim).context("launch_low_rank_add in_dim exceeds u32")?;
    let out_dim_u32 = u32::try_from(out_dim).context("launch_low_rank_add out_dim exceeds u32")?;
    let rank_u32 = u32::try_from(rank).context("launch_low_rank_add rank exceeds u32")?;
    let in_stride_u32 =
        u32::try_from(in_stride).context("launch_low_rank_add in_stride exceeds u32")?;
    let out_stride_u32 =
        u32::try_from(out_stride).context("launch_low_rank_add out_stride exceeds u32")?;
    let warps_u32 = rows_u32
        .checked_mul(rank_u32)
        .and_then(|w| w.checked_add(7))
        .context("launch_low_rank_add rows * rank overflows u32")?;
    let _ = warps_u32;
    let _ = out_dim_u32
        .checked_add(255)
        .context("launch_low_rank_add out_dim + 255 overflows u32")?;
    #[cfg(atlas_loop_ops)]
    {
        // SAFETY: All device pointers are validated non-null and dimensions fit u32 launch grids.
        let rc1 = unsafe {
            atlas_loop_proj_down_f32(
                x_bf16.0 as *const core::ffi::c_void,
                a_f32.0 as *const f32,
                tmp_f32.0 as *mut f32,
                rows_u32,
                in_dim_u32,
                rank_u32,
                in_stride_u32,
                stream,
            )
        };
        check_cuda(rc1, "atlas_loop_proj_down_f32")?;
        // SAFETY: `tmp_f32`, `b_f32`, and `out_bf16` cover `rows * rank`, `out_dim * rank`, and `rows * out_stride`.
        let rc2 = unsafe {
            atlas_loop_proj_up_add_bf16(
                tmp_f32.0 as *const f32,
                b_f32.0 as *const f32,
                out_bf16.0 as *mut core::ffi::c_void,
                rows_u32,
                out_dim_u32,
                rank_u32,
                out_stride_u32,
                alpha,
                stream,
            )
        };
        check_cuda(rc2, "atlas_loop_proj_up_add_bf16")
    }
    #[cfg(not(atlas_loop_ops))]
    {
        let _ = (
            rows_u32,
            in_dim_u32,
            out_dim_u32,
            rank_u32,
            in_stride_u32,
            out_stride_u32,
            stream,
        );
        bail!("loop adapter CUDA kernels require a CUDA build")
    }
}

impl PassLoraPair {
    /// Add pre-folded LoRA contribution onto `out_bf16` with arbitrary input/output row strides.
    pub fn add_strided(
        &self,
        x_bf16: DevicePtr,
        out_bf16: DevicePtr,
        tmp_f32: DevicePtr,
        rows: usize,
        in_stride: usize,
        out_stride: usize,
        stream: u64,
    ) -> Result<()> {
        launch_low_rank_add(
            x_bf16,
            self.a_f32,
            self.b_eff_f32,
            tmp_f32,
            out_bf16,
            rows,
            self.in_dim,
            self.out_dim,
            self.rank,
            in_stride,
            out_stride,
            1.0,
            stream,
        )
    }

    /// Add pre-folded LoRA contribution onto contiguous `[rows, out_dim]` BF16 buffer.
    pub fn add_contiguous(
        &self,
        x_bf16: DevicePtr,
        out_bf16: DevicePtr,
        tmp_f32: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        self.add_strided(
            x_bf16,
            out_bf16,
            tmp_f32,
            rows,
            self.in_dim,
            self.out_dim,
            stream,
        )
    }
}

impl SsmPassLora {
    /// Add `in_proj_qkv` (`[0..qkv_dim]`) and `in_proj_z` (`[qkv_dim..qkvz_dim]`) onto sequential `deinterleaved`.
    pub fn add_qkvz(
        &self,
        x_bf16: DevicePtr,
        deinterleaved: DevicePtr,
        rows: usize,
        qkv_dim: usize,
        qkvz_dim: usize,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref qkv) = self.qkv {
            check_tmp_capacity(rows, qkv.rank, self.tmp_f32_elems, "SsmPassLora::add_qkv")?;
            qkv.add_strided(
                x_bf16,
                deinterleaved,
                self.tmp_f32,
                rows,
                qkv.in_dim,
                qkvz_dim,
                stream,
            )?;
        }
        if let Some(ref z) = self.z {
            check_tmp_capacity(rows, z.rank, self.tmp_f32_elems, "SsmPassLora::add_z")?;
            let qkv_bytes = qkv_dim
                .checked_mul(2)
                .context("SsmPassLora::add_qkvz offset overflow")?;
            z.add_strided(
                x_bf16,
                deinterleaved.offset(qkv_bytes),
                self.tmp_f32,
                rows,
                z.in_dim,
                qkvz_dim,
                stream,
            )?;
        }
        Ok(())
    }

    /// Add `out_proj` LoRA onto contiguous `out_bf16 [rows, hidden_size]`.
    pub fn add_out(
        &self,
        normed_out: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref o) = self.out_proj {
            check_tmp_capacity(rows, o.rank, self.tmp_f32_elems, "SsmPassLora::add_out")?;
            o.add_contiguous(normed_out, out_bf16, self.tmp_f32, rows, stream)?;
        }
        Ok(())
    }
}

impl AttnPassLora {
    /// Add `q_proj` (planar `[Q|Gate]`) onto `q_out`.
    pub fn add_q(
        &self,
        normed: DevicePtr,
        q_out: DevicePtr,
        rows: usize,
        out_stride: usize,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref q) = self.q {
            check_tmp_capacity(rows, q.rank, self.tmp_f32_elems, "AttnPassLora::add_q")?;
            q.add_strided(
                normed,
                q_out,
                self.tmp_f32,
                rows,
                q.in_dim,
                out_stride,
                stream,
            )?;
        }
        Ok(())
    }

    /// Add `k_proj` and `v_proj` onto separate contiguous `k_out` / `v_out` buffers.
    pub fn add_kv(
        &self,
        normed: DevicePtr,
        k_out: DevicePtr,
        v_out: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref k) = self.k {
            check_tmp_capacity(rows, k.rank, self.tmp_f32_elems, "AttnPassLora::add_k")?;
            k.add_contiguous(normed, k_out, self.tmp_f32, rows, stream)?;
        }
        if let Some(ref v) = self.v {
            check_tmp_capacity(rows, v.rank, self.tmp_f32_elems, "AttnPassLora::add_v")?;
            v.add_contiguous(normed, v_out, self.tmp_f32, rows, stream)?;
        }
        Ok(())
    }

    /// Add `q_proj`, `k_proj`, and `v_proj` onto packed strided `qkv [rows, row_stride]`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_strided_qkv(
        &self,
        normed: DevicePtr,
        qkv: DevicePtr,
        rows: usize,
        q_proj_dim: usize,
        kv_dim: usize,
        row_stride: usize,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref q) = self.q {
            check_tmp_capacity(
                rows,
                q.rank,
                self.tmp_f32_elems,
                "AttnPassLora::add_strided_q",
            )?;
            q.add_strided(
                normed,
                qkv,
                self.tmp_f32,
                rows,
                q.in_dim,
                row_stride,
                stream,
            )?;
        }
        if let Some(ref k) = self.k {
            check_tmp_capacity(
                rows,
                k.rank,
                self.tmp_f32_elems,
                "AttnPassLora::add_strided_k",
            )?;
            let k_off = q_proj_dim
                .checked_mul(2)
                .context("AttnPassLora::add_strided_qkv k offset overflow")?;
            k.add_strided(
                normed,
                qkv.offset(k_off),
                self.tmp_f32,
                rows,
                k.in_dim,
                row_stride,
                stream,
            )?;
        }
        if let Some(ref v) = self.v {
            check_tmp_capacity(
                rows,
                v.rank,
                self.tmp_f32_elems,
                "AttnPassLora::add_strided_v",
            )?;
            let v_off = q_proj_dim
                .checked_add(kv_dim)
                .and_then(|d| d.checked_mul(2))
                .context("AttnPassLora::add_strided_qkv v offset overflow")?;
            v.add_strided(
                normed,
                qkv.offset(v_off),
                self.tmp_f32,
                rows,
                v.in_dim,
                row_stride,
                stream,
            )?;
        }
        Ok(())
    }

    /// Add `o_proj` LoRA onto contiguous `o_out [rows, hidden_size]`.
    pub fn add_o(
        &self,
        attn_out: DevicePtr,
        o_out: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref o) = self.o {
            check_tmp_capacity(rows, o.rank, self.tmp_f32_elems, "AttnPassLora::add_o")?;
            o.add_contiguous(attn_out, o_out, self.tmp_f32, rows, stream)?;
        }
        Ok(())
    }
}

impl MoePassLora {
    /// Add `mlp.gate` router LoRA onto `gate_logits [rows, num_experts]`.
    pub fn add_router(
        &self,
        router_in: DevicePtr,
        gate_logits: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref g) = self.router_gate {
            check_tmp_capacity(rows, g.rank, self.tmp_f32_elems, "MoePassLora::add_router")?;
            g.add_contiguous(router_in, gate_logits, self.tmp_f32, rows, stream)?;
        }
        Ok(())
    }

    /// Add `shared_expert.gate_proj` and `shared_expert.up_proj` LoRAs onto pre-SiLU buffers.
    pub fn add_shared_gate_up(
        &self,
        expert_input: DevicePtr,
        shared_gate: DevicePtr,
        shared_up: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref g) = self.shared_gate {
            check_tmp_capacity(
                rows,
                g.rank,
                self.tmp_f32_elems,
                "MoePassLora::add_shared_gate",
            )?;
            g.add_contiguous(expert_input, shared_gate, self.tmp_f32, rows, stream)?;
        }
        if let Some(ref u) = self.shared_up {
            check_tmp_capacity(
                rows,
                u.rank,
                self.tmp_f32_elems,
                "MoePassLora::add_shared_up",
            )?;
            u.add_contiguous(expert_input, shared_up, self.tmp_f32, rows, stream)?;
        }
        Ok(())
    }

    /// Add `shared_expert.down_proj` LoRA onto `shared_out` from activated `silu(gate)*up`.
    pub fn add_shared_down(
        &self,
        activated: DevicePtr,
        shared_out: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        if let Some(ref d) = self.shared_down {
            check_tmp_capacity(
                rows,
                d.rank,
                self.tmp_f32_elems,
                "MoePassLora::add_shared_down",
            )?;
            d.add_contiguous(activated, shared_out, self.tmp_f32, rows, stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_low_rank_add_rejects_invalid_dims_strides_and_overflow() {
        let p = DevicePtr(0x1000);
        assert!(launch_low_rank_add(p, p, p, p, p, 1, 0, 8, 4, 8, 8, 1.0, 0).is_err());
        assert!(launch_low_rank_add(p, p, p, p, p, 1, 8, 8, 0, 8, 8, 1.0, 0).is_err());
        assert!(launch_low_rank_add(p, p, p, p, p, 1, 8, 8, 4, 4, 8, 1.0, 0).is_err());
        assert!(launch_low_rank_add(p, p, p, p, p, 65_536, 8, 8, 4, 8, 8, 1.0, 0).is_err());
        assert!(launch_low_rank_add(p, p, p, p, p, 1, 8, 8, 4, 8, 8, f32::NAN, 0).is_err());
        assert!(check_tmp_capacity(32, 192, 32 * 64, "test").is_err());
        assert!(check_tmp_capacity(32, 64, 32 * 64, "test").is_ok());
    }
}
