// SPDX-License-Identifier: AGPL-3.0-only

//! Structural cross-pass FFI wrappers (`HCWorkspaceEntry`, `HCCrossPassMixer`,
//! `dflash_bridges`, `LoopCD-Hidden`, and `LoopCD-Logits`) around `csrc/loop_adapter_ops.cu`.

use anyhow::{Result, ensure};
#[cfg(not(atlas_loop_ops))]
use anyhow::bail;
use spark_runtime::gpu::DevicePtr;

#[cfg(atlas_loop_ops)]
use super::ops::{check_cuda, launch_low_rank_add};
use super::{CrossPassMixerWeights, DflashBridgeWeights, LoopScratch, WorkspaceEntryWeights};

#[cfg(atlas_loop_ops)]
unsafe extern "C" {
    fn atlas_loop_workspace_entry_prep_bf16(
        m_prev_bf16: *const core::ffi::c_void,
        anchor_bf16: *const core::ffi::c_void,
        norm_s_f32: *const f32,
        norm_a_f32: *const f32,
        cat_out_bf16: *mut core::ffi::c_void,
        x_out_bf16: *mut core::ffi::c_void,
        rows: u32,
        hidden_size: u32,
        hc_count: u32,
        gs_eff: f32,
        eps: f32,
        stream: u64,
    ) -> i32;

    fn atlas_loop_cross_pass_mixer_prep_bf16(
        m_prev_bf16: *const core::ffi::c_void,
        norm_f32: *const f32,
        u_out_bf16: *mut core::ffi::c_void,
        x_inout_bf16: *mut core::ffi::c_void,
        rows: u32,
        hidden_size: u32,
        hc_count: u32,
        dk_eff: f32,
        eps: f32,
        stream: u64,
    ) -> i32;

    fn atlas_loop_dflash_bridge_norm_bf16(
        tap_bf16: *const core::ffi::c_void,
        norm_f32: *const f32,
        u_out_bf16: *mut core::ffi::c_void,
        rows: u32,
        hidden_size: u32,
        eps: f32,
        stream: u64,
    ) -> i32;

    fn atlas_loop_cd_hidden_bf16(
        hidden_bf16: *mut core::ffi::c_void,
        ref_bf16: *const core::ffi::c_void,
        rows: u32,
        width: u32,
        omega: f32,
        rms_match: u32,
        stream: u64,
    ) -> i32;

    fn atlas_loop_cd_logits_bf16(
        logits_bf16: *mut core::ffi::c_void,
        ref_bf16: *const core::ffi::c_void,
        n_elems: u32,
        omega: f32,
        stream: u64,
    ) -> i32;
}

/// Execute `HCWorkspaceEntry` (`(m_prev, anchor) -> x_out [rows, 4*H]`).
#[allow(clippy::too_many_arguments)]
pub fn run_workspace_entry(
    entry: &WorkspaceEntryWeights,
    scratch: &LoopScratch,
    m_prev: DevicePtr,
    anchor: DevicePtr,
    x_out: DevicePtr,
    rows: usize,
    hidden_size: usize,
    hc_count: usize,
    gs_eff: f32,
    gm_eff: f32,
    stream: u64,
) -> Result<()> {
    ensure!(
        rows <= scratch.max_rows,
        "workspace_entry rows={rows} exceeds scratch {}",
        scratch.max_rows
    );
    #[cfg(atlas_loop_ops)]
    {
        let width = hc_count * hidden_size;
        // SAFETY: All pointers are allocated in `LoopScratch` and `WorkspaceEntryWeights` for `rows <= max_rows`.
        let rc = unsafe {
            atlas_loop_workspace_entry_prep_bf16(
                m_prev.0 as *const core::ffi::c_void,
                anchor.0 as *const core::ffi::c_void,
                entry.norm_s_f32.0 as *const f32,
                entry.norm_a_f32.0 as *const f32,
                scratch.cat_8h_bf16.0 as *mut core::ffi::c_void,
                x_out.0 as *mut core::ffi::c_void,
                rows as u32,
                hidden_size as u32,
                hc_count as u32,
                gs_eff,
                1e-6,
                stream,
            )
        };
        check_cuda(rc, "atlas_loop_workspace_entry_prep_bf16")?;
        launch_low_rank_add(
            scratch.cat_8h_bf16,
            entry.entry_a_f32,
            entry.entry_b_f32,
            scratch.tmp_rank_f32,
            x_out,
            rows,
            2 * width,
            width,
            entry.rank,
            2 * width,
            width,
            gm_eff,
            stream,
        )
    }
    #[cfg(not(atlas_loop_ops))]
    {
        let _ = (
            entry,
            m_prev,
            anchor,
            x_out,
            hidden_size,
            hc_count,
            gs_eff,
            gm_eff,
            stream,
        );
        bail!("loop adapter CUDA kernels require a CUDA build")
    }
}

/// Execute `HCCrossPassMixer` (`(x_inout, m_prev) -> x_inout [rows, 4*H]`).
#[allow(clippy::too_many_arguments)]
pub fn run_cross_pass_mixer(
    mixer: &CrossPassMixerWeights,
    scratch: &LoopScratch,
    m_prev: DevicePtr,
    x_inout: DevicePtr,
    rows: usize,
    hidden_size: usize,
    hc_count: usize,
    dk_eff: f32,
    g_eff: f32,
    stream: u64,
) -> Result<()> {
    ensure!(
        rows <= scratch.max_rows,
        "cross_pass_mixer rows={rows} exceeds scratch {}",
        scratch.max_rows
    );
    #[cfg(atlas_loop_ops)]
    {
        let width = hc_count * hidden_size;
        // SAFETY: `scratch.cat_8h_bf16` covers `8*H >= 4*H` per row for `u_out_bf16`.
        let rc = unsafe {
            atlas_loop_cross_pass_mixer_prep_bf16(
                m_prev.0 as *const core::ffi::c_void,
                mixer.norm_f32.0 as *const f32,
                scratch.cat_8h_bf16.0 as *mut core::ffi::c_void,
                x_inout.0 as *mut core::ffi::c_void,
                rows as u32,
                hidden_size as u32,
                hc_count as u32,
                dk_eff,
                1e-6,
                stream,
            )
        };
        check_cuda(rc, "atlas_loop_cross_pass_mixer_prep_bf16")?;
        launch_low_rank_add(
            scratch.cat_8h_bf16,
            mixer.mix_a_f32,
            mixer.mix_b_f32,
            scratch.tmp_rank_f32,
            x_inout,
            rows,
            width,
            width,
            mixer.rank,
            width,
            width,
            g_eff,
            stream,
        )
    }
    #[cfg(not(atlas_loop_ops))]
    {
        let _ = (
            mixer,
            m_prev,
            x_inout,
            hidden_size,
            hc_count,
            dk_eff,
            g_eff,
            stream,
        );
        bail!("loop adapter CUDA kernels require a CUDA build")
    }
}

/// Apply `dflash_bridges.layer_{lid}` (`tap += (RMSNorm(tap) @ proj_a^T) @ proj_b^T`) in-place on `tap_bf16 [rows, H]`.
pub fn run_dflash_bridge(
    bridge: &DflashBridgeWeights,
    scratch: &LoopScratch,
    tap_bf16: DevicePtr,
    rows: usize,
    hidden_size: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        rows <= scratch.max_rows,
        "dflash_bridge rows={rows} exceeds scratch {}",
        scratch.max_rows
    );
    #[cfg(atlas_loop_ops)]
    {
        // SAFETY: `scratch.cat_8h_bf16` holds `[rows, 8*H] >= [rows, H]` BF16 elements.
        let rc = unsafe {
            atlas_loop_dflash_bridge_norm_bf16(
                tap_bf16.0 as *const core::ffi::c_void,
                bridge.norm_f32.0 as *const f32,
                scratch.cat_8h_bf16.0 as *mut core::ffi::c_void,
                rows as u32,
                hidden_size as u32,
                1e-5,
                stream,
            )
        };
        check_cuda(rc, "atlas_loop_dflash_bridge_norm_bf16")?;
        launch_low_rank_add(
            scratch.cat_8h_bf16,
            bridge.proj_a_f32,
            bridge.proj_b_f32,
            scratch.tmp_rank_f32,
            tap_bf16,
            rows,
            hidden_size,
            hidden_size,
            bridge.rank,
            hidden_size,
            hidden_size,
            1.0,
            stream,
        )
    }
    #[cfg(not(atlas_loop_ops))]
    {
        let _ = (bridge, tap_bf16, hidden_size, stream);
        bail!("loop adapter CUDA kernels require a CUDA build")
    }
}

/// Apply `LoopCD-Hidden` in-place on `hidden_bf16 [rows, width]`.
pub fn run_loop_cd_hidden(
    hidden_bf16: DevicePtr,
    ref_bf16: DevicePtr,
    rows: usize,
    width: usize,
    omega: f32,
    rms_match: bool,
    stream: u64,
) -> Result<()> {
    if rows == 0 || omega == 0.0 {
        return Ok(());
    }
    #[cfg(atlas_loop_ops)]
    {
        // SAFETY: Both `hidden_bf16` and `ref_bf16` hold `rows * width` BF16 elements.
        let rc = unsafe {
            atlas_loop_cd_hidden_bf16(
                hidden_bf16.0 as *mut core::ffi::c_void,
                ref_bf16.0 as *const core::ffi::c_void,
                rows as u32,
                width as u32,
                omega,
                u32::from(rms_match),
                stream,
            )
        };
        check_cuda(rc, "atlas_loop_cd_hidden_bf16")
    }
    #[cfg(not(atlas_loop_ops))]
    {
        let _ = (hidden_bf16, ref_bf16, width, rms_match, stream);
        bail!("loop adapter CUDA kernels require a CUDA build")
    }
}

/// Apply `LoopCD` logit contrast `(1 + omega) * logits - omega * ref_logits` in-place on BF16 logits.
pub fn run_loop_cd_logits(
    logits_bf16: DevicePtr,
    ref_bf16: DevicePtr,
    n_elems: usize,
    omega: f32,
    stream: u64,
) -> Result<()> {
    if n_elems == 0 || omega == 0.0 {
        return Ok(());
    }
    #[cfg(atlas_loop_ops)]
    {
        // SAFETY: `logits_bf16` and `ref_bf16` each hold `n_elems` BF16 elements.
        let rc = unsafe {
            atlas_loop_cd_logits_bf16(
                logits_bf16.0 as *mut core::ffi::c_void,
                ref_bf16.0 as *const core::ffi::c_void,
                n_elems as u32,
                omega,
                stream,
            )
        };
        check_cuda(rc, "atlas_loop_cd_logits_bf16")
    }
    #[cfg(not(atlas_loop_ops))]
    {
        let _ = (logits_bf16, ref_bf16, stream);
        bail!("loop adapter CUDA kernels require a CUDA build")
    }
}
