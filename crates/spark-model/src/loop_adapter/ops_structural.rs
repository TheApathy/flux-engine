// SPDX-License-Identifier: AGPL-3.0-only

//! Structural cross-pass FFI wrappers (`HCWorkspaceEntry`, `HCCrossPassMixer`,
//! `dflash_bridges`, `LoopCD-Hidden`, and `LoopCD-Logits`) around `csrc/loop_adapter_ops.cu`.

#[cfg(not(atlas_loop_ops))]
use anyhow::bail;
use anyhow::{Context, Result, ensure};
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
    ensure!(
        entry.rank > 0 && entry.rank <= scratch.max_rank,
        "workspace_entry rank={} out of range 1..={}",
        entry.rank,
        scratch.max_rank
    );
    ensure!(
        hidden_size > 0 && hc_count > 0,
        "workspace_entry requires hidden_size > 0 and hc_count > 0 (got {hidden_size}, {hc_count})"
    );
    ensure!(
        !m_prev.is_null()
            && !anchor.is_null()
            && !x_out.is_null()
            && !entry.norm_s_f32.is_null()
            && !entry.norm_a_f32.is_null()
            && !entry.entry_a_f32.is_null()
            && !entry.entry_b_f32.is_null()
            && !scratch.cat_8h_bf16.is_null()
            && !scratch.tmp_rank_f32.is_null(),
        "workspace_entry received null device pointer"
    );
    let rows_u32 = u32::try_from(rows).context("workspace_entry rows exceeds u32")?;
    let hidden_u32 =
        u32::try_from(hidden_size).context("workspace_entry hidden_size exceeds u32")?;
    let hc_u32 = u32::try_from(hc_count).context("workspace_entry hc_count exceeds u32")?;
    ensure!(
        hc_u32 <= 65_535,
        "workspace_entry hc_count={hc_u32} exceeds CUDA gridDim.y limit"
    );
    let width = hc_count
        .checked_mul(hidden_size)
        .context("workspace_entry width overflow")?;
    let two_width = width
        .checked_mul(2)
        .context("workspace_entry 2*width overflow")?;
    let _ = u32::try_from(two_width).context("workspace_entry 2*width exceeds u32")?;
    if rows == 0 {
        return Ok(());
    }
    #[cfg(atlas_loop_ops)]
    {
        // SAFETY: All pointers are validated non-null and sized for `rows <= max_rows`, `rank <= max_rank`.
        let rc = unsafe {
            atlas_loop_workspace_entry_prep_bf16(
                m_prev.0 as *const core::ffi::c_void,
                anchor.0 as *const core::ffi::c_void,
                entry.norm_s_f32.0 as *const f32,
                entry.norm_a_f32.0 as *const f32,
                scratch.cat_8h_bf16.0 as *mut core::ffi::c_void,
                x_out.0 as *mut core::ffi::c_void,
                rows_u32,
                hidden_u32,
                hc_u32,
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
            two_width,
            width,
            entry.rank,
            two_width,
            width,
            gm_eff,
            stream,
        )
    }
    #[cfg(not(atlas_loop_ops))]
    {
        let _ = (
            rows_u32, hidden_u32, hc_u32, width, two_width, gs_eff, gm_eff, stream,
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
    ensure!(
        mixer.rank > 0 && mixer.rank <= scratch.max_rank,
        "cross_pass_mixer rank={} out of range 1..={}",
        mixer.rank,
        scratch.max_rank
    );
    ensure!(
        hidden_size > 0 && hc_count > 0,
        "cross_pass_mixer requires hidden_size > 0 and hc_count > 0 (got {hidden_size}, {hc_count})"
    );
    ensure!(
        !m_prev.is_null()
            && !x_inout.is_null()
            && !mixer.norm_f32.is_null()
            && !mixer.mix_a_f32.is_null()
            && !mixer.mix_b_f32.is_null()
            && !scratch.cat_8h_bf16.is_null()
            && !scratch.tmp_rank_f32.is_null(),
        "cross_pass_mixer received null device pointer"
    );
    let rows_u32 = u32::try_from(rows).context("cross_pass_mixer rows exceeds u32")?;
    let hidden_u32 =
        u32::try_from(hidden_size).context("cross_pass_mixer hidden_size exceeds u32")?;
    let hc_u32 = u32::try_from(hc_count).context("cross_pass_mixer hc_count exceeds u32")?;
    ensure!(
        hc_u32 <= 65_535,
        "cross_pass_mixer hc_count={hc_u32} exceeds CUDA gridDim.y limit"
    );
    let width = hc_count
        .checked_mul(hidden_size)
        .context("cross_pass_mixer width overflow")?;
    let _ = u32::try_from(width).context("cross_pass_mixer width exceeds u32")?;
    if rows == 0 {
        return Ok(());
    }
    #[cfg(atlas_loop_ops)]
    {
        // SAFETY: `scratch.cat_8h_bf16` covers `8*H >= 4*H` per row and pointers are non-null.
        let rc = unsafe {
            atlas_loop_cross_pass_mixer_prep_bf16(
                m_prev.0 as *const core::ffi::c_void,
                mixer.norm_f32.0 as *const f32,
                scratch.cat_8h_bf16.0 as *mut core::ffi::c_void,
                x_inout.0 as *mut core::ffi::c_void,
                rows_u32,
                hidden_u32,
                hc_u32,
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
        let _ = (rows_u32, hidden_u32, hc_u32, width, dk_eff, g_eff, stream);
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
    ensure!(
        bridge.rank > 0 && bridge.rank <= scratch.max_rank,
        "dflash_bridge rank={} out of range 1..={}",
        bridge.rank,
        scratch.max_rank
    );
    ensure!(hidden_size > 0, "dflash_bridge requires hidden_size > 0");
    ensure!(
        !tap_bf16.is_null()
            && !bridge.norm_f32.is_null()
            && !bridge.proj_a_f32.is_null()
            && !bridge.proj_b_f32.is_null()
            && !scratch.cat_8h_bf16.is_null()
            && !scratch.tmp_rank_f32.is_null(),
        "dflash_bridge received null device pointer"
    );
    let rows_u32 = u32::try_from(rows).context("dflash_bridge rows exceeds u32")?;
    let hidden_u32 = u32::try_from(hidden_size).context("dflash_bridge hidden_size exceeds u32")?;
    if rows == 0 {
        return Ok(());
    }
    #[cfg(atlas_loop_ops)]
    {
        // SAFETY: `scratch.cat_8h_bf16` holds `[rows, 8*H] >= [rows, H]` and `tmp_rank_f32` covers `rows * bridge.rank`.
        let rc = unsafe {
            atlas_loop_dflash_bridge_norm_bf16(
                tap_bf16.0 as *const core::ffi::c_void,
                bridge.norm_f32.0 as *const f32,
                scratch.cat_8h_bf16.0 as *mut core::ffi::c_void,
                rows_u32,
                hidden_u32,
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
        let _ = (rows_u32, hidden_u32, stream);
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
    ensure!(
        omega.is_finite(),
        "run_loop_cd_hidden received non-finite omega={omega}"
    );
    if rows == 0 || omega == 0.0 {
        return Ok(());
    }
    ensure!(
        !hidden_bf16.is_null() && !ref_bf16.is_null(),
        "run_loop_cd_hidden received null device pointer"
    );
    ensure!(width > 0, "run_loop_cd_hidden requires width > 0");
    let rows_u32 = u32::try_from(rows).context("run_loop_cd_hidden rows exceeds u32")?;
    let width_u32 = u32::try_from(width).context("run_loop_cd_hidden width exceeds u32")?;
    #[cfg(atlas_loop_ops)]
    {
        // SAFETY: Both `hidden_bf16` and `ref_bf16` are validated non-null and hold `rows * width` BF16 elements.
        let rc = unsafe {
            atlas_loop_cd_hidden_bf16(
                hidden_bf16.0 as *mut core::ffi::c_void,
                ref_bf16.0 as *const core::ffi::c_void,
                rows_u32,
                width_u32,
                omega,
                u32::from(rms_match),
                stream,
            )
        };
        check_cuda(rc, "atlas_loop_cd_hidden_bf16")
    }
    #[cfg(not(atlas_loop_ops))]
    {
        let _ = (rows_u32, width_u32, rms_match, stream);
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
    ensure!(
        omega.is_finite(),
        "run_loop_cd_logits received non-finite omega={omega}"
    );
    if n_elems == 0 || omega == 0.0 {
        return Ok(());
    }
    ensure!(
        !logits_bf16.is_null() && !ref_bf16.is_null(),
        "run_loop_cd_logits received null device pointer"
    );
    let n_u32 = u32::try_from(n_elems).context("run_loop_cd_logits n_elems exceeds u32")?;
    let _ = n_u32
        .checked_add(255)
        .context("run_loop_cd_logits n_elems + 255 overflows u32")?;
    #[cfg(atlas_loop_ops)]
    {
        // SAFETY: `logits_bf16` and `ref_bf16` are non-null and each hold `n_elems` BF16 elements.
        let rc = unsafe {
            atlas_loop_cd_logits_bf16(
                logits_bf16.0 as *mut core::ffi::c_void,
                ref_bf16.0 as *const core::ffi::c_void,
                n_u32,
                omega,
                stream,
            )
        };
        check_cuda(rc, "atlas_loop_cd_logits_bf16")
    }
    #[cfg(not(atlas_loop_ops))]
    {
        let _ = (n_u32, stream);
        bail!("loop adapter CUDA kernels require a CUDA build")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_scratch(max_rows: usize, max_rank: usize) -> LoopScratch {
        let p = DevicePtr(0x1000);
        LoopScratch {
            max_rows,
            max_rank,
            anchor_4h_bf16: p,
            m0_4h_bf16: p,
            m_prev_4h_bf16: p,
            m_penult_4h_bf16: p,
            cat_8h_bf16: p,
            tmp_rank_f32: p,
            ref_logits_bf16: p,
        }
    }

    #[test]
    fn dflash_bridge_rejects_rank_above_scratch_max_rank_zero_rank_and_nulls() {
        let p = DevicePtr(0x1000);
        let scratch = dummy_scratch(32, 64);
        let over_rank = DflashBridgeWeights {
            norm_f32: p,
            proj_a_f32: p,
            proj_b_f32: p,
            rank: 192,
        };
        assert!(run_dflash_bridge(&over_rank, &scratch, p, 32, 256, 0).is_err());

        let zero_rank = DflashBridgeWeights {
            norm_f32: p,
            proj_a_f32: p,
            proj_b_f32: p,
            rank: 0,
        };
        assert!(run_dflash_bridge(&zero_rank, &scratch, p, 1, 256, 0).is_err());

        let ok_bridge = DflashBridgeWeights {
            norm_f32: p,
            proj_a_f32: p,
            proj_b_f32: p,
            rank: 64,
        };
        assert!(run_dflash_bridge(&ok_bridge, &scratch, DevicePtr::NULL, 1, 256, 0).is_err());
        assert!(run_dflash_bridge(&ok_bridge, &scratch, p, 1, 0, 0).is_err());
        assert!(run_dflash_bridge(&ok_bridge, &scratch, p, 33, 256, 0).is_err());
        assert!(run_loop_cd_hidden(DevicePtr::NULL, p, 1, 16, 0.5, false, 0).is_err());
        assert!(run_loop_cd_hidden(p, p, 1, 0, 0.5, false, 0).is_err());
        assert!(run_loop_cd_logits(DevicePtr::NULL, p, 16, 0.5, 0).is_err());
    }
}
