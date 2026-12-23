// SPDX-License-Identifier: AGPL-3.0-only

//! Native **Tiered 3-bit Hot + 1.008-bit Cold Hadamard-32 Pass-1 + Exact BF16
//! Top-128 Refinement + Bit-Exact Gumbel/Argmax** target LM-head accelerator
//! for `Qwen4-35B-A3B` (`H=2048, V=248320`).
//!
//! Architecture & invariants:
//! - Activated by `ATLAS_QWEN4_LMHEAD_1BIT_REFINE=1` (opt-in; off by default).
//! - Requires resident BF16 `lm_head.weight` (`[V, 2048]`, `V % 128 == 0`,
//!   `final_logit_softcapping == 0.0`).
//! - Built once on GPU at model load (~8 ms, ~82 MiB index + ~4.3 MiB scratch
//!   for `1 <= M <= 64`) with **zero per-step allocations, zero host syncs,
//!   zero `copy_d2h`**, 100% CUDA-graph-capturable.
//! - Pass-1 scans all `V = 248,320` rows via persistent 240-CTA Blackwell TC
//!   `mma.m16n8k16` (`~0.38 ms`), merges global Top-128 candidates, and Pass-2
//!   computes **100% exact BF16 dot products** on all 128 candidates (`~0.03 ms`)
//!   followed by bit-exact Argmax or SplitMix64 Gumbel-Max (`top_k` / `top_p`).
//! - Full-logits callers (`fidelity` prompt echo, `M > 64`, `rejection` tail,
//!   or rows with `temperature < 0.0` / `top_k > 128`) transparently bypass to
//!   the full-vocab BF16 LM-head.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::trait_impl::device_topk::{
    GUMBEL_OUT_OFFSET, GUMBEL_POSITIONS_OFFSET, GUMBEL_SEEDS_OFFSET, GUMBEL_TEMPS_OFFSET,
    GUMBEL_TOPKS_OFFSET, GUMBEL_TOPPS_OFFSET,
};

/// Environment flag activating the tiered 3-bit/1-bit Pass-1 + exact BF16 Top-128 refine LM-head.
pub(crate) const LMHEAD_1BIT_REFINE_ENV: &str = "ATLAS_QWEN4_LMHEAD_1BIT_REFINE";
/// Optional path to a binary file of little-endian `i32` hot vocab token IDs
/// (e.g. `vocab_q4_dspark_32768.bin`). Falls back to `0..32768` + pinned XML/tool
/// tokens + last 384 special tokens when unset or absent.
pub(crate) const LMHEAD_HOT_VOCAB_FILE_ENV: &str = "ATLAS_QWEN4_LMHEAD_HOT_VOCAB_FILE";

const CUDA_MODULE: &str = "qwen4_lm_head_1bit";
/// Supported hidden sizes compiled into per-target `qwen4_lm_head_1bit.cu`
/// (`2048` for Qwen4-35B-A3B, `2560` for Qwen3.8-Flash-Next).
const SUPPORTED_HIDDEN: &[usize] = &[2048, 2560];
const CTA_GRID: u32 = 240;
const TOP_R: usize = 128;
pub(crate) const MAX_ROWS: usize = 64;
const ALIGN_BYTES: usize = 256;

/// Pinned Qwen4 XML/tool-call/delimiter token IDs always placed in the 3-bit hot tier.
const PINNED_TOOL_TOKS: &[i32] = &[
    1, 11, 14, 25, 27, 28, 29, 58, 60, 90, 92, 198, 271, 510, 1628, 15229, 15449, 15704, 79114,
    248058, 248059, 248068, 248069,
];

#[inline]
const fn align_up(offset: usize, align: usize) -> usize {
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset + (align - rem)
    }
}

/// Returns `true` when `ATLAS_QWEN4_LMHEAD_1BIT_REFINE` is explicitly enabled.
#[must_use]
pub fn enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var(LMHEAD_1BIT_REFINE_ENV)
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
    })
}

/// Disjoint hot (3-bit) and cold (1-bit) vocab partition, both multiples of 128.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VocabPartition {
    pub(crate) hot_ids: Vec<i32>,
    pub(crate) cold_ids: Vec<i32>,
}

/// Builds the disjoint hot/cold vocab partition, interleaving hot IDs across
/// 128-row tiles so every persistent CTA sees balanced hot rows.
pub(crate) fn build_hot_cold_vocab_partition(
    vocab_size: usize,
    freq_hot: &[i32],
) -> Result<VocabPartition> {
    ensure!(
        vocab_size >= 256,
        "qwen4_lm_head_1bit requires vocab_size >= 256, got {vocab_size}"
    );
    let mut is_hot = vec![false; vocab_size];
    let mut hot_ordered = Vec::with_capacity(34_000.min(vocab_size));

    {
        let mut push_hot = |gid: i32| {
            if gid >= 0 {
                let idx = gid as usize;
                if idx < vocab_size && !is_hot[idx] {
                    is_hot[idx] = true;
                    hot_ordered.push(gid);
                }
            }
        };

        if freq_hot.is_empty() {
            let fallback_n = 32_768.min(vocab_size);
            for gid in 0..fallback_n {
                push_hot(gid as i32);
            }
        } else {
            for &gid in freq_hot {
                push_hot(gid);
            }
        }
        for &gid in PINNED_TOOL_TOKS {
            push_hot(gid);
        }
        let tail_start = vocab_size.saturating_sub(384);
        for gid in tail_start..vocab_size {
            push_hot(gid as i32);
        }
    }

    let max_hot_aligned = (vocab_size / 128) * 128;
    let hot_pad_target = hot_ordered
        .len()
        .div_ceil(128)
        .saturating_mul(128)
        .max(128)
        .min(max_hot_aligned);
    for (gid, hot) in is_hot.iter_mut().enumerate() {
        if hot_ordered.len() >= hot_pad_target {
            break;
        }
        if !*hot {
            *hot = true;
            hot_ordered.push(gid as i32);
        }
    }
    hot_ordered.truncate(hot_pad_target);
    // Clear `is_hot` for any truncated tail entries if `hot_ordered` exceeded `max_hot_aligned`.
    is_hot.fill(false);
    for &gid in &hot_ordered {
        is_hot[gid as usize] = true;
    }

    let hot_total = hot_ordered.len();
    ensure!(
        hot_total.is_multiple_of(128),
        "internal error: hot_total={hot_total} not divisible by 128"
    );
    let hot_tiles = hot_total / 128;
    let mut hot_ids = vec![0i32; hot_total];
    for (idx, &gid) in hot_ordered.iter().enumerate() {
        hot_ids[(idx % hot_tiles) * 128 + (idx / hot_tiles)] = gid;
    }

    let cold_valid = vocab_size - hot_total;
    let cold_padded = cold_valid.div_ceil(128).saturating_mul(128);
    let mut cold_ids = Vec::with_capacity(cold_padded);
    for (gid, &hot) in is_hot.iter().enumerate() {
        if !hot {
            cold_ids.push(gid as i32);
        }
    }
    cold_ids.resize(cold_padded, -1);
    ensure!(
        cold_ids.len() == cold_padded && cold_padded.is_multiple_of(128),
        "internal error: cold_padded={} mismatch",
        cold_ids.len()
    );

    Ok(VocabPartition { hot_ids, cold_ids })
}

fn load_hot_vocab_file(path: &Path) -> Option<Vec<i32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 4 || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut ids = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        ids.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Some(ids)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScratchLayout {
    x_had_h2_off: usize,
    x_sc_off: usize,
    cta_top32_off: usize,
    cand_ids_off: usize,
    cand_vals_off: usize,
    margin_skip_off: usize,
    total_bytes: usize,
}

impl ScratchLayout {
    fn compute(max_rows: usize, hidden: usize) -> Self {
        let mut off = 0usize;
        let x_had_h2_off = off;
        off = align_up(off + max_rows * (hidden / 2) * 4, ALIGN_BYTES);
        let x_sc_off = off;
        off = align_up(off + max_rows * 4, ALIGN_BYTES);
        let cta_top32_off = off;
        off = align_up(off + max_rows * (CTA_GRID as usize) * 32 * 8, ALIGN_BYTES);
        let cand_ids_off = off;
        off = align_up(off + max_rows * TOP_R * 4, ALIGN_BYTES);
        let cand_vals_off = off;
        off = align_up(off + max_rows * TOP_R * 4, ALIGN_BYTES);
        let margin_skip_off = off;
        off = align_up(off + max_rows * 4, ALIGN_BYTES);
        Self {
            x_had_h2_off,
            x_sc_off,
            cta_top32_off,
            cand_ids_off,
            cand_vals_off,
            margin_skip_off,
            total_bytes: off,
        }
    }
}

/// Device layout for the tiered 3-bit hot + 1-bit cold index buffer, shared by
/// [`ensure_ready`] and [`estimated_device_bytes`] so preflight and allocation
/// use one layout calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IndexLayout {
    q3_off: usize,
    s3_off: usize,
    hot_ids_off: usize,
    q1_off: usize,
    rs1_off: usize,
    cold_ids_off: usize,
    total_bytes: usize,
}

impl IndexLayout {
    fn compute(hot_total: usize, cold_rows: usize, hidden: usize) -> Self {
        let num_sg = hidden / 128;
        let q3_bytes = (hot_total / 32) * num_sg * 3 * 32 * 16;
        let s3_bytes = (hot_total / 32) * num_sg * 32 * 4;
        let hot_ids_bytes = hot_total * 4;
        let q1_bytes = (cold_rows / 32) * num_sg * 32 * 16;
        let rs1_bytes = cold_rows * 2;
        let cold_ids_bytes = cold_rows * 4;

        let mut idx_off = 0usize;
        let q3_off = idx_off;
        idx_off = align_up(idx_off + q3_bytes, ALIGN_BYTES);
        let s3_off = idx_off;
        idx_off = align_up(idx_off + s3_bytes, ALIGN_BYTES);
        let hot_ids_off = idx_off;
        idx_off = align_up(idx_off + hot_ids_bytes, ALIGN_BYTES);
        let q1_off = idx_off;
        idx_off = align_up(idx_off + q1_bytes, ALIGN_BYTES);
        let rs1_off = idx_off;
        idx_off = align_up(idx_off + rs1_bytes, ALIGN_BYTES);
        let cold_ids_off = idx_off;
        idx_off = align_up(idx_off + cold_ids_bytes, ALIGN_BYTES);
        Self {
            q3_off,
            s3_off,
            hot_ids_off,
            q1_off,
            rs1_off,
            cold_ids_off,
            total_bytes: idx_off,
        }
    }
}

/// Pure device-memory estimate (index + verify scratch) allocated once at load
/// when `ATLAS_QWEN4_LMHEAD_1BIT_REFINE=1` is active on a supported Qwen4 head.
///
/// Shares [`IndexLayout::compute`] and [`ScratchLayout::compute`] with
/// [`ensure_ready`] using the default 32,768 + pinned + 384-tail hot partition.
/// Returns `0` when dimensions are unsupported.
#[must_use]
pub fn estimated_device_bytes(vocab_size: usize, hidden: usize) -> usize {
    if !SUPPORTED_HIDDEN.contains(&hidden) || vocab_size < 256 {
        return 0;
    }
    let Ok(part) = build_hot_cold_vocab_partition(vocab_size, &[]) else {
        return 0;
    };
    let index = IndexLayout::compute(part.hot_ids.len(), part.cold_ids.len(), hidden);
    let scratch = ScratchLayout::compute(MAX_ROWS, hidden);
    index.total_bytes.saturating_add(scratch.total_bytes)
}

#[derive(Clone, Copy)]
struct LmHead1BitKernels {
    had32_prerot: KernelHandle,
    tc_top32_m8: KernelHandle,
    tc_top32_m16: KernelHandle,
    tc_top32_m24: KernelHandle,
    merge_top128: KernelHandle,
    merge_top128_margin: KernelHandle,
    bf16_refine: KernelHandle,
    bf16_refine_masked: KernelHandle,
    argmax_top128: KernelHandle,
    gumbel_top128: KernelHandle,
}

#[derive(Clone, Copy)]
struct LmHead1BitState {
    lm_bf16_key: u64,
    hidden: usize,
    vocab_size: usize,
    padded_vocab_size: usize,
    hot_total: usize,
    ws2_3b: f32,
    kernels: LmHead1BitKernels,
    w_q3_hot: DevicePtr,
    w_s3_hot: DevicePtr,
    w_hot_ids: DevicePtr,
    w_q1: DevicePtr,
    w_rs1: DevicePtr,
    w_cold_ids: DevicePtr,
    scratch_base: DevicePtr,
    scratch: ScratchLayout,
}

static STATE: OnceLock<LmHead1BitState> = OnceLock::new();

#[inline]
fn to_le_bytes(ids: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

/// Eagerly builds the GPU tiered 3-bit hot + 1-bit cold index and pre-allocates
/// fixed verify scratch for `M <= 64` from the resident BF16 `lm_head.weight`.
///
/// Must be called once at model load time (outside CUDA graph capture).
pub(crate) fn ensure_ready(
    gpu: &dyn GpuBackend,
    lm_bf16: DevicePtr,
    vocab_size: usize,
    hidden: usize,
    draft_dir_hint: Option<&Path>,
    stream: u64,
) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    if let Some(existing) = STATE.get() {
        ensure!(
            existing.lm_bf16_key == lm_bf16.0 && existing.vocab_size == vocab_size,
            "qwen4_lm_head_1bit already initialized for a different lm_head weight"
        );
        return Ok(());
    }
    if !SUPPORTED_HIDDEN.contains(&hidden) || lm_bf16.is_null() || vocab_size < 256 {
        tracing::warn!(
            hidden,
            vocab_size,
            lm_bf16_null = lm_bf16.is_null(),
            "ATLAS_QWEN4_LMHEAD_1BIT_REFINE=1 ignored (requires resident BF16 H in {:?}, V>=256)",
            SUPPORTED_HIDDEN
        );
        return Ok(());
    }

    let req = |name: &str| -> Result<KernelHandle> {
        gpu.kernel(CUDA_MODULE, name)
            .with_context(|| format!("missing CUDA kernel {CUDA_MODULE}::{name}"))
    };

    let hot_amax_k = req("qwen4_lm_head_hot_amax_k")?;
    let quant_hot_k = req("qwen4_lm_head_quant_hot_3bit_k")?;
    let quant_cold_k = req("qwen4_lm_head_quant_cold_1bit_k")?;
    let margin_cfg = super::margin_refine::active_margin_refine_config()
        .context("invalid margin-refine configuration")?;
    let merge_top128_margin = gpu
        .kernel(CUDA_MODULE, "qwen4_lm_head_merge_top128_margin_k")
        .unwrap_or(KernelHandle(0));
    let bf16_refine_masked = gpu
        .kernel(CUDA_MODULE, "qwen4_lm_head_bf16_refine_masked_k")
        .unwrap_or(KernelHandle(0));
    if margin_cfg.is_some() {
        ensure!(
            merge_top128_margin.0 != 0 && bf16_refine_masked.0 != 0,
            "margin-gated refine enabled, but {CUDA_MODULE}::qwen4_lm_head_{{merge_top128_margin,bf16_refine_masked}}_k missing"
        );
    }
    let kernels = LmHead1BitKernels {
        had32_prerot: req("qwen4_lm_head_had32_prerot_k")?,
        tc_top32_m8: req("qwen4_lm_head_1bit_tc_top32_m8")?,
        tc_top32_m16: req("qwen4_lm_head_1bit_tc_top32_m16")?,
        tc_top32_m24: req("qwen4_lm_head_1bit_tc_top32_m24")?,
        merge_top128: req("qwen4_lm_head_merge_top128_k")?,
        merge_top128_margin,
        bf16_refine: req("qwen4_lm_head_bf16_refine_k")?,
        bf16_refine_masked,
        argmax_top128: req("qwen4_lm_head_argmax_top128_k")?,
        gumbel_top128: req("qwen4_lm_head_gumbel_top128_k")?,
    };

    let freq_hot = std::env::var_os(LMHEAD_HOT_VOCAB_FILE_ENV)
        .filter(|v| !v.is_empty())
        .and_then(|p| load_hot_vocab_file(Path::new(&p)))
        .or_else(|| {
            draft_dir_hint
                .map(|d| d.join("vocab_q4_dspark_32768.bin"))
                .and_then(|p| load_hot_vocab_file(&p))
        })
        .unwrap_or_default();
    let used_freq_file = !freq_hot.is_empty();

    let part = build_hot_cold_vocab_partition(vocab_size, &freq_hot)?;
    let hot_total = part.hot_ids.len();
    let cold_rows = part.cold_ids.len();

    let index_layout = IndexLayout::compute(hot_total, cold_rows, hidden);
    let index_total_bytes = index_layout.total_bytes;

    let index_base = gpu.alloc(index_total_bytes)?;
    let w_q3_hot = index_base.offset(index_layout.q3_off);
    let w_s3_hot = index_base.offset(index_layout.s3_off);
    let w_hot_ids = index_base.offset(index_layout.hot_ids_off);
    let w_q1 = index_base.offset(index_layout.q1_off);
    let w_rs1 = index_base.offset(index_layout.rs1_off);
    let w_cold_ids = index_base.offset(index_layout.cold_ids_off);

    let hot_bytes = to_le_bytes(&part.hot_ids);
    let cold_bytes = to_le_bytes(&part.cold_ids);
    gpu.copy_h2d(&hot_bytes, w_hot_ids)?;
    gpu.copy_h2d(&cold_bytes, w_cold_ids)?;

    // 1. Compute global hot Had-32 amax -> ws2_3b.
    let amax_dev = gpu.alloc(ALIGN_BYTES)?;
    gpu.memset(amax_dev, 0, 4)?;
    KernelLaunch::new(gpu, hot_amax_k)
        .grid([hot_total as u32, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(lm_bf16)
        .arg_ptr(w_hot_ids)
        .arg_ptr(amax_dev)
        .arg_i32(hot_total as i32)
        .launch(stream)?;
    gpu.synchronize(stream)?;
    let mut amax_host = [0u8; 4];
    gpu.copy_d2h(amax_dev, &mut amax_host)?;
    let _ = gpu.free(amax_dev);
    let amax = f32::from_bits(u32::from_le_bytes(amax_host));
    let ws2_3b = (amax / (2.15195_f32 * 448.0_f32)).max(1e-12_f32);

    // 2. Quantize hot rows (3-bit Lloyd-Max Had-32) and cold rows (1.008-bit Had-32) on GPU.
    KernelLaunch::new(gpu, quant_hot_k)
        .grid([hot_total as u32, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(lm_bf16)
        .arg_ptr(w_hot_ids)
        .arg_ptr(w_q3_hot)
        .arg_ptr(w_s3_hot)
        .arg_i32(hot_total as i32)
        .arg_f32(ws2_3b)
        .launch(stream)?;

    if cold_rows > 0 {
        KernelLaunch::new(gpu, quant_cold_k)
            .grid([cold_rows as u32, 1, 1])
            .block([32, 1, 1])
            .arg_ptr(lm_bf16)
            .arg_ptr(w_cold_ids)
            .arg_ptr(w_q1)
            .arg_ptr(w_rs1)
            .arg_i32(cold_rows as i32)
            .launch(stream)?;
    }

    // 3. Allocate fixed verify scratch for M <= 64.
    let scratch = ScratchLayout::compute(MAX_ROWS, hidden);
    let scratch_base = gpu.alloc(scratch.total_bytes)?;
    gpu.memset(scratch_base, 0, scratch.total_bytes)?;
    gpu.synchronize(stream)?;

    let state = LmHead1BitState {
        lm_bf16_key: lm_bf16.0,
        hidden,
        vocab_size,
        padded_vocab_size: hot_total + cold_rows,
        hot_total,
        ws2_3b,
        kernels,
        w_q3_hot,
        w_s3_hot,
        w_hot_ids,
        w_q1,
        w_rs1,
        w_cold_ids,
        scratch_base,
        scratch,
    };

    if STATE.set(state).is_err() {
        let _ = gpu.free(scratch_base);
        let _ = gpu.free(index_base);
    } else {
        tracing::info!(
            "QWEN4_LMHEAD_1BIT_REFINE_READY vocab={} hot_rows={} cold_rows={} freq_vocab={} \
             ws2_3b={:.6e} index_mib={:.2} scratch_mib={:.2}",
            vocab_size,
            hot_total,
            cold_rows,
            used_freq_file,
            ws2_3b,
            index_total_bytes as f64 / (1024.0 * 1024.0),
            scratch.total_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    Ok(())
}

/// Returns `true` when the tiered 1-bit + exact BF16 Top-128 LM-head is built
/// and eligible for `(lm_bf16, rows, vocab_size, softcap)`.
#[inline]
#[must_use]
pub(crate) fn is_ready_for(
    lm_bf16: DevicePtr,
    rows: usize,
    vocab_size: usize,
    final_logit_softcapping: f32,
) -> bool {
    if !enabled() || rows == 0 || rows > MAX_ROWS || final_logit_softcapping != 0.0 {
        return false;
    }
    STATE
        .get()
        .is_some_and(|s| s.lm_bf16_key == lm_bf16.0 && s.vocab_size == vocab_size)
}

fn launch_pass1_and_refine(
    gpu: &dyn GpuBackend,
    st: &LmHead1BitState,
    normed_bf16: DevicePtr,
    lm_bf16: DevicePtr,
    rows: usize,
    stream: u64,
) -> Result<(DevicePtr, DevicePtr)> {
    let x_had_h2 = st.scratch_base.offset(st.scratch.x_had_h2_off);
    let x_sc = st.scratch_base.offset(st.scratch.x_sc_off);
    let cta_top32 = st.scratch_base.offset(st.scratch.cta_top32_off);
    let cand_ids = st.scratch_base.offset(st.scratch.cand_ids_off);
    let cand_vals = st.scratch_base.offset(st.scratch.cand_vals_off);

    // 1. Had-32 pre-rotation + per-token overflow-safe scale (~2 us).
    KernelLaunch::new(gpu, st.kernels.had32_prerot)
        .grid([rows as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(normed_bf16)
        .arg_ptr(x_had_h2)
        .arg_ptr(x_sc)
        .arg_i32(rows as i32)
        .launch(stream)?;

    // 2. Persistent 240-CTA Blackwell TC Pass-1 (tiered 3-bit hot + 1.008-bit cold).
    let launch_strip = |m0: usize, mc: usize| -> Result<()> {
        let kernel = if mc <= 8 {
            st.kernels.tc_top32_m8
        } else if mc <= 16 {
            st.kernels.tc_top32_m16
        } else {
            st.kernels.tc_top32_m24
        };
        let xh_ptr = x_had_h2.offset(m0 * (st.hidden / 2) * 4);
        let xs_ptr = x_sc.offset(m0 * 4);
        let cta_ptr = cta_top32.offset(m0 * (CTA_GRID as usize) * 32 * 8);
        KernelLaunch::new(gpu, kernel)
            .grid([CTA_GRID, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(xh_ptr)
            .arg_ptr(xs_ptr)
            .arg_ptr(st.w_q3_hot)
            .arg_ptr(st.w_s3_hot)
            .arg_ptr(st.w_hot_ids)
            .arg_i32(st.hot_total as i32)
            .arg_f32(st.ws2_3b)
            .arg_ptr(st.w_q1)
            .arg_ptr(st.w_rs1)
            .arg_ptr(st.w_cold_ids)
            .arg_ptr(cta_ptr)
            .arg_i32(mc as i32)
            .arg_i32(st.padded_vocab_size as i32)
            .launch(stream)
    };

    if rows <= 24 {
        launch_strip(0, rows)?;
    } else {
        let mut m0 = 0usize;
        while m0 < rows {
            let mc = (rows - m0).min(24);
            launch_strip(m0, mc)?;
            m0 += mc;
        }
    }

    // 3. Global 240x32 -> Top-128 candidate merge + 4. Pass-2 BF16 refine.
    //    When margin-refine is configured (Theorem #24), rows with finite
    //    (z1 - z2) >= tau skip Pass-2 BF16 dot products (`margin_skip[m] = 1`).
    if let Some(margin_cfg) = super::margin_refine::active_margin_refine_config()
        .context("invalid margin-refine configuration")?
    {
        ensure!(
            st.kernels.merge_top128_margin.0 != 0 && st.kernels.bf16_refine_masked.0 != 0,
            "margin-gated refine enabled, but {CUDA_MODULE} masked refine kernels are unavailable"
        );
        let margin_skip = st.scratch_base.offset(st.scratch.margin_skip_off);
        KernelLaunch::new(gpu, st.kernels.merge_top128_margin)
            .grid([rows as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(cta_top32)
            .arg_ptr(cand_ids)
            .arg_ptr(cand_vals)
            .arg_ptr(margin_skip)
            .arg_f32(margin_cfg.tau())
            .arg_i32(rows as i32)
            .launch(stream)?;

        KernelLaunch::new(gpu, st.kernels.bf16_refine_masked)
            .grid([TOP_R as u32, rows as u32, 1])
            .block([32, 1, 1])
            .arg_ptr(normed_bf16)
            .arg_ptr(lm_bf16)
            .arg_ptr(cand_ids)
            .arg_ptr(margin_skip)
            .arg_ptr(cand_vals)
            .arg_i32(st.vocab_size as i32)
            .arg_i32(TOP_R as i32)
            .launch(stream)?;
    } else {
        KernelLaunch::new(gpu, st.kernels.merge_top128)
            .grid([rows as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(cta_top32)
            .arg_ptr(cand_ids)
            .arg_i32(rows as i32)
            .launch(stream)?;

        KernelLaunch::new(gpu, st.kernels.bf16_refine)
            .grid([TOP_R as u32, rows as u32, 1])
            .block([32, 1, 1])
            .arg_ptr(normed_bf16)
            .arg_ptr(lm_bf16)
            .arg_ptr(cand_ids)
            .arg_ptr(cand_vals)
            .arg_i32(st.vocab_size as i32)
            .arg_i32(TOP_R as i32)
            .launch(stream)?;
    }

    Ok((cand_ids, cand_vals))
}

/// Runs Pass-1 + Exact BF16 Top-128 Refine + Exact Argmax into `out_tokens` (`[rows] u32`).
pub(crate) fn run_argmax(
    gpu: &dyn GpuBackend,
    normed_bf16: DevicePtr,
    lm_bf16: DevicePtr,
    out_tokens: DevicePtr,
    rows: usize,
    stream: u64,
) -> Result<()> {
    let st = STATE
        .get()
        .context("qwen4_lm_head_1bit state not initialized")?;
    ensure!(
        rows > 0 && rows <= MAX_ROWS && st.lm_bf16_key == lm_bf16.0,
        "qwen4_lm_head_1bit::run_argmax precondition violated (rows={rows})"
    );
    let (cand_ids, cand_vals) =
        launch_pass1_and_refine(gpu, st, normed_bf16, lm_bf16, rows, stream)?;

    KernelLaunch::new(gpu, st.kernels.argmax_top128)
        .grid([rows as u32, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(cand_vals)
        .arg_ptr(cand_ids)
        .arg_ptr(out_tokens)
        .arg_i32(TOP_R as i32)
        .launch(stream)
}

/// Runs Pass-1 + Exact BF16 Top-128 Refine + Bit-Exact Gumbel/Greedy Verify into
/// `target_gumbel_verify_buf + GUMBEL_OUT_OFFSET` (`[rows] u32`).
pub(crate) fn run_gumbel(
    gpu: &dyn GpuBackend,
    normed_bf16: DevicePtr,
    lm_bf16: DevicePtr,
    gumbel_stage_buf: DevicePtr,
    rows: usize,
    stream: u64,
) -> Result<()> {
    let st = STATE
        .get()
        .context("qwen4_lm_head_1bit state not initialized")?;
    ensure!(
        rows > 0 && rows <= MAX_ROWS && st.lm_bf16_key == lm_bf16.0,
        "qwen4_lm_head_1bit::run_gumbel precondition violated (rows={rows})"
    );
    let (cand_ids, cand_vals) =
        launch_pass1_and_refine(gpu, st, normed_bf16, lm_bf16, rows, stream)?;

    KernelLaunch::new(gpu, st.kernels.gumbel_top128)
        .grid([rows as u32, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(cand_vals)
        .arg_ptr(cand_ids)
        .arg_ptr(gumbel_stage_buf.offset(GUMBEL_SEEDS_OFFSET))
        .arg_ptr(gumbel_stage_buf.offset(GUMBEL_POSITIONS_OFFSET))
        .arg_ptr(gumbel_stage_buf.offset(GUMBEL_TEMPS_OFFSET))
        .arg_ptr(gumbel_stage_buf.offset(GUMBEL_TOPKS_OFFSET))
        .arg_ptr(gumbel_stage_buf.offset(GUMBEL_TOPPS_OFFSET))
        .arg_ptr(gumbel_stage_buf.offset(GUMBEL_OUT_OFFSET))
        .arg_i32(TOP_R as i32)
        .launch(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_partition_is_disjoint_complete_and_aligned() {
        let vocab = 248_320usize;
        let fake_freq: Vec<i32> = (0..32_768).map(|i| (i * 7) % (vocab as i32)).collect();
        let part = build_hot_cold_vocab_partition(vocab, &fake_freq).unwrap();
        assert_eq!(part.hot_ids.len() % 128, 0);
        assert_eq!(part.cold_ids.len() % 128, 0);
        assert_eq!(part.hot_ids.len() + part.cold_ids.len(), vocab);

        let mut seen = vec![false; vocab];
        for &id in part.hot_ids.iter().chain(part.cold_ids.iter()) {
            let idx = usize::try_from(id).unwrap();
            assert!(!seen[idx], "duplicate vocab id {idx}");
            seen[idx] = true;
        }
        assert!(seen.into_iter().all(|v| v));
        // Tail specials and pinned tool tokens are all in hot_ids.
        let hot_set: std::collections::HashSet<i32> = part.hot_ids.iter().copied().collect();
        for &tok in PINNED_TOOL_TOKS {
            assert!(hot_set.contains(&tok));
        }
        for tok in (vocab - 384)..vocab {
            assert!(hot_set.contains(&(tok as i32)));
        }
    }

    #[test]
    fn vocab_partition_handles_unaligned_qwen4_vocab_248077() {
        let vocab = 248_077usize;
        let fake_freq: Vec<i32> = (0..32_768).map(|i| (i * 7) % (vocab as i32)).collect();
        let part = build_hot_cold_vocab_partition(vocab, &fake_freq).unwrap();
        assert_eq!(part.hot_ids.len() % 128, 0);
        assert_eq!(part.cold_ids.len() % 128, 0);
        let mut seen = vec![false; vocab];
        let mut pad_count = 0usize;
        for &id in part.hot_ids.iter().chain(part.cold_ids.iter()) {
            if id < 0 {
                pad_count += 1;
                continue;
            }
            let idx = usize::try_from(id).unwrap();
            assert!(!seen[idx], "duplicate vocab id {idx}");
            seen[idx] = true;
        }
        assert!(seen.into_iter().all(|v| v));
        assert!(pad_count < 128);
    }

    #[test]
    fn scratch_layout_aligned_and_compact() {
        for &h in SUPPORTED_HIDDEN {
            let s = ScratchLayout::compute(MAX_ROWS, h);
            assert_eq!(s.x_had_h2_off % ALIGN_BYTES, 0);
            assert_eq!(s.x_sc_off % ALIGN_BYTES, 0);
            assert_eq!(s.cta_top32_off % ALIGN_BYTES, 0);
            assert_eq!(s.cand_ids_off % ALIGN_BYTES, 0);
            assert_eq!(s.cand_vals_off % ALIGN_BYTES, 0);
            assert_eq!(s.margin_skip_off % ALIGN_BYTES, 0);
            assert!(s.total_bytes < 6 * 1024 * 1024);
        }
    }

    #[test]
    fn estimated_device_bytes_matches_index_and_scratch_layouts() {
        for &(vocab, hidden, expected_mib) in &[
            (248_077usize, 2_560usize, 104usize),
            (248_077usize, 2_048usize, 84usize),
        ] {
            let part = build_hot_cold_vocab_partition(vocab, &[]).unwrap();
            let index = IndexLayout::compute(part.hot_ids.len(), part.cold_ids.len(), hidden);
            let scratch = ScratchLayout::compute(MAX_ROWS, hidden);
            let expected = index.total_bytes + scratch.total_bytes;
            assert_eq!(estimated_device_bytes(vocab, hidden), expected);
            assert_eq!(expected / (1024 * 1024), expected_mib);
        }
        assert_eq!(estimated_device_bytes(248_077, 4_096), 0);
    }
}
