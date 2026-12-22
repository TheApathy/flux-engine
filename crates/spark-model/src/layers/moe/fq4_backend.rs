// SPDX-License-Identifier: AGPL-3.0-only

//! Native **FluxQuant-4 (`FQ4`, `3.25 bpw` Nested `E8-24` @ `scale_group = 16`)**
//! routed MoE runtime backend for **`Qwen4-35B-A3B` (`H=2048, I=512, E=256, topk=8, L=40`)**.
//!
//! Architecture & invariants:
//! - Activated by `ATLAS_QWEN4_FQ4_MOE_DIR=/path/to/fq4_moe` containing `layer_{idx:02}.fq4`.
//! - Stores per-layer resident GPU weights in a process-wide registry keyed by the layer's
//!   unique `shared_expert_gate.weight` `DevicePtr`, guarded by an `AtomicBool` fast path so
//!   non-FQ4 models incur zero overhead and `MoeLayer::clone_for_loop_pass` shares the handle.
//! - Pre-allocates a single contiguous GPU scratch slab (`~29.1 MiB` for `M <= 8192`) and
//!   resolves all CUDA kernel handles + `E8` codebook tables once at layer load time —
//!   **zero per-step `gpu.alloc()`, zero host syncs, zero `copy_d2h`**, 100% CUDA-graph-safe.
//! - Preserves Qwen4 top-k routing weights (`norm_topk_prob`), shared-expert execution,
//!   sigmoid-gated shared-expert blend (`shared_expert_gate`), and EP all-reduce identically.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, ensure};
use parking_lot::RwLock;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::{MoeLayer, ops};
use crate::layer::ForwardContext;

/// Environment variable pointing to the directory containing `layer_{idx:02}.fq4` sidecar files.
pub(crate) const FQ4_MOE_DIR_ENV: &str = "ATLAS_QWEN4_FQ4_MOE_DIR";

/// Canonical `Qwen4-35B-A3B` routed MoE dimensions.
#[allow(dead_code)]
pub(crate) const FQ4_QWEN4_HIDDEN: usize = 2048;
#[allow(dead_code)]
pub(crate) const FQ4_QWEN4_INTER: usize = 512;
#[allow(dead_code)]
pub(crate) const FQ4_QWEN4_EXPERTS: usize = 256;
#[allow(dead_code)]
pub(crate) const FQ4_QWEN4_TOP_K: usize = 8;
#[allow(dead_code)]
pub(crate) const FQ4_QWEN4_SCALE_GROUP: u32 = 16;
pub(crate) const FQ4_QWEN4_MAX_PREFILL_ROWS: usize = 8192;

const FQ4_GAUGE_MODULE: &str = "fq4_gauge_moe";
const FQ4_PERSISTENT_CTAS: u32 = 96;
const FQ4_BLOCK_THREADS: u32 = 256;
const FQ4_ALIGN_BYTES: usize = 256;
const FQ4_WARP_N: usize = 16;
const FQ4_MMA_K: usize = 64;
const FQ4_CSR_BM: usize = 64;

/// Resolves `ATLAS_QWEN4_FQ4_MOE_DIR` when set and non-empty.
#[must_use]
pub(crate) fn fq4_moe_dir_from_env() -> Option<PathBuf> {
    std::env::var_os(FQ4_MOE_DIR_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Canonical per-layer sidecar file path (`<dir>/layer_00.fq4` .. `<dir>/layer_39.fq4`).
#[must_use]
pub(crate) fn fq4_layer_file_path(dir: &Path, layer_idx: usize) -> PathBuf {
    dir.join(format!("layer_{layer_idx:02}.fq4"))
}

/// Computes the exact number of `u32` words per expert matrix in `fq4_gauge_moe.cu`'s
/// `[codes_u2 | d4_u32 | res_u32]` swizzled layout.
///
/// # Errors
///
/// Returns an error if `n == 0`, `k == 0`, `k % 64 != 0`, or `scale_group` is not `16` or `64`.
pub(crate) fn words_per_expert(
    n: usize,
    k: usize,
    scale_group: u32,
    has_res: bool,
) -> Result<usize> {
    ensure!(n > 0 && k > 0, "FQ4 matrix dimensions must be non-zero");
    ensure!(
        k.is_multiple_of(FQ4_MMA_K),
        "FQ4 K dimension ({k}) must be divisible by {FQ4_MMA_K}"
    );
    ensure!(
        matches!(scale_group, 16 | 64),
        "FQ4 scale_group must be 16 or 64, got {scale_group}"
    );
    let padded_n = (n + FQ4_WARP_N - 1) & !(FQ4_WARP_N - 1);
    let n_tiles = padded_n / FQ4_WARP_N;
    let k_steps = k / FQ4_MMA_K;
    let d4_groups = if scale_group == 64 {
        k_steps.div_ceil(16)
    } else {
        k_steps.div_ceil(4)
    };
    let codes_words = n_tiles
        .checked_mul(k_steps)
        .and_then(|v| v.checked_mul(64))
        .context("FQ4 codes word count overflow")?;
    let d4_words = n_tiles
        .checked_mul(d4_groups)
        .and_then(|v| v.checked_mul(32))
        .context("FQ4 d4 word count overflow")?;
    let res_words = if has_res {
        n_tiles
            .checked_mul(k_steps)
            .and_then(|v| v.checked_mul(32))
            .context("FQ4 residual word count overflow")?
    } else {
        0
    };
    codes_words
        .checked_add(d4_words)
        .and_then(|v| v.checked_add(res_words))
        .context("FQ4 total words_per_expert overflow")
}

/// Exact padded row count used by `fq4_gauge_moe.cu` (`16`-row warp tiles).
#[inline]
#[must_use]
pub(crate) const fn padded_n_rows(n: usize) -> usize {
    (n + FQ4_WARP_N - 1) & !(FQ4_WARP_N - 1)
}

#[inline]
const fn align_up(offset: usize, align: usize) -> usize {
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset + (align - rem)
    }
}

/// Byte offsets within the pre-allocated contiguous FQ4 scratch slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fq4ScratchLayout {
    pub(crate) max_rows: usize,
    pub(crate) max_picks: usize,
    pub(crate) max_chunks: usize,
    pub(crate) tok_a_packed_off: usize,
    pub(crate) tok_a_scale_off: usize,
    pub(crate) tok_a_scale2_off: usize,
    pub(crate) h_packed_off: usize,
    pub(crate) h_scale_off: usize,
    pub(crate) h_scale2_off: usize,
    pub(crate) expert_offsets_off: usize,
    pub(crate) row2tok_off: usize,
    pub(crate) tok2row_off: usize,
    pub(crate) work_eid_off: usize,
    pub(crate) work_row_start_off: usize,
    pub(crate) work_cnt_off: usize,
    pub(crate) d_num_chunks_off: usize,
    pub(crate) total_bytes: usize,
}

impl Fq4ScratchLayout {
    /// Computes deterministic 256-byte-aligned scratch offsets for `(max_rows, hidden, inter, num_experts, top_k)`.
    ///
    /// # Errors
    ///
    /// Returns an error if any dimension is zero, misaligned to NVFP4 block geometry (`16`), or overflows.
    pub(crate) fn compute(
        max_rows: usize,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<Self> {
        ensure!(
            max_rows > 0 && hidden > 0 && inter > 0 && num_experts > 0 && top_k > 0,
            "FQ4 scratch dimensions must be positive"
        );
        ensure!(
            hidden.is_multiple_of(128) && inter.is_multiple_of(128),
            "FQ4 scratch requires hidden ({hidden}) and inter ({inter}) divisible by 128"
        );
        let max_picks = max_rows
            .checked_mul(top_k)
            .context("FQ4 scratch max_picks overflow")?;
        // Worst-case BM=64 chunk count across `num_experts` experts with total `max_picks` rows:
        // every active expert contributes at most `1` partial tail chunk plus `floor(cnt / 64)`.
        let max_chunks = num_experts
            .checked_add(max_picks / FQ4_CSR_BM)
            .context("FQ4 scratch max_chunks overflow")?;

        let mut cur = 0usize;
        let mut alloc = |bytes: usize| -> Result<usize> {
            let off = align_up(cur, FQ4_ALIGN_BYTES);
            cur = off
                .checked_add(bytes.max(FQ4_ALIGN_BYTES))
                .context("FQ4 scratch byte offset overflow")?;
            Ok(off)
        };

        let tok_a_packed_off = alloc(max_rows.checked_mul(hidden / 2).context("overflow")?)?;
        let tok_a_scale_off = alloc(max_rows.checked_mul(hidden / 16).context("overflow")?)?;
        let tok_a_scale2_off = alloc(max_rows.checked_mul(4).context("overflow")?)?;
        let h_packed_off = alloc(max_picks.checked_mul(inter / 2).context("overflow")?)?;
        let h_scale_off = alloc(max_picks.checked_mul(inter / 16).context("overflow")?)?;
        let h_scale2_off = alloc(max_picks.checked_mul(4).context("overflow")?)?;
        let expert_offsets_off = alloc((num_experts + 1).checked_mul(4).context("overflow")?)?;
        let row2tok_off = alloc(max_picks.checked_mul(4).context("overflow")?)?;
        let tok2row_off = alloc(max_picks.checked_mul(4).context("overflow")?)?;
        let work_eid_off = alloc(max_chunks.checked_mul(4).context("overflow")?)?;
        let work_row_start_off = alloc(max_chunks.checked_mul(4).context("overflow")?)?;
        let work_cnt_off = alloc(max_chunks.checked_mul(4).context("overflow")?)?;
        let d_num_chunks_off = alloc(4)?;
        let total_bytes = align_up(cur, FQ4_ALIGN_BYTES);

        Ok(Self {
            max_rows,
            max_picks,
            max_chunks,
            tok_a_packed_off,
            tok_a_scale_off,
            tok_a_scale2_off,
            h_packed_off,
            h_scale_off,
            h_scale2_off,
            expert_offsets_off,
            row2tok_off,
            tok2row_off,
            work_eid_off,
            work_row_start_off,
            work_cnt_off,
            d_num_chunks_off,
            total_bytes,
        })
    }
}

/// Resident GPU storage for one FQ4 routed projection (`w1`, `w3`, or `w2`) across all `E` experts.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub(crate) struct Fq4Qwen4ProjDevice {
    pub(crate) delta_scale2: DevicePtr,
    pub(crate) res_beta: DevicePtr,
    pub(crate) row_bases: DevicePtr,
    pub(crate) all_expert_ptrs: DevicePtr,
    pub(crate) swizzled_slab: DevicePtr,
    pub(crate) words_per_expert: usize,
    pub(crate) n_dim: usize,
    pub(crate) k_dim: usize,
    pub(crate) scale_group: u32,
    pub(crate) has_res: bool,
    pub(crate) enable_q_out: bool,
}

/// Resident GPU `3.25 bpw` E8-24 routed experts for one `Qwen4-35B-A3B` MoE layer.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct Fq4Qwen4RoutedExperts {
    pub(crate) layer_idx: usize,
    pub(crate) num_experts: usize,
    pub(crate) hidden_size: usize,
    pub(crate) inter_size: usize,
    pub(crate) w13_q_in_signs: DevicePtr,
    pub(crate) w1_q_out_signs: DevicePtr,
    pub(crate) w3_q_out_signs: DevicePtr,
    pub(crate) w2_q_in_signs: DevicePtr,
    pub(crate) w2_q_out_signs: DevicePtr,
    pub(crate) w1: Fq4Qwen4ProjDevice,
    pub(crate) w3: Fq4Qwen4ProjDevice,
    pub(crate) w2: Fq4Qwen4ProjDevice,
    pub(crate) total_device_bytes: usize,
}

#[derive(Clone, Copy)]
struct Fq4Qwen4Kernels {
    prepare_tokens: KernelHandle,
    csr_bucket: KernelHandle,
    csr_worklist_from_offsets: KernelHandle,
    e8f16_w13_persistent_moe_csr: KernelHandle,
    silu_mul_quant_w2_csr: KernelHandle,
    e8f16_persistent_moe_csr: KernelHandle,
    reduce_csr_bf16: KernelHandle,
}

#[derive(Clone, Copy)]
struct Fq4E8CodebookDevice {
    cb_base: DevicePtr,
    cb_meta: DevicePtr,
    cb_direct: DevicePtr,
}

#[derive(Clone, Copy)]
struct Fq4RuntimeState {
    kernels: Fq4Qwen4Kernels,
    e8_cb: Fq4E8CodebookDevice,
    scratch_base: DevicePtr,
    layout: Fq4ScratchLayout,
}

impl Fq4RuntimeState {
    #[inline]
    fn tok_a_packed(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.tok_a_packed_off)
    }

    #[inline]
    fn tok_a_scale(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.tok_a_scale_off)
    }

    #[inline]
    fn tok_a_scale2(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.tok_a_scale2_off)
    }

    #[inline]
    fn h_packed(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.h_packed_off)
    }

    #[inline]
    fn h_scale(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.h_scale_off)
    }

    #[inline]
    fn h_scale2(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.h_scale2_off)
    }

    #[inline]
    fn expert_offsets(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.expert_offsets_off)
    }

    #[inline]
    fn row2tok(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.row2tok_off)
    }

    #[inline]
    fn tok2row(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.tok2row_off)
    }

    #[inline]
    fn work_eid(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.work_eid_off)
    }

    #[inline]
    fn work_row_start(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.work_row_start_off)
    }

    #[inline]
    fn work_cnt(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.work_cnt_off)
    }

    #[inline]
    fn d_num_chunks(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.d_num_chunks_off)
    }
}

static FQ4_RUNTIME_STATE: OnceLock<Fq4RuntimeState> = OnceLock::new();
static FQ4_ANY_ATTACHED: AtomicBool = AtomicBool::new(false);
static FQ4_LAYER_REGISTRY: OnceLock<RwLock<HashMap<u64, Arc<Fq4Qwen4RoutedExperts>>>> =
    OnceLock::new();
static FQ4_PREFILL_RECEIPT_LOGGED: AtomicBool = AtomicBool::new(false);
static FQ4_VERIFY_RECEIPT_LOGGED: AtomicBool = AtomicBool::new(false);

fn layer_registry() -> &'static RwLock<HashMap<u64, Arc<Fq4Qwen4RoutedExperts>>> {
    FQ4_LAYER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

fn upload_u32_le(gpu: &dyn GpuBackend, data: &[u32]) -> Result<DevicePtr> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &w in data {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let alloc_bytes = bytes.len().max(FQ4_ALIGN_BYTES);
    let ptr = gpu.alloc(alloc_bytes)?;
    if let Err(err) = gpu.copy_h2d(&bytes, ptr) {
        let _ = gpu.free(ptr);
        return Err(err);
    }
    Ok(ptr)
}

fn upload_u16_le(gpu: &dyn GpuBackend, data: &[u16]) -> Result<DevicePtr> {
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for &w in data {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let alloc_bytes = bytes.len().max(FQ4_ALIGN_BYTES);
    let ptr = gpu.alloc(alloc_bytes)?;
    if let Err(err) = gpu.copy_h2d(&bytes, ptr) {
        let _ = gpu.free(ptr);
        return Err(err);
    }
    Ok(ptr)
}

/// Initializes the shared FQ4 GPU runtime state (kernels, E8 codebook tables, and the
/// single pre-allocated `M <= 8192` CSR + NVFP4 activation scratch slab).
///
/// Called eagerly during layer loading so forward passes and CUDA graph capture perform
/// zero allocations, zero kernel lookups, and zero host transfers.
///
/// # Errors
///
/// Returns an error if any required `fq4_gauge_moe` kernel is missing or GPU allocation fails.
pub(crate) fn ensure_fq4_runtime_ready(
    gpu: &dyn GpuBackend,
    hidden: usize,
    inter: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<()> {
    if let Some(existing) = FQ4_RUNTIME_STATE.get() {
        ensure!(
            existing.layout.max_rows >= FQ4_QWEN4_MAX_PREFILL_ROWS,
            "FQ4 runtime scratch already initialized with insufficient max_rows"
        );
        return Ok(());
    }

    let req = |name: &str| -> Result<KernelHandle> {
        gpu.kernel(FQ4_GAUGE_MODULE, name)
            .with_context(|| format!("missing CUDA kernel {FQ4_GAUGE_MODULE}::{name}"))
    };
    let kernels = Fq4Qwen4Kernels {
        prepare_tokens: req("qwen4_fq4_prepare_tokens_sm121")?,
        csr_bucket: req("qwen4_fq4_csr_bucket_sm121")?,
        csr_worklist_from_offsets: req("qwen4_fq4_csr_worklist_from_offsets_sm121")?,
        e8f16_w13_persistent_moe_csr: req("fq4_e8f16_w13_persistent_moe_csr_sm121")?,
        silu_mul_quant_w2_csr: req("qwen4_fq4_silu_mul_quant_w2_csr_sm121")?,
        e8f16_persistent_moe_csr: req("fq4_e8f16_persistent_moe_csr_sm121")?,
        reduce_csr_bf16: req("qwen4_fq4_reduce_csr_bf16")?,
    };

    let layout = Fq4ScratchLayout::compute(
        FQ4_QWEN4_MAX_PREFILL_ROWS,
        hidden,
        inter,
        num_experts,
        top_k,
    )?;

    let cb = atlas_quant::e8_nvfp4::global_e8_codebook();
    let cb_base = upload_u32_le(gpu, cb.bucket_base_table())?;
    let cb_meta = match upload_u16_le(gpu, cb.bucket_meta_table()) {
        Ok(p) => p,
        Err(err) => {
            let _ = gpu.free(cb_base);
            return Err(err);
        }
    };
    let cb_direct = match upload_u32_le(gpu, cb.direct_words_table()) {
        Ok(p) => p,
        Err(err) => {
            let _ = gpu.free(cb_meta);
            let _ = gpu.free(cb_base);
            return Err(err);
        }
    };
    let scratch_base = match gpu.alloc(layout.total_bytes) {
        Ok(p) => p,
        Err(err) => {
            let _ = gpu.free(cb_direct);
            let _ = gpu.free(cb_meta);
            let _ = gpu.free(cb_base);
            return Err(err);
        }
    };
    if let Err(err) = gpu.memset(scratch_base, 0, layout.total_bytes) {
        let _ = gpu.free(scratch_base);
        let _ = gpu.free(cb_direct);
        let _ = gpu.free(cb_meta);
        let _ = gpu.free(cb_base);
        return Err(err);
    }

    let state = Fq4RuntimeState {
        kernels,
        e8_cb: Fq4E8CodebookDevice {
            cb_base,
            cb_meta,
            cb_direct,
        },
        scratch_base,
        layout,
    };

    if FQ4_RUNTIME_STATE.set(state).is_err() {
        let _ = gpu.free(scratch_base);
        let _ = gpu.free(cb_direct);
        let _ = gpu.free(cb_meta);
        let _ = gpu.free(cb_base);
    } else {
        tracing::info!(
            "QWEN4_FQ4_RUNTIME_READY scratch_mib={:.2} max_rows={} max_picks={} max_chunks={}",
            layout.total_bytes as f64 / (1024.0 * 1024.0),
            layout.max_rows,
            layout.max_picks,
            layout.max_chunks,
        );
    }
    Ok(())
}

fn runtime_state_ready() -> Result<Fq4RuntimeState> {
    FQ4_RUNTIME_STATE
        .get()
        .copied()
        .context("FQ4 runtime scratch was not initialized at layer load time")
}

/// Registers an `Fq4Qwen4RoutedExperts` handle under `layer_key`.
pub(crate) fn register_fq4_layer(
    layer_key: DevicePtr,
    experts: Arc<Fq4Qwen4RoutedExperts>,
) -> Result<()> {
    ensure!(
        !layer_key.is_null(),
        "cannot register FQ4 routed experts under a null layer key"
    );
    layer_registry().write().insert(layer_key.0, experts);
    FQ4_ANY_ATTACHED.store(true, Ordering::Release);
    Ok(())
}

/// Fast-path lookup for a layer's attached `Fq4Qwen4RoutedExperts`.
#[inline]
#[must_use]
pub(crate) fn lookup_fq4_layer(layer_key: DevicePtr) -> Option<Arc<Fq4Qwen4RoutedExperts>> {
    if !FQ4_ANY_ATTACHED.load(Ordering::Acquire) || layer_key.is_null() {
        return None;
    }
    layer_registry().read().get(&layer_key.0).cloned()
}

impl MoeLayer {
    #[inline]
    fn fq4_layer_key(&self) -> DevicePtr {
        self.weights.shared_expert_gate.weight
    }

    /// Attaches loaded `3.25 bpw` FQ4 routed experts to this `MoeLayer`.
    ///
    /// # Errors
    ///
    /// Returns an error if `self.weights.shared_expert_gate.weight` is null.
    pub(crate) fn attach_fq4_routed(&self, experts: Arc<Fq4Qwen4RoutedExperts>) -> Result<()> {
        register_fq4_layer(self.fq4_layer_key(), experts)
    }

    /// Returns the attached FQ4 routed experts for this layer, if any.
    #[inline]
    #[must_use]
    pub(crate) fn fq4_routed(&self) -> Option<Arc<Fq4Qwen4RoutedExperts>> {
        lookup_fq4_layer(self.fq4_layer_key())
    }

    /// Returns `true` when this layer executes routed experts via FluxQuant-4 (`FQ4`).
    #[inline]
    #[must_use]
    pub(crate) fn has_fq4_routed(&self) -> bool {
        self.fq4_routed().is_some()
    }

    /// Executes the shared expert for `rows` tokens into `shared_down_out`, supporting
    /// `shared_bf16`, transposed NVFP4 (`shared_*_t` / `fast_v2`), and untransposed NVFP4.
    #[allow(clippy::too_many_arguments)]
    fn run_fq4_shared_expert(
        &self,
        input: DevicePtr,
        shared_gate_out: DevicePtr,
        shared_up_out: DevicePtr,
        shared_down_out: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let shared_inter = ctx.config.shared_expert_intermediate_size;
        if shared_inter == 0 {
            return Ok(());
        }
        let h = ctx.config.hidden_size;
        if let Some(ref sh) = self.weights.shared_bf16 {
            return self.shared_verify_rows_bf16(
                sh,
                ctx,
                input,
                shared_gate_out,
                shared_up_out,
                shared_down_out,
                rows as u32,
                h as u32,
                shared_inter as u32,
                stream,
            );
        }
        if let (Some(sg), Some(su), Some(sd)) =
            (&self.shared_gate_t, &self.shared_up_t, &self.shared_down_t)
        {
            if (2..=256).contains(&rows)
                && !input.is_null()
                && input.0.is_multiple_of(16)
                && !shared_gate_out.is_null()
                && shared_gate_out.0.is_multiple_of(16)
                && !shared_down_out.is_null()
                && shared_down_out.0.is_multiple_of(16)
                && crate::layers::qwen4_fast_proj::shared_expert_nvfp4_t_fast_v2_available(
                    ctx.gpu, rows,
                )
                && crate::layers::qwen4_fast_proj::try_shared_expert_nvfp4_t_fast_v2(
                    ctx.gpu,
                    input,
                    sg,
                    su,
                    sd,
                    shared_gate_out,
                    shared_down_out,
                    rows,
                    shared_inter,
                    h,
                    stream,
                )?
            {
                return Ok(());
            }
            ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t,
                input,
                sg,
                shared_gate_out,
                rows as u32,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t,
                input,
                su,
                shared_up_out,
                rows as u32,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::silu_mul(
                ctx.gpu,
                self.moe_act_mul,
                shared_gate_out,
                shared_up_out,
                shared_gate_out,
                (rows * shared_inter) as u32,
                stream,
            )?;
            return ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t,
                shared_gate_out,
                sd,
                shared_down_out,
                rows as u32,
                h as u32,
                shared_inter as u32,
                stream,
            );
        }

        ensure!(
            !self.weights.shared_expert.gate_proj.is_null()
                && !self.weights.shared_expert.up_proj.is_null()
                && !self.weights.shared_expert.down_proj.is_null(),
            "FQ4 shared expert has neither shared_bf16 nor live NVFP4 weights"
        );
        if rows == 1 {
            ops::w4a16_gemv(
                ctx.gpu,
                self.w4a16_gemv,
                input,
                &self.weights.shared_expert.gate_proj,
                shared_gate_out,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::w4a16_gemv(
                ctx.gpu,
                self.w4a16_gemv,
                input,
                &self.weights.shared_expert.up_proj,
                shared_up_out,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::silu_mul(
                ctx.gpu,
                self.moe_act_mul,
                shared_gate_out,
                shared_up_out,
                shared_gate_out,
                shared_inter as u32,
                stream,
            )?;
            return ops::w4a16_gemv(
                ctx.gpu,
                self.w4a16_gemv,
                shared_gate_out,
                &self.weights.shared_expert.down_proj,
                shared_down_out,
                h as u32,
                shared_inter as u32,
                stream,
            );
        }
        ops::w4a16_gemm(
            ctx.gpu,
            self.w4a16_gemm,
            input,
            &self.weights.shared_expert.gate_proj,
            shared_gate_out,
            rows as u32,
            shared_inter as u32,
            h as u32,
            stream,
        )?;
        ops::w4a16_gemm(
            ctx.gpu,
            self.w4a16_gemm,
            input,
            &self.weights.shared_expert.up_proj,
            shared_up_out,
            rows as u32,
            shared_inter as u32,
            h as u32,
            stream,
        )?;
        ops::silu_mul(
            ctx.gpu,
            self.moe_act_mul,
            shared_gate_out,
            shared_up_out,
            shared_gate_out,
            (rows * shared_inter) as u32,
            stream,
        )?;
        ops::w4a16_gemm(
            ctx.gpu,
            self.w4a16_gemm,
            shared_gate_out,
            &self.weights.shared_expert.down_proj,
            shared_down_out,
            rows as u32,
            h as u32,
            shared_inter as u32,
            stream,
        )
    }

    /// Launches the 4 core FQ4 CSR stages (`prepare_tokens -> w13 -> silu+quant -> w2`)
    /// given pre-built CSR routing (`expert_offsets`, `row2tok`, `work_*`, `d_num_chunks`).
    ///
    /// Writes sorted-row outputs directly into `expert_down_out` (`[picks, H]` BF16).
    /// Zero allocations, zero host syncs, 100% CUDA-graph-capturable.
    #[allow(clippy::too_many_arguments)]
    fn launch_fq4_csr_gemms(
        fq4: &Fq4Qwen4RoutedExperts,
        rt: &Fq4RuntimeState,
        input: DevicePtr,
        expert_offsets: DevicePtr,
        row2tok: DevicePtr,
        expert_gate_out: DevicePtr,
        expert_up_out: DevicePtr,
        expert_down_out: DevicePtr,
        rows: usize,
        picks: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let h = fq4.hidden_size as u32;
        let inter = fq4.inter_size as u32;
        let num_experts = fq4.num_experts as u32;
        let w13_enable_q_out = u32::from(fq4.w1.enable_q_out && fq4.w3.enable_q_out);
        let w2_enable_q_out = u32::from(fq4.w2.enable_q_out);

        // 1. Per-token input gauge `Q_in = (I x H_128) S` + dynamic NVFP4 quantization.
        KernelLaunch::new(gpu, rt.kernels.prepare_tokens)
            .grid([rows as u32, 1, 1])
            .block([FQ4_BLOCK_THREADS, 1, 1])
            .arg_ptr(input)
            .arg_ptr(fq4.w13_q_in_signs)
            .arg_ptr(rt.tok_a_packed())
            .arg_ptr(rt.tok_a_scale())
            .arg_ptr(rt.tok_a_scale2())
            .arg_u32(h)
            .launch(stream)?;

        // 2. Persistent CSR dual-projection `w1` (gate) + `w3` (up) Tensor Core GEMM.
        KernelLaunch::new(gpu, rt.kernels.e8f16_w13_persistent_moe_csr)
            .grid([FQ4_PERSISTENT_CTAS, 1, 1])
            .block([FQ4_BLOCK_THREADS, 1, 1])
            .arg_ptr(rt.tok_a_packed())
            .arg_ptr(rt.tok_a_scale())
            .arg_ptr(rt.tok_a_scale2())
            .arg_ptr(row2tok)
            .arg_ptr(expert_offsets)
            .arg_ptr(rt.work_eid())
            .arg_ptr(rt.work_row_start())
            .arg_ptr(rt.work_cnt())
            .arg_ptr(rt.d_num_chunks())
            .arg_ptr(rt.e8_cb.cb_base)
            .arg_ptr(rt.e8_cb.cb_meta)
            .arg_ptr(rt.e8_cb.cb_direct)
            .arg_ptr(fq4.w1.delta_scale2)
            .arg_ptr(fq4.w1.res_beta)
            .arg_ptr(fq4.w1.row_bases)
            .arg_ptr(fq4.w1.all_expert_ptrs)
            .arg_ptr(fq4.w1_q_out_signs)
            .arg_ptr(expert_gate_out)
            .arg_ptr(fq4.w3.delta_scale2)
            .arg_ptr(fq4.w3.res_beta)
            .arg_ptr(fq4.w3.row_bases)
            .arg_ptr(fq4.w3.all_expert_ptrs)
            .arg_ptr(fq4.w3_q_out_signs)
            .arg_ptr(expert_up_out)
            .arg_u32(num_experts)
            .arg_u32(inter)
            .arg_u32(h)
            .arg_u32(fq4.w1.scale_group)
            .arg_u32(fq4.w3.scale_group)
            .arg_u32(w13_enable_q_out)
            .launch(stream)?;

        // 3. Unclamped Qwen4 `SiLU(gate) * up` + `Q_in_w2` + dynamic NVFP4 quantization.
        KernelLaunch::new(gpu, rt.kernels.silu_mul_quant_w2_csr)
            .grid([picks as u32, 1, 1])
            .block([FQ4_BLOCK_THREADS, 1, 1])
            .arg_ptr(expert_gate_out)
            .arg_ptr(expert_up_out)
            .arg_ptr(fq4.w2_q_in_signs)
            .arg_ptr(rt.h_packed())
            .arg_ptr(rt.h_scale())
            .arg_ptr(rt.h_scale2())
            .arg_u32(inter)
            .launch(stream)?;

        // 4. Persistent CSR `w2` (down) Tensor Core GEMM with in-register `Q_out^T` epilogue.
        KernelLaunch::new(gpu, rt.kernels.e8f16_persistent_moe_csr)
            .grid([FQ4_PERSISTENT_CTAS, 1, 1])
            .block([FQ4_BLOCK_THREADS, 1, 1])
            .arg_ptr(rt.h_packed())
            .arg_ptr(rt.h_scale())
            .arg_ptr(rt.h_scale2())
            .arg_ptr(expert_offsets)
            .arg_ptr(rt.work_eid())
            .arg_ptr(rt.work_row_start())
            .arg_ptr(rt.work_cnt())
            .arg_ptr(rt.d_num_chunks())
            .arg_ptr(rt.e8_cb.cb_base)
            .arg_ptr(rt.e8_cb.cb_meta)
            .arg_ptr(rt.e8_cb.cb_direct)
            .arg_ptr(fq4.w2.delta_scale2)
            .arg_ptr(fq4.w2.res_beta)
            .arg_ptr(fq4.w2.row_bases)
            .arg_ptr(fq4.w2.all_expert_ptrs)
            .arg_ptr(fq4.w2_q_out_signs)
            .arg_ptr(expert_down_out)
            .arg_u32(num_experts)
            .arg_u32(h)
            .arg_u32(inter)
            .arg_u32(fq4.w2.scale_group)
            .arg_u32(w2_enable_q_out)
            .launch(stream)
    }

    /// Prefill routed-MoE dispatch (`M = 1..=8192`) inside `run_qwen4_compact`.
    ///
    /// Reuses `expert_offsets` and `sorted_token_ids` (`== row2tok`) produced by
    /// `moe_sort_by_expert` and writes BF16 sorted expert outputs into
    /// `ctx.buffers.expert_down_out()` so downstream `moe_unpermute_reduce_indexed`
    /// and `moe_batched_blend` (shared expert + sigmoid gate) run unmodified.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions exceed pre-allocated scratch or kernel launch fails.
    pub(crate) fn forward_fq4_prefill_compact(
        &self,
        fq4: &Fq4Qwen4RoutedExperts,
        input: DevicePtr,
        expert_offsets: DevicePtr,
        sorted_token_ids: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let rt = runtime_state_ready()?;
        let top_k = ctx.config.num_experts_per_tok;
        let picks = rows
            .checked_mul(top_k)
            .context("FQ4 prefill picks overflow")?;
        ensure!(
            rows > 0 && rows <= rt.layout.max_rows && picks <= rt.layout.max_picks,
            "FQ4 prefill rows={rows} (picks={picks}) exceeds pre-allocated scratch (max_rows={}, max_picks={})",
            rt.layout.max_rows,
            rt.layout.max_picks,
        );
        ensure!(
            ctx.config.hidden_size == fq4.hidden_size
                && ctx.config.moe_intermediate_size == fq4.inter_size
                && ctx.config.num_experts == fq4.num_experts,
            "FQ4 prefill layer {} geometry mismatch: config=({}, {}, {}), fq4=({}, {}, {})",
            fq4.layer_idx,
            ctx.config.hidden_size,
            ctx.config.moe_intermediate_size,
            ctx.config.num_experts,
            fq4.hidden_size,
            fq4.inter_size,
            fq4.num_experts,
        );
        let b_sizes = ctx.buffers.sizes();
        let inter_bytes = picks * fq4.inter_size * 2;
        let down_bytes = picks * fq4.hidden_size * 2;
        ensure!(
            inter_bytes <= b_sizes.expert_gate_out
                && inter_bytes <= b_sizes.expert_up_out
                && down_bytes <= b_sizes.expert_down_out,
            "FQ4 prefill arena too small for rows={rows} picks={picks}: need inter={inter_bytes} B / down={down_bytes} B, have ({}, {}, {})",
            b_sizes.expert_gate_out,
            b_sizes.expert_up_out,
            b_sizes.expert_down_out,
        );

        // Build `BM=64` CSR worklist directly from `moe_sort_by_expert`'s `expert_offsets`.
        KernelLaunch::new(ctx.gpu, rt.kernels.csr_worklist_from_offsets)
            .grid([1, 1, 1])
            .block([FQ4_BLOCK_THREADS, 1, 1])
            .arg_ptr(expert_offsets)
            .arg_ptr(rt.work_eid())
            .arg_ptr(rt.work_row_start())
            .arg_ptr(rt.work_cnt())
            .arg_ptr(rt.d_num_chunks())
            .arg_u32(fq4.num_experts as u32)
            .launch(stream)?;

        Self::launch_fq4_csr_gemms(
            fq4,
            &rt,
            input,
            expert_offsets,
            sorted_token_ids,
            ctx.buffers.expert_gate_out(),
            ctx.buffers.expert_up_out(),
            ctx.buffers.expert_down_out(),
            rows,
            picks,
            ctx.gpu,
            stream,
        )?;

        if !FQ4_PREFILL_RECEIPT_LOGGED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                "QWEN4_FQ4_PREFILL_ENGAGED layer={} rows={rows} experts={} H={} I={} sg={} has_res={}",
                fq4.layer_idx,
                fq4.num_experts,
                fq4.hidden_size,
                fq4.inter_size,
                fq4.w1.scale_group,
                fq4.w1.has_res,
            );
        }
        Ok(())
    }

    /// Decode (`M = 1`) and verify (`M = 2..=256`) routed + shared MoE dispatch given
    /// router `indices_dev` (`[rows, top_k]` u32) and `weights_dev` (`[rows, top_k]` f32).
    ///
    /// Zero allocations, zero host syncs, 100% CUDA-graph-capturable.
    ///
    /// # Errors
    ///
    /// Returns an error if buffer sizing or kernel launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_fq4_routed_and_shared(
        &self,
        fq4: &Fq4Qwen4RoutedExperts,
        input: DevicePtr,
        indices_dev: DevicePtr,
        weights_dev: DevicePtr,
        shared_gate_out: DevicePtr,
        shared_up_out: DevicePtr,
        shared_down_out: DevicePtr,
        output: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let rt = runtime_state_ready()?;
        let h = ctx.config.hidden_size;
        let inter = ctx.config.moe_intermediate_size;
        let top_k = ctx.config.num_experts_per_tok;
        let picks = rows
            .checked_mul(top_k)
            .context("FQ4 verify/decode picks overflow")?;
        ensure!(
            rows > 0 && rows <= rt.layout.max_rows && picks <= rt.layout.max_picks,
            "FQ4 verify/decode rows={rows} (picks={picks}) exceeds pre-allocated scratch"
        );
        ensure!(
            h == fq4.hidden_size
                && inter == fq4.inter_size
                && ctx.config.num_experts == fq4.num_experts,
            "FQ4 verify/decode layer {} geometry mismatch",
            fq4.layer_idx,
        );
        let b_sizes = ctx.buffers.sizes();
        let inter_bytes = picks * inter * 2;
        let down_bytes = picks * h * 2;
        ensure!(
            inter_bytes <= b_sizes.expert_gate_out
                && inter_bytes <= b_sizes.expert_up_out
                && down_bytes <= b_sizes.expert_down_out,
            "FQ4 verify/decode arena too small for rows={rows} picks={picks}"
        );

        let is_ep = ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1);
        if is_ep {
            let (ep_start, ep_end) = ctx.config.local_expert_range();
            super::qwen4_compact_ops::launch_ep_mask_remote_weights(
                ctx.gpu,
                indices_dev,
                weights_dev,
                ep_start,
                ep_end,
                picks as u32,
                stream,
            )?;
        }

        // 1. Zero-sync CSR bucketing (`indices_dev -> expert_offsets, row2tok, tok2row, work_*`).
        KernelLaunch::new(ctx.gpu, rt.kernels.csr_bucket)
            .grid([1, 1, 1])
            .block([FQ4_BLOCK_THREADS, 1, 1])
            .arg_ptr(indices_dev)
            .arg_ptr(rt.expert_offsets())
            .arg_ptr(rt.row2tok())
            .arg_ptr(rt.tok2row())
            .arg_ptr(rt.work_eid())
            .arg_ptr(rt.work_row_start())
            .arg_ptr(rt.work_cnt())
            .arg_ptr(rt.d_num_chunks())
            .arg_u32(picks as u32)
            .arg_u32(top_k as u32)
            .launch(stream)?;

        // 2. FQ4 routed expert GEMMs (`w13 -> SiLU + Q_in_w2 -> w2`).
        let expert_down_out = ctx.buffers.expert_down_out();
        Self::launch_fq4_csr_gemms(
            fq4,
            &rt,
            input,
            rt.expert_offsets(),
            rt.row2tok(),
            ctx.buffers.expert_gate_out(),
            ctx.buffers.expert_up_out(),
            expert_down_out,
            rows,
            picks,
            ctx.gpu,
            stream,
        )?;

        // 3. Weighted top-k reduction from CSR `expert_down_out` -> `output [rows, H]` BF16.
        KernelLaunch::new(ctx.gpu, rt.kernels.reduce_csr_bf16)
            .grid([rows as u32, 1, 1])
            .block([FQ4_BLOCK_THREADS, 1, 1])
            .arg_ptr(expert_down_out)
            .arg_ptr(rt.tok2row())
            .arg_ptr(weights_dev)
            .arg_ptr(output)
            .arg_u32(rows as u32)
            .arg_u32(h as u32)
            .arg_u32(top_k as u32)
            .launch(stream)?;

        // 4. EP all-reduce (if multi-GPU EP) before adding shared expert so shared is not doubled.
        if is_ep && let Some(comm) = ctx.comm {
            if ctx.graph_capture {
                comm.all_reduce(output.0, rows * h * 2)?;
            } else {
                comm.all_reduce_async(output.0, rows * h * 2, stream)?;
            }
        }

        // 5. Shared expert + sigmoid gate blend (`output += sigmoid(dot(input, gate)) * shared`).
        let has_shared =
            ctx.config.shared_expert_intermediate_size > 0 && !shared_down_out.is_null();
        if has_shared {
            self.run_fq4_shared_expert(
                input,
                shared_gate_out,
                shared_up_out,
                shared_down_out,
                rows,
                ctx,
                stream,
            )?;
            if self.weights.shared_expert_gate.weight.is_null() {
                ops::residual_add(
                    ctx.gpu,
                    self.bf16_residual_add,
                    output,
                    shared_down_out,
                    (rows * h) as u32,
                    stream,
                )?;
            } else {
                ops::moe_batched_blend(
                    ctx.gpu,
                    self.moe_batched_blend,
                    output,
                    shared_down_out,
                    input,
                    self.weights.shared_expert_gate.weight,
                    h as u32,
                    rows as u32,
                    stream,
                )?;
            }
        }

        if !FQ4_VERIFY_RECEIPT_LOGGED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                "QWEN4_FQ4_DECODE_VERIFY_ENGAGED layer={} rows={rows} experts={} H={} I={} sg={} has_res={}",
                fq4.layer_idx,
                fq4.num_experts,
                fq4.hidden_size,
                fq4.inter_size,
                fq4.w1.scale_group,
                fq4.w1.has_res,
            );
        }
        Ok(())
    }

    /// Single-token (`M = 1`) decode entry point for `forward.rs` when `self.fq4_routed()` is active.
    ///
    /// Runs router GEMV + top-k softmax/sigmoid + FQ4 CSR routed MoE + shared expert + sigmoid blend.
    /// Zero allocations, zero host syncs, 100% CUDA-graph-capturable.
    ///
    /// # Errors
    ///
    /// Returns an error if FQ4 weights are absent or any kernel launch fails.
    #[allow(dead_code)]
    pub(crate) fn forward_fq4_decode(
        &self,
        input: DevicePtr,
        output: DevicePtr,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let fq4 = self
            .fq4_routed()
            .context("forward_fq4_decode called on a non-FQ4 MoE layer")?;
        let h = ctx.config.hidden_size as u32;
        let num_experts = ctx.config.num_experts as u32;
        let top_k = ctx.config.num_experts_per_tok as u32;
        let router_in = self.router_input(input, 1, h, ctx, stream)?;
        let gate_logits = ctx.buffers.gate_logits();
        if let Some(ref nvfp4) = self.gate_nvfp4 {
            ops::w4a16_gemv(
                ctx.gpu,
                self.w4a16_gemv,
                router_in,
                nvfp4,
                gate_logits,
                num_experts,
                h,
                stream,
            )?;
        } else {
            ensure!(
                !self.weights.gate.weight.is_null(),
                "FQ4 decode BF16 router weight is null"
            );
            ops::dense_gemv(
                ctx.gpu,
                self.dense_gemv,
                router_in,
                &self.weights.gate,
                gate_logits,
                num_experts,
                h,
                stream,
            )?;
        }
        let indices_dev = ctx.buffers.scratch();
        let weights_dev = indices_dev.offset(top_k as usize * 4);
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
                1,
                stream,
            )?;
        } else {
            ops::moe_topk_softmax_batched(
                ctx.gpu,
                self.moe_topk_batched,
                gate_logits,
                indices_dev,
                weights_dev,
                num_experts,
                top_k,
                ctx.config.norm_topk_prob,
                1,
                stream,
            )?;
        }
        let shared_gate_out = ctx.buffers.logits();
        let shared_up_out = ctx.buffers.ssm_qkvz();
        let shared_down_out = ctx.buffers.attn_output();
        self.forward_fq4_routed_and_shared(
            &fq4,
            input,
            indices_dev,
            weights_dev,
            shared_gate_out,
            shared_up_out,
            shared_down_out,
            output,
            1,
            ctx,
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_35b_e8_24_words_per_expert_is_exact_3_25_bpw() {
        let w13_words = words_per_expert(
            FQ4_QWEN4_INTER,
            FQ4_QWEN4_HIDDEN,
            FQ4_QWEN4_SCALE_GROUP,
            true,
        )
        .unwrap();
        let w2_words = words_per_expert(
            FQ4_QWEN4_HIDDEN,
            FQ4_QWEN4_INTER,
            FQ4_QWEN4_SCALE_GROUP,
            true,
        )
        .unwrap();
        // 512 * 2048 = 1,048,576 weights; 3.25 bpw = 425,984 bytes = 106,496 u32 words.
        assert_eq!(w13_words, 106_496);
        assert_eq!(w2_words, 106_496);
        assert_eq!(w13_words * 4, 425_984);
        assert_eq!(w2_words * 4, 425_984);
        // Each expert is 3 * 425,984 = 1,277,952 bytes (exact multiple of 4096).
        let per_expert_bytes = (2 * w13_words + w2_words) * 4;
        assert_eq!(per_expert_bytes, 1_277_952);
        assert_eq!(per_expert_bytes % 4096, 0);
        // 256 experts/layer * 40 layers = 13,086,228,480 bytes (~13.09 GB).
        let per_layer_bytes = per_expert_bytes * FQ4_QWEN4_EXPERTS;
        assert_eq!(per_layer_bytes, 327_155_712);
        assert_eq!(per_layer_bytes * 40, 13_086_228_480);

        // Verify exact 3.250000 bpw.
        let total_weights_per_expert = 3 * FQ4_QWEN4_INTER * FQ4_QWEN4_HIDDEN;
        assert_eq!(per_expert_bytes * 8 * 4, total_weights_per_expert * 13);
    }

    #[test]
    fn words_per_expert_rejects_invalid_geometry() {
        assert!(words_per_expert(0, 2048, 16, true).is_err());
        assert!(words_per_expert(512, 0, 16, true).is_err());
        assert!(words_per_expert(512, 2000, 16, true).is_err());
        assert!(words_per_expert(512, 2048, 32, true).is_err());
    }

    #[test]
    fn scratch_layout_sizes_and_alignment_for_verify_and_prefill() {
        for rows in [1usize, 16, 256, FQ4_QWEN4_MAX_PREFILL_ROWS] {
            let layout = Fq4ScratchLayout::compute(
                rows,
                FQ4_QWEN4_HIDDEN,
                FQ4_QWEN4_INTER,
                FQ4_QWEN4_EXPERTS,
                FQ4_QWEN4_TOP_K,
            )
            .unwrap();
            assert_eq!(layout.max_rows, rows);
            assert_eq!(layout.max_picks, rows * FQ4_QWEN4_TOP_K);
            assert_eq!(
                layout.max_chunks,
                FQ4_QWEN4_EXPERTS + (rows * FQ4_QWEN4_TOP_K) / 64
            );
            for off in [
                layout.tok_a_packed_off,
                layout.tok_a_scale_off,
                layout.tok_a_scale2_off,
                layout.h_packed_off,
                layout.h_scale_off,
                layout.h_scale2_off,
                layout.expert_offsets_off,
                layout.row2tok_off,
                layout.tok2row_off,
                layout.work_eid_off,
                layout.work_row_start_off,
                layout.work_cnt_off,
                layout.d_num_chunks_off,
                layout.total_bytes,
            ] {
                assert_eq!(off % FQ4_ALIGN_BYTES, 0, "unaligned offset {off}");
            }
            // Strictly monotonic, non-overlapping sections.
            assert!(layout.tok_a_packed_off < layout.tok_a_scale_off);
            assert!(layout.tok_a_scale_off < layout.tok_a_scale2_off);
            assert!(layout.tok_a_scale2_off < layout.h_packed_off);
            assert!(layout.h_packed_off < layout.h_scale_off);
            assert!(layout.h_scale_off < layout.h_scale2_off);
            assert!(layout.h_scale2_off < layout.expert_offsets_off);
            assert!(layout.expert_offsets_off < layout.row2tok_off);
            assert!(layout.row2tok_off < layout.tok2row_off);
            assert!(layout.tok2row_off < layout.work_eid_off);
            assert!(layout.work_eid_off < layout.work_row_start_off);
            assert!(layout.work_row_start_off < layout.work_cnt_off);
            assert!(layout.work_cnt_off < layout.d_num_chunks_off);
            assert!(layout.d_num_chunks_off < layout.total_bytes);
        }

        // Full 8192-row prefill scratch stays compact (~29.1 MiB).
        let full = Fq4ScratchLayout::compute(
            FQ4_QWEN4_MAX_PREFILL_ROWS,
            FQ4_QWEN4_HIDDEN,
            FQ4_QWEN4_INTER,
            FQ4_QWEN4_EXPERTS,
            FQ4_QWEN4_TOP_K,
        )
        .unwrap();
        assert!(
            full.total_bytes < 32 * 1024 * 1024,
            "expected < 32 MiB scratch, got {} B",
            full.total_bytes
        );
    }

    #[test]
    fn layer_file_path_formatting() {
        let dir = Path::new("/tmp/qwen4_fq4");
        assert_eq!(
            fq4_layer_file_path(dir, 0),
            PathBuf::from("/tmp/qwen4_fq4/layer_00.fq4")
        );
        assert_eq!(
            fq4_layer_file_path(dir, 39),
            PathBuf::from("/tmp/qwen4_fq4/layer_39.fq4")
        );
    }
}
