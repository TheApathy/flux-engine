// SPDX-License-Identifier: AGPL-3.0-only

//! Native CUDA 13.0 cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`) fast
//! projection backend for Flash-Next dense projections (`qkvz`, `ssm.out`,
//! `q_proj`, `k_proj`, `v_proj`, `o_proj`).
//!
//! Selected by `ATLAS_QWEN4_FAST_PROJ_NVFP4`:
//! - absent / `""` / `"auto"`: auto-selects `"all"` on high-SM Blackwell GPUs
//!   (`active_sm_count() > 64` AND `active_compute_capability() >= 10.0`, e.g.
//!   SM120/SM103) and stays `"off"` on GB10 (`active_sm_count() <= 64`) and
//!   pre-Blackwell GPUs (`CC < 10.0`, preserving exact existing FP8/W4A16 behavior).
//! - `"0"` / `"off"` / `"false"`: explicitly disabled everywhere.
//! - `"wide"`: wide dense projections (`N >= 2560`: `qkvz`, `ssm.out`,
//!   `q_proj`, `o_proj`), keeping narrow `k_proj`/`v_proj` (`N = 512`) on FP8.
//! - `"1"` / `"all"` / `"on"` / `"true"`: all eligible dense projections
//!   (`N >= 512`, excluding MoE router `qg == Some((0, 0))`, hyperconnections,
//!   and `lm_head`).
//!
//! Zero host synchronization per call: activation `amax`, `128x4` UE4M3 block
//! scales, packed E2M1 nibbles, and device FP32 `alpha = act_scale2 * weight_scale_2`
//! are produced on stream and passed via [`BlockScaleScalars::device_alpha`],
//! making the steady-state path 100% CUDA-graph capture safe.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, bail};
use spark_runtime::cublaslt::{
    self, BlockScaleScalars, GemmDtype, NVFP4_BLOCK_SIZE, block_scale_padded_bytes,
};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use crate::weight_map::QuantizedWeight;

/// Primary selector gating native cuBLASLt NVFP4 dense projections.
pub(crate) const NVFP4_SELECTOR: &str = "ATLAS_QWEN4_FAST_PROJ_NVFP4";

/// Opt-in selector gating interior-layer NVFP4 GDN `QKVZ` prefill on full chunks while keeping
/// the first `first_keep_fp8` and last `last_keep_fp8` layers on FP8 (default OFF).
///
/// Accepted tokens:
/// - absent / `""` / `"0"` / `"off"` / `"false"` -> [`InteriorQkvzNvfp4Policy::Disabled`]
/// - `"1"` / `"on"` / `"true"` / `"8/8"` -> protect first 8 & last 8 layers (`min_rows = 256`)
/// - `"<first>/<last>"` (e.g. `"8/8"`, `"6/6"`) -> custom edge protection (`min_rows = 256`)
/// - `"<first>/<last>:<min_rows>"` (e.g. `"8/8:512"`) -> custom edge protection + chunk floor
///
/// Any malformed token fails closed on the first prefill.
pub(crate) const INTERIOR_QKVZ_NVFP4_SELECTOR: &str = "ATLAS_QWEN4_PREFILL_INTERIOR_QKVZ_NVFP4";

/// Default protected leading and trailing FP8 layer count for `W8-1` (`8/8` on 40-layer Qwen4-35B-A3B).
pub(crate) const DEFAULT_INTERIOR_QKVZ_EDGE_LAYERS: usize = 8;

/// Default minimum prefill chunk size (rows) for interior `8/8` NVFP4 GDN `QKVZ`.
pub(crate) const DEFAULT_INTERIOR_QKVZ_MIN_ROWS: usize = 256;

/// Opt-in policy for interior-layer NVFP4 GDN `QKVZ` prefill (keeping edge layers on FP8).
///
/// # Chunking / prefix-cache caveat
/// Because admission requires `rows >= min_rows` (default `256`), a prompt split into a full
/// chunk plus a short tail (e.g. `8192 + 100` rows) runs NVFP4 on the full chunk and FP8 on
/// the `< min_rows` tail. Outputs can therefore differ slightly across chunk or prefix-cache
/// boundaries (`ATLAS_DETERMINISTIC_BATCH=1` disables this policy automatically).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum InteriorQkvzNvfp4Policy {
    /// Disabled (default): preserve exact existing FP8 / global-NVFP4 behavior.
    #[default]
    Disabled,
    /// Enable native Blackwell NVFP4 GDN `QKVZ` on full prefill chunks (`rows >= min_rows`)
    /// strictly for interior layers `layer_idx in first_keep_fp8..(num_hidden_layers - last_keep_fp8)`.
    Interior {
        first_keep_fp8: usize,
        last_keep_fp8: usize,
        min_rows: usize,
    },
}

impl InteriorQkvzNvfp4Policy {
    /// Pure eligibility predicate for one SSM prefill call.
    ///
    /// Fails closed (returns `false`) when disabled, `layer_idx` is unknown, `rows < min_rows`,
    /// `first_keep_fp8 + last_keep_fp8 >= num_hidden_layers`, `layer_idx` lies in the protected
    /// leading or trailing edge layers, or deterministic-batch / parity-check / LoRA is active.
    #[inline]
    #[must_use]
    pub(crate) const fn admits_layer_and_rows(
        self,
        layer_idx: Option<usize>,
        num_hidden_layers: usize,
        rows: usize,
        det_batch: crate::layers::deterministic_batch::DeterministicBatchPolicy,
        check_active: bool,
        lora_active: bool,
    ) -> bool {
        let Self::Interior {
            first_keep_fp8,
            last_keep_fp8,
            min_rows,
        } = self
        else {
            return false;
        };
        if det_batch.is_enabled() || check_active || lora_active || rows < min_rows {
            return false;
        }
        let Some(layer) = layer_idx else {
            return false;
        };
        if first_keep_fp8.saturating_add(last_keep_fp8) >= num_hidden_layers {
            return false;
        }
        layer >= first_keep_fp8 && layer < num_hidden_layers - last_keep_fp8
    }
}

/// Strictly parse [`INTERIOR_QKVZ_NVFP4_SELECTOR`] (fail-closed on any unrecognized token).
pub(crate) fn parse_interior_qkvz_policy(raw: Option<&str>) -> Result<InteriorQkvzNvfp4Policy> {
    let Some(raw) = raw else {
        return Ok(InteriorQkvzNvfp4Policy::Disabled);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(InteriorQkvzNvfp4Policy::Disabled);
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "0" | "off" | "false" => return Ok(InteriorQkvzNvfp4Policy::Disabled),
        "1" | "on" | "true" => {
            return Ok(InteriorQkvzNvfp4Policy::Interior {
                first_keep_fp8: DEFAULT_INTERIOR_QKVZ_EDGE_LAYERS,
                last_keep_fp8: DEFAULT_INTERIOR_QKVZ_EDGE_LAYERS,
                min_rows: DEFAULT_INTERIOR_QKVZ_MIN_ROWS,
            });
        }
        _ => {}
    }

    let (edges_str, min_rows) = match trimmed.split_once(':') {
        Some((edges, min_str)) => {
            if min_str.is_empty() || !min_str.bytes().all(|b| b.is_ascii_digit()) {
                bail!(
                    "{INTERIOR_QKVZ_NVFP4_SELECTOR}: invalid min_rows {min_str:?} in {raw:?} (expected positive integer)"
                );
            }
            let parsed = min_str.parse::<usize>().map_err(|_| {
                anyhow::anyhow!("{INTERIOR_QKVZ_NVFP4_SELECTOR}: min_rows overflow in {raw:?}")
            })?;
            if parsed == 0 {
                bail!("{INTERIOR_QKVZ_NVFP4_SELECTOR}: min_rows must be >= 1 in {raw:?}");
            }
            (edges, parsed)
        }
        None => (trimmed, DEFAULT_INTERIOR_QKVZ_MIN_ROWS),
    };

    let Some((first_str, last_str)) = edges_str.split_once('/') else {
        bail!(
            "{INTERIOR_QKVZ_NVFP4_SELECTOR}: unknown value {raw:?} (expected 0/off, 1/on, or <first>/<last>[:<min_rows>])"
        );
    };
    if first_str.is_empty()
        || last_str.is_empty()
        || !first_str.bytes().all(|b| b.is_ascii_digit())
        || !last_str.bytes().all(|b| b.is_ascii_digit())
    {
        bail!(
            "{INTERIOR_QKVZ_NVFP4_SELECTOR}: invalid edge counts in {raw:?} (expected <first>/<last>[:<min_rows>])"
        );
    }
    let first_keep_fp8 = first_str.parse::<usize>().map_err(|_| {
        anyhow::anyhow!("{INTERIOR_QKVZ_NVFP4_SELECTOR}: first_keep_fp8 overflow in {raw:?}")
    })?;
    let last_keep_fp8 = last_str.parse::<usize>().map_err(|_| {
        anyhow::anyhow!("{INTERIOR_QKVZ_NVFP4_SELECTOR}: last_keep_fp8 overflow in {raw:?}")
    })?;
    Ok(InteriorQkvzNvfp4Policy::Interior {
        first_keep_fp8,
        last_keep_fp8,
        min_rows,
    })
}

/// Strictly parse an optional OS string for [`INTERIOR_QKVZ_NVFP4_SELECTOR`] (fail-closed on
/// non-UTF-8 or any unrecognized token).
pub(crate) fn parse_interior_qkvz_policy_os(
    raw: Option<&std::ffi::OsStr>,
) -> Result<InteriorQkvzNvfp4Policy> {
    let Some(os_val) = raw else {
        return Ok(InteriorQkvzNvfp4Policy::Disabled);
    };
    let Some(utf8) = os_val.to_str() else {
        bail!("{INTERIOR_QKVZ_NVFP4_SELECTOR}: environment value must be valid UTF-8");
    };
    parse_interior_qkvz_policy(Some(utf8))
}

/// Process-wide parsed [`InteriorQkvzNvfp4Policy`]; malformed or non-UTF-8 values fail closed
/// on first prefill.
pub(crate) fn interior_qkvz_policy() -> Result<InteriorQkvzNvfp4Policy> {
    static POLICY: OnceLock<std::result::Result<InteriorQkvzNvfp4Policy, String>> = OnceLock::new();
    POLICY
        .get_or_init(|| {
            parse_interior_qkvz_policy_os(std::env::var_os(INTERIOR_QKVZ_NVFP4_SELECTOR).as_deref())
                .map_err(|e| e.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Toggle for fused BA projection + GDN gate transform directly from pre-quantized
/// NVFP4 activations (`default ON` when [`NVFP4_SELECTOR`] is enabled; set `0`/`off`/`false`
/// to keep the BF16 cuBLASLt BA GEMM + `mixed` BF16 writeback).
pub(crate) const BA_NVFP4_SELECTOR: &str = "ATLAS_QWEN4_PREFILL_BA_NVFP4";

/// Toggle for native Blackwell W4A4 MoE router GEMM (`qwen4_router_w4a4_gemm`) reading
/// pre-quantized linear NVFP4 activations (`w4_xq` + `w4_xs` + `w4_xscale2`) directly
/// from `hc_inject_upmix_bm64_mxfp8_w4a4_gate`, eliminating the 41 MiB/layer FP8 `a8_out`
/// write + read across all 48 MoE layers (`default ON` on Blackwell SM100+/SM120+; set
/// `0`/`off`/`false` to keep the FP8 router + `a8_out` path).
pub(crate) const ROUTER_W4A4_SELECTOR: &str = "ATLAS_QWEN4_PREFILL_ROUTER_W4A4";

/// Returns `true` when fused NVFP4 BA projection is enabled (default ON whenever
/// native cuBLASLt NVFP4 projections are active).
#[must_use]
pub(crate) fn ba_nvfp4_enabled() -> bool {
    if !mode_or_off().is_enabled() {
        return false;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var(BA_NVFP4_SELECTOR)
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
        )
    })
}

/// Toggle for QSA indexer `iq_proj` (N=512) and `ik_proj` (N=128) reading pre-quantized
/// `128x4` NVFP4 activations directly from `NVFP4_SCRATCH`, allowing all 12 Attention
/// layers to skip writing BF16 `mixed` (81.9 MiB/layer) from `hc_combine_mxfp8_nvfp4`
/// (`default ON` when [`NVFP4_SELECTOR`] is enabled; set `0`/`off`/`false` to disable).
pub(crate) const QSA_IQ_NVFP4_SELECTOR: &str = "ATLAS_QWEN4_PREFILL_QSA_IQ_NVFP4";

/// Returns `true` when QSA `iq_proj`/`ik_proj` from pre-quantized NVFP4 is enabled.
#[must_use]
pub(crate) fn qsa_iq_nvfp4_enabled() -> bool {
    if !mode_or_off().is_enabled() {
        return false;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var(QSA_IQ_NVFP4_SELECTOR)
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
        )
    })
}

/// Returns `true` when native Blackwell W4A4 MoE router GEMM is enabled.
#[must_use]
pub(crate) fn router_w4a4_enabled() -> bool {
    if !mode_or_off().is_enabled() {
        return false;
    }
    if atlas_core::device::active_compute_capability().is_none_or(|(maj, _)| maj < 12) {
        return false;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var(ROUTER_W4A4_SELECTOR)
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
        )
    })
}

/// Optional override for the minimum batched-verify row count (`scope_active`)
/// at which cuBLASLt NVFP4 supersedes single-launch coalesced W4A16.
pub(crate) const NVFP4_MIN_M_ENV: &str = "ATLAS_QWEN4_FAST_PROJ_NVFP4_MIN_M";

/// Minimum output width `N` admitted in [`Nvfp4FastProjMode::Wide`] mode
/// (`ssm.qkvz` 16384/12288, `attn.q_proj` 12288/8192, `ssm.out` 2560/2048, `attn.o_proj` 2560/2048).
pub(crate) const NVFP4_WIDE_MIN_N: usize = 2_048;

/// Minimum output width `N` admitted in [`Nvfp4FastProjMode::All`] mode
/// (adds `attn.k_proj` / `attn.v_proj` at `N = 512`).
pub(crate) const NVFP4_ALL_MIN_N: usize = 512;

/// Maximum output width `N` admitted for dense projections (excludes `lm_head`
/// vocabulary projections at `N >= 65536` from 4-bit activation quantization).
pub(crate) const NVFP4_MAX_N: usize = 32_768;

/// Minimum inner width `K` admitted (excludes short-K `hc.up` at `K = 320`).
pub(crate) const NVFP4_MIN_K: usize = 1_024;

/// Default minimum batch rows inside batched verify (`scope_active == true`)
/// on GB10 (`sm_count <= 64`) where cuBLASLt NVFP4 supersedes single-launch
/// coalesced W4A16.
pub(crate) const DEFAULT_NVFP4_VERIFY_MIN_M: usize = 64;

/// Default minimum batch rows inside batched verify (`scope_active == true`)
/// on high-SM Blackwell GPUs (`sm_count > 64`), keeping `C=4/8` (`rows=32..64`)
/// and ragged `C=16` on cuBLASLt NVFP4 Tensor Cores.
pub(crate) const DEFAULT_NVFP4_VERIFY_MIN_M_HIGH_SM: usize = 32;

/// Minimum batched-verify row capacity pre-allocated for CUDA-graph safety.
const VERIFY_SCRATCH_MIN_M: usize = 256;

/// Minimum inner-width capacity pre-allocated for Flash-Next dense projections
/// (`ssm.out` / `attn.o_proj` use `K = 6144`).
const SCRATCH_MIN_K: usize = 6_144;

/// Maximum `grid.y` for `qwen4_nvfp4_act_quant` kernels (grid-stride loops
/// cover larger row counts cleanly without exceeding CUDA's 65535 Y limit).
const MAX_QUANT_GRID_Y: u32 = 32_768;

/// Kernel module name built from `kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_nvfp4_act_quant.cu`.
const QUANT_MODULE: &str = "qwen4_nvfp4_act_quant";

/// Selection mode for `ATLAS_QWEN4_FAST_PROJ_NVFP4`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum Nvfp4FastProjMode {
    /// Disabled (default): preserve exact existing FP8 and coalesced W4A16 paths.
    #[default]
    Off,
    /// Wide dense projections (`N >= 2560`: `qkvz`, `ssm.out`, `q_proj`, `o_proj`);
    /// narrow `k_proj`/`v_proj` (`N = 512`) remain on FP8 for KV-precision A/B.
    Wide,
    /// All eligible Flash-Next dense projections (`N >= 512`: `qkvz`, `ssm.out`,
    /// `q_proj`, `k_proj`, `v_proj`, `o_proj`; excludes MoE router, hyperconnections,
    /// and `lm_head`).
    All,
}

impl Nvfp4FastProjMode {
    /// Returns `true` when any native NVFP4 projection mode is enabled.
    #[inline]
    #[must_use]
    pub(crate) const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Minimum output width `N` admitted by this mode.
    #[inline]
    #[must_use]
    pub(crate) const fn min_n(self) -> usize {
        match self {
            Self::Off => usize::MAX,
            Self::Wide => NVFP4_WIDE_MIN_N,
            Self::All => NVFP4_ALL_MIN_N,
        }
    }

    /// Short telemetry label for one-time engagement logs.
    #[inline]
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Wide => "wide",
            Self::All => "all",
        }
    }

    /// Whether a projection weight `(n, k, qg)` is eligible for native cuBLASLt NVFP4.
    ///
    /// Excludes the MoE router sentinel `qg == Some((0, 0))`, hyperconnections
    /// (`N = 320` or `K = 320`), `lm_head` (`N > 32768`), and shapes violating
    /// cuBLASLt NVFP4 alignment (`n % 16 == 0`, `k % 32 == 0`).
    #[inline]
    #[must_use]
    pub(crate) const fn admits_weight(
        self,
        n: usize,
        k: usize,
        qg: Option<(usize, usize)>,
    ) -> bool {
        if !self.is_enabled() {
            return false;
        }
        if let Some((heads, head_dim)) = qg
            && (heads == 0
                || head_dim == 0
                || heads.saturating_mul(head_dim).saturating_mul(2) != n)
        {
            return false;
        }
        n >= self.min_n()
            && n <= NVFP4_MAX_N
            && k >= NVFP4_MIN_K
            && n.is_multiple_of(16)
            && k.is_multiple_of(32)
    }

    /// Policy-aware variant of [`Self::admits_call`].
    ///
    /// Under `ATLAS_DETERMINISTIC_BATCH=1`, batched-verify scopes (`scope_active == true`)
    /// never switch from exact scalar GEMV to cuBLASLt NVFP4 at `m >= verify_min_m`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[must_use]
    pub(crate) const fn admits_call_with_policy(
        self,
        m: usize,
        n: usize,
        k: usize,
        ldc: usize,
        qg: Option<(usize, usize)>,
        scope_active: bool,
        verify_min_m: usize,
        det_batch: crate::layers::deterministic_batch::DeterministicBatchPolicy,
    ) -> bool {
        if det_batch.is_enabled() && scope_active {
            return false;
        }
        self.admits_call(m, n, k, ldc, qg, scope_active, verify_min_m)
    }

    /// Whether a full projection call `(m, n, k, ldc, qg)` should execute on
    /// native cuBLASLt NVFP4 under `scope_active` (batched verify vs prefill).
    ///
    /// In prefill (`!scope_active`), every `m >= 1` is admitted so short warmup
    /// prompts never fall back to FP8 and materialize the 2.55 GiB FP8 weight cache.
    /// In batched verify (`scope_active`), `m >= verify_min_m` hands compute-bound
    /// wide cohorts (`M = 64..=256`) to cuBLASLt NVFP4 while keeping small `M` on
    /// single-launch coalesced W4A16.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[must_use]
    pub(crate) const fn admits_call(
        self,
        m: usize,
        n: usize,
        k: usize,
        ldc: usize,
        qg: Option<(usize, usize)>,
        scope_active: bool,
        verify_min_m: usize,
    ) -> bool {
        if !self.admits_weight(n, k, qg) || m == 0 || ldc < n || !ldc.is_multiple_of(8) {
            return false;
        }
        if scope_active {
            m >= verify_min_m
        } else {
            true
        }
    }

    /// Policy-aware variant of [`Self::admits_coalesced_verify`].
    #[inline]
    #[must_use]
    pub(crate) const fn admits_coalesced_verify_with_policy(
        self,
        scope_active: bool,
        m: usize,
        n: usize,
        k: usize,
        verify_min_m: usize,
        det_batch: crate::layers::deterministic_batch::DeterministicBatchPolicy,
    ) -> bool {
        if det_batch.is_enabled() {
            return false;
        }
        self.admits_coalesced_verify(scope_active, m, n, k, verify_min_m)
    }

    /// Whether a `try_coalesced_nvfp4_w4a16_gemm` call inside a batched-verify
    /// dense TC scope should upgrade to native cuBLASLt NVFP4.
    ///
    /// Restricts to wide dense projections (`N >= 2560`: `ssm.qkvz`, `ssm.out`,
    /// `attn.q_proj`, `attn.o_proj`) so MoE router (`N = 512`), hyperconnections
    /// (`N = 320` or `K = 320`), and `lm_head` (`N >= 65536`) are never diverted.
    #[inline]
    #[must_use]
    pub(crate) const fn admits_coalesced_verify(
        self,
        scope_active: bool,
        m: usize,
        n: usize,
        k: usize,
        verify_min_m: usize,
    ) -> bool {
        scope_active
            && self.is_enabled()
            && m >= verify_min_m
            && n >= NVFP4_WIDE_MIN_N
            && n <= NVFP4_MAX_N
            && k >= NVFP4_MIN_K
            && n.is_multiple_of(16)
            && k.is_multiple_of(32)
    }
}

/// SM count threshold above which unset/`"auto"` [`NVFP4_SELECTOR`] auto-enables
/// on Blackwell GPUs (keeping GB10 `<= 64` SMs [`Nvfp4FastProjMode::Off`]).
pub(crate) const NVFP4_HIGH_SM_THRESHOLD: u32 = 64;

/// Minimum CUDA compute capability major version required for auto-enabling
/// native cuBLASLt NVFP4 (Blackwell `SM100+` / `SM120+`; prevents Hopper/Ada/Ampere
/// `> 64`-SM GPUs from attempting unsupported FP4 Tensor Core GEMMs).
pub(crate) const NVFP4_MIN_COMPUTE_MAJOR: u32 = 10;

/// Parse `ATLAS_QWEN4_FAST_PROJ_NVFP4` into an explicit override (`Some(mode)`)
/// or device-aware auto selection (`None` for unset / `""` / `"auto"`).
fn parse_mode_override(raw: Option<&str>) -> Result<Option<Nvfp4FastProjMode>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(None),
        "0" | "off" | "false" => Ok(Some(Nvfp4FastProjMode::Off)),
        "wide" => Ok(Some(Nvfp4FastProjMode::Wide)),
        "1" | "all" | "on" | "true" => Ok(Some(Nvfp4FastProjMode::All)),
        other => bail!(
            "{NVFP4_SELECTOR}: unknown mode {other:?} (expected 0/off, auto, wide, 1, or all)"
        ),
    }
}

/// Resolve an optional explicit override against `(sm_count, compute_capability)`:
/// unset/`"auto"` (`None`) defaults to [`Nvfp4FastProjMode::All`] only when
/// `sm_count > 64` AND `compute_major >= 10` (SM120/SM103 Blackwell), staying
/// [`Nvfp4FastProjMode::Off`] on GB10 (`<= 64`) and all pre-Blackwell GPUs.
#[inline]
#[must_use]
pub(crate) const fn resolve_mode_for_device(
    override_mode: Option<Nvfp4FastProjMode>,
    sm_count: u32,
    cc: Option<(u32, u32)>,
) -> Nvfp4FastProjMode {
    match override_mode {
        Some(mode) => mode,
        None if sm_count > NVFP4_HIGH_SM_THRESHOLD
            && matches!(cc, Some((maj, _)) if maj >= NVFP4_MIN_COMPUTE_MAJOR) =>
        {
            Nvfp4FastProjMode::All
        }
        None => Nvfp4FastProjMode::Off,
    }
}

/// Parse `ATLAS_QWEN4_FAST_PROJ_NVFP4` for a GPU with `(sm_count, cc)`:
/// - `None` / `""` / `"auto"`: `All` when `sm_count > 64` and `cc >= 10.0`,
///   `Off` on GB10 (`<= 64`) and non-Blackwell GPUs (`cc < 10.0` or unknown).
/// - `"0"` / `"off"` / `"false"` -> `Off`
/// - `"wide"` -> `Wide`
/// - `"1"` / `"all"` / `"on"` / `"true"` -> `All`
#[cfg(test)]
pub(crate) fn parse_mode_for_device(
    raw: Option<&str>,
    sm_count: u32,
    cc: Option<(u32, u32)>,
) -> Result<Nvfp4FastProjMode> {
    Ok(resolve_mode_for_device(
        parse_mode_override(raw)?,
        sm_count,
        cc,
    ))
}

/// Process-wide parsed [`Nvfp4FastProjMode`]; malformed values fail the first call.
///
/// Caches only the parsed env override so unset/`"auto"` resolves against live
/// `active_sm_count()` and `active_compute_capability()` (preventing pre-CUDA
/// probes from latching uninitialized device properties).
pub(crate) fn mode() -> Result<Nvfp4FastProjMode> {
    static OVERRIDE: OnceLock<std::result::Result<Option<Nvfp4FastProjMode>, String>> =
        OnceLock::new();
    let parsed = OVERRIDE
        .get_or_init(|| {
            parse_mode_override(std::env::var(NVFP4_SELECTOR).ok().as_deref())
                .map_err(|e| e.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)?;
    Ok(resolve_mode_for_device(
        parsed,
        atlas_core::device::active_sm_count(),
        atlas_core::device::active_compute_capability(),
    ))
}

/// Non-fallible view of [`mode`] for pure query sites (e.g. cache-readiness probes).
#[inline]
#[must_use]
pub(crate) fn mode_or_off() -> Nvfp4FastProjMode {
    mode().unwrap_or(Nvfp4FastProjMode::Off)
}

/// Default batched-verify row floor for native cuBLASLt NVFP4 on a GPU with
/// `sm_count` SMs (`32` on `sm_count > 64`, `64` on GB10 `<= 64`).
#[inline]
#[must_use]
pub(crate) const fn nvfp4_verify_min_m_for_sm(sm_count: u32) -> usize {
    if sm_count > NVFP4_HIGH_SM_THRESHOLD {
        DEFAULT_NVFP4_VERIFY_MIN_M_HIGH_SM
    } else {
        DEFAULT_NVFP4_VERIFY_MIN_M
    }
}

/// Parse an explicit positive integer override from `ATLAS_QWEN4_FAST_PROJ_NVFP4_MIN_M`.
#[inline]
#[must_use]
fn parse_verify_min_m_override(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
}

/// Parse `ATLAS_QWEN4_FAST_PROJ_NVFP4_MIN_M` for a GPU with `sm_count` SMs.
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn parse_verify_min_m_for_sm(raw: Option<&str>, sm_count: u32) -> usize {
    parse_verify_min_m_override(raw).unwrap_or_else(|| nvfp4_verify_min_m_for_sm(sm_count))
}

/// Parse `ATLAS_QWEN4_FAST_PROJ_NVFP4_MIN_M` against the active device SM count.
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn parse_verify_min_m(raw: Option<&str>) -> usize {
    parse_verify_min_m_for_sm(raw, atlas_core::device::active_sm_count())
}

/// Minimum batched-verify row count (`scope_active == true`) for native cuBLASLt NVFP4.
///
/// Caches only the parsed env override so unset resolves against live
/// `active_sm_count()` (`32` on `sm_count > 64`, `64` on GB10 `<= 64`).
#[inline]
#[must_use]
pub(crate) fn verify_min_m() -> usize {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    let parsed = *OVERRIDE.get_or_init(|| {
        parse_verify_min_m_override(std::env::var(NVFP4_MIN_M_ENV).ok().as_deref())
    });
    parsed.unwrap_or_else(|| nvfp4_verify_min_m_for_sm(atlas_core::device::active_sm_count()))
}

/// Outcome of routing [`super::fp8_gemm_shared_act`] through native NVFP4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SharedActNvfp4Outcome {
    /// Mode is off, no output is eligible, or kernels/capture state fell back to FP8.
    NotHandled,
    /// All outputs were computed via native NVFP4 with a single activation quantization.
    HandledAll,
}

#[derive(Clone, Copy, Debug)]
struct Nvfp4QuantKernels {
    act_amax: KernelHandle,
    quant_bf16: KernelHandle,
    quant_e4m3: KernelHandle,
    swizzle_weight: KernelHandle,
    compute_alphas4: KernelHandle,
    mul_scale2_dev: KernelHandle,
    ba_gates_from_nvfp4: KernelHandle,
    ba_gates_from_nvfp4_n64: KernelHandle,
    router_w4a4_gemm: KernelHandle,
    router_w4a4_gemm_bn256: KernelHandle,
    router_w4a4_topk_512_k10: KernelHandle,
    bf16_proj_from_nvfp4: KernelHandle,
}

impl Nvfp4QuantKernels {
    #[inline]
    const fn is_complete(self) -> bool {
        self.act_amax.0 != 0
            && self.quant_bf16.0 != 0
            && self.quant_e4m3.0 != 0
            && self.swizzle_weight.0 != 0
            && self.compute_alphas4.0 != 0
    }
}

struct Nvfp4QuantKernelCache {
    primary: OnceLock<(usize, Nvfp4QuantKernels)>,
    fallback: OnceLock<parking_lot::Mutex<HashMap<usize, Nvfp4QuantKernels>>>,
}

impl Nvfp4QuantKernelCache {
    const fn new() -> Self {
        Self {
            primary: OnceLock::new(),
            fallback: OnceLock::new(),
        }
    }

    fn get_or_load(&self, gpu: &dyn GpuBackend) -> Nvfp4QuantKernels {
        let key = gpu_backend_key(gpu);
        if let Some(&(cached_key, cached_val)) = self.primary.get() {
            if cached_key == key {
                return cached_val;
            }
        } else {
            let val = probe_nvfp4_quant_kernels(gpu);
            let &(stored_key, stored_val) = self.primary.get_or_init(|| (key, val));
            if stored_key == key {
                return stored_val;
            }
            let map = self
                .fallback
                .get_or_init(|| parking_lot::Mutex::new(HashMap::new()));
            return *map.lock().entry(key).or_insert(val);
        }
        let map = self
            .fallback
            .get_or_init(|| parking_lot::Mutex::new(HashMap::new()));
        if let Some(val) = map.lock().get(&key).copied() {
            return val;
        }
        let val = probe_nvfp4_quant_kernels(gpu);
        *map.lock().entry(key).or_insert(val)
    }
}

#[inline]
fn gpu_backend_key(gpu: &dyn GpuBackend) -> usize {
    std::ptr::from_ref(gpu) as *const () as usize
}

fn probe_nvfp4_quant_kernels(gpu: &dyn GpuBackend) -> Nvfp4QuantKernels {
    let act_amax = {
        let self_contained =
            crate::layers::try_kernel(gpu, QUANT_MODULE, "qwen4_nvfp4_act_amax_bf16");
        if self_contained.0 != 0 {
            self_contained
        } else {
            crate::layers::try_kernel(gpu, "qwen4_fp8_proj", "qwen4_fp8_act_amax")
        }
    };
    Nvfp4QuantKernels {
        act_amax,
        quant_bf16: crate::layers::try_kernel(
            gpu,
            QUANT_MODULE,
            "qwen4_nvfp4_quant_bf16_128x4_from_amax",
        ),
        quant_e4m3: crate::layers::try_kernel(gpu, QUANT_MODULE, "qwen4_nvfp4_quant_e4m3_128x4"),
        swizzle_weight: crate::layers::try_kernel(
            gpu,
            QUANT_MODULE,
            "qwen4_nvfp4_swizzle_weight_scales_128x4",
        ),
        compute_alphas4: crate::layers::try_kernel(
            gpu,
            QUANT_MODULE,
            "qwen4_nvfp4_compute_alphas4",
        ),
        mul_scale2_dev: crate::layers::try_kernel(gpu, QUANT_MODULE, "qwen4_nvfp4_mul_scale2_dev"),
        ba_gates_from_nvfp4: crate::layers::try_kernel(
            gpu,
            QUANT_MODULE,
            "qwen4_ba_gates_from_nvfp4",
        ),
        ba_gates_from_nvfp4_n64: crate::layers::try_kernel(
            gpu,
            QUANT_MODULE,
            "qwen4_ba_gates_from_nvfp4_n64",
        ),
        router_w4a4_gemm: crate::layers::try_kernel(gpu, QUANT_MODULE, "qwen4_router_w4a4_gemm"),
        router_w4a4_gemm_bn256: crate::layers::try_kernel(
            gpu,
            QUANT_MODULE,
            "qwen4_router_w4a4_gemm_bn256",
        ),
        router_w4a4_topk_512_k10: crate::layers::try_kernel(
            gpu,
            QUANT_MODULE,
            "qwen4_router_w4a4_topk_512_k10",
        ),
        bf16_proj_from_nvfp4: crate::layers::try_kernel(
            gpu,
            QUANT_MODULE,
            "qwen4_bf16_proj_from_nvfp4",
        ),
    }
}

fn quant_kernel_cache() -> &'static Nvfp4QuantKernelCache {
    static CACHE: Nvfp4QuantKernelCache = Nvfp4QuantKernelCache::new();
    &CACHE
}

/// Returns `true` when every `qwen4_nvfp4_act_quant` kernel handle required by
/// native cuBLASLt NVFP4 dense projections is loaded on `gpu`.
#[must_use]
pub(crate) fn quant_kernels_ready(gpu: &dyn GpuBackend) -> bool {
    quant_kernel_cache().get_or_load(gpu).is_complete()
}

/// Returns `true` when fused NVFP4 BA projection is both enabled and loaded on `gpu`.
#[must_use]
pub(crate) fn ba_nvfp4_ready(gpu: &dyn GpuBackend) -> bool {
    let ks = quant_kernel_cache().get_or_load(gpu);
    ba_nvfp4_enabled() && (ks.ba_gates_from_nvfp4.0 != 0 || ks.ba_gates_from_nvfp4_n64.0 != 0)
}

/// Returns `true` when fused NVFP4 BA projection is enabled and loaded for `ba_gates_dim` (`96` or `64`).
#[must_use]
pub(crate) fn ba_nvfp4_ready_for_dim(gpu: &dyn GpuBackend, ba_gates_dim: usize) -> bool {
    if !ba_nvfp4_enabled() {
        return false;
    }
    let ks = quant_kernel_cache().get_or_load(gpu);
    match ba_gates_dim {
        96 => ks.ba_gates_from_nvfp4.0 != 0,
        64 => ks.ba_gates_from_nvfp4_n64.0 != 0,
        _ => false,
    }
}

/// Returns `true` when native Blackwell W4A4 MoE router GEMM is enabled and loaded on `gpu`.
#[must_use]
pub(crate) fn router_w4a4_ready(gpu: &dyn GpuBackend) -> bool {
    router_w4a4_enabled() && quant_kernel_cache().get_or_load(gpu).router_w4a4_gemm.0 != 0
}

/// Returns `true` when QSA `iq_proj`/`ik_proj` from pre-quantized NVFP4 is enabled and loaded on `gpu`.
#[must_use]
pub(crate) fn qsa_iq_nvfp4_ready(gpu: &dyn GpuBackend) -> bool {
    qsa_iq_nvfp4_enabled() && quant_kernel_cache().get_or_load(gpu).bf16_proj_from_nvfp4.0 != 0
}

/// Launch native Blackwell W4A4 NVFP4xNVFP4 MoE router GEMM reading linear pre-quantized
/// activations (`w4_xq` + `w4_xs` + `w4_xscale2`) directly against `nvfp4` router weights.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_router_w4a4_gemm(
    gpu: &dyn GpuBackend,
    w4_xq: DevicePtr,
    w4_xs: DevicePtr,
    w4_xscale2: DevicePtr,
    nvfp4: &QuantizedWeight,
    gate_logits: DevicePtr,
    m: usize,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    let ks = quant_kernel_cache().get_or_load(gpu);
    anyhow::ensure!(
        ks.router_w4a4_gemm.0 != 0 && n.is_multiple_of(128) && k.is_multiple_of(128),
        "qwen4_router_w4a4_gemm unavailable or unsupported shape ({m}x{n}x{k})"
    );
    let (rtr_k, bn) = if n.is_multiple_of(256)
        && ks.router_w4a4_gemm_bn256.0 != 0
        && (n == 256 || atlas_core::device::active_sm_count() > 64 || (3072..=9216).contains(&m))
    {
        (ks.router_w4a4_gemm_bn256, 256usize)
    } else {
        (ks.router_w4a4_gemm, 128usize)
    };
    KernelLaunch::new(gpu, rtr_k)
        .grid([(n / bn) as u32, m.div_ceil(64) as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(w4_xq)
        .arg_ptr(w4_xs)
        .arg_ptr(w4_xscale2)
        .arg_ptr(nvfp4.weight)
        .arg_ptr(nvfp4.weight_scale)
        .arg_f32(nvfp4.weight_scale_2)
        .arg_ptr(gate_logits)
        .arg_u32(m as u32)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .launch(stream)?;
    static LOGGED_ROUTER_W4A4: std::sync::Once = std::sync::Once::new();
    LOGGED_ROUTER_W4A4.call_once(|| {
        tracing::info!(
            selector = ROUTER_W4A4_SELECTOR,
            m,
            n,
            k,
            "ROUTER_W4A4_GEMM_ENGAGED"
        );
    });
    Ok(())
}

/// Launch fused 0-ULP Blackwell W4A4 MoE router GEMM (`N = 512`) + normalized top-10 softmax
/// (`qwen4_router_w4a4_topk_512_k10`), eliminating the `gate_logits` `[M, 512]` BF16 global
/// roundtrip and separate `moe_topk` launch when eligible.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_router_w4a4_topk_512_k10(
    gpu: &dyn GpuBackend,
    w4_xq: DevicePtr,
    w4_xs: DevicePtr,
    w4_xscale2: DevicePtr,
    nvfp4: &QuantizedWeight,
    indices_dev: DevicePtr,
    weights_dev: DevicePtr,
    m: usize,
    n: usize,
    k: usize,
    top_k: u32,
    normalize: bool,
    stream: u64,
) -> Result<bool> {
    if !router_w4a4_enabled()
        || atlas_core::device::active_sm_count() <= 64
        || m < 1024
        || n != 512
        || top_k != 10
        || !normalize
        || !k.is_multiple_of(128)
        || indices_dev.is_null()
        || weights_dev.is_null()
    {
        return Ok(false);
    }
    let ks = quant_kernel_cache().get_or_load(gpu);
    if ks.router_w4a4_topk_512_k10.0 == 0 {
        return Ok(false);
    }
    KernelLaunch::new(gpu, ks.router_w4a4_topk_512_k10)
        .grid([div_ceil(m as u32, 64), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(w4_xq)
        .arg_ptr(w4_xs)
        .arg_ptr(w4_xscale2)
        .arg_ptr(nvfp4.weight)
        .arg_ptr(nvfp4.weight_scale)
        .arg_f32(nvfp4.weight_scale_2)
        .arg_ptr(indices_dev)
        .arg_ptr(weights_dev)
        .arg_u32(m as u32)
        .arg_u32(k as u32)
        .launch(stream)?;
    static LOGGED_ROUTER_W4A4_TOPK: std::sync::Once = std::sync::Once::new();
    LOGGED_ROUTER_W4A4_TOPK.call_once(|| {
        tracing::info!(
            selector = ROUTER_W4A4_SELECTOR,
            m,
            n,
            k,
            top_k,
            "ROUTER_W4A4_TOPK_FUSED_ENGAGED"
        );
    });
    Ok(true)
}

fn quant_kernels(gpu: &dyn GpuBackend) -> Option<Nvfp4QuantKernels> {
    let ks = quant_kernel_cache().get_or_load(gpu);
    if ks.is_complete() {
        Some(ks)
    } else {
        static MISSING_WARNED: std::sync::Once = std::sync::Once::new();
        crate::layers::warn_kernel_fallback(
            &MISSING_WARNED,
            NVFP4_SELECTOR,
            "qwen4_nvfp4_act_quant::*",
            "falling back to FP8 / coalesced W4A16 projections",
        );
        None
    }
}

/// Grow-only stream-ordered scratch for quantized NVFP4 activations, `128x4`
/// block scales, and device-resident scalar metadata (`[amax, scale2, alphas[0..4]]`).
#[derive(Clone, Copy, Debug)]
struct Nvfp4ActScratch {
    a_packed: (DevicePtr, usize),
    a_scale: (DevicePtr, usize),
    meta: DevicePtr,
    ba_f32: (DevicePtr, usize),
}

impl Nvfp4ActScratch {
    const fn empty() -> Self {
        Self {
            a_packed: (DevicePtr::NULL, 0),
            a_scale: (DevicePtr::NULL, 0),
            meta: DevicePtr::NULL,
            ba_f32: (DevicePtr::NULL, 0),
        }
    }

    #[inline]
    const fn a_amax(self) -> DevicePtr {
        self.meta
    }

    #[inline]
    fn a_scale2(self) -> DevicePtr {
        self.meta.offset(16)
    }

    #[inline]
    fn alpha(self, idx: usize) -> DevicePtr {
        self.meta.offset(32 + idx * 4)
    }

    #[inline]
    fn covers(self, m_cap: usize, k_cap: usize) -> bool {
        let need_packed = m_cap * (k_cap / 2);
        let need_scale = block_scale_padded_bytes(m_cap as u32, k_cap as u32, NVFP4_BLOCK_SIZE);
        !self.meta.is_null() && self.a_packed.1 >= need_packed && self.a_scale.1 >= need_scale
    }
}

static NVFP4_SCRATCH: Mutex<Option<HashMap<usize, Nvfp4ActScratch>>> = Mutex::new(None);

#[inline]
#[must_use]
fn nvfp4_scratch_caps(m: usize, k: usize, scope_active: bool) -> (usize, usize) {
    let verify_floor = if scope_active {
        VERIFY_SCRATCH_MIN_M
    } else {
        0
    };
    let chunk_floor = crate::layers::qwen4_prefill_moe::max_chunk_rows();
    let m_cap = m.max(verify_floor).max(chunk_floor).next_multiple_of(256);
    let k_cap = k.max(SCRATCH_MIN_K);
    (m_cap, k_cap)
}

/// Whether any initialized process-wide NVFP4 activation scratch already covers
/// `(m, k)` without allocating GPU memory (CUDA-graph capture safe).
#[must_use]
pub(crate) fn scratch_ready_for_capture(m: usize, k: usize) -> bool {
    let Ok(guard) = NVFP4_SCRATCH.lock() else {
        return false;
    };
    let Some(map) = guard.as_ref() else {
        return false;
    };
    let scope_active = crate::layers::qwen4_hyper::batched_verify_tc_dense_scope_active();
    let (m_cap, k_cap) = nvfp4_scratch_caps(m, k, scope_active);
    map.values().any(|s| s.covers(m_cap, k_cap))
}

/// Whether `gpu`'s initialized NVFP4 activation scratch already covers `(m, k)`
/// without allocating GPU memory (CUDA-graph capture safe).
#[must_use]
pub(crate) fn scratch_ready_for_capture_for_gpu(gpu: &dyn GpuBackend, m: usize, k: usize) -> bool {
    let Ok(guard) = NVFP4_SCRATCH.lock() else {
        return false;
    };
    let Some(map) = guard.as_ref() else {
        return false;
    };
    let scope_active = crate::layers::qwen4_hyper::batched_verify_tc_dense_scope_active();
    let (m_cap, k_cap) = nvfp4_scratch_caps(m, k, scope_active);
    map.get(&gpu_backend_key(gpu))
        .is_some_and(|s| s.covers(m_cap, k_cap))
}

fn ensure_act_scratch(
    gpu: &dyn GpuBackend,
    m: usize,
    k: usize,
    scope_active: bool,
) -> Result<Option<Nvfp4ActScratch>> {
    let key = gpu_backend_key(gpu);
    let (m_cap, k_cap) = nvfp4_scratch_caps(m, k, scope_active);
    let need_packed = m_cap * (k_cap / 2);
    let need_scale = block_scale_padded_bytes(m_cap as u32, k_cap as u32, NVFP4_BLOCK_SIZE);

    let mut guard = NVFP4_SCRATCH
        .lock()
        .expect("qwen4_fast_proj_nvfp4 scratch lock poisoned");
    let map = guard.get_or_insert_with(HashMap::new);
    let mut cur = map
        .get(&key)
        .copied()
        .unwrap_or_else(Nvfp4ActScratch::empty);
    if cur.covers(m_cap, k_cap) {
        return Ok(Some(cur));
    }
    if spark_runtime::gpu_capture_region::active_capture_region().is_some() {
        return Ok(None);
    }
    if cur.meta.is_null() {
        cur.meta = gpu
            .alloc(256)
            .with_context(|| format!("{NVFP4_SELECTOR}: alloc 256 B scalar metadata"))?;
        spark_runtime::scratch_init::init_grown(gpu, cur.meta, 256, "nvfp4_proj_meta")?;
    }
    if cur.a_packed.1 < need_packed {
        let cap = need_packed.next_multiple_of(1 << 20);
        let ptr = gpu.alloc(cap).with_context(|| {
            format!("{NVFP4_SELECTOR}: alloc {cap} B activation packed scratch")
        })?;
        spark_runtime::scratch_init::init_grown(gpu, ptr, cap, "nvfp4_proj_act")?;
        cur.a_packed = (ptr, cap);
    }
    if cur.a_scale.1 < need_scale {
        let cap = need_scale.next_multiple_of(1 << 20);
        let ptr = gpu
            .alloc(cap)
            .with_context(|| format!("{NVFP4_SELECTOR}: alloc {cap} B activation scale scratch"))?;
        spark_runtime::scratch_init::init_grown(gpu, ptr, cap, "nvfp4_proj_act_scale")?;
        cur.a_scale = (ptr, cap);
    }
    map.insert(key, cur);
    Ok(Some(cur))
}

pub(super) fn ensure_ba_f32_scratch(
    gpu: &dyn GpuBackend,
    rows: usize,
    gates_dim: usize,
) -> Result<Option<DevicePtr>> {
    let key = gpu_backend_key(gpu);
    let need = rows * gates_dim * std::mem::size_of::<f32>();
    let mut guard = NVFP4_SCRATCH
        .lock()
        .expect("qwen4_fast_proj_nvfp4 scratch lock poisoned");
    let map = guard.get_or_insert_with(HashMap::new);
    let cur = map.entry(key).or_insert_with(Nvfp4ActScratch::empty);
    if cur.ba_f32.1 >= need {
        return Ok(Some(cur.ba_f32.0));
    }
    if spark_runtime::gpu_capture_region::active_capture_region().is_some() {
        return Ok(None);
    }
    let cap = need.next_multiple_of(1 << 20);
    let ptr = gpu
        .alloc(cap)
        .with_context(|| format!("{NVFP4_SELECTOR}: alloc {cap} B fused BA scratch"))?;
    spark_runtime::scratch_init::init_grown(gpu, ptr, cap, "nvfp4_proj_ba_f32")?;
    cur.ba_f32 = (ptr, cap);
    Ok(Some(ptr))
}

std::thread_local! {
    static PREQUANT_NVFP4_READY: std::cell::Cell<Option<(u64, usize, usize, u64)>> =
        const { std::cell::Cell::new(None) };
    // Retains `(act_base, total_m, k, producer_stream, from_prequant)` for `k in {2048, 2560}`
    // across `qkv_proj` / `qkvz_proj` so downstream QSA `ik_proj`/`iq_proj` (on main or side
    // stream when `from_prequant == true`) and same-stream `ba_gates_from_nvfp4` can read the
    // immutable `NVFP4_SCRATCH` without re-quantizing or writing BF16 `mixed`.
    static LAST_PREQUANT_NVFP4_ACT: std::cell::Cell<Option<(u64, usize, usize, u64, bool)>> =
        const { std::cell::Cell::new(None) };
}

/// Pure inner-width predicate for `128x4` pre-quantized NVFP4 activation hand-off
/// (admits both Qwen4-35B-A3B `2048`/`4096` and Flash-Next `2560`/`6144` plus aligned `K >= 1024`).
#[inline]
#[must_use]
pub(crate) const fn admits_prequant_nvfp4_k(k: usize) -> bool {
    k >= NVFP4_MIN_K && k.is_multiple_of(64)
}

/// Reserve `(a_packed, a_scale_128x4, a_scale2)` inside `NVFP4_SCRATCH` so an upstream
/// fused producer (`hc_bm64_mxfp8_nvfp4` or `qwen4_gdn_chunk_tc_f16_nvfp4_conv`) can emit
/// cuBLASLt-ready NVFP4 activations directly.
pub(crate) fn reserve_prequant_nvfp4_128x4(
    gpu: &dyn GpuBackend,
    m: usize,
    k: usize,
) -> Result<Option<(DevicePtr, DevicePtr, DevicePtr)>> {
    PREQUANT_NVFP4_READY.with(|c| c.set(None));
    LAST_PREQUANT_NVFP4_ACT.with(|c| c.set(None));
    if !mode_or_off().is_enabled()
        || m < 1024
        || !admits_prequant_nvfp4_k(k)
        || quant_kernels(gpu).is_none()
    {
        return Ok(None);
    }
    let Some(scratch) = ensure_act_scratch(gpu, m, k, false)? else {
        return Ok(None);
    };
    Ok(Some((
        scratch.a_packed.0,
        scratch.a_scale.0,
        scratch.a_scale2(),
    )))
}

pub(crate) fn note_prequant_nvfp4_128x4(act: DevicePtr, m: usize, k: usize, stream: u64) {
    PREQUANT_NVFP4_READY.with(|c| c.set(Some((act.0, m, k, stream))));
    if matches!(k, 2_048 | 2_560) {
        LAST_PREQUANT_NVFP4_ACT.with(|c| c.set(Some((act.0, m, k, stream, true))));
    } else {
        LAST_PREQUANT_NVFP4_ACT.with(|c| c.set(None));
    }
}

#[derive(Clone, Copy, Debug)]
struct CachedBf16AsNvfp4Weight {
    packed: DevicePtr,
    scale_swizzled: DevicePtr,
    w_scale2_dev: DevicePtr,
}

static BF16_AS_NVFP4_WEIGHT_CACHE: Mutex<
    Option<HashMap<(usize, u64, usize, usize), CachedBf16AsNvfp4Weight>>,
> = Mutex::new(None);

/// Toggle for 400-TFLOPS block-scaled cuBLASLt NVFP4 QSA `iq_proj`/`ik_proj` using
/// one-time cached BF16->NVFP4 `128x4` weight quantization (`default ON` when
/// [`qsa_iq_nvfp4_enabled`] is active; set `0`/`off`/`false` to keep BF16 weights).
pub(crate) const QSA_IQ_W4A4_SELECTOR: &str = "ATLAS_QWEN4_PREFILL_QSA_IQ_W4A4";

#[must_use]
fn qsa_iq_w4a4_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var(QSA_IQ_W4A4_SELECTOR)
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

fn get_or_prepare_bf16_weight_as_nvfp4(
    gpu: &dyn GpuBackend,
    ks: Nvfp4QuantKernels,
    weight_bf16: DevicePtr,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<Option<CachedBf16AsNvfp4Weight>> {
    let key = (gpu_backend_key(gpu), weight_bf16.0, n, k);
    {
        let guard = BF16_AS_NVFP4_WEIGHT_CACHE
            .lock()
            .expect("qwen4_fast_proj_nvfp4 bf16->nvfp4 cache lock poisoned");
        if let Some(map) = guard.as_ref()
            && let Some(&hit) = map.get(&key)
        {
            return Ok(Some(hit));
        }
    }
    if spark_runtime::gpu_capture_region::active_capture_region().is_some()
        || ks.act_amax.0 == 0
        || ks.quant_bf16.0 == 0
    {
        return Ok(None);
    }
    let packed_bytes = (n * (k / 2)).next_multiple_of(256);
    let scale_bytes =
        block_scale_padded_bytes(n as u32, k as u32, NVFP4_BLOCK_SIZE).next_multiple_of(256);
    let meta_bytes = 256usize;
    let total_bytes = packed_bytes + scale_bytes + meta_bytes;
    let base = gpu.alloc(total_bytes).with_context(|| {
        format!("{QSA_IQ_W4A4_SELECTOR}: alloc {total_bytes} B cached NVFP4 indexer weight")
    })?;
    let packed = base;
    let scale_swizzled = base.offset(packed_bytes);
    let amax_dev = base.offset(packed_bytes + scale_bytes);
    let w_scale2_dev = amax_dev.offset(16);

    launch_act_amax_bf16(gpu, ks, weight_bf16, amax_dev, n, k, stream)?;
    let groups = (k / 16) as u32;
    let padded_groups = groups.next_multiple_of(4);
    let padded_rows = (n as u32).next_multiple_of(128);
    KernelLaunch::new(gpu, ks.quant_bf16)
        .grid([
            div_ceil(padded_groups, 128),
            padded_rows.min(MAX_QUANT_GRID_Y),
            1,
        ])
        .block([128, 1, 1])
        .arg_ptr(weight_bf16)
        .arg_ptr(amax_dev)
        .arg_ptr(packed)
        .arg_ptr(scale_swizzled)
        .arg_ptr(w_scale2_dev)
        .arg_ptr(DevicePtr::NULL)
        .arg_f32(1.0)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .launch(stream)?;

    let entry = CachedBf16AsNvfp4Weight {
        packed,
        scale_swizzled,
        w_scale2_dev,
    };
    let mut guard = BF16_AS_NVFP4_WEIGHT_CACHE
        .lock()
        .expect("qwen4_fast_proj_nvfp4 bf16->nvfp4 cache lock poisoned");
    guard.get_or_insert_with(HashMap::new).insert(key, entry);
    Ok(Some(entry))
}

/// Launch `qwen4_bf16_proj_from_nvfp4` (or cached 400-TFLOPS W4A4 block-scaled cuBLASLt
/// GEMM when `m >= 128 && n % 128 == 0`) against the retained `k in {2048, 2560}` pre-quantized
/// `128x4` NVFP4 activation slice (`row_offset..row_offset + m`, with `row_offset % 128 == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_bf16_proj_from_prequant_nvfp4(
    gpu: &dyn GpuBackend,
    act_base: DevicePtr,
    row_offset: usize,
    weight: DevicePtr,
    out: DevicePtr,
    m: usize,
    n: usize,
    k: usize,
    producer_stream: u64,
    launch_stream: u64,
) -> Result<bool> {
    if !qsa_iq_nvfp4_enabled()
        || m == 0
        || !matches!(k, 2_048 | 2_560)
        || !n.is_multiple_of(64)
        || !row_offset.is_multiple_of(128)
    {
        return Ok(false);
    }
    let Some((stored_act, total_m, stored_k, stored_stream, from_prequant)) =
        LAST_PREQUANT_NVFP4_ACT.with(|c| c.get())
    else {
        return Ok(false);
    };
    if stored_act != act_base.0
        || stored_k != k
        || stored_stream != producer_stream
        || (!from_prequant && launch_stream != producer_stream)
        || row_offset + m > total_m
    {
        return Ok(false);
    }
    let ks = quant_kernel_cache().get_or_load(gpu);
    let Some(scratch) = ensure_act_scratch(gpu, total_m, k, false)? else {
        return Ok(false);
    };
    let k_tiles = (k / 16) / 4;
    let a_packed = scratch.a_packed.0.offset(row_offset * (k / 2));
    let a_scale = scratch.a_scale.0.offset((row_offset / 128) * k_tiles * 512);

    if qsa_iq_w4a4_enabled()
        && m >= 128
        && n.is_multiple_of(128)
        && out.0.is_multiple_of(16)
        && weight.0.is_multiple_of(16)
        && ks.mul_scale2_dev.0 != 0
        && let Some(cached_w) =
            get_or_prepare_bf16_weight_as_nvfp4(gpu, ks, weight, n, k, launch_stream)?
    {
        let alpha_slot = if launch_stream == producer_stream {
            8
        } else {
            12
        };
        let d_alpha = scratch.alpha(alpha_slot);
        KernelLaunch::new(gpu, ks.mul_scale2_dev)
            .grid([1, 1, 1])
            .block([32, 1, 1])
            .arg_ptr(scratch.a_scale2())
            .arg_ptr(cached_w.w_scale2_dev)
            .arg_ptr(d_alpha)
            .launch(launch_stream)?;
        cublaslt::nvfp4_gemm_block_scaled(
            a_packed.0,
            a_scale.0,
            cached_w.packed.0,
            cached_w.scale_swizzled.0,
            out.0,
            m as u32,
            n as u32,
            k as u32,
            n as u32,
            BlockScaleScalars::device_alpha(d_alpha.0),
            launch_stream,
        )?;
        static LOGGED_QSA_IQ_W4A4: std::sync::Once = std::sync::Once::new();
        LOGGED_QSA_IQ_W4A4.call_once(|| {
            tracing::info!(
                selector = QSA_IQ_W4A4_SELECTOR,
                m,
                n,
                k,
                row_offset,
                "QSA_IQ_PROJ_W4A4_CUBLASLT_ENGAGED"
            );
        });
        return Ok(true);
    }

    if ks.bf16_proj_from_nvfp4.0 == 0 {
        return Ok(false);
    }
    KernelLaunch::new(gpu, ks.bf16_proj_from_nvfp4)
        .grid([(n / 64) as u32, m.div_ceil(64) as u32, 1])
        .block([128, 1, 1])
        .arg_ptr(a_packed)
        .arg_ptr(a_scale)
        .arg_ptr(scratch.a_scale2())
        .arg_ptr(weight)
        .arg_ptr(out)
        .arg_u32(m as u32)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .launch(launch_stream)?;
    static LOGGED_QSA_IQ_NVFP4: std::sync::Once = std::sync::Once::new();
    LOGGED_QSA_IQ_NVFP4.call_once(|| {
        tracing::info!(
            selector = QSA_IQ_NVFP4_SELECTOR,
            m,
            n,
            k,
            row_offset,
            "QSA_IQ_PROJ_FROM_NVFP4_ENGAGED"
        );
    });
    Ok(true)
}

fn take_prequant_nvfp4_128x4(act: DevicePtr, m: usize, k: usize, stream: u64) -> bool {
    PREQUANT_NVFP4_READY.with(|c| c.take()) == Some((act.0, m, k, stream))
}

/// Pre-load NVFP4 activation quantization kernels and pre-allocate the
/// batched-verify activation scratch (`m_cap = 256, k_cap = 6144`) before
/// CUDA graph capture starts.
pub(crate) fn warm_kernels_and_scratch(gpu: &dyn GpuBackend) {
    if !mode_or_off().is_enabled() {
        return;
    }
    if quant_kernels(gpu).is_some() {
        let _ = ensure_act_scratch(gpu, VERIFY_SCRATCH_MIN_M, SCRATCH_MIN_K, true);
    }
}

/// Pre-allocate batched-verify activation scratch covering `(m, k)` and
/// pre-swizzle `weight` into `NVFP4_WEIGHT_CACHE` strictly outside CUDA graph
/// capture so subsequent captured replays execute with zero GPU allocations.
pub(crate) fn prewarm_weight_and_scratch(
    gpu: &dyn GpuBackend,
    weight: &QuantizedWeight,
    m: usize,
    n: usize,
    k: usize,
    qg: Option<(usize, usize)>,
    stream: u64,
) -> Result<bool> {
    let active_mode = mode()?;
    if !active_mode.admits_weight(n, k, qg)
        || m == 0
        || weight.weight.is_null()
        || weight.weight_scale.is_null()
        || !weight.weight_scale_2.is_finite()
        || !weight.weight.0.is_multiple_of(16)
    {
        return Ok(false);
    }
    let Some(ks) = quant_kernels(gpu) else {
        return Ok(false);
    };
    let Some(_scratch) = ensure_act_scratch(gpu, m, k, true)? else {
        return Ok(false);
    };
    let Some(_cached_w) = get_or_prepare_weight(gpu, ks, weight, n, k, qg, stream)? else {
        return Ok(false);
    };
    Ok(true)
}

/// Cached one-time `128x4`-swizzled NVFP4 weight representation.
///
/// For unpermuted weights (`qg == None`), `packed` borrows `weight.weight` directly
/// (zero weight bytes duplicated; only the `128x4` UE4M3 scale buffer is allocated).
/// For gated-Q weights (`qg == Some((heads, head_dim))`), `packed` holds a one-time
/// row-permuted `[Q_all | G_all]` packed E2M1 copy co-allocated with its swizzled scales.
#[derive(Clone, Copy, Debug)]
struct CachedNvfp4Weight {
    packed: DevicePtr,
    scale_swizzled: DevicePtr,
    #[allow(dead_code)]
    bytes: usize,
}

type WeightIdentityKey = (u64, u64, u32, usize, usize, usize, usize);
type ScopedWeightKey = (usize, WeightIdentityKey);

struct Nvfp4WeightCache {
    entries: HashMap<ScopedWeightKey, CachedNvfp4Weight>,
    present_weights: HashSet<WeightIdentityKey>,
    bytes: usize,
    cached: usize,
}

static NVFP4_WEIGHT_CACHE: Mutex<Option<Nvfp4WeightCache>> = Mutex::new(None);

#[inline]
fn weight_identity_key(
    weight: &QuantizedWeight,
    n: usize,
    k: usize,
    qg: Option<(usize, usize)>,
) -> WeightIdentityKey {
    (
        weight.weight.0,
        weight.weight_scale.0,
        weight.weight_scale_2.to_bits(),
        n,
        k,
        qg.map_or(0, |(h, _)| h),
        qg.map_or(0, |(_, d)| d),
    )
}

/// Returns `true` when `weight` already has cached `128x4`-swizzled NVFP4 scales
/// (and permuted packed weights when `qg.is_some()`).
#[cfg(test)]
#[must_use]
pub(crate) fn has_cached_weight(
    weight: &QuantizedWeight,
    n: usize,
    k: usize,
    qg: Option<(usize, usize)>,
) -> bool {
    let Ok(guard) = NVFP4_WEIGHT_CACHE.lock() else {
        return false;
    };
    let Some(cache) = guard.as_ref() else {
        return false;
    };
    let id = weight_identity_key(weight, n, k, qg);
    cache.present_weights.contains(&id)
}

/// Returns `true` when `weight` is already cached in `NVFP4_WEIGHT_CACHE` for
/// `gpu` under `(n, k, qg)` (exact match with [`get_or_prepare_weight`], so
/// CUDA graph capture is guaranteed zero-allocation and zero-swizzle).
#[must_use]
pub(crate) fn has_cached_weight_for_gpu(
    gpu: &dyn GpuBackend,
    weight: &QuantizedWeight,
    n: usize,
    k: usize,
    qg: Option<(usize, usize)>,
) -> bool {
    let Ok(guard) = NVFP4_WEIGHT_CACHE.lock() else {
        return false;
    };
    let Some(cache) = guard.as_ref() else {
        return false;
    };
    let scoped = (gpu_backend_key(gpu), weight_identity_key(weight, n, k, qg));
    cache.entries.contains_key(&scoped)
}

#[allow(clippy::too_many_arguments)]
fn get_or_prepare_weight(
    gpu: &dyn GpuBackend,
    ks: Nvfp4QuantKernels,
    weight: &QuantizedWeight,
    n: usize,
    k: usize,
    qg: Option<(usize, usize)>,
    stream: u64,
) -> Result<Option<CachedNvfp4Weight>> {
    let id = weight_identity_key(weight, n, k, qg);
    let scoped = (gpu_backend_key(gpu), id);

    {
        let guard = NVFP4_WEIGHT_CACHE
            .lock()
            .expect("qwen4_fast_proj_nvfp4 weight cache lock poisoned");
        if let Some(cache) = guard.as_ref()
            && let Some(&hit) = cache.entries.get(&scoped)
        {
            return Ok(Some(hit));
        }
    }

    if spark_runtime::gpu_capture_region::active_capture_region().is_some() {
        return Ok(None);
    }

    let (qg_heads, qg_head_dim) = qg.unwrap_or((0, 0));
    let scale_bytes = block_scale_padded_bytes(n as u32, k as u32, NVFP4_BLOCK_SIZE);
    let need_packed_copy = qg_heads > 0;
    let packed_padded_bytes = if need_packed_copy {
        (n * (k / 2)).next_multiple_of(256)
    } else {
        0
    };
    let alloc_bytes = packed_padded_bytes + scale_bytes.next_multiple_of(256);

    let base = gpu
        .alloc(alloc_bytes)
        .with_context(|| format!("{NVFP4_SELECTOR}: alloc {alloc_bytes} B swizzled weight"))?;
    let (packed_dst, scale_dst, packed_arg) = if need_packed_copy {
        (base, base.offset(packed_padded_bytes), base)
    } else {
        (weight.weight, base, DevicePtr::NULL)
    };

    let groups = (k / 16) as u32;
    let padded_groups = groups.next_multiple_of(4);
    let padded_n = (n as u32).next_multiple_of(128);
    if let Err(err) = KernelLaunch::new(gpu, ks.swizzle_weight)
        .grid([
            div_ceil(padded_groups, 128),
            padded_n.min(MAX_QUANT_GRID_Y),
            1,
        ])
        .block([128, 1, 1])
        .arg_ptr(if need_packed_copy {
            weight.weight
        } else {
            DevicePtr::NULL
        })
        .arg_ptr(weight.weight_scale)
        .arg_ptr(packed_arg)
        .arg_ptr(scale_dst)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .arg_u32(qg_heads as u32)
        .arg_u32(qg_head_dim as u32)
        .launch(stream)
    {
        let _ = gpu.free(base);
        return Err(err);
    }

    let entry = CachedNvfp4Weight {
        packed: packed_dst,
        scale_swizzled: scale_dst,
        bytes: alloc_bytes,
    };

    let mut guard = NVFP4_WEIGHT_CACHE
        .lock()
        .expect("qwen4_fast_proj_nvfp4 weight cache lock poisoned");
    let cache = guard.get_or_insert_with(|| Nvfp4WeightCache {
        entries: HashMap::new(),
        present_weights: HashSet::new(),
        bytes: 0,
        cached: 0,
    });
    if let Some(&existing) = cache.entries.get(&scoped) {
        drop(guard);
        gpu.synchronize(stream)?;
        let _ = gpu.free(base);
        return Ok(Some(existing));
    }
    cache.entries.insert(scoped, entry);
    cache.present_weights.insert(id);
    cache.bytes += alloc_bytes;
    cache.cached += 1;
    let count = cache.cached;
    if count == 1 || count.is_multiple_of(32) {
        tracing::info!(
            "FAST_PROJ_NVFP4_WEIGHT_CACHE selector={NVFP4_SELECTOR} weights={count} bytes={} resident_mib={}",
            cache.bytes,
            cache.bytes >> 20,
        );
    }
    Ok(Some(entry))
}

#[inline]
fn nvfp4_ptrs_valid(act: DevicePtr, weight: &QuantizedWeight, out: DevicePtr) -> bool {
    !act.is_null()
        && !out.is_null()
        && !weight.weight.is_null()
        && !weight.weight_scale.is_null()
        && weight.weight_scale_2.is_finite()
        && act.0.is_multiple_of(16)
        && weight.weight.0.is_multiple_of(16)
        && out.0.is_multiple_of(16)
}

fn launch_act_amax_bf16(
    gpu: &dyn GpuBackend,
    ks: Nvfp4QuantKernels,
    act: DevicePtr,
    a_amax: DevicePtr,
    m: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    gpu.memset_async(a_amax, 0, 4, stream)?;
    let count = (m * k) as u64;
    let blocks = div_ceil((count / 8) as u32, 256).clamp(1, 256);
    KernelLaunch::new(gpu, ks.act_amax)
        .grid([blocks, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(act)
        .arg_u64(count)
        .arg_ptr(a_amax)
        .launch(stream)
}

#[allow(clippy::too_many_arguments)]
fn launch_quant_bf16_128x4(
    gpu: &dyn GpuBackend,
    ks: Nvfp4QuantKernels,
    act: DevicePtr,
    a_amax: DevicePtr,
    scratch: Nvfp4ActScratch,
    alpha_out: DevicePtr,
    weight_scale_2: f32,
    m: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    LAST_PREQUANT_NVFP4_ACT.with(|c| c.set(None));
    let groups = (k / 16) as u32;
    let padded_groups = groups.next_multiple_of(4);
    let padded_rows = (m as u32).next_multiple_of(128);
    KernelLaunch::new(gpu, ks.quant_bf16)
        .grid([
            div_ceil(padded_groups, 128),
            padded_rows.min(MAX_QUANT_GRID_Y),
            1,
        ])
        .block([128, 1, 1])
        .arg_ptr(act)
        .arg_ptr(a_amax)
        .arg_ptr(scratch.a_packed.0)
        .arg_ptr(scratch.a_scale.0)
        .arg_ptr(scratch.a_scale2())
        .arg_ptr(alpha_out)
        .arg_f32(weight_scale_2)
        .arg_u32(m as u32)
        .arg_u32(k as u32)
        .launch(stream)?;
    if matches!(k, 2_048 | 2_560) {
        LAST_PREQUANT_NVFP4_ACT.with(|c| c.set(Some((act.0, m, k, stream, false))));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_quant_e4m3_128x4(
    gpu: &dyn GpuBackend,
    ks: Nvfp4QuantKernels,
    a8: DevicePtr,
    a_scale: DevicePtr,
    scratch: Nvfp4ActScratch,
    alpha_out: DevicePtr,
    weight_scale_2: f32,
    m: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    LAST_PREQUANT_NVFP4_ACT.with(|c| c.set(None));
    let groups = (k / 16) as u32;
    let padded_groups = groups.next_multiple_of(4);
    let padded_rows = (m as u32).next_multiple_of(128);
    KernelLaunch::new(gpu, ks.quant_e4m3)
        .grid([
            div_ceil(padded_groups, 128),
            padded_rows.min(MAX_QUANT_GRID_Y),
            1,
        ])
        .block([128, 1, 1])
        .arg_ptr(a8)
        .arg_ptr(a_scale)
        .arg_ptr(scratch.a_packed.0)
        .arg_ptr(scratch.a_scale.0)
        .arg_ptr(scratch.a_scale2())
        .arg_ptr(alpha_out)
        .arg_f32(weight_scale_2)
        .arg_u32(m as u32)
        .arg_u32(k as u32)
        .launch(stream)
}

/// Core BF16 -> NVFP4 activation quantization + native cuBLASLt NVFP4 GEMM
/// bypassing the process-wide env selector (used by both production dispatch
/// and live GPU parity tests).
#[allow(clippy::too_many_arguments)]
fn run_bf16_gemm_unchecked(
    gpu: &dyn GpuBackend,
    act: DevicePtr,
    precomputed_amax: Option<DevicePtr>,
    weight: &QuantizedWeight,
    out: DevicePtr,
    m: usize,
    n: usize,
    k: usize,
    ldc: usize,
    qg: Option<(usize, usize)>,
    scope_active: bool,
    stream: u64,
) -> Result<bool> {
    if !nvfp4_ptrs_valid(act, weight, out)
        || m == 0
        || n == 0
        || k == 0
        || ldc < n
        || !k.is_multiple_of(32)
        || !n.is_multiple_of(8)
        || !ldc.is_multiple_of(8)
    {
        return Ok(false);
    }
    let Some(ks) = quant_kernels(gpu) else {
        return Ok(false);
    };
    let Some(scratch) = ensure_act_scratch(gpu, m, k, scope_active)? else {
        return Ok(false);
    };
    let Some(cached_w) = get_or_prepare_weight(gpu, ks, weight, n, k, qg, stream)? else {
        return Ok(false);
    };

    let d_alpha = scratch.alpha(0);
    if precomputed_amax.is_none() && take_prequant_nvfp4_128x4(act, m, k, stream) {
        KernelLaunch::new(gpu, ks.compute_alphas4)
            .grid([1, 1, 1])
            .block([32, 1, 1])
            .arg_ptr(scratch.a_scale2())
            .arg_f32(weight.weight_scale_2)
            .arg_f32(0.0)
            .arg_f32(0.0)
            .arg_f32(0.0)
            .arg_u32(1)
            .arg_ptr(d_alpha)
            .launch(stream)?;
    } else {
        let a_amax = match precomputed_amax {
            Some(ptr) => ptr,
            None if crate::layers::qwen4_fp8_act_amax::take_matching(act, m, k, stream) => {
                crate::layers::qwen4_fp8_act_amax::slot(gpu)?
            }
            None => {
                let slot = scratch.a_amax();
                launch_act_amax_bf16(gpu, ks, act, slot, m, k, stream)?;
                slot
            }
        };

        launch_quant_bf16_128x4(
            gpu,
            ks,
            act,
            a_amax,
            scratch,
            d_alpha,
            weight.weight_scale_2,
            m,
            k,
            stream,
        )?;
    }

    launch_nvfp4_gemm_l2_strips(
        scratch.a_packed.0.0,
        scratch.a_scale.0.0,
        cached_w.packed.0,
        cached_w.scale_swizzled.0,
        out.0,
        m,
        n,
        k,
        ldc,
        d_alpha.0,
        stream,
    )?;
    Ok(true)
}

/// Core FP8 E4M3 -> NVFP4 requantization + native cuBLASLt NVFP4 GEMM
/// bypassing the process-wide env selector.
#[allow(clippy::too_many_arguments)]
fn run_e4m3_gemm_unchecked(
    gpu: &dyn GpuBackend,
    a8: DevicePtr,
    a_scale: DevicePtr,
    weight: &QuantizedWeight,
    out: DevicePtr,
    m: usize,
    n: usize,
    k: usize,
    ldc: usize,
    qg: Option<(usize, usize)>,
    scope_active: bool,
    stream: u64,
) -> Result<bool> {
    if !nvfp4_ptrs_valid(a8, weight, out)
        || a_scale.is_null()
        || !a_scale.0.is_multiple_of(4)
        || m == 0
        || n == 0
        || k == 0
        || ldc < n
        || !k.is_multiple_of(32)
        || !n.is_multiple_of(8)
        || !ldc.is_multiple_of(8)
    {
        return Ok(false);
    }
    let Some(ks) = quant_kernels(gpu) else {
        return Ok(false);
    };
    let Some(scratch) = ensure_act_scratch(gpu, m, k, scope_active)? else {
        return Ok(false);
    };
    let Some(cached_w) = get_or_prepare_weight(gpu, ks, weight, n, k, qg, stream)? else {
        return Ok(false);
    };

    let d_alpha = scratch.alpha(0);
    launch_quant_e4m3_128x4(
        gpu,
        ks,
        a8,
        a_scale,
        scratch,
        d_alpha,
        weight.weight_scale_2,
        m,
        k,
        stream,
    )?;

    launch_nvfp4_gemm_l2_strips(
        scratch.a_packed.0.0,
        scratch.a_scale.0.0,
        cached_w.packed.0,
        cached_w.scale_swizzled.0,
        out.0,
        m,
        n,
        k,
        ldc,
        d_alpha.0,
        stream,
    )?;
    Ok(true)
}

/// Row-strip ceiling on <=64-SM GB10 UMA (`24 MiB` L2) for wide (`n >= 8192`) NVFP4 GEMMs.
const GB10_NVFP4_WIDE_STRIP_ROWS: usize = 8_192;

/// Computes `(act_ptr, act_scale_ptr, out_ptr)` for a `128`-row-aligned slice starting at `row_off`.
#[must_use]
fn nvfp4_strip_slice_ptrs(
    act: u64,
    act_scale: u64,
    out: u64,
    row_off: usize,
    k: usize,
    ldc: usize,
) -> (u64, u64, u64) {
    debug_assert!(row_off.is_multiple_of(128));
    let act_off = (row_off * (k / 2)) as u64;
    let scale_off = block_scale_padded_bytes(row_off as u32, k as u32, NVFP4_BLOCK_SIZE) as u64;
    let out_off = (row_off * ldc * 2) as u64;
    (act + act_off, act_scale + scale_off, out + out_off)
}

/// Launches [`cublaslt::nvfp4_gemm_block_scaled`], slicing `m > 8192` with wide `n >= 8192`
/// into `8192`-row strips (`64 * 128`, exact `128x4` swizzle tile boundary) on <=64-SM GB10
/// so `16384 x 12288` QKVZ / `16384 x 8192` Q avoids L2/tile blowup with 0-ULP identical math.
#[allow(clippy::too_many_arguments)]
fn launch_nvfp4_gemm_l2_strips(
    act: u64,
    act_scale: u64,
    weight: u64,
    weight_scale: u64,
    out: u64,
    m: usize,
    n: usize,
    k: usize,
    ldc: usize,
    d_alpha: u64,
    stream: u64,
) -> Result<()> {
    let n_u32 = u32::try_from(n)?;
    let k_u32 = u32::try_from(k)?;
    let ldc_u32 = u32::try_from(ldc)?;
    if atlas_core::device::active_sm_count() <= 64
        && m > GB10_NVFP4_WIDE_STRIP_ROWS
        && n >= 8_192
        && k.is_multiple_of(32)
    {
        let mut row_off = 0usize;
        while row_off < m {
            let strip_m = (m - row_off).min(GB10_NVFP4_WIDE_STRIP_ROWS);
            let (act_s, scale_s, out_s) =
                nvfp4_strip_slice_ptrs(act, act_scale, out, row_off, k, ldc);
            cublaslt::nvfp4_gemm_block_scaled(
                act_s,
                scale_s,
                weight,
                weight_scale,
                out_s,
                u32::try_from(strip_m)?,
                n_u32,
                k_u32,
                ldc_u32,
                BlockScaleScalars::device_alpha(d_alpha),
                stream,
            )?;
            row_off += strip_m;
        }
        return Ok(());
    }
    cublaslt::nvfp4_gemm_block_scaled(
        act,
        act_scale,
        weight,
        weight_scale,
        out,
        u32::try_from(m)?,
        n_u32,
        k_u32,
        ldc_u32,
        BlockScaleScalars::device_alpha(d_alpha),
        stream,
    )
}

/// Try dispatching one BF16-activation projection via native cuBLASLt NVFP4.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemm_bf16(
    gpu: &dyn GpuBackend,
    act: DevicePtr,
    weight: &QuantizedWeight,
    out: DevicePtr,
    m: usize,
    n: usize,
    k: usize,
    ldc: usize,
    qg: Option<(usize, usize)>,
    scope_active: bool,
    stream: u64,
) -> Result<bool> {
    let active_mode = mode()?;
    let det_batch = crate::layers::deterministic_batch::deterministic_batch_policy_or_disabled();
    if !active_mode.admits_call_with_policy(
        m,
        n,
        k,
        ldc,
        qg,
        scope_active,
        verify_min_m(),
        det_batch,
    ) {
        return Ok(false);
    }
    let ran = run_bf16_gemm_unchecked(
        gpu,
        act,
        None,
        weight,
        out,
        m,
        n,
        k,
        ldc,
        qg,
        scope_active,
        stream,
    )?;
    if ran {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                selector = NVFP4_SELECTOR,
                mode = active_mode.label(),
                m,
                n,
                k,
                ldc,
                scope_active,
                "FAST_PROJ_NVFP4_ENGAGED"
            );
        });
    }
    Ok(ran)
}

/// Try dispatching one BF16-activation projection using an already-computed device
/// `a_amax` slot (used for mixed `wide` shared-act Q/K/V where FP8 already reduced
/// `act` absmax).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemm_bf16_with_amax(
    gpu: &dyn GpuBackend,
    act: DevicePtr,
    a_amax: DevicePtr,
    weight: &QuantizedWeight,
    out: DevicePtr,
    m: usize,
    n: usize,
    k: usize,
    ldc: usize,
    qg: Option<(usize, usize)>,
    scope_active: bool,
    stream: u64,
) -> Result<bool> {
    let active_mode = mode()?;
    let det_batch = crate::layers::deterministic_batch::deterministic_batch_policy_or_disabled();
    if !active_mode.admits_call_with_policy(
        m,
        n,
        k,
        ldc,
        qg,
        scope_active,
        verify_min_m(),
        det_batch,
    ) {
        return Ok(false);
    }
    let ran = run_bf16_gemm_unchecked(
        gpu,
        act,
        Some(a_amax),
        weight,
        out,
        m,
        n,
        k,
        ldc,
        qg,
        scope_active,
        stream,
    )?;
    if ran {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                selector = NVFP4_SELECTOR,
                mode = active_mode.label(),
                m,
                n,
                k,
                ldc,
                scope_active,
                "FAST_PROJ_NVFP4_ENGAGED"
            );
        });
    }
    Ok(ran)
}

/// Try upgrading a batched-verify `try_coalesced_nvfp4_w4a16_gemm` call (`m >= verify_min_m`,
/// wide dense projections `ssm.qkvz`, `ssm.out`, `attn.q_proj`, `attn.o_proj`) to native
/// cuBLASLt NVFP4.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemm_coalesced_verify(
    gpu: &dyn GpuBackend,
    act: DevicePtr,
    weight: &QuantizedWeight,
    out: DevicePtr,
    m: usize,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<bool> {
    let active_mode = mode()?;
    let scope_active = crate::layers::qwen4_hyper::batched_verify_tc_dense_scope_active();
    let det_batch = crate::layers::deterministic_batch::deterministic_batch_policy_or_disabled();
    if !active_mode.admits_coalesced_verify_with_policy(
        scope_active,
        m,
        n,
        k,
        verify_min_m(),
        det_batch,
    ) {
        return Ok(false);
    }
    let ran = run_bf16_gemm_unchecked(gpu, act, None, weight, out, m, n, k, n, None, true, stream)?;
    if ran {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                selector = NVFP4_SELECTOR,
                mode = active_mode.label(),
                m,
                n,
                k,
                "FAST_PROJ_NVFP4_VERIFY_ENGAGED"
            );
        });
    }
    Ok(ran)
}

/// Try dispatching one pre-quantized FP8 E4M3 activation (`a8` + device `a_scale`)
/// via single-pass E4M3 -> NVFP4 requantization + native cuBLASLt NVFP4 GEMM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemm_from_e4m3(
    gpu: &dyn GpuBackend,
    a8: DevicePtr,
    a_scale: DevicePtr,
    weight: &QuantizedWeight,
    out: DevicePtr,
    m: usize,
    n: usize,
    k: usize,
    ldc: usize,
    qg: Option<(usize, usize)>,
    scope_active: bool,
    stream: u64,
) -> Result<bool> {
    let active_mode = mode()?;
    let det_batch = crate::layers::deterministic_batch::deterministic_batch_policy_or_disabled();
    if !active_mode.admits_call_with_policy(
        m,
        n,
        k,
        ldc,
        qg,
        scope_active,
        verify_min_m(),
        det_batch,
    ) {
        return Ok(false);
    }
    let ran = run_e4m3_gemm_unchecked(
        gpu,
        a8,
        a_scale,
        weight,
        out,
        m,
        n,
        k,
        ldc,
        qg,
        scope_active,
        stream,
    )?;
    if ran {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                selector = NVFP4_SELECTOR,
                mode = active_mode.label(),
                m,
                n,
                k,
                ldc,
                scope_active,
                "FAST_PROJ_NVFP4_E4M3_ENGAGED"
            );
        });
    }
    Ok(ran)
}

fn run_shared_act_all_unchecked(
    gpu: &dyn GpuBackend,
    act: DevicePtr,
    outs: &[super::SharedActOut<'_>],
    m: usize,
    k: usize,
    ldc: usize,
    scope_active: bool,
    stream: u64,
) -> Result<SharedActNvfp4Outcome> {
    if outs.is_empty()
        || outs.len() > 4
        || m == 0
        || k == 0
        || !k.is_multiple_of(32)
        || !ldc.is_multiple_of(8)
        || !outs.iter().all(|o| {
            o.n > 0 && o.n.is_multiple_of(8) && ldc >= o.n && nvfp4_ptrs_valid(act, o.weight, o.out)
        })
    {
        return Ok(SharedActNvfp4Outcome::NotHandled);
    }
    let Some(ks) = quant_kernels(gpu) else {
        return Ok(SharedActNvfp4Outcome::NotHandled);
    };
    let Some(scratch) = ensure_act_scratch(gpu, m, k, scope_active)? else {
        return Ok(SharedActNvfp4Outcome::NotHandled);
    };

    // Prepare every weight BEFORE consuming any fused `act_amax` hand-off so
    // a capture-time refusal never drops the producer absmax record.
    let mut cached_weights = [CachedNvfp4Weight {
        packed: DevicePtr::NULL,
        scale_swizzled: DevicePtr::NULL,
        bytes: 0,
    }; 4];
    let mut ws2 = [0.0f32; 4];
    for (i, o) in outs.iter().enumerate() {
        let Some(cw) = get_or_prepare_weight(gpu, ks, o.weight, o.n, k, o.qg, stream)? else {
            return Ok(SharedActNvfp4Outcome::NotHandled);
        };
        cached_weights[i] = cw;
        ws2[i] = o.weight.weight_scale_2;
    }

    if !take_prequant_nvfp4_128x4(act, m, k, stream) {
        let a_amax = if crate::layers::qwen4_fp8_act_amax::take_matching(act, m, k, stream) {
            crate::layers::qwen4_fp8_act_amax::slot(gpu)?
        } else {
            let slot = scratch.a_amax();
            launch_act_amax_bf16(gpu, ks, act, slot, m, k, stream)?;
            slot
        };

        launch_quant_bf16_128x4(
            gpu,
            ks,
            act,
            a_amax,
            scratch,
            DevicePtr::NULL,
            1.0,
            m,
            k,
            stream,
        )?;
    }

    KernelLaunch::new(gpu, ks.compute_alphas4)
        .grid([1, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(scratch.a_scale2())
        .arg_f32(ws2[0])
        .arg_f32(ws2[1])
        .arg_f32(ws2[2])
        .arg_f32(ws2[3])
        .arg_u32(outs.len() as u32)
        .arg_ptr(scratch.alpha(0))
        .launch(stream)?;

    for (i, o) in outs.iter().enumerate() {
        launch_nvfp4_gemm_l2_strips(
            scratch.a_packed.0.0,
            scratch.a_scale.0.0,
            cached_weights[i].packed.0,
            cached_weights[i].scale_swizzled.0,
            o.out.0,
            m,
            o.n,
            k,
            ldc,
            scratch.alpha(i).0,
            stream,
        )?;
    }

    Ok(SharedActNvfp4Outcome::HandledAll)
}

/// Try dispatching all outputs of [`super::fp8_gemm_shared_act`] via native cuBLASLt
/// NVFP4 with a single BF16 -> NVFP4 activation quantization.
///
/// Returns [`SharedActNvfp4Outcome::HandledAll`] only when EVERY output in `outs`
/// is admitted by the active mode (e.g. `mode == All` for `[K, V, Q]` or `[K, V]`).
/// Mixed lists (e.g. `mode == Wide` for `[K, V, Q]`) return `NotHandled` so the
/// caller runs one shared `a_amax` pass and dispatches wide outputs via
/// [`try_gemm_bf16_with_amax`].
pub(crate) fn try_gemm_shared_act_all(
    gpu: &dyn GpuBackend,
    act: DevicePtr,
    outs: &[super::SharedActOut<'_>],
    m: usize,
    k: usize,
    ldc: usize,
    stream: u64,
) -> Result<SharedActNvfp4Outcome> {
    let active_mode = mode()?;
    if !active_mode.is_enabled() || outs.is_empty() || outs.len() > 4 {
        return Ok(SharedActNvfp4Outcome::NotHandled);
    }
    let scope_active = crate::layers::qwen4_hyper::batched_verify_tc_dense_scope_active();
    let min_m = verify_min_m();
    if !outs.iter().all(|o| {
        active_mode.admits_call(m, o.n, k, ldc, o.qg, scope_active, min_m)
            && nvfp4_ptrs_valid(act, o.weight, o.out)
    }) {
        return Ok(SharedActNvfp4Outcome::NotHandled);
    }
    let outcome = run_shared_act_all_unchecked(gpu, act, outs, m, k, ldc, scope_active, stream)?;
    if outcome == SharedActNvfp4Outcome::HandledAll {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                selector = NVFP4_SELECTOR,
                mode = active_mode.label(),
                m,
                k,
                ldc,
                outputs = outs.len(),
                "FAST_PROJ_NVFP4_SHARED_ACT_ENGAGED"
            );
        });
    }
    Ok(outcome)
}

pub(crate) fn ba_gates_kernel(gpu: &dyn GpuBackend, planar: bool) -> Option<KernelHandle> {
    if planar {
        let h = crate::layers::try_kernel(gpu, "qwen4_wide_glue", "qwen4_ba_gates_from_f32_planar");
        (h.0 != 0).then_some(h)
    } else {
        let v2 = crate::layers::try_kernel(gpu, "qwen4_wide_glue", "qwen4_ba_gates_from_f32_v2");
        if v2.0 != 0 {
            Some(v2)
        } else {
            let v1 = crate::layers::try_kernel(gpu, "qwen4_wide_glue", "qwen4_ba_gates_from_f32");
            (v1.0 != 0).then_some(v1)
        }
    }
}

/// Resolve `(ba_gates_dim, nv, vheads_per_group)` for fused SSM QKVZ + BA projections across
/// Flash-Next (`H = 2560`, `nk = 16/8/4`, `nv = 48/24/12`, `vpg = 3`) and Qwen4-35B-A3B
/// (`H = 2048`, `nk = 16/8/4`, `nv = 32/16/8`, `vpg = 2`).
#[inline]
#[must_use]
pub(crate) const fn qkvz_ba_geometry(n_qkvz: usize, k: usize) -> Option<(usize, usize, u32)> {
    match (n_qkvz, k) {
        (16_384, 2_560) => Some((96, 48, 3)),
        (8_192, 2_560) => Some((48, 24, 3)),
        (4_096, 2_560) => Some((24, 12, 3)),
        (12_288, 2_048) => Some((64, 32, 2)),
        (6_144, 2_048) => Some((32, 16, 2)),
        (3_072, 2_048) => Some((16, 8, 2)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_ba_gates_from_nvfp4_scratch(
    gpu: &dyn GpuBackend,
    ks: Nvfp4QuantKernels,
    scratch: Nvfp4ActScratch,
    ba_weight: DevicePtr,
    a_log: DevicePtr,
    dt_bias: DevicePtr,
    gates_out: DevicePtr,
    m: usize,
    k: usize,
    ba_gates_dim: usize,
    vheads_per_group: u32,
    planar: bool,
    stream: u64,
) -> Result<bool> {
    let m_u32 = u32::try_from(m)?;
    let k_u32 = u32::try_from(k)?;
    match ba_gates_dim {
        96 if vheads_per_group == 3 && ks.ba_gates_from_nvfp4.0 != 0 => {
            KernelLaunch::new(gpu, ks.ba_gates_from_nvfp4)
                .grid([div_ceil(m_u32, 64), 1, 1])
                .block([128, 1, 1])
                .arg_ptr(scratch.a_packed.0)
                .arg_ptr(scratch.a_scale.0)
                .arg_ptr(scratch.a_scale2())
                .arg_ptr(ba_weight)
                .arg_ptr(a_log)
                .arg_ptr(dt_bias)
                .arg_ptr(gates_out)
                .arg_u32(m_u32)
                .arg_u32(k_u32)
                .arg_u32(u32::from(planar))
                .arg_u32(96)
                .launch(stream)?;
            Ok(true)
        }
        64 if ks.ba_gates_from_nvfp4_n64.0 != 0 => {
            KernelLaunch::new(gpu, ks.ba_gates_from_nvfp4_n64)
                .grid([div_ceil(m_u32, 64), 1, 1])
                .block([128, 1, 1])
                .arg_ptr(scratch.a_packed.0)
                .arg_ptr(scratch.a_scale.0)
                .arg_ptr(scratch.a_scale2())
                .arg_ptr(ba_weight)
                .arg_ptr(a_log)
                .arg_ptr(dt_bias)
                .arg_ptr(gates_out)
                .arg_u32(m_u32)
                .arg_u32(k_u32)
                .arg_u32(vheads_per_group)
                .arg_u32(u32::from(planar))
                .arg_u32(64)
                .launch(stream)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Try running fused `qwen4_ba_gates_from_nvfp4*` (`ba_gates_dim` in `{64, 96}`) directly from
/// the same-stream `LAST_PREQUANT_NVFP4_ACT` slice in `NVFP4_SCRATCH` when `ATLAS_QWEN4_PREFILL_BA_NVFP4=1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_ba_gates_from_prequant_nvfp4(
    gpu: &dyn GpuBackend,
    act: DevicePtr,
    ba_weight: DevicePtr,
    a_log: DevicePtr,
    dt_bias: DevicePtr,
    gates_out: DevicePtr,
    m: usize,
    k: usize,
    ba_gates_dim: usize,
    vheads_per_group: u32,
    planar: bool,
    stream: u64,
) -> Result<bool> {
    if !ba_nvfp4_ready_for_dim(gpu, ba_gates_dim)
        || m == 0
        || !k.is_multiple_of(32)
        || ba_weight.is_null()
        || !ba_weight.0.is_multiple_of(16)
    {
        return Ok(false);
    }
    let Some((stored_act, stored_m, stored_k, stored_stream, _)) =
        LAST_PREQUANT_NVFP4_ACT.with(|c| c.get())
    else {
        return Ok(false);
    };
    if stored_act != act.0 || stored_m != m || stored_k != k || stored_stream != stream {
        return Ok(false);
    }
    let ks = quant_kernel_cache().get_or_load(gpu);
    let Some(scratch) = ensure_act_scratch(gpu, m, k, false)? else {
        return Ok(false);
    };
    launch_ba_gates_from_nvfp4_scratch(
        gpu,
        ks,
        scratch,
        ba_weight,
        a_log,
        dt_bias,
        gates_out,
        m,
        k,
        ba_gates_dim,
        vheads_per_group,
        planar,
        stream,
    )
}

/// Try dispatching a standalone interior GDN `QKVZ` prefill GEMM via native Blackwell cuBLASLt
/// NVFP4 when `ATLAS_QWEN4_PREFILL_INTERIOR_QKVZ_NVFP4` admitted this interior layer and full chunk.
///
/// Fails closed (returns `Ok(false)`) on pre-Blackwell GPUs (`CC < 10.0`), unsupported shapes,
/// or unavailable NVFP4 kernels/scratch so the caller seamlessly falls back to FP8.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_bf16_qkvz_interior_nvfp4(
    gpu: &dyn GpuBackend,
    act: DevicePtr,
    qkvz_weight: &QuantizedWeight,
    qkvz_out: DevicePtr,
    m: usize,
    n_qkvz: usize,
    k: usize,
    stream: u64,
) -> Result<bool> {
    if !matches!(
        atlas_core::device::active_compute_capability(),
        Some((maj, _)) if maj >= NVFP4_MIN_COMPUTE_MAJOR
    ) {
        return Ok(false);
    }
    if !Nvfp4FastProjMode::Wide.admits_call(m, n_qkvz, k, n_qkvz, None, false, verify_min_m()) {
        return Ok(false);
    }
    let handled = run_bf16_gemm_unchecked(
        gpu,
        act,
        None,
        qkvz_weight,
        qkvz_out,
        m,
        n_qkvz,
        k,
        n_qkvz,
        None,
        false,
        stream,
    )?;
    if handled {
        static LOGGED_INTERIOR: std::sync::Once = std::sync::Once::new();
        LOGGED_INTERIOR.call_once(|| {
            tracing::info!(
                selector = INTERIOR_QKVZ_NVFP4_SELECTOR,
                m,
                n_qkvz,
                k,
                "FAST_PROJ_NVFP4_INTERIOR_QKVZ_PREFILL_ENGAGED"
            );
        });
    }
    Ok(handled)
}

/// Try dispatching [`super::fp8_qkvz_and_ba_gates_fused_ex`] via native cuBLASLt NVFP4
/// for `qkvz_weight` (`16384 x 2560` on Flash-Next or `12288 x 2048` on Qwen4-35B-A3B)
/// paired with fused NVFP4 or cuBLASLt BF16 -> FP32 BA projection + GDN gate transform,
/// also honoring per-layer opt-in `allow_interior_nvfp4`
/// (`ATLAS_QWEN4_PREFILL_INTERIOR_QKVZ_NVFP4`) on Blackwell GPUs (`CC >= 10.0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_qkvz_and_ba_gates_fused_ex(
    gpu: &dyn GpuBackend,
    act: DevicePtr,
    qkvz_weight: &QuantizedWeight,
    qkvz_out: DevicePtr,
    ba_weight: DevicePtr,
    a_log: DevicePtr,
    dt_bias: DevicePtr,
    gates_out: DevicePtr,
    m: usize,
    n_qkvz: usize,
    k: usize,
    planar: bool,
    allow_interior_nvfp4: bool,
    stream: u64,
) -> Result<bool> {
    let global_mode = mode()?;
    let active_mode = if global_mode.is_enabled() {
        global_mode
    } else if allow_interior_nvfp4
        && matches!(
            atlas_core::device::active_compute_capability(),
            Some((maj, _)) if maj >= NVFP4_MIN_COMPUTE_MAJOR
        )
    {
        Nvfp4FastProjMode::Wide
    } else {
        Nvfp4FastProjMode::Off
    };
    let Some((ba_gates_dim, _nv, vheads_per_group)) = qkvz_ba_geometry(n_qkvz, k) else {
        return Ok(false);
    };
    if !active_mode.admits_call(m, n_qkvz, k, n_qkvz, None, false, verify_min_m())
        || !nvfp4_ptrs_valid(act, qkvz_weight, qkvz_out)
        || ba_weight.is_null()
        || !ba_weight.0.is_multiple_of(16)
    {
        return Ok(false);
    }

    // Fast path: when upstream fused mHC already materialized `128x4` NVFP4 activations
    // in `NVFP4_SCRATCH` and `ba_nvfp4_ready_for_dim`, run fused `ba_gates_from_nvfp4*` FIRST
    // while the tail of `a_packed` is still L2-hot (eliminating both the BF16 `mixed`
    // writeback in mHC and the BF16 cuBLASLt BA GEMM + `ba_f32` scratch + `ba_k` launch).
    if ba_nvfp4_ready_for_dim(gpu, ba_gates_dim)
        && k.is_multiple_of(32)
        && let Some(ks) = quant_kernels(gpu)
        && let Some(scratch) = ensure_act_scratch(gpu, m, k, false)?
        && let Some(cached_w) =
            get_or_prepare_weight(gpu, ks, qkvz_weight, n_qkvz, k, None, stream)?
        && take_prequant_nvfp4_128x4(act, m, k, stream)
    {
        let launched = launch_ba_gates_from_nvfp4_scratch(
            gpu,
            ks,
            scratch,
            ba_weight,
            a_log,
            dt_bias,
            gates_out,
            m,
            k,
            ba_gates_dim,
            vheads_per_group,
            planar,
            stream,
        )?;
        debug_assert!(launched, "ba_nvfp4_ready_for_dim guaranteed kernel handle");
        let d_alpha = scratch.alpha(0);
        KernelLaunch::new(gpu, ks.compute_alphas4)
            .grid([1, 1, 1])
            .block([32, 1, 1])
            .arg_ptr(scratch.a_scale2())
            .arg_f32(qkvz_weight.weight_scale_2)
            .arg_f32(0.0)
            .arg_f32(0.0)
            .arg_f32(0.0)
            .arg_u32(1)
            .arg_ptr(d_alpha)
            .launch(stream)?;

        launch_nvfp4_gemm_l2_strips(
            scratch.a_packed.0.0,
            scratch.a_scale.0.0,
            cached_w.packed.0,
            cached_w.scale_swizzled.0,
            qkvz_out.0,
            m,
            n_qkvz,
            k,
            n_qkvz,
            d_alpha.0,
            stream,
        )?;

        static LOGGED_BA_NVFP4: std::sync::Once = std::sync::Once::new();
        LOGGED_BA_NVFP4.call_once(|| {
            tracing::info!(
                selector = BA_NVFP4_SELECTOR,
                mode = active_mode.label(),
                m,
                n_qkvz,
                k,
                ba_gates_dim,
                vheads_per_group,
                planar,
                "FAST_PROJ_NVFP4_QKVZ_BA_FUSED_NVFP4_ENGAGED"
            );
        });
        return Ok(true);
    }

    let Some(ba_k) = ba_gates_kernel(gpu, planar) else {
        return Ok(false);
    };
    let Some(ba_buf) = ensure_ba_f32_scratch(gpu, m, ba_gates_dim)? else {
        return Ok(false);
    };

    if !run_bf16_gemm_unchecked(
        gpu,
        act,
        None,
        qkvz_weight,
        qkvz_out,
        m,
        n_qkvz,
        k,
        n_qkvz,
        None,
        false,
        stream,
    )? {
        return Ok(false);
    }

    let m_u32 = u32::try_from(m)?;
    let k_u32 = u32::try_from(k)?;
    let ba_u32 = u32::try_from(ba_gates_dim)?;
    cublaslt::gemm_act_weight_t_typed_pinned(
        act.0,
        k_u32,
        ba_weight.0,
        ba_buf.0,
        ba_u32,
        m_u32,
        ba_u32,
        k_u32,
        GemmDtype::Bf16,
        GemmDtype::F32,
        false,
        m_u32,
        stream,
    )?;
    let last_arg = if planar { m_u32 } else { ba_u32 };
    KernelLaunch::new(gpu, ba_k)
        .grid([m_u32, 1, 1])
        .block([ba_u32, 1, 1])
        .arg_ptr(ba_buf)
        .arg_ptr(a_log)
        .arg_ptr(dt_bias)
        .arg_ptr(gates_out)
        .arg_u32(ba_u32)
        .arg_u32(vheads_per_group)
        .arg_u32(last_arg)
        .launch(stream)?;

    if !global_mode.is_enabled() && allow_interior_nvfp4 {
        static LOGGED_INTERIOR_BA: std::sync::Once = std::sync::Once::new();
        LOGGED_INTERIOR_BA.call_once(|| {
            tracing::info!(
                selector = INTERIOR_QKVZ_NVFP4_SELECTOR,
                mode = active_mode.label(),
                m,
                n_qkvz,
                k,
                ba_gates_dim,
                vheads_per_group,
                planar,
                "FAST_PROJ_NVFP4_INTERIOR_QKVZ_BA_ENGAGED"
            );
        });
    } else {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                selector = NVFP4_SELECTOR,
                mode = active_mode.label(),
                m,
                n_qkvz,
                k,
                ba_gates_dim,
                vheads_per_group,
                planar,
                "FAST_PROJ_NVFP4_QKVZ_BA_ENGAGED"
            );
        });
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interior_qkvz_nvfp4_policy_protects_edges_and_fails_closed() {
        use crate::layers::deterministic_batch::DeterministicBatchPolicy;

        // Default OFF on unset, empty, 0, off, false.
        for raw in [None, Some(""), Some("0"), Some("off"), Some("FALSE")] {
            assert_eq!(
                parse_interior_qkvz_policy(raw).unwrap(),
                InteriorQkvzNvfp4Policy::Disabled
            );
        }

        // Default 8/8 edge protection with 256-row chunk floor.
        let p_default = InteriorQkvzNvfp4Policy::Interior {
            first_keep_fp8: 8,
            last_keep_fp8: 8,
            min_rows: 256,
        };
        for raw in [Some("1"), Some("on"), Some("TRUE"), Some("8/8")] {
            assert_eq!(parse_interior_qkvz_policy(raw).unwrap(), p_default);
        }

        // Custom edge margins + chunk floor.
        assert_eq!(
            parse_interior_qkvz_policy(Some("6/10:512")).unwrap(),
            InteriorQkvzNvfp4Policy::Interior {
                first_keep_fp8: 6,
                last_keep_fp8: 10,
                min_rows: 512,
            }
        );

        // Malformed values fail closed.
        for bad in [
            "2",
            "8",
            "8/",
            "/8",
            "8/8:0",
            "8/8:abc",
            "-1/8",
            "8/8:512:1",
        ] {
            assert!(
                parse_interior_qkvz_policy(Some(bad)).is_err(),
                "expected fail-closed error for {bad:?}"
            );
        }

        // Qwen4-35B-A3B (40 layers): 0..8 and 32..40 protected on FP8; 8..32 (24 layers) admitted.
        let off = DeterministicBatchPolicy::Disabled;
        let on = DeterministicBatchPolicy::Enabled;
        let mut admitted = Vec::new();
        for layer in 0..40 {
            if p_default.admits_layer_and_rows(Some(layer), 40, 256, off, false, false) {
                admitted.push(layer);
            }
        }
        assert_eq!(admitted, (8..32).collect::<Vec<_>>());

        // Short chunk (< min_rows), unknown layer_idx, det_batch, parity check, LoRA, or shallow model reject.
        assert!(!p_default.admits_layer_and_rows(Some(16), 40, 255, off, false, false));
        assert!(!p_default.admits_layer_and_rows(None, 40, 512, off, false, false));
        assert!(!p_default.admits_layer_and_rows(Some(16), 40, 512, on, false, false));
        assert!(!p_default.admits_layer_and_rows(Some(16), 40, 512, off, true, false));
        assert!(!p_default.admits_layer_and_rows(Some(16), 40, 512, off, false, true));
        assert!(!p_default.admits_layer_and_rows(Some(8), 16, 512, off, false, false));
        assert!(!InteriorQkvzNvfp4Policy::Disabled.admits_layer_and_rows(
            Some(16),
            40,
            512,
            off,
            false,
            false
        ));

        // Verify prefix parsing used by linear_attn_arms.rs to stamp layer_idx.
        use crate::layers::Qwen3SsmLayer;
        assert_eq!(
            Qwen3SsmLayer::parse_layer_idx_from_prefix("model.layers.8"),
            Some(8)
        );
        assert_eq!(
            Qwen3SsmLayer::parse_layer_idx_from_prefix("model.language_model.layers.31"),
            Some(31)
        );
        assert_eq!(
            Qwen3SsmLayer::parse_layer_idx_from_prefix("model.layers.abc"),
            None
        );
        assert_eq!(
            Qwen3SsmLayer::parse_layer_idx_from_prefix("model.layers."),
            None
        );
        assert_eq!(
            Qwen3SsmLayer::parse_layer_idx_from_prefix("no_layer_segment"),
            None
        );
    }

    #[test]
    fn parses_selector_modes_and_min_m_cleanly() {
        // GB10 (<= 64 SMs): unset / "" / "auto" stay Off even on CC 12.1 (100% unchanged).
        for gb10_sms in [0u32, 48, 64] {
            for cc in [None, Some((12, 1)), Some((12, 0))] {
                assert_eq!(
                    parse_mode_for_device(None, gb10_sms, cc).unwrap(),
                    Nvfp4FastProjMode::Off,
                    "gb10_sms={gb10_sms} cc={cc:?}"
                );
                assert_eq!(
                    parse_mode_for_device(Some(""), gb10_sms, cc).unwrap(),
                    Nvfp4FastProjMode::Off
                );
                assert_eq!(
                    parse_mode_for_device(Some("auto"), gb10_sms, cc).unwrap(),
                    Nvfp4FastProjMode::Off
                );
            }
            assert_eq!(
                parse_mode_for_device(Some("0"), gb10_sms, Some((12, 1))).unwrap(),
                Nvfp4FastProjMode::Off
            );
            assert_eq!(
                parse_mode_for_device(Some("wide"), gb10_sms, Some((12, 1))).unwrap(),
                Nvfp4FastProjMode::Wide
            );
            assert_eq!(
                parse_mode_for_device(Some("1"), gb10_sms, Some((12, 1))).unwrap(),
                Nvfp4FastProjMode::All
            );
        }

        // Pre-Blackwell high-SM GPUs (Hopper CC 9.0, Ada CC 8.9, Ampere CC 8.0) and
        // uninitialized CC (None) MUST stay Off under auto to avoid unsupported FP4 TC crash.
        for (non_blackwell_sms, cc) in [
            (108u32, Some((8, 0))),
            (128, Some((8, 9))),
            (132, Some((9, 0))),
            (188, None),
        ] {
            assert_eq!(
                parse_mode_for_device(None, non_blackwell_sms, cc).unwrap(),
                Nvfp4FastProjMode::Off,
                "non-Blackwell sm={non_blackwell_sms} cc={cc:?} must stay Off"
            );
            assert_eq!(
                parse_mode_for_device(Some("auto"), non_blackwell_sms, cc).unwrap(),
                Nvfp4FastProjMode::Off,
                "non-Blackwell auto sm={non_blackwell_sms} cc={cc:?} must stay Off"
            );
        }

        // SM120 / SM103 Blackwell (> 64 SMs AND CC >= 10.0): unset / "" / "auto" default
        // to All; explicit overrides ("0"/"off"/"false", "wide", "1"/"all"/"on"/"true") win.
        for (high_sms, cc) in [
            (65u32, Some((10, 0))),
            (110, Some((10, 3))),
            (148, Some((10, 3))),
            (170, Some((12, 0))),
            (188, Some((12, 0))),
        ] {
            assert_eq!(
                parse_mode_for_device(None, high_sms, cc).unwrap(),
                Nvfp4FastProjMode::All,
                "high_sms={high_sms} cc={cc:?}"
            );
            assert_eq!(
                parse_mode_for_device(Some(""), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::All
            );
            assert_eq!(
                parse_mode_for_device(Some(" AUTO "), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::All
            );
            assert_eq!(
                parse_mode_for_device(Some("0"), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::Off
            );
            assert_eq!(
                parse_mode_for_device(Some(" off "), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::Off
            );
            assert_eq!(
                parse_mode_for_device(Some("false"), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::Off
            );
            assert_eq!(
                parse_mode_for_device(Some(" WIDE "), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::Wide
            );
            assert_eq!(
                parse_mode_for_device(Some("1"), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::All
            );
            assert_eq!(
                parse_mode_for_device(Some("all"), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::All
            );
            assert_eq!(
                parse_mode_for_device(Some("ON"), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::All
            );
            assert_eq!(
                parse_mode_for_device(Some("true"), high_sms, cc).unwrap(),
                Nvfp4FastProjMode::All
            );
        }
        assert!(parse_mode_for_device(Some("2"), 188, Some((12, 0))).is_err());
        assert!(parse_mode_for_device(Some("fp4"), 48, Some((12, 1))).is_err());

        // SM-aware verify_min_m: 64 on GB10 (<=64 SMs), 32 on SM120/SM103 (>64 SMs).
        assert_eq!(nvfp4_verify_min_m_for_sm(48), DEFAULT_NVFP4_VERIFY_MIN_M);
        assert_eq!(nvfp4_verify_min_m_for_sm(64), DEFAULT_NVFP4_VERIFY_MIN_M);
        assert_eq!(
            nvfp4_verify_min_m_for_sm(65),
            DEFAULT_NVFP4_VERIFY_MIN_M_HIGH_SM
        );
        assert_eq!(
            nvfp4_verify_min_m_for_sm(188),
            DEFAULT_NVFP4_VERIFY_MIN_M_HIGH_SM
        );
        assert_eq!(parse_verify_min_m_for_sm(None, 48), 64);
        assert_eq!(parse_verify_min_m_for_sm(None, 188), 32);
        assert_eq!(parse_verify_min_m_for_sm(Some("0"), 188), 32);
        assert_eq!(parse_verify_min_m_for_sm(Some("64"), 188), 64);
        assert_eq!(parse_verify_min_m(None), DEFAULT_NVFP4_VERIFY_MIN_M);
        assert_eq!(parse_verify_min_m(Some("")), DEFAULT_NVFP4_VERIFY_MIN_M);
        assert_eq!(parse_verify_min_m(Some("0")), DEFAULT_NVFP4_VERIFY_MIN_M);
        assert_eq!(parse_verify_min_m(Some("bad")), DEFAULT_NVFP4_VERIFY_MIN_M);
        assert_eq!(parse_verify_min_m(Some("32")), 32);
        assert_eq!(parse_verify_min_m(Some(" 128 ")), 128);
    }

    #[test]
    fn mode_admits_exact_flash_next_dense_projections_and_excludes_sensitive_shapes() {
        // Off never admits anything.
        assert!(!Nvfp4FastProjMode::Off.admits_weight(16_384, 2_560, None));

        // Wide dense projections: admitted by both Wide and All.
        for (n, k, qg) in [
            (16_384usize, 2_560usize, None),  // ssm.qkvz
            (2_560, 6_144, None),             // ssm.out / attn.o_proj
            (12_288, 2_560, Some((24, 256))), // attn.q_proj (gated-Q permuted)
            (12_288, 2_560, None),            // attn.q_proj (verify coalesced)
            (8_192, 2_560, None),             // TP2 ssm.qkvz
            (2_560, 3_072, None),             // TP2 ssm.out / o_proj
            (6_144, 2_560, Some((12, 256))),  // TP2 attn.q_proj
        ] {
            assert!(
                Nvfp4FastProjMode::Wide.admits_weight(n, k, qg),
                "wide should admit n={n} k={k} qg={qg:?}"
            );
            assert!(
                Nvfp4FastProjMode::All.admits_weight(n, k, qg),
                "all should admit n={n} k={k} qg={qg:?}"
            );
        }

        // Narrow K/V projections (N=512, K=2560, qg=None): All only, excluded in Wide.
        assert!(!Nvfp4FastProjMode::Wide.admits_weight(512, 2_560, None));
        assert!(Nvfp4FastProjMode::All.admits_weight(512, 2_560, None));

        // Excluded in both Wide and All: MoE router sentinel, hyperconnections, lm_head.
        for (n, k, qg) in [
            (512usize, 2_560usize, Some((0, 0))), // MoE router sentinel
            (320, 10_240, None),                  // hc.down
            (10_240, 320, None),                  // hc.up (short K)
            (96_000, 2_560, None),                // mtp_lm_head
            (248_077, 2_560, None),               // lm_head
            (2_560, 6_128, None),                 // k % 32 != 0
            (12_288, 2_560, Some((24, 128))),     // mismatched qg heads*head_dim*2 != n
        ] {
            assert!(
                !Nvfp4FastProjMode::Wide.admits_weight(n, k, qg),
                "wide must reject n={n} k={k} qg={qg:?}"
            );
            assert!(
                !Nvfp4FastProjMode::All.admits_weight(n, k, qg),
                "all must reject n={n} k={k} qg={qg:?}"
            );
        }

        // Prefill admits m >= 1; batched verify enforces verify_min_m and rejects strided < n.
        assert!(Nvfp4FastProjMode::Wide.admits_call(1, 16_384, 2_560, 16_384, None, false, 64));
        assert!(!Nvfp4FastProjMode::Wide.admits_call(32, 16_384, 2_560, 16_384, None, true, 64));
        assert!(Nvfp4FastProjMode::Wide.admits_call(64, 16_384, 2_560, 16_384, None, true, 64));
        assert!(Nvfp4FastProjMode::Wide.admits_call(160, 16_384, 2_560, 16_384, None, true, 64));
        assert!(Nvfp4FastProjMode::Wide.admits_call(256, 2_560, 6_144, 2_560, None, true, 64));
        assert!(Nvfp4FastProjMode::All.admits_call(
            2048,
            12_288,
            2_560,
            13_312,
            Some((24, 256)),
            false,
            64
        ));
        assert!(!Nvfp4FastProjMode::All.admits_call(
            2048,
            12_288,
            2_560,
            12_280,
            Some((24, 256)),
            false,
            64
        ));

        // Coalesced-verify upgrade hits wide dense shapes only (never router/hc/lm_head).
        assert!(Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 16_384, 2_560, 64));
        assert!(Nvfp4FastProjMode::All.admits_coalesced_verify(true, 256, 2_560, 6_144, 64));
        assert!(Nvfp4FastProjMode::All.admits_coalesced_verify(true, 160, 12_288, 2_560, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(false, 128, 16_384, 2_560, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 40, 16_384, 2_560, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 512, 2_560, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 320, 10_240, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 10_240, 320, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 96_000, 2_560, 64));
    }

    #[test]
    fn qwen4_35b_a3b_shapes_admit_nvfp4_prequant_and_ba_geometry() {
        // Qwen4-35B-A3B wide dense projections: H=2048, QKVZ=12288, Out=2048x4096, Q=8192x2048, O=2048x4096.
        for (n, k, qg) in [
            (12_288usize, 2_048usize, None), // ssm.in_proj_qkvz
            (2_048, 4_096, None),            // ssm.out_proj / attn.o_proj
            (8_192, 2_048, Some((16, 256))), // attn.q_proj (gated-Q permuted)
            (8_192, 2_048, None),            // attn.q_proj (verify coalesced)
            (6_144, 2_048, None),            // TP2 ssm.in_proj_qkvz
            (2_048, 2_048, None),            // TP2 ssm.out_proj / attn.o_proj
            (4_096, 2_048, Some((8, 256))),  // TP2 attn.q_proj
        ] {
            assert!(
                Nvfp4FastProjMode::Wide.admits_weight(n, k, qg),
                "wide should admit Qwen4-35B shape n={n} k={k} qg={qg:?}"
            );
            assert!(
                Nvfp4FastProjMode::All.admits_weight(n, k, qg),
                "all should admit Qwen4-35B shape n={n} k={k} qg={qg:?}"
            );
        }

        // Narrow K/V projections (N=512, K=2048): admitted in All, excluded in Wide.
        assert!(!Nvfp4FastProjMode::Wide.admits_weight(512, 2_048, None));
        assert!(Nvfp4FastProjMode::All.admits_weight(512, 2_048, None));
        assert!(Nvfp4FastProjMode::All.admits_call(
            16_384,
            8_192,
            2_048,
            9_216,
            Some((16, 256)),
            false,
            64
        ));

        // Coalesced verify admits Qwen4-35B wide projections (including N=2048 out_proj/o_proj)
        // and rejects MoE router (N=256), mHC (256x8192 / 8192x256), and lm_head (248320).
        assert!(Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 12_288, 2_048, 64));
        assert!(Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 2_048, 4_096, 64));
        assert!(Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 8_192, 2_048, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 512, 2_048, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 256, 2_048, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 256, 8_192, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 8_192, 256, 64));
        assert!(!Nvfp4FastProjMode::All.admits_coalesced_verify(true, 128, 248_320, 2_048, 64));

        // Pre-quantized 128x4 NVFP4 activation K check and retained H=2048/2560 state.
        for k in [1_024usize, 2_048, 2_560, 4_096, 5_120, 6_144] {
            assert!(admits_prequant_nvfp4_k(k), "k={k}");
        }
        for bad_k in [0usize, 256, 512, 960, 2_080] {
            assert!(!admits_prequant_nvfp4_k(bad_k), "bad_k={bad_k}");
        }
        note_prequant_nvfp4_128x4(DevicePtr(0x10000), 16_384, 2_048, 7);
        assert_eq!(
            LAST_PREQUANT_NVFP4_ACT.with(|c| c.get()),
            Some((0x10000, 16_384, 2_048, 7, true))
        );
        assert!(take_prequant_nvfp4_128x4(
            DevicePtr(0x10000),
            16_384,
            2_048,
            7
        ));
        // Retained slot survives `take_prequant_nvfp4_128x4` for downstream QSA / BA consumers.
        assert_eq!(
            LAST_PREQUANT_NVFP4_ACT.with(|c| c.get()),
            Some((0x10000, 16_384, 2_048, 7, true))
        );
        note_prequant_nvfp4_128x4(DevicePtr(0x20000), 16_384, 4_096, 7);
        assert_eq!(LAST_PREQUANT_NVFP4_ACT.with(|c| c.get()), None);
        PREQUANT_NVFP4_READY.with(|c| c.set(None));

        // Fused QKVZ+BA geometry table.
        assert_eq!(qkvz_ba_geometry(12_288, 2_048), Some((64, 32, 2)));
        assert_eq!(qkvz_ba_geometry(6_144, 2_048), Some((32, 16, 2)));
        assert_eq!(qkvz_ba_geometry(3_072, 2_048), Some((16, 8, 2)));
        assert_eq!(qkvz_ba_geometry(16_384, 2_560), Some((96, 48, 3)));
        assert_eq!(qkvz_ba_geometry(8_192, 2_560), Some((48, 24, 3)));
        assert_eq!(qkvz_ba_geometry(4_096, 2_560), Some((24, 12, 3)));
        assert_eq!(qkvz_ba_geometry(8_192, 2_048), None);
    }

    #[test]
    fn vram_savings_estimate_matches_flash_next_geometry() {
        // Flash-Next 48 layers: 36 SSM (qkvz 16384x2560, out 2560x6144) +
        // 12 Attn (q 12288x2560 permuted, k 512x2560, v 512x2560, o 2560x6144).
        let fp8_cache_bytes = 36 * (16_384 * 2_560 + 2_560 * 6_144)
            + 12 * (12_288 * 2_560 + 512 * 2_560 * 2 + 2_560 * 6_144);
        let nvfp4_scales_bytes = 36
            * (block_scale_padded_bytes(16_384, 2_560, NVFP4_BLOCK_SIZE)
                + block_scale_padded_bytes(2_560, 6_144, NVFP4_BLOCK_SIZE))
            + 12 * (block_scale_padded_bytes(12_288, 2_560, NVFP4_BLOCK_SIZE)
                + 2 * block_scale_padded_bytes(512, 2_560, NVFP4_BLOCK_SIZE)
                + block_scale_padded_bytes(2_560, 6_144, NVFP4_BLOCK_SIZE));
        let q_proj_perm_bytes = 12 * (12_288 * (2_560 / 2));
        let saved_bytes = fp8_cache_bytes - (nvfp4_scales_bytes + q_proj_perm_bytes);
        assert_eq!(fp8_cache_bytes >> 20, 2_550);
        assert_eq!(nvfp4_scales_bytes >> 20, 159);
        assert_eq!(q_proj_perm_bytes >> 20, 180);
        assert_eq!(saved_bytes >> 20, 2_210);
    }

    #[test]
    fn has_cached_weight_and_gpu_scoped_probe_isolate_qg_permutation_keys() {
        let gpu_a = spark_runtime::gpu::mock::MockGpuBackend::new();
        let gpu_b = spark_runtime::gpu::mock::MockGpuBackend::new();
        // Use distinct non-colliding sentinel pointers unique to this unit test.
        let q_weight = QuantizedWeight {
            weight: DevicePtr(0x0000_7f00_0010_0000),
            weight_scale: DevicePtr(0x0000_7f00_0020_0000),
            weight_scale_2: 1.25,
            input_scale: DevicePtr::NULL,
        };
        let qg = Some((24usize, 256usize));

        assert!(!has_cached_weight(&q_weight, 12_288, 2_560, qg));
        assert!(!has_cached_weight_for_gpu(
            &gpu_a, &q_weight, 12_288, 2_560, qg
        ));

        // Insert a gated-Q cached entry on gpu_a (simulating warmup under FAST_PROJ_NVFP4=wide).
        let id = weight_identity_key(&q_weight, 12_288, 2_560, qg);
        let scoped_a = (gpu_backend_key(&gpu_a), id);
        {
            let mut guard = NVFP4_WEIGHT_CACHE.lock().expect("weight cache lock");
            let cache = guard.get_or_insert_with(|| Nvfp4WeightCache {
                entries: HashMap::new(),
                present_weights: HashSet::new(),
                bytes: 0,
                cached: 0,
            });
            cache.entries.insert(
                scoped_a,
                CachedNvfp4Weight {
                    packed: DevicePtr(0x0000_7f00_0030_0000),
                    scale_swizzled: DevicePtr(0x0000_7f00_0040_0000),
                    bytes: 16 * 1024 * 1024,
                },
            );
            cache.present_weights.insert(id);
        }

        // Gated-Q key hits on gpu_a, misses on gpu_b, and misses under `qg = None`.
        assert!(has_cached_weight(&q_weight, 12_288, 2_560, qg));
        assert!(has_cached_weight_for_gpu(
            &gpu_a, &q_weight, 12_288, 2_560, qg
        ));
        assert!(!has_cached_weight_for_gpu(
            &gpu_b, &q_weight, 12_288, 2_560, qg
        ));
        assert!(!has_cached_weight(&q_weight, 12_288, 2_560, None));
        assert!(!has_cached_weight_for_gpu(
            &gpu_a, &q_weight, 12_288, 2_560, None
        ));

        // Clean up global test entry so other tests see a pristine cache.
        if let Some(cache) = NVFP4_WEIGHT_CACHE
            .lock()
            .expect("weight cache lock")
            .as_mut()
        {
            cache.entries.remove(&scoped_a);
            cache.present_weights.remove(&id);
        }
    }

    #[test]
    #[ignore = "requires live CUDA 13.0 Blackwell GPU (GB10 SM121 / SM120)"]
    fn real_gpu_nvfp4_fast_proj_matches_bf16_reference_across_flash_next_shapes() {
        use std::process::Command;

        use spark_runtime::cuda_backend::AtlasCudaBackend;
        use spark_runtime::gpu::GpuBackend;

        // Compile `qwen4_nvfp4_act_quant.cu` to PTX directly so the test works
        // even under `ATLAS_SKIP_BUILD` or multi-target cargo test invocations.
        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let cu_path = manifest_dir
            .join("../../kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_nvfp4_act_quant.cu");
        assert!(cu_path.is_file(), "missing {}", cu_path.display());

        let tmp_ptx = std::env::temp_dir().join(format!(
            "qwen4_nvfp4_act_quant_test_{}.ptx",
            std::process::id()
        ));
        let nvcc = std::path::Path::new("/usr/local/cuda/bin/nvcc");
        let nvcc_bin = if nvcc.is_file() {
            nvcc.as_os_str()
        } else {
            std::ffi::OsStr::new("nvcc")
        };
        let status = Command::new(nvcc_bin)
            .args([
                "-O3",
                "--fmad=false",
                "-arch=sm_121a",
                "-ptx",
                "-o",
                tmp_ptx.to_str().expect("utf8 tmp ptx"),
                cu_path.to_str().expect("utf8 cu path"),
            ])
            .status()
            .expect("invoke nvcc");
        assert!(
            status.success(),
            "nvcc failed to compile {}",
            cu_path.display()
        );
        let ptx_src = std::fs::read_to_string(&tmp_ptx).expect("read compiled ptx");
        let _ = std::fs::remove_file(&tmp_ptx);

        let ptx_static: &'static str = Box::leak(ptx_src.into_boxed_str());
        let _cuda_guard = crate::cuda_default_stream_test_lock();
        let gpu = AtlasCudaBackend::new(0, &[(QUANT_MODULE, ptx_static)])
            .expect("init AtlasCudaBackend with qwen4_nvfp4_act_quant");
        let stream = 0u64;

        let decode_e2m1 = |nib: u8| -> f32 {
            const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let mag = LUT[(nib & 0x7) as usize];
            if (nib & 0x8) != 0 { -mag } else { mag }
        };
        let decode_e4m3 = |byte: u8| -> f32 {
            let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = ((byte >> 3) & 0x0f) as i32;
            let man = (byte & 0x07) as u32;
            if exp == 0 {
                sign * (man as f32) * (1.0f32 / 512.0f32)
            } else if exp == 15 && man == 7 {
                0.0
            } else {
                let f32_bits = (((exp + 120) as u32) << 23) | (man << 20);
                sign * f32::from_bits(f32_bits)
            }
        };

        // Positive UE4M3 scales spanning 0.25..2.0.
        const W_SCALES: [u8; 8] = [0x28, 0x2c, 0x30, 0x34, 0x38, 0x3a, 0x3c, 0x40];

        // Keep weight device allocations alive until test teardown so `cuMemAlloc`
        // never reuses a freed pointer address and hits a stale entry in the
        // process-wide static `NVFP4_WEIGHT_CACHE`.
        let kept_weights = std::cell::RefCell::new(Vec::<DevicePtr>::new());

        let run_bf16_shape = |label: &str,
                              m: usize,
                              n: usize,
                              k: usize,
                              ldc: usize,
                              qg: Option<(usize, usize)>,
                              act_amp: f32,
                              weight_scale_2: f32| {
            let mut state: u64 = 0x517c_c1b7_2722_0a95
                ^ ((m as u64) << 32)
                ^ ((n as u64) << 16)
                ^ (k as u64)
                ^ u64::from(act_amp.to_bits());
            let mut next_u32 = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 32) as u32
            };

            // Generate smooth BF16 activations (Gaussian-like sum of uniforms).
            let mut act_bf16 = vec![0u16; m * k];
            let mut act_f32 = vec![0.0f32; m * k];
            for idx in 0..(m * k) {
                let u0 = ((next_u32() >> 8) as f32) * (1.0 / 16_777_216.0) - 0.5;
                let u1 = ((next_u32() >> 8) as f32) * (1.0 / 16_777_216.0) - 0.5;
                let v = (u0 + u1) * act_amp;
                let b = half::bf16::from_f32(v);
                act_bf16[idx] = b.to_bits();
                act_f32[idx] = b.to_f32();
            }

            // Generate NVFP4 weights (packed [n, k/2] + flat [n, k/16] UE4M3 scales).
            let mut w_packed = vec![0u8; n * (k / 2)];
            let mut w_scales = vec![0u8; n * (k / 16)];
            for b in &mut w_packed {
                let lo = (next_u32() & 0x0f) as u8;
                let hi = (next_u32() & 0x0f) as u8;
                *b = (hi << 4) | lo;
            }
            for (idx, s) in w_scales.iter_mut().enumerate() {
                *s = W_SCALES[((next_u32() as usize) ^ idx) % W_SCALES.len()];
            }

            // Dequantize weights to BF16 (applying QG permutation when set) so cuBLASLt BF16
            // computes the exact reference in <1 ms even for 2048x16384x2560.
            let mut w_ref_bf16 = vec![0u16; n * k];
            for src_row in 0..n {
                let dst_row = if let Some((heads, head_dim)) = qg {
                    let group_dim = 2 * head_dim;
                    let h = src_row / group_dim;
                    let idx = src_row - h * group_dim;
                    if idx < head_dim {
                        h * head_dim + idx
                    } else {
                        heads * head_dim + h * head_dim + (idx - head_dim)
                    }
                } else {
                    src_row
                };
                for g in 0..(k / 16) {
                    let sc = decode_e4m3(w_scales[src_row * (k / 16) + g]) * weight_scale_2;
                    for j in 0..16 {
                        let byte = w_packed[src_row * (k / 2) + g * 8 + (j / 2)];
                        let nib = if (j & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                        w_ref_bf16[dst_row * k + g * 16 + j] =
                            half::bf16::from_f32(decode_e2m1(nib) * sc).to_bits();
                    }
                }
            }

            let d_act = gpu.alloc(act_bf16.len() * 2).expect("alloc act");
            let d_w_packed = gpu.alloc(w_packed.len()).expect("alloc w_packed");
            let d_w_scales = gpu.alloc(w_scales.len()).expect("alloc w_scales");
            kept_weights.borrow_mut().push(d_w_packed);
            kept_weights.borrow_mut().push(d_w_scales);
            let d_w_ref = gpu.alloc(w_ref_bf16.len() * 2).expect("alloc w_ref");
            let out_elems = m * ldc;
            let d_out_nvfp4 = gpu.alloc(out_elems * 2).expect("alloc out_nvfp4");
            let d_out_ref = gpu.alloc(out_elems * 2).expect("alloc out_ref");

            let act_bytes: Vec<u8> = act_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w_ref_bytes: Vec<u8> = w_ref_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.copy_h2d(&act_bytes, d_act).expect("h2d act");
            gpu.copy_h2d(&w_packed, d_w_packed).expect("h2d w_packed");
            gpu.copy_h2d(&w_scales, d_w_scales).expect("h2d w_scales");
            gpu.copy_h2d(&w_ref_bytes, d_w_ref).expect("h2d w_ref");

            // Fill strided padding columns with sentinel to verify ldc > n is untouched.
            let sentinel_bits = half::bf16::from_f32(3.5).to_bits();
            let sentinel_buf: Vec<u8> = (0..out_elems)
                .flat_map(|_| sentinel_bits.to_le_bytes())
                .collect();
            gpu.copy_h2d(&sentinel_buf, d_out_nvfp4)
                .expect("h2d sentinel");

            let qw = QuantizedWeight {
                weight: d_w_packed,
                weight_scale: d_w_scales,
                weight_scale_2,
                input_scale: DevicePtr::NULL,
            };

            // Run native zero-sync cuBLASLt NVFP4 path.
            let ran = run_bf16_gemm_unchecked(
                &gpu,
                d_act,
                None,
                &qw,
                d_out_nvfp4,
                m,
                n,
                k,
                ldc,
                qg,
                false,
                stream,
            )
            .expect("nvfp4 gemm");
            assert!(ran, "case `{label}` failed to dispatch");

            // Run BF16 cuBLASLt reference on the exact dequantized weight.
            cublaslt::bf16_gemm_act_weight_t_ldc(
                d_act.0,
                d_w_ref.0,
                d_out_ref.0,
                m as u32,
                n as u32,
                k as u32,
                ldc as u32,
                1.0,
                stream,
            )
            .expect("bf16 ref gemm");
            gpu.synchronize(stream).expect("sync");

            let mut got_bytes = vec![0u8; out_elems * 2];
            let mut ref_bytes = vec![0u8; out_elems * 2];
            gpu.copy_d2h(d_out_nvfp4, &mut got_bytes).expect("d2h got");
            gpu.copy_d2h(d_out_ref, &mut ref_bytes).expect("d2h ref");

            let mut dot = 0.0f64;
            let mut norm_g = 0.0f64;
            let mut norm_r = 0.0f64;
            let mut sq_err = 0.0f64;
            for row in 0..m {
                for col in 0..ldc {
                    let idx = row * ldc + col;
                    let g_bits = u16::from_le_bytes([got_bytes[idx * 2], got_bytes[idx * 2 + 1]]);
                    if col >= n {
                        assert_eq!(
                            g_bits, sentinel_bits,
                            "case `{label}` clobbered ldc padding at ({row}, {col})"
                        );
                        continue;
                    }
                    let r_bits = u16::from_le_bytes([ref_bytes[idx * 2], ref_bytes[idx * 2 + 1]]);
                    let g = f64::from(half::bf16::from_bits(g_bits).to_f32());
                    let r = f64::from(half::bf16::from_bits(r_bits).to_f32());
                    assert!(g.is_finite(), "non-finite NVFP4 output at ({row}, {col})");
                    dot += g * r;
                    norm_g += g * g;
                    norm_r += r * r;
                    let d = g - r;
                    sq_err += d * d;
                }
            }
            let cosine = dot / (norm_g.sqrt() * norm_r.sqrt());
            let rel_rmse = sq_err.sqrt() / norm_r.sqrt();
            println!(
                "NVFP4_FAST_PROJ [{label}] {m}x{n}x{k} ldc={ldc} amp={act_amp}: cosine={cosine:.6} rel_rmse={rel_rmse:.6}"
            );
            assert!(
                cosine > 0.995,
                "case `{label}` cosine {cosine:.6} <= 0.995 (rel_rmse={rel_rmse:.6})"
            );
            assert!(
                rel_rmse < 0.10,
                "case `{label}` rel_rmse {rel_rmse:.6} >= 0.10 (cosine={cosine:.6})"
            );

            // Also verify back-to-back ZERO-SYNC 100x scale jump on the SAME cached weight
            // (no `gpu.synchronize` between call 1 and call 2) to prove zero stale `d_alpha`.
            if label == "verify_m128_ssm_out" {
                let act100_bytes: Vec<u8> = act_f32
                    .iter()
                    .flat_map(|&v| half::bf16::from_f32(v * 100.0).to_bits().to_le_bytes())
                    .collect();
                let d_act100 = gpu.alloc(act100_bytes.len()).expect("alloc act100");
                let d_out1 = gpu.alloc(out_elems * 2).expect("alloc out1");
                let d_out2 = gpu.alloc(out_elems * 2).expect("alloc out2");
                let d_ref2 = gpu.alloc(out_elems * 2).expect("alloc ref2");
                gpu.copy_h2d(&act100_bytes, d_act100).expect("h2d act100");

                // Queue 1x followed IMMEDIATELY by 100x on the same stream (zero host sync).
                assert!(
                    run_bf16_gemm_unchecked(
                        &gpu, d_act, None, &qw, d_out1, m, n, k, ldc, qg, true, stream
                    )
                    .expect("async call1")
                );
                assert!(
                    run_bf16_gemm_unchecked(
                        &gpu, d_act100, None, &qw, d_out2, m, n, k, ldc, qg, true, stream
                    )
                    .expect("async call2")
                );
                cublaslt::bf16_gemm_act_weight_t_ldc(
                    d_act100.0, d_w_ref.0, d_ref2.0, m as u32, n as u32, k as u32, ldc as u32, 1.0,
                    stream,
                )
                .expect("bf16 ref2");
                gpu.synchronize(stream).expect("sync back_to_back");

                let mut out2_bytes = vec![0u8; out_elems * 2];
                let mut ref2_bytes = vec![0u8; out_elems * 2];
                gpu.copy_d2h(d_out2, &mut out2_bytes).expect("d2h out2");
                gpu.copy_d2h(d_ref2, &mut ref2_bytes).expect("d2h ref2");
                let (mut s_dot, mut s_ng, mut s_nr, mut s_sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for idx in 0..(m * n) {
                    let g = f64::from(
                        half::bf16::from_bits(u16::from_le_bytes([
                            out2_bytes[idx * 2],
                            out2_bytes[idx * 2 + 1],
                        ]))
                        .to_f32(),
                    );
                    let r = f64::from(
                        half::bf16::from_bits(u16::from_le_bytes([
                            ref2_bytes[idx * 2],
                            ref2_bytes[idx * 2 + 1],
                        ]))
                        .to_f32(),
                    );
                    s_dot += g * r;
                    s_ng += g * g;
                    s_nr += r * r;
                    let d = g - r;
                    s_sq += d * d;
                }
                let s_cos = s_dot / (s_ng.sqrt() * s_nr.sqrt());
                let s_rmse = s_sq.sqrt() / s_nr.sqrt();
                println!(
                    "NVFP4_FAST_PROJ [back_to_back_zero_sync_1x_to_100x] {m}x{n}x{k}: cosine={s_cos:.6} rel_rmse={s_rmse:.6}"
                );
                assert!(
                    s_cos > 0.995 && s_rmse < 0.10,
                    "back-to-back zero-sync 100x jump failed: cosine={s_cos:.6} rel_rmse={s_rmse:.6}"
                );
                gpu.free(d_act100).expect("free act100");
                gpu.free(d_out1).expect("free out1");
                gpu.free(d_out2).expect("free out2");
                gpu.free(d_ref2).expect("free ref2");
            }

            // Also verify E4M3 -> NVFP4 requant path on the same shape (zero amax pass).
            if qg.is_none() && m <= 256 {
                let amax = act_f32
                    .iter()
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()))
                    .max(1e-30);
                let a_scale_val = amax / 448.0;
                let inv = 448.0 / amax;
                let mut a8_host = vec![0u8; m * k];
                for (i, &v) in act_f32.iter().enumerate() {
                    // Nearest finite E4M3 encoding via bf16-precision scaled magnitude.
                    let scaled = (v * inv).clamp(-448.0, 448.0);
                    let sign = if scaled < 0.0 { 0x80u8 } else { 0u8 };
                    let av = scaled.abs();
                    let bits = av.to_bits();
                    let exp = ((bits >> 23) & 0xff) as i32 - 127;
                    let man = bits & 0x7f_ffff;
                    let mag_byte = if av == 0.0 || exp < -9 {
                        0u8
                    } else if exp < -6 {
                        ((av * 512.0).round() as u8).min(7)
                    } else {
                        let mut e = exp + 7;
                        let mut m3 = ((man + (1 << 19)) >> 20) as i32;
                        if m3 > 7 {
                            m3 = 0;
                            e += 1;
                        }
                        if e > 15 || (e == 15 && m3 > 6) {
                            (15u8 << 3) | 6
                        } else {
                            ((e as u8) << 3) | (m3 as u8)
                        }
                    };
                    a8_host[i] = sign | mag_byte;
                }
                let d_a8 = gpu.alloc(a8_host.len()).expect("alloc a8");
                let d_ascale = gpu.alloc(4).expect("alloc a_scale");
                let a8_dequant_bytes: Vec<u8> = a8_host
                    .iter()
                    .flat_map(|&b| {
                        half::bf16::from_f32(decode_e4m3(b) * a_scale_val)
                            .to_bits()
                            .to_le_bytes()
                    })
                    .collect();
                let d_a8_bf16 = gpu.alloc(a8_dequant_bytes.len()).expect("alloc a8_bf16");
                let d_e4m3_ref = gpu.alloc(out_elems * 2).expect("alloc e4m3_ref");
                gpu.copy_h2d(&a8_host, d_a8).expect("h2d a8");
                gpu.copy_h2d(&a_scale_val.to_le_bytes(), d_ascale)
                    .expect("h2d a_scale");
                gpu.copy_h2d(&a8_dequant_bytes, d_a8_bf16)
                    .expect("h2d a8_bf16");
                gpu.copy_h2d(&sentinel_buf, d_out_nvfp4)
                    .expect("reset sentinel");
                let ran_e4m3 = run_e4m3_gemm_unchecked(
                    &gpu,
                    d_a8,
                    d_ascale,
                    &qw,
                    d_out_nvfp4,
                    m,
                    n,
                    k,
                    ldc,
                    qg,
                    false,
                    stream,
                )
                .expect("nvfp4 e4m3 gemm");
                assert!(ran_e4m3, "e4m3 case `{label}` failed to dispatch");
                cublaslt::bf16_gemm_act_weight_t_ldc(
                    d_a8_bf16.0,
                    d_w_ref.0,
                    d_e4m3_ref.0,
                    m as u32,
                    n as u32,
                    k as u32,
                    ldc as u32,
                    1.0,
                    stream,
                )
                .expect("e4m3 dequant ref gemm");
                gpu.synchronize(stream).expect("sync e4m3");
                gpu.copy_d2h(d_out_nvfp4, &mut got_bytes)
                    .expect("d2h e4m3 got");
                let mut e4m3_ref_bytes = vec![0u8; out_elems * 2];
                gpu.copy_d2h(d_e4m3_ref, &mut e4m3_ref_bytes)
                    .expect("d2h e4m3 ref");
                let (mut e_dot, mut e_ng, mut e_nr, mut e_sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                let (mut b_dot, mut b_nr, mut b_sq) = (0.0f64, 0.0f64, 0.0f64);
                for row in 0..m {
                    for col in 0..n {
                        let idx = row * ldc + col;
                        let g = f64::from(
                            half::bf16::from_bits(u16::from_le_bytes([
                                got_bytes[idx * 2],
                                got_bytes[idx * 2 + 1],
                            ]))
                            .to_f32(),
                        );
                        let r_e4m3 = f64::from(
                            half::bf16::from_bits(u16::from_le_bytes([
                                e4m3_ref_bytes[idx * 2],
                                e4m3_ref_bytes[idx * 2 + 1],
                            ]))
                            .to_f32(),
                        );
                        let r_bf16 = f64::from(
                            half::bf16::from_bits(u16::from_le_bytes([
                                ref_bytes[idx * 2],
                                ref_bytes[idx * 2 + 1],
                            ]))
                            .to_f32(),
                        );
                        e_dot += g * r_e4m3;
                        e_ng += g * g;
                        e_nr += r_e4m3 * r_e4m3;
                        let d_e = g - r_e4m3;
                        e_sq += d_e * d_e;
                        b_dot += g * r_bf16;
                        b_nr += r_bf16 * r_bf16;
                        let d_b = g - r_bf16;
                        b_sq += d_b * d_b;
                    }
                }
                let cos_vs_e4m3 = e_dot / (e_ng.sqrt() * e_nr.sqrt());
                let rmse_vs_e4m3 = e_sq.sqrt() / e_nr.sqrt();
                let cos_vs_bf16 = b_dot / (e_ng.sqrt() * b_nr.sqrt());
                let rmse_vs_bf16 = b_sq.sqrt() / b_nr.sqrt();
                println!(
                    "NVFP4_FAST_PROJ_E4M3 [{label}] {m}x{n}x{k}: vs_e4m3=(cos={cos_vs_e4m3:.6}, rmse={rmse_vs_e4m3:.6}) vs_bf16=(cos={cos_vs_bf16:.6}, rmse={rmse_vs_bf16:.6})"
                );
                assert!(
                    cos_vs_e4m3 > 0.995 && rmse_vs_e4m3 < 0.10,
                    "e4m3 case `{label}` vs E4M3 ref failed: cos={cos_vs_e4m3:.6} rmse={rmse_vs_e4m3:.6}"
                );
                assert!(
                    cos_vs_bf16 > 0.994 && rmse_vs_bf16 < 0.11,
                    "e4m3 case `{label}` vs BF16 ref failed: cos={cos_vs_bf16:.6} rmse={rmse_vs_bf16:.6}"
                );
                gpu.free(d_a8).expect("free a8");
                gpu.free(d_ascale).expect("free a_scale");
                gpu.free(d_a8_bf16).expect("free a8_bf16");
                gpu.free(d_e4m3_ref).expect("free e4m3_ref");
            }

            gpu.free(d_act).expect("free act");
            gpu.free(d_w_ref).expect("free w_ref");
            gpu.free(d_out_nvfp4).expect("free out_nvfp4");
            gpu.free(d_out_ref).expect("free out_ref");
        };

        // Cover Flash-Next shapes across verify (M=128, 160, 256) and prefill (M=2048),
        // including strided gated-Q permutation and 100x zero-sync back-to-back scale jump.
        run_bf16_shape(
            "verify_m128_ssm_out",
            128,
            2_560,
            6_144,
            2_560,
            None,
            1.0,
            0.25,
        );
        run_bf16_shape(
            "verify_m160_qkvz",
            160,
            16_384,
            2_560,
            16_384,
            None,
            2.0,
            0.125,
        );
        run_bf16_shape(
            "verify_m256_ssm_out",
            256,
            2_560,
            6_144,
            2_560,
            None,
            0.5,
            0.5,
        );
        run_bf16_shape(
            "verify_m256_attn_q_strided_qg",
            256,
            12_288,
            2_560,
            13_312,
            Some((24, 256)),
            1.5,
            0.375,
        );
        run_bf16_shape(
            "verify_m128_kv_strided",
            128,
            512,
            2_560,
            13_312,
            None,
            1.0,
            0.25,
        );
        run_bf16_shape(
            "prefill_m2048_ssm_out",
            2_048,
            2_560,
            6_144,
            2_560,
            None,
            1.0,
            0.25,
        );
        run_bf16_shape(
            "prefill_m2048_attn_q_qg",
            2_048,
            12_288,
            2_560,
            13_312,
            Some((24, 256)),
            1.0,
            0.25,
        );
        run_bf16_shape(
            "prefill_m2048_qkvz",
            2_048,
            16_384,
            2_560,
            16_384,
            None,
            1.0,
            0.125,
        );
        run_bf16_shape(
            "prefill_m2048_kv",
            2_048,
            512,
            2_560,
            13_312,
            None,
            1.0,
            0.25,
        );

        // Verify shared-activation [Q, K, V] single-quant path (`qwen4_nvfp4_compute_alphas4`)
        // writing packed `[Q_all(6144) | G_all(6144) | K(512) | V(512)]` at ldc=13312.
        {
            let (m, k, ldc) = (256usize, 2_560usize, 13_312usize);
            let mut state = 0x1234_5678_9abc_def0u64;
            let mut next_u32 = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 32) as u32
            };
            let act_bytes: Vec<u8> = (0..(m * k))
                .flat_map(|_| {
                    let u0 = ((next_u32() >> 8) as f32) * (1.0 / 16_777_216.0) - 0.5;
                    let u1 = ((next_u32() >> 8) as f32) * (1.0 / 16_777_216.0) - 0.5;
                    half::bf16::from_f32((u0 + u1) * 1.25)
                        .to_bits()
                        .to_le_bytes()
                })
                .collect();
            let d_act = gpu.alloc(act_bytes.len()).expect("alloc shared act");
            gpu.copy_h2d(&act_bytes, d_act).expect("h2d shared act");

            let specs: [(&str, usize, usize, Option<(usize, usize)>, f32); 3] = [
                ("q", 12_288, 0, Some((24, 256)), 0.125),
                ("k", 512, 12_288, None, 0.25),
                ("v", 512, 12_800, None, 0.5),
            ];
            let mut qws = Vec::new();
            let mut refs = Vec::new();
            for &(_, n, _, qg, ws2) in &specs {
                let mut wp = vec![0u8; n * (k / 2)];
                let mut ws = vec![0u8; n * (k / 16)];
                for b in &mut wp {
                    *b = (((next_u32() & 0x0f) << 4) | (next_u32() & 0x0f)) as u8;
                }
                for (i, s) in ws.iter_mut().enumerate() {
                    *s = W_SCALES[((next_u32() as usize) ^ i) % W_SCALES.len()];
                }
                let mut w_ref = vec![0u16; n * k];
                for src_row in 0..n {
                    let dst_row = if let Some((heads, head_dim)) = qg {
                        let group_dim = 2 * head_dim;
                        let h = src_row / group_dim;
                        let idx = src_row - h * group_dim;
                        if idx < head_dim {
                            h * head_dim + idx
                        } else {
                            heads * head_dim + h * head_dim + (idx - head_dim)
                        }
                    } else {
                        src_row
                    };
                    for g in 0..(k / 16) {
                        let sc = decode_e4m3(ws[src_row * (k / 16) + g]) * ws2;
                        for j in 0..16 {
                            let byte = wp[src_row * (k / 2) + g * 8 + (j / 2)];
                            let nib = if (j & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                            w_ref[dst_row * k + g * 16 + j] =
                                half::bf16::from_f32(decode_e2m1(nib) * sc).to_bits();
                        }
                    }
                }
                let d_wp = gpu.alloc(wp.len()).expect("alloc shared wp");
                let d_ws = gpu.alloc(ws.len()).expect("alloc shared ws");
                kept_weights.borrow_mut().push(d_wp);
                kept_weights.borrow_mut().push(d_ws);
                let d_wr = gpu.alloc(w_ref.len() * 2).expect("alloc shared wr");
                gpu.copy_h2d(&wp, d_wp).expect("h2d shared wp");
                gpu.copy_h2d(&ws, d_ws).expect("h2d shared ws");
                let wr_bytes: Vec<u8> = w_ref.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.copy_h2d(&wr_bytes, d_wr).expect("h2d shared wr");
                qws.push(QuantizedWeight {
                    weight: d_wp,
                    weight_scale: d_ws,
                    weight_scale_2: ws2,
                    input_scale: DevicePtr::NULL,
                });
                refs.push(d_wr);
            }

            let d_out = gpu.alloc(m * ldc * 2).expect("alloc shared out");
            let d_ref = gpu.alloc(m * ldc * 2).expect("alloc shared ref");
            let outs = [
                super::super::SharedActOut {
                    weight: &qws[0],
                    out: d_out,
                    n: 12_288,
                    qg: Some((24, 256)),
                },
                super::super::SharedActOut {
                    weight: &qws[1],
                    out: d_out.offset(12_288 * 2),
                    n: 512,
                    qg: None,
                },
                super::super::SharedActOut {
                    weight: &qws[2],
                    out: d_out.offset(12_800 * 2),
                    n: 512,
                    qg: None,
                },
            ];
            let outcome =
                run_shared_act_all_unchecked(&gpu, d_act, &outs, m, k, ldc, false, stream)
                    .expect("shared_act nvfp4");
            assert_eq!(outcome, SharedActNvfp4Outcome::HandledAll);

            for (i, &(_, n, col_off, _, _)) in specs.iter().enumerate() {
                cublaslt::bf16_gemm_act_weight_t_ldc(
                    d_act.0,
                    refs[i].0,
                    d_ref.offset(col_off * 2).0,
                    m as u32,
                    n as u32,
                    k as u32,
                    ldc as u32,
                    1.0,
                    stream,
                )
                .expect("shared ref gemm");
            }
            gpu.synchronize(stream).expect("sync shared");

            let mut got_bytes = vec![0u8; m * ldc * 2];
            let mut ref_bytes = vec![0u8; m * ldc * 2];
            gpu.copy_d2h(d_out, &mut got_bytes).expect("d2h shared got");
            gpu.copy_d2h(d_ref, &mut ref_bytes).expect("d2h shared ref");
            for &(name, n, col_off, _, _) in &specs {
                let (mut dot, mut ng, mut nr, mut sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for row in 0..m {
                    for col in col_off..(col_off + n) {
                        let idx = row * ldc + col;
                        let g = f64::from(
                            half::bf16::from_bits(u16::from_le_bytes([
                                got_bytes[idx * 2],
                                got_bytes[idx * 2 + 1],
                            ]))
                            .to_f32(),
                        );
                        let r = f64::from(
                            half::bf16::from_bits(u16::from_le_bytes([
                                ref_bytes[idx * 2],
                                ref_bytes[idx * 2 + 1],
                            ]))
                            .to_f32(),
                        );
                        dot += g * r;
                        ng += g * g;
                        nr += r * r;
                        let d = g - r;
                        sq += d * d;
                    }
                }
                let cos = dot / (ng.sqrt() * nr.sqrt());
                let rmse = sq.sqrt() / nr.sqrt();
                println!(
                    "NVFP4_FAST_PROJ_SHARED_ACT [{name}] {m}x{n}x{k} ldc={ldc}: cosine={cos:.6} rel_rmse={rmse:.6}"
                );
                assert!(
                    cos > 0.995 && rmse < 0.10,
                    "shared_act `{name}` parity failed: cosine={cos:.6} rel_rmse={rmse:.6}"
                );
            }
            gpu.free(d_act).expect("free shared act");
            gpu.free(d_out).expect("free shared out");
            gpu.free(d_ref).expect("free shared ref");
            for ptr in refs {
                gpu.free(ptr).expect("free shared ref weight");
            }
        }

        for ptr in kept_weights.into_inner() {
            let _ = gpu.free(ptr);
        }
    }

    #[test]
    fn nvfp4_strip_slice_ptrs_aligns_128x4_swizzle_and_packed_extents() {
        let base_act = 0x1000_0000u64;
        let base_scale = 0x2000_0000u64;
        let base_out = 0x3000_0000u64;
        for (k, ldc) in [(2048usize, 12_288usize), (2560, 16_384)] {
            let (a0, s0, o0) =
                super::nvfp4_strip_slice_ptrs(base_act, base_scale, base_out, 0, k, ldc);
            assert_eq!((a0, s0, o0), (base_act, base_scale, base_out));
            let (a1, s1, o1) =
                super::nvfp4_strip_slice_ptrs(base_act, base_scale, base_out, 8_192, k, ldc);
            assert_eq!(a1 - base_act, (8_192 * (k / 2)) as u64);
            assert_eq!(s1 - base_scale, (8_192 * (k / 16)) as u64);
            assert_eq!(o1 - base_out, (8_192 * ldc * 2) as u64);
            assert_eq!(a1 % 16, 0);
            assert_eq!(s1 % 16, 0);
            assert_eq!(o1 % 16, 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn interior_qkvz_policy_os_fails_closed_on_non_utf8() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let bad = OsStr::from_bytes(&[0xFF, 0xFE]);
        let err = super::parse_interior_qkvz_policy_os(Some(bad))
            .expect_err("non-UTF-8 ATLAS_QWEN4_PREFILL_INTERIOR_QKVZ_NVFP4 must fail closed");
        let msg = err.to_string();
        assert!(
            msg.contains("valid UTF-8"),
            "unexpected error message: {msg}"
        );
        assert_eq!(
            super::parse_interior_qkvz_policy_os(None).unwrap(),
            super::InteriorQkvzNvfp4Policy::Disabled
        );
        assert_eq!(
            super::parse_interior_qkvz_policy_os(Some(OsStr::new("1"))).unwrap(),
            super::InteriorQkvzNvfp4Policy::Interior {
                first_keep_fp8: super::DEFAULT_INTERIOR_QKVZ_EDGE_LAYERS,
                last_keep_fp8: super::DEFAULT_INTERIOR_QKVZ_EDGE_LAYERS,
                min_rows: super::DEFAULT_INTERIOR_QKVZ_MIN_ROWS,
            }
        );
    }
}
