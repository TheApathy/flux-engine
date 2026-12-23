// SPDX-License-Identifier: AGPL-3.0-only

//! Runtime Eckart–Young–Mirsky (EYM) low-rank spike sidecar (`y = Q_nvfp4(x) + U (V^T x)`).
//!
//! Opt-in via `ATLAS_EYM_SPIKE_SIDECAR=<path.safetensors>` (default OFF: zero
//! allocations, zero extra kernel launches, zero runtime overhead). When enabled,
//! parses and validates paired `<prefix>.eym_u` (`[N, R]` BF16) and
//! `<prefix>.eym_vt` (`[R, K]` BF16) tensors from a `.safetensors` file, uploads
//! them once to GPU memory, and executes Flux's compiled `sm_121a` kernels
//! (`eym_spike_gemm::eym_spike_vt_proj_bf16` and
//! `eym_spike_gemm::eym_spike_u_add_bf16`) using a single shared CUDA-graph-safe
//! FP32 scratch slab across layers.

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use serde::Deserialize;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

/// Environment variable pointing to an optional `.safetensors` EYM spike sidecar.
pub const EYM_SPIKE_SIDECAR_ENV: &str = "ATLAS_EYM_SPIKE_SIDECAR";

/// Maximum supported low-rank spike dimension `R`.
///
/// Matches the 64-float shared-memory chunk in `eym_spike_u_add_bf16` so every
/// admitted rank executes in a single shared-memory iteration while bounding
/// scratch memory cleanly.
pub const EYM_SPIKE_MAX_RANK: usize = 64;

/// Default token strip capacity for the model-wide shared [`EymSpikeScratch`] slab.
///
/// At `max_m = 4096, max_r = 16`, the whole-model scratch footprint is `256 KiB`.
pub const EYM_SPIKE_DEFAULT_MAX_M: usize = 4096;

/// Compiled CUDA module hosting the BF16 EYM spike kernels (`kernels/gb10/common/eym_spike_gemm.cu`).
pub const EYM_SPIKE_KERNEL_MODULE: &str = "eym_spike_gemm";
/// Stage-1 kernel: `tmp_r[M, R] = X[M, K] @ V_t^T[K, R]` (FP32).
pub const EYM_SPIKE_VT_PROJ_KERNEL: &str = "eym_spike_vt_proj_bf16";
/// Stage-2 kernel: `Y[M, N] = beta * Y[M, N] + tmp_r[M, R] @ U^T[R, N]` (BF16).
pub const EYM_SPIKE_U_ADD_KERNEL: &str = "eym_spike_u_add_bf16";

const EYM_SPIKE_BLOCK_THREADS: u32 = 256;
const CUDA_MAX_GRID_Y: usize = 65_535;
const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;
const BF16_BYTES: usize = 2;
const F32_BYTES: usize = 4;

/// Uploaded GPU device pointers and validated dimensions for one projection's
/// EYM low-rank spike factors (`U: [N, R]`, `V^T: [R, K]`, both BF16 row-major).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EymSpikeWeights {
    /// Device pointer to `U` (`[n, rank]` BF16 row-major).
    pub u: DevicePtr,
    /// Device pointer to `V^T` (`[rank, k]` BF16 row-major).
    pub vt: DevicePtr,
    /// Output feature dimension `N`.
    pub n: usize,
    /// Input feature dimension `K`.
    pub k: usize,
    /// Spike rank `R` (`1..=EYM_SPIKE_MAX_RANK`).
    pub rank: usize,
}

/// Model-wide shared FP32 scratch slab (`[max_m, max_r]`) and pre-resolved
/// kernel handles for CUDA-graph-safe EYM spike evaluation across layers.
#[derive(Debug)]
pub struct EymSpikeScratch {
    /// Device pointer to `[max_m, max_r]` FP32 intermediate buffer (`tmp_r`).
    pub tmp_r: DevicePtr,
    /// Maximum rows evaluated per strip before chunking.
    pub max_m: usize,
    /// Maximum spike rank supported by `tmp_r`.
    pub max_r: usize,
    vt_proj_k: KernelHandle,
    u_add_k: KernelHandle,
}

impl EymSpikeScratch {
    /// Resolve the EYM spike kernels and allocate one shared `[max_m, max_r]` FP32 scratch slab.
    ///
    /// # Errors
    /// Fails closed if `max_m == 0`, `max_r` is outside `1..=EYM_SPIKE_MAX_RANK`,
    /// the byte size overflows, either `eym_spike_gemm` kernel symbol is missing,
    /// or GPU allocation fails.
    pub fn new(gpu: &dyn GpuBackend, max_m: usize, max_r: usize) -> Result<Self> {
        ensure!(max_m > 0, "EYM spike scratch max_m must be > 0");
        ensure!(
            (1..=EYM_SPIKE_MAX_RANK).contains(&max_r),
            "EYM spike scratch max_r={max_r} out of range 1..={EYM_SPIKE_MAX_RANK}"
        );
        let bytes = max_m
            .checked_mul(max_r)
            .and_then(|elems| elems.checked_mul(F32_BYTES))
            .context("EYM spike scratch byte count overflow")?;

        // Resolve kernels before allocating so missing PTX never leaks VRAM.
        let vt_proj_k = gpu.kernel(EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_VT_PROJ_KERNEL)?;
        let u_add_k = gpu.kernel(EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_U_ADD_KERNEL)?;
        ensure!(
            vt_proj_k.0 != 0 && u_add_k.0 != 0,
            "EYM spike kernels resolved to null KernelHandle(0)"
        );
        let tmp_r = gpu.alloc(bytes)?;
        ensure!(
            !tmp_r.is_null(),
            "EYM spike scratch allocation returned NULL"
        );
        ensure!(
            tmp_r.0.is_multiple_of(F32_BYTES as u64),
            "EYM spike scratch tmp_r ({:#x}) is not 4-byte aligned",
            tmp_r.0
        );

        Ok(Self {
            tmp_r,
            max_m,
            max_r,
            vt_proj_k,
            u_add_k,
        })
    }

    /// Accumulate `y_bf16 += U (V^T x_bf16)` for `m` rows, strip-chunking by
    /// `min(self.max_m, 65_535)` so huge prefills never overflow `tmp_r` and
    /// decode (`m <= max_m`) executes in a single CUDA-graph-safe strip.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, any pointer is NULL, `spike.rank` exceeds
    /// `self.max_r`, dimensions are invalid, or kernel launch fails.
    pub fn apply_bf16(
        &self,
        gpu: &dyn GpuBackend,
        x_bf16: DevicePtr,
        y_bf16: DevicePtr,
        spike: &EymSpikeWeights,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        validate_spike_call(x_bf16, y_bf16, spike, self.tmp_r, m)?;
        ensure!(self.max_m > 0, "EYM spike scratch max_m must be > 0");
        ensure!(
            spike.rank <= self.max_r,
            "EYM spike rank {} exceeds scratch max_r {}",
            spike.rank,
            self.max_r
        );
        let strip_cap = self.max_m.min(CUDA_MAX_GRID_Y);
        launch_eym_spike_chunked(
            gpu,
            self.vt_proj_k,
            self.u_add_k,
            x_bf16,
            y_bf16,
            spike,
            self.tmp_r,
            m,
            strip_cap,
            stream,
        )
    }
}

/// Loaded `.safetensors` EYM spike sidecar owning validated GPU projections.
#[derive(Debug)]
pub struct EymSpikeSidecar {
    entries: HashMap<String, EymSpikeWeights>,
    max_rank: usize,
    source_path: PathBuf,
}

#[derive(Debug, Deserialize)]
struct SafetensorHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug)]
struct ValidatedSpikePair {
    prefix: String,
    n: usize,
    k: usize,
    rank: usize,
    u_offset: u64,
    u_bytes: usize,
    vt_offset: u64,
    vt_bytes: usize,
}

impl EymSpikeSidecar {
    /// Load an EYM spike sidecar from [`EYM_SPIKE_SIDECAR_ENV`] when set and non-empty.
    ///
    /// Returns `Ok(None)` immediately (zero allocations, zero kernel launches) when
    /// the environment variable is unset or empty/whitespace-only.
    ///
    /// # Errors
    /// Fails closed if the variable contains invalid UTF-8 or the referenced
    /// `.safetensors` file fails parsing, validation, finiteness checks, or GPU upload.
    pub fn load_from_env(gpu: &dyn GpuBackend) -> Result<Option<Self>> {
        Self::load_from_env_value(std::env::var_os(EYM_SPIKE_SIDECAR_ENV), gpu)
    }

    fn load_from_env_value(raw: Option<OsString>, gpu: &dyn GpuBackend) -> Result<Option<Self>> {
        let Some(raw) = raw else {
            return Ok(None);
        };
        let path_str = raw
            .into_string()
            .map_err(|_| anyhow::anyhow!("{EYM_SPIKE_SIDECAR_ENV} contains invalid UTF-8"))?;
        let trimmed = path_str.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        Self::load_from_path(Path::new(trimmed), gpu).map(Some)
    }

    /// Parse, validate (fail-closed), and upload an EYM spike `.safetensors` file.
    ///
    /// Every `<prefix>.eym_u` (`BF16`, `[N, R]`) must pair with `<prefix>.eym_vt`
    /// (`BF16`, `[R, K]`), with `N > 0`, `K > 0`, `1 <= R <= EYM_SPIKE_MAX_RANK`,
    /// exact byte lengths, and zero NaN/Inf BF16 elements.
    ///
    /// # Errors
    /// Returns an error and rolls back any already-allocated GPU buffers if any
    /// header, tensor, finiteness, or upload check fails.
    pub fn load_from_path(path: &Path, gpu: &dyn GpuBackend) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("opening EYM spike sidecar {}", path.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("reading metadata for EYM spike sidecar {}", path.display()))?
            .len();
        ensure!(
            file_len >= 8,
            "EYM spike sidecar {} is too short ({file_len} bytes)",
            path.display()
        );

        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .with_context(|| format!("reading safetensors header length in {}", path.display()))?;
        let header_len_u64 = u64::from_le_bytes(len_buf);
        let header_len = usize::try_from(header_len_u64)
            .context("EYM spike sidecar header length overflows usize")?;
        ensure!(
            header_len > 0 && header_len <= MAX_SAFETENSORS_HEADER_BYTES,
            "invalid EYM spike sidecar header length {header_len} in {}",
            path.display()
        );
        let data_start = 8u64
            .checked_add(header_len_u64)
            .filter(|&end| end <= file_len)
            .with_context(|| {
                format!(
                    "EYM spike sidecar header bounds exceed file length ({file_len}) in {}",
                    path.display()
                )
            })?;

        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)
            .with_context(|| format!("reading safetensors header in {}", path.display()))?;
        let raw_map: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&header_bytes).with_context(|| {
                format!("parsing safetensors JSON header in {}", path.display())
            })?;

        let mut grouped: BTreeMap<
            String,
            (Option<SafetensorHeaderEntry>, Option<SafetensorHeaderEntry>),
        > = BTreeMap::new();
        for (name, value) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let entry: SafetensorHeaderEntry =
                serde_json::from_value(value).with_context(|| {
                    format!("invalid safetensors entry {name:?} in {}", path.display())
                })?;
            if let Some(prefix) = name.strip_suffix(".eym_u") {
                ensure!(
                    !prefix.is_empty(),
                    "empty prefix for tensor {name:?} in {}",
                    path.display()
                );
                let slot = grouped.entry(prefix.to_owned()).or_insert((None, None));
                ensure!(
                    slot.0.is_none(),
                    "duplicate EYM tensor {name:?} in {}",
                    path.display()
                );
                slot.0 = Some(entry);
            } else if let Some(prefix) = name.strip_suffix(".eym_vt") {
                ensure!(
                    !prefix.is_empty(),
                    "empty prefix for tensor {name:?} in {}",
                    path.display()
                );
                let slot = grouped.entry(prefix.to_owned()).or_insert((None, None));
                ensure!(
                    slot.1.is_none(),
                    "duplicate EYM tensor {name:?} in {}",
                    path.display()
                );
                slot.1 = Some(entry);
            } else {
                bail!(
                    "unexpected non-EYM tensor {name:?} in {} (expected `<prefix>.eym_u` or `<prefix>.eym_vt`)",
                    path.display()
                );
            }
        }

        ensure!(
            !grouped.is_empty(),
            "EYM spike sidecar {} contains no EYM tensor pairs",
            path.display()
        );

        // Validate every pair completely before issuing any GPU allocations.
        let mut plan = Vec::with_capacity(grouped.len());
        let mut max_rank = 0usize;
        let mut total_bytes = 0usize;

        for (prefix, (u_opt, vt_opt)) in grouped {
            let u_hdr = u_opt.with_context(|| {
                format!(
                    "EYM spike sidecar {} has `{prefix}.eym_vt` without matching `{prefix}.eym_u`",
                    path.display()
                )
            })?;
            let vt_hdr = vt_opt.with_context(|| {
                format!(
                    "EYM spike sidecar {} has `{prefix}.eym_u` without matching `{prefix}.eym_vt`",
                    path.display()
                )
            })?;

            ensure!(
                u_hdr.dtype == "BF16",
                "EYM tensor `{prefix}.eym_u` in {} has dtype {:?}, expected \"BF16\"",
                path.display(),
                u_hdr.dtype
            );
            ensure!(
                vt_hdr.dtype == "BF16",
                "EYM tensor `{prefix}.eym_vt` in {} has dtype {:?}, expected \"BF16\"",
                path.display(),
                vt_hdr.dtype
            );
            ensure!(
                u_hdr.shape.len() == 2 && vt_hdr.shape.len() == 2,
                "EYM tensors for `{prefix}` must be 2D, got U={:?} and VT={:?}",
                u_hdr.shape,
                vt_hdr.shape
            );

            let (n, rank_u) = (u_hdr.shape[0], u_hdr.shape[1]);
            let (rank_vt, k) = (vt_hdr.shape[0], vt_hdr.shape[1]);
            ensure!(
                n > 0 && k > 0,
                "EYM tensors for `{prefix}` must have positive N and K, got N={n}, K={k}"
            );
            ensure!(
                u32::try_from(n).is_ok() && u32::try_from(k).is_ok(),
                "EYM tensors for `{prefix}` dimensions exceed u32 (N={n}, K={k})"
            );
            ensure!(
                rank_u == rank_vt,
                "EYM rank mismatch for `{prefix}`: U has rank {rank_u}, VT has rank {rank_vt}"
            );
            ensure!(
                (1..=EYM_SPIKE_MAX_RANK).contains(&rank_u),
                "EYM rank {rank_u} for `{prefix}` out of range 1..={EYM_SPIKE_MAX_RANK}"
            );

            let (u_offset, u_bytes) = validate_tensor_span(
                &format!("{prefix}.eym_u"),
                &u_hdr,
                n,
                rank_u,
                data_start,
                file_len,
            )?;
            let (vt_offset, vt_bytes) = validate_tensor_span(
                &format!("{prefix}.eym_vt"),
                &vt_hdr,
                rank_u,
                k,
                data_start,
                file_len,
            )?;

            max_rank = max_rank.max(rank_u);
            total_bytes = total_bytes
                .checked_add(u_bytes)
                .and_then(|b| b.checked_add(vt_bytes))
                .context("EYM spike sidecar total byte count overflow")?;
            plan.push(ValidatedSpikePair {
                prefix,
                n,
                k,
                rank: rank_u,
                u_offset,
                u_bytes,
                vt_offset,
                vt_bytes,
            });
        }

        // Read, verify 0 NaN/Inf BF16 elements, and upload with rollback on any failure.
        let mut entries = HashMap::with_capacity(plan.len());
        let mut allocated: Vec<DevicePtr> = Vec::with_capacity(plan.len() * 2);
        let mut scratch_buf = Vec::new();

        let upload_res: Result<()> = (|| {
            for item in &plan {
                let u_name = format!("{}.eym_u", item.prefix);
                read_and_validate_bf16(
                    &mut file,
                    item.u_offset,
                    item.u_bytes,
                    &u_name,
                    &mut scratch_buf,
                )?;
                let u_ptr = gpu.alloc(item.u_bytes)?;
                ensure!(!u_ptr.is_null(), "GPU alloc returned NULL for {u_name}");
                allocated.push(u_ptr);
                gpu.copy_h2d(&scratch_buf, u_ptr)?;

                let vt_name = format!("{}.eym_vt", item.prefix);
                read_and_validate_bf16(
                    &mut file,
                    item.vt_offset,
                    item.vt_bytes,
                    &vt_name,
                    &mut scratch_buf,
                )?;
                let vt_ptr = gpu.alloc(item.vt_bytes)?;
                ensure!(!vt_ptr.is_null(), "GPU alloc returned NULL for {vt_name}");
                allocated.push(vt_ptr);
                gpu.copy_h2d(&scratch_buf, vt_ptr)?;

                entries.insert(
                    item.prefix.clone(),
                    EymSpikeWeights {
                        u: u_ptr,
                        vt: vt_ptr,
                        n: item.n,
                        k: item.k,
                        rank: item.rank,
                    },
                );
            }
            Ok(())
        })();

        if let Err(err) = upload_res {
            for ptr in allocated.into_iter().rev() {
                let _ = gpu.free(ptr);
            }
            return Err(err);
        }

        let total_mib = (total_bytes as f64) / (1024.0 * 1024.0);
        tracing::info!(
            "Loaded EYM spike sidecar {} ({} modules, max_rank={max_rank}, {total_mib:.2} MiB GPU)",
            path.display(),
            entries.len(),
        );

        Ok(Self {
            entries,
            max_rank,
            source_path: path.to_path_buf(),
        })
    }

    /// Maximum spike rank across all modules in this sidecar (`1..=EYM_SPIKE_MAX_RANK`).
    #[must_use]
    pub fn max_rank(&self) -> usize {
        self.max_rank
    }

    /// Number of loaded projection modules in this sidecar.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether this sidecar contains zero modules.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Source `.safetensors` path from which this sidecar was loaded.
    #[must_use]
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Look up a projection's EYM spike weights by `prefix` and fail closed on shape mismatch.
    ///
    /// Tries exact `prefix` first, then falls back across `model.language_model.`,
    /// `language_model.`, `model.`, and bare `layers...` forms so sidecars match
    /// regardless of wrapper prefix convention.
    ///
    /// # Errors
    /// Returns an error if a matching entry exists whose `(n, k)` disagrees with
    /// `(expected_n, expected_k)`.
    pub fn take_for_module(
        &self,
        prefix: &str,
        expected_n: usize,
        expected_k: usize,
    ) -> Result<Option<EymSpikeWeights>> {
        let Some((matched_key, entry)) = self.lookup_prefix(prefix) else {
            return Ok(None);
        };
        ensure!(
            entry.n == expected_n && entry.k == expected_k,
            "EYM spike shape mismatch for {prefix:?} (matched {matched_key:?} in {}): got [N={}, K={}, R={}], expected [N={expected_n}, K={expected_k}]",
            self.source_path.display(),
            entry.n,
            entry.k,
            entry.rank,
        );
        Ok(Some(*entry))
    }

    /// Take exclusive ownership of a projection's EYM spike weights by `prefix`, removing
    /// the entry from the sidecar so unclaimed entries can later be freed via
    /// [`Self::free_unclaimed`] without leaking UMA/VRAM or double-freeing claimed weights.
    ///
    /// # Errors
    /// Returns an error (leaving the entry untouched) if a matching entry exists whose
    /// `(n, k)` disagrees with `(expected_n, expected_k)`.
    pub fn claim_for_module(
        &mut self,
        prefix: &str,
        expected_n: usize,
        expected_k: usize,
    ) -> Result<Option<EymSpikeWeights>> {
        let Some(matched_key) = self.lookup_prefix(prefix).map(|(k, _)| k.to_owned()) else {
            return Ok(None);
        };
        let entry = self.entries[&matched_key];
        ensure!(
            entry.n == expected_n && entry.k == expected_k,
            "EYM spike shape mismatch for {prefix:?} (matched {matched_key:?} in {}): got [N={}, K={}, R={}], expected [N={expected_n}, K={expected_k}]",
            self.source_path.display(),
            entry.n,
            entry.k,
            entry.rank,
        );
        Ok(self.entries.remove(&matched_key))
    }

    /// Free GPU device buffers for every sidecar entry that was never claimed by a layer.
    ///
    /// Prevents multi-hundred-MiB UMA leaks when a sidecar contains entries for projections
    /// not wired into the active model (e.g. `q/k/v/gate/up` entries when only `o_proj`/`down_proj`
    /// consume spikes).
    pub fn free_unclaimed(mut self, gpu: &dyn GpuBackend) -> usize {
        let mut freed_modules = 0usize;
        for (_, weights) in self.entries.drain() {
            let _ = gpu.free(weights.u);
            let _ = gpu.free(weights.vt);
            freed_modules += 1;
        }
        freed_modules
    }

    fn lookup_prefix(&self, prefix: &str) -> Option<(&str, &EymSpikeWeights)> {
        if let Some((k, v)) = self.entries.get_key_value(prefix) {
            return Some((k.as_str(), v));
        }
        let bare = prefix
            .strip_prefix("model.language_model.")
            .or_else(|| prefix.strip_prefix("language_model."))
            .or_else(|| prefix.strip_prefix("model."))
            .unwrap_or(prefix);
        if bare != prefix
            && let Some((k, v)) = self.entries.get_key_value(bare)
        {
            return Some((k.as_str(), v));
        }
        for wrapper in ["model.", "language_model.", "model.language_model."] {
            let candidate = format!("{wrapper}{bare}");
            if candidate != prefix
                && let Some((k, v)) = self.entries.get_key_value(candidate.as_str())
            {
                return Some((k.as_str(), v));
            }
        }
        None
    }
}

/// Launch the two-stage BF16 EYM spike kernels (`y_bf16 += U (V^T x_bf16)`)
/// using caller-provided FP32 scratch `tmp_r_f32` (`>= min(m, 65_535) * spike.rank * 4` bytes).
///
/// For model forward passes, prefer [`EymSpikeScratch::apply_bf16`] which reuses
/// pre-resolved kernel handles and chunks by `scratch.max_m`.
///
/// # Errors
/// Fails closed if `m == 0`, any dimension is zero or overflows `u32`,
/// `spike.rank` exceeds [`EYM_SPIKE_MAX_RANK`], any device pointer is NULL,
/// either `eym_spike_gemm` kernel symbol is unavailable, or launch fails.
pub fn apply_eym_spike_bf16(
    gpu: &dyn GpuBackend,
    x_bf16: DevicePtr,
    y_bf16: DevicePtr,
    spike: &EymSpikeWeights,
    tmp_r_f32: DevicePtr,
    m: usize,
    stream: u64,
) -> Result<()> {
    validate_spike_call(x_bf16, y_bf16, spike, tmp_r_f32, m)?;
    let vt_proj_k = gpu.kernel(EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_VT_PROJ_KERNEL)?;
    let u_add_k = gpu.kernel(EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_U_ADD_KERNEL)?;
    launch_eym_spike_chunked(
        gpu,
        vt_proj_k,
        u_add_k,
        x_bf16,
        y_bf16,
        spike,
        tmp_r_f32,
        m,
        CUDA_MAX_GRID_Y,
        stream,
    )
}

/// Launch the two-stage BF16 EYM spike kernels chunked to fit `scratch.max_m`.
///
/// # Errors
/// See [`EymSpikeScratch::apply_bf16`].
pub fn apply_eym_spike_bf16_chunked(
    gpu: &dyn GpuBackend,
    x_bf16: DevicePtr,
    y_bf16: DevicePtr,
    spike: &EymSpikeWeights,
    scratch: &EymSpikeScratch,
    m: usize,
    stream: u64,
) -> Result<()> {
    scratch.apply_bf16(gpu, x_bf16, y_bf16, spike, m, stream)
}

fn validate_spike_call(
    x_bf16: DevicePtr,
    y_bf16: DevicePtr,
    spike: &EymSpikeWeights,
    tmp_r_f32: DevicePtr,
    m: usize,
) -> Result<()> {
    ensure!(m > 0, "EYM spike batch size M must be > 0");
    ensure!(
        spike.n > 0 && spike.k > 0,
        "EYM spike dimensions must be positive, got N={}, K={}",
        spike.n,
        spike.k
    );
    ensure!(
        (1..=EYM_SPIKE_MAX_RANK).contains(&spike.rank),
        "EYM spike rank {} out of range 1..={EYM_SPIKE_MAX_RANK}",
        spike.rank
    );
    ensure!(
        u32::try_from(spike.n).is_ok() && u32::try_from(spike.k).is_ok(),
        "EYM spike dimensions exceed u32: N={}, K={}",
        spike.n,
        spike.k
    );
    ensure!(!x_bf16.is_null(), "EYM spike input x_bf16 pointer is NULL");
    ensure!(!y_bf16.is_null(), "EYM spike output y_bf16 pointer is NULL");
    ensure!(!spike.u.is_null(), "EYM spike weight U pointer is NULL");
    ensure!(!spike.vt.is_null(), "EYM spike weight V^T pointer is NULL");
    ensure!(
        !tmp_r_f32.is_null(),
        "EYM spike scratch tmp_r_f32 pointer is NULL"
    );
    ensure!(
        x_bf16.0.is_multiple_of(BF16_BYTES as u64)
            && y_bf16.0.is_multiple_of(BF16_BYTES as u64)
            && spike.u.0.is_multiple_of(BF16_BYTES as u64)
            && spike.vt.0.is_multiple_of(BF16_BYTES as u64),
        "EYM spike BF16 pointers must be 2-byte aligned"
    );
    ensure!(
        tmp_r_f32.0.is_multiple_of(F32_BYTES as u64),
        "EYM spike scratch tmp_r_f32 pointer ({:#x}) must be 4-byte aligned",
        tmp_r_f32.0
    );
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "low-level CUDA strip launcher forwarding pre-resolved handles, pointers, and chunk bounds"
)]
fn launch_eym_spike_chunked(
    gpu: &dyn GpuBackend,
    vt_proj_k: KernelHandle,
    u_add_k: KernelHandle,
    x_bf16: DevicePtr,
    y_bf16: DevicePtr,
    spike: &EymSpikeWeights,
    tmp_r_f32: DevicePtr,
    m: usize,
    strip_cap: usize,
    stream: u64,
) -> Result<()> {
    let n_u32 = u32::try_from(spike.n).context("EYM spike N exceeds u32")?;
    let k_u32 = u32::try_from(spike.k).context("EYM spike K exceeds u32")?;
    let r_u32 = u32::try_from(spike.rank).context("EYM spike rank exceeds u32")?;
    let x_row_bytes = spike
        .k
        .checked_mul(BF16_BYTES)
        .context("EYM spike x row byte stride overflow")?;
    let y_row_bytes = spike
        .n
        .checked_mul(BF16_BYTES)
        .context("EYM spike y row byte stride overflow")?;

    let mut offset = 0usize;
    while offset < m {
        let chunk_m = (m - offset).min(strip_cap);
        let chunk_m_u32 = u32::try_from(chunk_m).context("EYM spike strip M exceeds u32")?;
        let x_off = offset
            .checked_mul(x_row_bytes)
            .context("EYM spike x strip byte offset overflow")?;
        let y_off = offset
            .checked_mul(y_row_bytes)
            .context("EYM spike y strip byte offset overflow")?;
        let x_row = x_bf16.offset(x_off);
        let y_row = y_bf16.offset(y_off);

        KernelLaunch::new(gpu, vt_proj_k)
            .grid([r_u32, chunk_m_u32, 1])
            .block([EYM_SPIKE_BLOCK_THREADS, 1, 1])
            .arg_ptr(x_row)
            .arg_ptr(spike.vt)
            .arg_ptr(tmp_r_f32)
            .arg_u32(chunk_m_u32)
            .arg_u32(k_u32)
            .arg_u32(r_u32)
            .launch(stream)?;

        KernelLaunch::new(gpu, u_add_k)
            .grid([n_u32.div_ceil(EYM_SPIKE_BLOCK_THREADS), chunk_m_u32, 1])
            .block([EYM_SPIKE_BLOCK_THREADS, 1, 1])
            .arg_ptr(tmp_r_f32)
            .arg_ptr(spike.u)
            .arg_ptr(y_row)
            .arg_u32(chunk_m_u32)
            .arg_u32(n_u32)
            .arg_u32(r_u32)
            .arg_f32(1.0_f32)
            .launch(stream)?;

        offset += chunk_m;
    }
    Ok(())
}

fn validate_tensor_span(
    name: &str,
    hdr: &SafetensorHeaderEntry,
    dim0: usize,
    dim1: usize,
    data_start: u64,
    file_len: u64,
) -> Result<(u64, usize)> {
    let expected_bytes = dim0
        .checked_mul(dim1)
        .and_then(|elems| elems.checked_mul(BF16_BYTES))
        .with_context(|| format!("EYM tensor `{name}` byte size overflow"))?;
    let [start_rel, end_rel] = hdr.data_offsets;
    ensure!(
        start_rel <= end_rel,
        "EYM tensor `{name}` has inverted data_offsets [{start_rel}, {end_rel}]"
    );
    let actual_bytes = end_rel - start_rel;
    ensure!(
        actual_bytes == expected_bytes,
        "EYM tensor `{name}` byte length mismatch: header has {actual_bytes} bytes, shape [{dim0}, {dim1}] BF16 requires {expected_bytes} bytes"
    );
    let start_rel_u64 = u64::try_from(start_rel)
        .with_context(|| format!("EYM tensor `{name}` start offset overflow"))?;
    let end_rel_u64 = u64::try_from(end_rel)
        .with_context(|| format!("EYM tensor `{name}` end offset overflow"))?;
    let abs_start = data_start
        .checked_add(start_rel_u64)
        .with_context(|| format!("EYM tensor `{name}` absolute start overflow"))?;
    let abs_end = data_start
        .checked_add(end_rel_u64)
        .with_context(|| format!("EYM tensor `{name}` absolute end overflow"))?;
    ensure!(
        abs_end <= file_len,
        "EYM tensor `{name}` extends past EOF ({abs_end} > {file_len})"
    );
    Ok((abs_start, expected_bytes))
}

fn read_and_validate_bf16(
    file: &mut File,
    abs_offset: u64,
    byte_len: usize,
    tensor_name: &str,
    buf: &mut Vec<u8>,
) -> Result<()> {
    buf.resize(byte_len, 0);
    file.seek(SeekFrom::Start(abs_offset))
        .with_context(|| format!("seeking to EYM tensor `{tensor_name}`"))?;
    file.read_exact(buf)
        .with_context(|| format!("reading EYM tensor `{tensor_name}`"))?;
    for (idx, chunk) in buf.chunks_exact(BF16_BYTES).enumerate() {
        let val = bf16::from_le_bytes([chunk[0], chunk[1]]);
        ensure!(
            val.is_finite(),
            "EYM tensor `{tensor_name}` contains non-finite BF16 value at element {idx} (bits={:#06x})",
            val.to_bits()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;
    use spark_runtime::gpu::KernelArg;
    use spark_runtime::gpu::mock::MockGpuBackend;

    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempSafetensors {
        path: PathBuf,
    }

    impl TempSafetensors {
        fn write(tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> Self {
            let mut header = serde_json::Map::new();
            let mut payload = Vec::new();
            for &(name, dtype, shape, ref bytes) in tensors {
                let start = payload.len();
                payload.extend_from_slice(bytes);
                let end = payload.len();
                header.insert(
                    name.to_owned(),
                    json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            }
            Self::write_raw_header(serde_json::Value::Object(header), &payload)
        }

        fn write_raw_header(header_val: serde_json::Value, payload: &[u8]) -> Self {
            let header_bytes = serde_json::to_vec(&header_val).expect("serialize header");
            let mut raw = Vec::with_capacity(8 + header_bytes.len() + payload.len());
            raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            raw.extend_from_slice(&header_bytes);
            raw.extend_from_slice(payload);

            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "flux_eym_sidecar_test_{}_{}.safetensors",
                std::process::id(),
                id
            ));
            std::fs::write(&path, &raw).expect("write temp safetensors");
            Self { path }
        }
    }

    impl Drop for TempSafetensors {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum RecordedArg {
        Buffer(DevicePtr),
        Bytes(Vec<u8>),
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedLaunch {
        func: u64,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        stream: u64,
        args: Vec<RecordedArg>,
    }

    /// Recording wrapper around [`MockGpuBackend`] that captures distinct kernel handles
    /// per `(module, func)` and full typed launch arguments.
    struct RecordingGpu {
        inner: MockGpuBackend,
        kernel_ids: Mutex<HashMap<(String, String), u64>>,
        next_kernel: AtomicU64,
        launches: Mutex<Vec<RecordedLaunch>>,
    }

    impl RecordingGpu {
        fn new() -> Self {
            Self {
                inner: MockGpuBackend::new(),
                kernel_ids: Mutex::new(HashMap::new()),
                next_kernel: AtomicU64::new(100),
                launches: Mutex::new(Vec::new()),
            }
        }

        fn handle_for(&self, module: &str, func: &str) -> Option<u64> {
            self.kernel_ids
                .lock()
                .expect("kernel_ids lock")
                .get(&(module.to_owned(), func.to_owned()))
                .copied()
        }

        fn launches(&self) -> Vec<RecordedLaunch> {
            self.launches.lock().expect("launches lock").clone()
        }
    }

    impl GpuBackend for RecordingGpu {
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
            let recorded_args = args
                .iter()
                .map(|arg| match arg {
                    KernelArg::Buffer(ptr) => RecordedArg::Buffer(*ptr),
                    KernelArg::Bytes(bytes) => RecordedArg::Bytes(bytes.to_vec()),
                })
                .collect();
            self.launches
                .lock()
                .expect("launches lock")
                .push(RecordedLaunch {
                    func: func.0,
                    grid,
                    block,
                    shared_mem,
                    stream,
                    args: recorded_args,
                });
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
            let mut map = self.kernel_ids.lock().expect("kernel_ids lock");
            let id = *map
                .entry((module.to_owned(), func_name.to_owned()))
                .or_insert_with(|| self.next_kernel.fetch_add(1, Ordering::Relaxed));
            Ok(KernelHandle(id))
        }
        fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> Result<()> {
            self.inner.memset(ptr, value, bytes)
        }
        fn memset_async(&self, ptr: DevicePtr, value: u8, bytes: usize, stream: u64) -> Result<()> {
            self.inner.memset_async(ptr, value, bytes, stream)
        }
        fn total_memory(&self) -> Result<usize> {
            self.inner.total_memory()
        }
        fn free_memory(&self) -> Result<usize> {
            self.inner.free_memory()
        }
    }

    #[test]
    fn unset_or_empty_env_returns_none_with_zero_allocs_and_launches() {
        let gpu = MockGpuBackend::new();
        assert!(
            EymSpikeSidecar::load_from_env_value(None, &gpu)
                .expect("None env")
                .is_none()
        );
        assert!(
            EymSpikeSidecar::load_from_env_value(Some(OsString::from("")), &gpu)
                .expect("empty env")
                .is_none()
        );
        assert!(
            EymSpikeSidecar::load_from_env_value(Some(OsString::from("   \t ")), &gpu)
                .expect("whitespace env")
                .is_none()
        );
        assert_eq!(gpu.alloc_count(), 0);
        assert_eq!(gpu.launch_count(), 0);
    }

    #[test]
    fn valid_safetensors_loads_uploads_matches_prefixes_and_dispatches_exact_kernels() {
        let n = 300usize;
        let k = 64usize;
        let r = 8usize;
        let u_data = bf16_bytes(&vec![0.25_f32; n * r]);
        let vt_data = bf16_bytes(&vec![-0.5_f32; r * k]);
        let down_u = bf16_bytes(&vec![0.125_f32; 128 * 4]);
        let down_vt = bf16_bytes(&vec![0.75_f32; 4 * 256]);

        let st = TempSafetensors::write(&[
            (
                "model.language_model.layers.0.self_attn.o_proj.eym_u",
                "BF16",
                &[n, r],
                u_data.clone(),
            ),
            (
                "model.language_model.layers.0.self_attn.o_proj.eym_vt",
                "BF16",
                &[r, k],
                vt_data.clone(),
            ),
            (
                "layers.1.mlp.down_proj.eym_u",
                "BF16",
                &[128, 4],
                down_u.clone(),
            ),
            (
                "layers.1.mlp.down_proj.eym_vt",
                "BF16",
                &[4, 256],
                down_vt.clone(),
            ),
        ]);

        let gpu = RecordingGpu::new();
        let sidecar =
            EymSpikeSidecar::load_from_env_value(Some(st.path.clone().into_os_string()), &gpu)
                .expect("load sidecar")
                .expect("Some(sidecar)");
        assert_eq!(sidecar.len(), 2);
        assert!(!sidecar.is_empty());
        assert_eq!(sidecar.max_rank(), 8);
        assert_eq!(sidecar.source_path(), st.path.as_path());
        assert_eq!(gpu.inner.alloc_count(), 4);

        // Exact prefix lookup.
        let o_spike = sidecar
            .take_for_module("model.language_model.layers.0.self_attn.o_proj", n, k)
            .expect("exact lookup")
            .expect("found o_proj");
        assert_eq!(o_spike.n, n);
        assert_eq!(o_spike.k, k);
        assert_eq!(o_spike.rank, r);
        assert_eq!(
            gpu.inner.read_alloc(o_spike.u).as_deref(),
            Some(u_data.as_slice())
        );
        assert_eq!(
            gpu.inner.read_alloc(o_spike.vt).as_deref(),
            Some(vt_data.as_slice())
        );

        // Stripped-prefix fallback (`layers.0...` finds `model.language_model.layers.0...`,
        // and `model.language_model.layers.1...` finds `layers.1...`).
        let o_stripped = sidecar
            .take_for_module("layers.0.self_attn.o_proj", n, k)
            .expect("stripped lookup")
            .expect("found via wrapper");
        assert_eq!(o_stripped, o_spike);
        let down_spike = sidecar
            .take_for_module("model.language_model.layers.1.mlp.down_proj", 128, 256)
            .expect("wrapped lookup")
            .expect("found bare layers.1");
        assert_eq!(down_spike.rank, 4);

        // Unmatched module returns Ok(None).
        assert!(
            sidecar
                .take_for_module("model.language_model.layers.2.self_attn.o_proj", n, k)
                .expect("absent lookup")
                .is_none()
        );

        // Allocate dummy x, y, and shared scratch with max_m=4 to verify strip-chunking at M=10.
        let scratch = EymSpikeScratch::new(&gpu, 4, sidecar.max_rank()).expect("alloc scratch");
        let x_ptr = gpu.alloc(10 * k * 2).expect("alloc x");
        let y_ptr = gpu.alloc(10 * n * 2).expect("alloc y");
        let stream = 7u64;

        scratch
            .apply_bf16(&gpu, x_ptr, y_ptr, &o_spike, 10, stream)
            .expect("chunked launch");

        let vt_id = gpu
            .handle_for(EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_VT_PROJ_KERNEL)
            .expect("vt kernel registered");
        let u_id = gpu
            .handle_for(EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_U_ADD_KERNEL)
            .expect("u_add kernel registered");

        let launches = gpu.launches();
        // M=10 with max_m=4 -> 3 strips (4, 4, 2) * 2 kernels = 6 launches.
        assert_eq!(launches.len(), 6);
        let expected_strips: [(usize, u32); 3] = [(0, 4), (4, 4), (8, 2)];
        for (idx, &(row_off, chunk_m)) in expected_strips.iter().enumerate() {
            let x_row = x_ptr.offset(row_off * k * 2);
            let y_row = y_ptr.offset(row_off * n * 2);

            let l_vt = &launches[idx * 2];
            assert_eq!(l_vt.func, vt_id);
            assert_eq!(l_vt.grid, [r as u32, chunk_m, 1]);
            assert_eq!(l_vt.block, [256, 1, 1]);
            assert_eq!(l_vt.stream, stream);
            assert_eq!(
                l_vt.args,
                vec![
                    RecordedArg::Buffer(x_row),
                    RecordedArg::Buffer(o_spike.vt),
                    RecordedArg::Buffer(scratch.tmp_r),
                    RecordedArg::Bytes(chunk_m.to_le_bytes().to_vec()),
                    RecordedArg::Bytes((k as u32).to_le_bytes().to_vec()),
                    RecordedArg::Bytes((r as u32).to_le_bytes().to_vec()),
                ]
            );

            let l_u = &launches[idx * 2 + 1];
            assert_eq!(l_u.func, u_id);
            assert_eq!(l_u.grid, [(n as u32).div_ceil(256), chunk_m, 1]);
            assert_eq!(l_u.block, [256, 1, 1]);
            assert_eq!(l_u.stream, stream);
            assert_eq!(
                l_u.args,
                vec![
                    RecordedArg::Buffer(scratch.tmp_r),
                    RecordedArg::Buffer(o_spike.u),
                    RecordedArg::Buffer(y_row),
                    RecordedArg::Bytes(chunk_m.to_le_bytes().to_vec()),
                    RecordedArg::Bytes((n as u32).to_le_bytes().to_vec()),
                    RecordedArg::Bytes((r as u32).to_le_bytes().to_vec()),
                    RecordedArg::Bytes(1.0_f32.to_le_bytes().to_vec()),
                ]
            );
        }

        // Direct `apply_eym_spike_bf16` call (single-token decode M=1).
        apply_eym_spike_bf16(&gpu, x_ptr, y_ptr, &o_spike, scratch.tmp_r, 1, 9)
            .expect("direct M=1 apply");
        let launches = gpu.launches();
        assert_eq!(launches.len(), 8);
        assert_eq!(launches[6].grid, [r as u32, 1, 1]);
        assert_eq!(launches[7].grid, [2, 1, 1]);
        assert_eq!(launches[7].stream, 9);
    }

    #[test]
    fn rejects_missing_vt_or_u_partner_and_unexpected_tensor_names() {
        let gpu = MockGpuBackend::new();

        let missing_vt = TempSafetensors::write(&[(
            "layers.0.self_attn.o_proj.eym_u",
            "BF16",
            &[16, 4],
            bf16_bytes(&vec![1.0; 16 * 4]),
        )]);
        let err = EymSpikeSidecar::load_from_path(&missing_vt.path, &gpu).unwrap_err();
        assert!(
            format!("{err:#}").contains("without matching"),
            "unexpected error: {err:#}"
        );
        assert_eq!(gpu.alloc_count(), 0);

        let missing_u = TempSafetensors::write(&[(
            "layers.0.self_attn.o_proj.eym_vt",
            "BF16",
            &[4, 16],
            bf16_bytes(&vec![1.0; 4 * 16]),
        )]);
        assert!(EymSpikeSidecar::load_from_path(&missing_u.path, &gpu).is_err());
        assert_eq!(gpu.alloc_count(), 0);

        let stray = TempSafetensors::write(&[(
            "layers.0.self_attn.o_proj.weight",
            "BF16",
            &[4, 4],
            bf16_bytes(&[1.0; 16]),
        )]);
        assert!(EymSpikeSidecar::load_from_path(&stray.path, &gpu).is_err());
        assert_eq!(gpu.alloc_count(), 0);
    }

    #[test]
    fn rejects_shape_mismatch_rank_zero_rank_over_max_and_wrong_dtype() {
        let gpu = MockGpuBackend::new();

        // Shape mismatch on lookup.
        let valid = TempSafetensors::write(&[
            (
                "layers.0.mlp.down_proj.eym_u",
                "BF16",
                &[32, 4],
                bf16_bytes(&vec![0.5; 32 * 4]),
            ),
            (
                "layers.0.mlp.down_proj.eym_vt",
                "BF16",
                &[4, 64],
                bf16_bytes(&vec![0.5; 4 * 64]),
            ),
        ]);
        let sidecar = EymSpikeSidecar::load_from_path(&valid.path, &gpu).expect("valid");
        assert!(
            sidecar
                .take_for_module("layers.0.mlp.down_proj", 32, 128)
                .is_err()
        );
        assert!(
            sidecar
                .take_for_module("layers.0.mlp.down_proj", 16, 64)
                .is_err()
        );

        // Rank mismatch between U and VT.
        let rank_mismatch = TempSafetensors::write(&[
            (
                "layers.0.mlp.down_proj.eym_u",
                "BF16",
                &[32, 4],
                bf16_bytes(&vec![0.5; 32 * 4]),
            ),
            (
                "layers.0.mlp.down_proj.eym_vt",
                "BF16",
                &[8, 64],
                bf16_bytes(&vec![0.5; 8 * 64]),
            ),
        ]);
        assert!(EymSpikeSidecar::load_from_path(&rank_mismatch.path, &gpu).is_err());

        // Rank == 0.
        let rank_zero = TempSafetensors::write(&[
            ("layers.0.mlp.down_proj.eym_u", "BF16", &[32, 0], Vec::new()),
            (
                "layers.0.mlp.down_proj.eym_vt",
                "BF16",
                &[0, 64],
                Vec::new(),
            ),
        ]);
        assert!(EymSpikeSidecar::load_from_path(&rank_zero.path, &gpu).is_err());

        // Rank > 64.
        let rank_65 = TempSafetensors::write(&[
            (
                "layers.0.mlp.down_proj.eym_u",
                "BF16",
                &[8, 65],
                bf16_bytes(&vec![0.1; 8 * 65]),
            ),
            (
                "layers.0.mlp.down_proj.eym_vt",
                "BF16",
                &[65, 8],
                bf16_bytes(&vec![0.1; 65 * 8]),
            ),
        ]);
        assert!(EymSpikeSidecar::load_from_path(&rank_65.path, &gpu).is_err());

        // Wrong dtype (F32 instead of BF16).
        let wrong_dtype = TempSafetensors::write(&[
            (
                "layers.0.mlp.down_proj.eym_u",
                "F32",
                &[8, 2],
                vec![0u8; 8 * 2 * 4],
            ),
            (
                "layers.0.mlp.down_proj.eym_vt",
                "BF16",
                &[2, 8],
                bf16_bytes(&[0.1; 2 * 8]),
            ),
        ]);
        assert!(EymSpikeSidecar::load_from_path(&wrong_dtype.path, &gpu).is_err());
    }

    #[test]
    fn rejects_nan_and_inf_bf16_and_rolls_back_allocations() {
        let gpu = MockGpuBackend::new();

        // NaN in eym_u (0x7FC0).
        let mut nan_u = bf16_bytes(&[1.0, 2.0, 3.0, 4.0]);
        nan_u[2..4].copy_from_slice(&0x7FC0_u16.to_le_bytes());
        let st_nan = TempSafetensors::write(&[
            ("layers.0.self_attn.o_proj.eym_u", "BF16", &[2, 2], nan_u),
            (
                "layers.0.self_attn.o_proj.eym_vt",
                "BF16",
                &[2, 4],
                bf16_bytes(&[0.5; 8]),
            ),
        ]);
        let err = EymSpikeSidecar::load_from_path(&st_nan.path, &gpu).unwrap_err();
        assert!(
            format!("{err:#}").contains("non-finite BF16"),
            "unexpected error: {err:#}"
        );
        assert_eq!(
            gpu.alloc_count(),
            0,
            "NaN rejection must leak zero GPU allocs"
        );

        // -Inf in eym_vt (0xFF80) AFTER a valid eym_u allocation -> must roll back eym_u alloc!
        let mut inf_vt = bf16_bytes(&[0.5; 8]);
        inf_vt[6..8].copy_from_slice(&0xFF80_u16.to_le_bytes());
        let st_inf = TempSafetensors::write(&[
            (
                "layers.0.self_attn.o_proj.eym_u",
                "BF16",
                &[2, 2],
                bf16_bytes(&[0.25; 4]),
            ),
            ("layers.0.self_attn.o_proj.eym_vt", "BF16", &[2, 4], inf_vt),
        ]);
        let err = EymSpikeSidecar::load_from_path(&st_inf.path, &gpu).unwrap_err();
        assert!(
            format!("{err:#}").contains("non-finite BF16"),
            "unexpected error: {err:#}"
        );
        assert_eq!(
            gpu.alloc_count(),
            0,
            "Inf rejection must roll back earlier GPU allocs"
        );
    }

    #[test]
    fn rejects_invalid_apply_arguments() {
        let gpu = MockGpuBackend::new();
        let x = gpu.alloc(64).expect("x");
        let y = gpu.alloc(64).expect("y");
        let u = gpu.alloc(64).expect("u");
        let vt = gpu.alloc(64).expect("vt");
        let scratch = EymSpikeScratch::new(&gpu, 4, 8).expect("scratch");
        let spike = EymSpikeWeights {
            u,
            vt,
            n: 16,
            k: 16,
            rank: 4,
        };

        assert!(apply_eym_spike_bf16(&gpu, x, y, &spike, scratch.tmp_r, 0, 0).is_err());
        assert!(
            apply_eym_spike_bf16(&gpu, DevicePtr::NULL, y, &spike, scratch.tmp_r, 1, 0).is_err()
        );
        assert!(
            apply_eym_spike_bf16(&gpu, x, DevicePtr::NULL, &spike, scratch.tmp_r, 1, 0).is_err()
        );
        assert!(apply_eym_spike_bf16(&gpu, x, y, &spike, DevicePtr::NULL, 1, 0).is_err());

        let too_large_rank = EymSpikeWeights { rank: 16, ..spike };
        assert!(
            scratch
                .apply_bf16(&gpu, x, y, &too_large_rank, 1, 0)
                .is_err()
        );
        assert_eq!(gpu.launch_count(), 0);
    }

    #[test]
    fn rejects_empty_truncated_byte_mismatch_and_rolls_back_alloc_failure() {
        let gpu = MockGpuBackend::new();

        // Empty safetensors header (0 tensors).
        let empty = TempSafetensors::write_raw_header(json!({}), &[]);
        assert!(EymSpikeSidecar::load_from_path(&empty.path, &gpu).is_err());
        assert_eq!(gpu.alloc_count(), 0);

        // Byte-length mismatch in header (declares 2x2 BF16 = 8 bytes, provides 6 bytes).
        let bad_len = TempSafetensors::write(&[
            (
                "layers.0.self_attn.o_proj.eym_u",
                "BF16",
                &[2, 2],
                vec![0u8; 6],
            ),
            (
                "layers.0.self_attn.o_proj.eym_vt",
                "BF16",
                &[2, 2],
                vec![0u8; 8],
            ),
        ]);
        let err = EymSpikeSidecar::load_from_path(&bad_len.path, &gpu).unwrap_err();
        assert!(
            format!("{err:#}").contains("byte length mismatch"),
            "unexpected error: {err:#}"
        );
        assert_eq!(gpu.alloc_count(), 0);

        // Mid-upload GPU allocation failure rolls back already-allocated buffers cleanly.
        let valid = TempSafetensors::write(&[
            (
                "layers.0.self_attn.o_proj.eym_u",
                "BF16",
                &[4, 2],
                bf16_bytes(&[0.25; 8]),
            ),
            (
                "layers.0.self_attn.o_proj.eym_vt",
                "BF16",
                &[2, 4],
                bf16_bytes(&[0.5; 8]),
            ),
        ]);
        gpu.fail_alloc_after(1);
        assert!(EymSpikeSidecar::load_from_path(&valid.path, &gpu).is_err());
        assert_eq!(
            gpu.alloc_count(),
            0,
            "failed upload must free prior allocations"
        );
        assert_eq!(gpu.invalid_free_count(), 0);
    }

    #[test]
    fn claim_for_module_and_free_unclaimed_reclaims_unused_uma_and_validates_alignment() {
        let gpu = MockGpuBackend::new();
        let st = TempSafetensors::write(&[
            (
                "model.layers.0.self_attn.o_proj.eym_u",
                "BF16",
                &[4, 2],
                bf16_bytes(&[0.25; 8]),
            ),
            (
                "model.layers.0.self_attn.o_proj.eym_vt",
                "BF16",
                &[2, 4],
                bf16_bytes(&[0.5; 8]),
            ),
            (
                "model.layers.0.self_attn.q_proj.eym_u",
                "BF16",
                &[4, 2],
                bf16_bytes(&[0.1; 8]),
            ),
            (
                "model.layers.0.self_attn.q_proj.eym_vt",
                "BF16",
                &[2, 4],
                bf16_bytes(&[0.2; 8]),
            ),
        ]);

        let mut sidecar = EymSpikeSidecar::load_from_path(&st.path, &gpu).expect("load");
        assert_eq!(gpu.alloc_count(), 4);

        let claimed = sidecar
            .claim_for_module("layers.0.self_attn.o_proj", 4, 4)
            .expect("claim o_proj")
            .expect("present");
        // Second claim of the same module returns None (ownership transferred).
        assert!(
            sidecar
                .claim_for_module("layers.0.self_attn.o_proj", 4, 4)
                .expect("second claim")
                .is_none()
        );
        let freed = sidecar.free_unclaimed(&gpu);
        assert_eq!(freed, 1, "unclaimed q_proj must be freed");
        assert_eq!(
            gpu.alloc_count(),
            2,
            "only claimed o_proj (u + vt) should remain allocated"
        );

        // Misaligned BF16 / FP32 pointers must fail closed before kernel launch.
        assert!(
            validate_spike_call(
                DevicePtr(0x1001),
                DevicePtr(0x2000),
                &claimed,
                DevicePtr(0x3000),
                1
            )
            .is_err()
        );
        assert!(
            validate_spike_call(
                DevicePtr(0x1000),
                DevicePtr(0x2000),
                &claimed,
                DevicePtr(0x3002),
                1
            )
            .is_err()
        );

        gpu.free(claimed.u).expect("free u");
        gpu.free(claimed.vt).expect("free vt");
        assert_eq!(gpu.alloc_count(), 0);
        assert_eq!(gpu.invalid_free_count(), 0);
    }
}
