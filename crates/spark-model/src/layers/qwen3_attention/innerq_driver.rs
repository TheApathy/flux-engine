// SPDX-License-Identifier: AGPL-3.0-only

//! Host-side driver for TurboQuant+ InnerQ per-channel K equalization.
//!
//! Triggers via `TURBO_INNERQ=N` env var (N = calibration token count). The
//! kernel-side state lives in `kernels/gb10/common/tq_plus_innerq.cu` as a
//! set of `__device__` globals inside `namespace tq_plus`. PTX strips the
//! companion host functions in that translation unit, so this driver
//! reproduces their work directly via the CUDA Driver API:
//!
//!   `cuModuleGetGlobal_v2` → device pointer for each symbol
//!   synchronous pageable-safe CUDA copies → push/pull state
//!
//! Two-phase operation:
//!   1. `start()`     — zero counters, set `d_innerq_calibrating = 1`.
//!   2. `maybe_finalize()` — read `d_innerq_count`; once it crosses
//!      `target_tokens`, read `d_innerq_sq_accum`, compute per-channel
//!      scale + scale_inv, upload, set `d_innerq_active = 1`.
//!
//! Math identity: `<(H q)/s, s·(H k)> = <H q, H k> = <q, k>` — the kernel-side
//! apply pass multiplies both Q (by `scale_inv`) and K (by `scale`) post-WHT,
//! leaving attention dot products unchanged while smoothing K variance across
//! channels.

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use atlas_core::registry::AtlasRegistry;

// Itanium-mangled names for `tq_plus::*` device globals. The kernel TU is
// `kernels/gb10/common/tq_plus_innerq.cu`, which compiles to PTX module
// `tq_plus_innerq` (no [modules] override in common/KERNEL.toml).
const MODULE: &str = "tq_plus_innerq";
const SYM_SCALE: &str = "_ZN7tq_plus14d_innerq_scaleE";
const SYM_SCALE_INV: &str = "_ZN7tq_plus18d_innerq_scale_invE";
const SYM_SQ_ACCUM: &str = "_ZN7tq_plus17d_innerq_sq_accumE";
const SYM_COUNT: &str = "_ZN7tq_plus14d_innerq_countE";
const SYM_ACTIVE: &str = "_ZN7tq_plus15d_innerq_activeE";
const SYM_CALIBRATING: &str = "_ZN7tq_plus20d_innerq_calibratingE";

// Matches INNERQ_MAX_CHANNELS in tq_plus_innerq.cuh. Head dim = 128 today.
const MAX_CHANNELS: usize = 128;

fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding and every byte is initialized while the
    // returned slice cannot outlive the shared source borrow.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

fn f32_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: every `f32` bit pattern is valid and the exclusive byte view is
    // bounded by the exclusive source borrow.
    unsafe {
        std::slice::from_raw_parts_mut(
            values.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(values),
        )
    }
}

fn i32_bytes(value: &i32) -> &[u8] {
    // SAFETY: `i32` has no padding and the byte view shares its source borrow.
    unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(value).cast::<u8>(),
            std::mem::size_of::<i32>(),
        )
    }
}

fn i32_bytes_mut(value: &mut i32) -> &mut [u8] {
    // SAFETY: every `i32` bit pattern is valid and the byte view is exclusive.
    unsafe {
        std::slice::from_raw_parts_mut(
            std::ptr::from_mut(value).cast::<u8>(),
            std::mem::size_of::<i32>(),
        )
    }
}

pub struct InnerQDriver {
    pub target_tokens: i32,
    pub strength: f32,
    pub calibrating: AtomicBool,
    pub finalized: AtomicBool,
}

impl InnerQDriver {
    /// Reads `TURBO_INNERQ` and `TURBO_INNERQ_STRENGTH` env vars. Returns
    /// `None` if `TURBO_INNERQ` is unset, unparsable, or `<= 0`.
    pub fn from_env() -> Option<Self> {
        let n = std::env::var("TURBO_INNERQ")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .filter(|&n| n > 0)?;
        let strength: f32 = std::env::var("TURBO_INNERQ_STRENGTH")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&s: &f32| s > 0.0 && s <= 1.0)
            .unwrap_or(0.5);
        Some(Self {
            target_tokens: n,
            strength,
            calibrating: AtomicBool::new(false),
            finalized: AtomicBool::new(false),
        })
    }

    /// Enter calibration phase: zero `d_innerq_sq_accum` / `d_innerq_count`
    /// / `d_innerq_active`, set `d_innerq_calibrating = 1`. Idempotent.
    pub fn start(&self) -> Result<()> {
        let reg = AtlasRegistry::get();
        let stream = reg.raw_stream();

        let zeros_f32 = [0.0f32; MAX_CHANNELS];
        let zero_i32: i32 = 0;
        let one_i32: i32 = 1;

        let (sq_ptr, sq_bytes) = reg
            .device_symbol(MODULE, SYM_SQ_ACCUM)
            .with_context(|| format!("resolve {MODULE}::{SYM_SQ_ACCUM}"))?;
        let (count_ptr, count_bytes) = reg.device_symbol(MODULE, SYM_COUNT)?;
        let (active_ptr, active_bytes) = reg.device_symbol(MODULE, SYM_ACTIVE)?;
        let (calib_ptr, calib_bytes) = reg.device_symbol(MODULE, SYM_CALIBRATING)?;

        let zeros_bytes = f32_bytes(&zeros_f32);
        let zero_i32_bytes = i32_bytes(&zero_i32);
        let one_i32_bytes = i32_bytes(&one_i32);
        anyhow::ensure!(
            sq_bytes >= zeros_bytes.len(),
            "{MODULE}::{SYM_SQ_ACCUM} too small: {sq_bytes} < {}",
            zeros_bytes.len()
        );
        anyhow::ensure!(
            count_bytes >= zero_i32_bytes.len(),
            "{MODULE}::{SYM_COUNT} too small: {count_bytes} < {}",
            zero_i32_bytes.len()
        );
        anyhow::ensure!(
            active_bytes >= zero_i32_bytes.len(),
            "{MODULE}::{SYM_ACTIVE} too small: {active_bytes} < {}",
            zero_i32_bytes.len()
        );
        anyhow::ensure!(
            calib_bytes >= one_i32_bytes.len(),
            "{MODULE}::{SYM_CALIBRATING} too small: {calib_bytes} < {}",
            one_i32_bytes.len()
        );
        // SAFETY: `sq_ptr`, `count_ptr`, `active_ptr`, and `calib_ptr` were
        // resolved from live module globals in `tq_plus_innerq` with verified
        // byte sizes >= each host slice, and `stream` comes from `reg.raw_stream()`.
        unsafe {
            reg.copy_h2d_group(
                &[
                    (sq_ptr, zeros_bytes),
                    (count_ptr, zero_i32_bytes),
                    (active_ptr, zero_i32_bytes),
                    (calib_ptr, one_i32_bytes),
                ],
                stream,
            )?;
        }

        self.calibrating.store(true, Ordering::Release);
        self.finalized.store(false, Ordering::Release);
        tracing::info!(
            "InnerQ calibration started: target={} tokens, strength={:.2}",
            self.target_tokens,
            self.strength,
        );
        Ok(())
    }

    /// Poll `d_innerq_count`. When it crosses `target_tokens`, pull
    /// `d_innerq_sq_accum`, compute per-channel scale/scale_inv, upload,
    /// and flip `d_innerq_active = 1`. Returns `Ok(true)` on the call
    /// that activates, `Ok(false)` on every other call (including
    /// auto-disable when channels are already balanced).
    pub fn maybe_finalize(&self, group_size: i32) -> Result<bool> {
        if self.finalized.load(Ordering::Acquire) {
            return Ok(false);
        }
        let gs = group_size as usize;
        if gs == 0 || gs > MAX_CHANNELS {
            bail!("group_size {group_size} out of range (1..={MAX_CHANNELS})");
        }

        let reg = AtlasRegistry::get();
        let stream = reg.raw_stream();

        let (count_ptr, count_bytes) = reg.device_symbol(MODULE, SYM_COUNT)?;
        let mut count: i32 = 0;
        let count_slice = i32_bytes_mut(&mut count);
        anyhow::ensure!(
            count_bytes >= count_slice.len(),
            "{MODULE}::{SYM_COUNT} too small: {count_bytes} < {}",
            count_slice.len()
        );
        // SAFETY: `count_ptr` is the resolved device `int` symbol `d_innerq_count`
        // with verified byte size >= `count_slice.len()`, and `stream` is `reg.raw_stream()`.
        unsafe { reg.copy_d2h(count_slice, count_ptr, stream)? };

        if count < self.target_tokens {
            return Ok(false);
        }

        let (sq_ptr, sq_bytes) = reg.device_symbol(MODULE, SYM_SQ_ACCUM)?;
        let mut sq_accum = [0.0f32; MAX_CHANNELS];
        let sq_slice = f32_bytes_mut(&mut sq_accum[..gs]);
        anyhow::ensure!(
            sq_bytes >= sq_slice.len(),
            "{MODULE}::{SYM_SQ_ACCUM} too small: {sq_bytes} < {}",
            sq_slice.len()
        );
        // SAFETY: `sq_ptr` is the resolved `[MAX_CHANNELS] f32` device symbol
        // `d_innerq_sq_accum` with verified byte size >= `sq_slice.len()`, `gs <= MAX_CHANNELS`,
        // and `stream` is live.
        unsafe { reg.copy_d2h(sq_slice, sq_ptr, stream)? };

        // Identity-preserving equalization (mirrors turbo_innerq_finalize in
        // tq_plus_innerq.cu): scale[i] = (mean_rms / rms[i])^strength, clamped
        // to [0.5, 2.0]; auto-disable if max/min ratio < 1.2 either way.
        let count_f = count as f32;
        let mut rms = [0.0f32; MAX_CHANNELS];
        let mut mean_rms = 0.0f32;
        for i in 0..gs {
            rms[i] = (sq_accum[i] / count_f).sqrt();
            mean_rms += rms[i];
        }
        mean_rms /= gs as f32;

        let mut scale = [1.0f32; MAX_CHANNELS];
        let mut scale_inv = [1.0f32; MAX_CHANNELS];
        let mut max_ratio = 0.0f32;
        let mut min_ratio = 1e30f32;
        for i in 0..gs {
            let ratio = if rms[i] > 1e-10 {
                mean_rms / rms[i]
            } else {
                1.0
            };
            let s = ratio.powf(self.strength).clamp(0.5, 2.0);
            scale[i] = s;
            scale_inv[i] = 1.0 / s;
            if ratio > max_ratio {
                max_ratio = ratio;
            }
            if ratio < min_ratio {
                min_ratio = ratio;
            }
        }

        let (calib_ptr, calib_bytes) = reg.device_symbol(MODULE, SYM_CALIBRATING)?;
        let zero_i32: i32 = 0;
        let zero_i32_bytes = i32_bytes(&zero_i32);
        anyhow::ensure!(
            calib_bytes >= zero_i32_bytes.len(),
            "{MODULE}::{SYM_CALIBRATING} too small: {calib_bytes} < {}",
            zero_i32_bytes.len()
        );
        let calibration_off = (calib_ptr, zero_i32_bytes);

        if max_ratio < 1.2 && min_ratio > (1.0 / 1.2) {
            // SAFETY: `calib_ptr` is the resolved device `int` symbol
            // `d_innerq_calibrating` with verified byte size >= `zero_i32_bytes.len()`,
            // and `stream` is `reg.raw_stream()`.
            unsafe { reg.copy_h2d_group(&[calibration_off], stream)? };
            self.calibrating.store(false, Ordering::Release);
            self.finalized.store(true, Ordering::Release);
            tracing::info!(
                "InnerQ auto-disabled (channels already balanced: max_ratio={max_ratio:.3}, \
                 min_ratio={min_ratio:.3})"
            );
            return Ok(false);
        }

        let (scale_ptr, scale_bytes) = reg.device_symbol(MODULE, SYM_SCALE)?;
        let (scale_inv_ptr, scale_inv_bytes) = reg.device_symbol(MODULE, SYM_SCALE_INV)?;
        let (active_ptr, active_bytes) = reg.device_symbol(MODULE, SYM_ACTIVE)?;
        let one_i32: i32 = 1;
        let scale_slice = f32_bytes(&scale[..gs]);
        let scale_inv_slice = f32_bytes(&scale_inv[..gs]);
        let one_i32_bytes = i32_bytes(&one_i32);
        anyhow::ensure!(
            scale_bytes >= scale_slice.len(),
            "{MODULE}::{SYM_SCALE} too small: {scale_bytes} < {}",
            scale_slice.len()
        );
        anyhow::ensure!(
            scale_inv_bytes >= scale_inv_slice.len(),
            "{MODULE}::{SYM_SCALE_INV} too small: {scale_inv_bytes} < {}",
            scale_inv_slice.len()
        );
        anyhow::ensure!(
            active_bytes >= one_i32_bytes.len(),
            "{MODULE}::{SYM_ACTIVE} too small: {active_bytes} < {}",
            one_i32_bytes.len()
        );
        // Ordered synchronous group: scales retire before active flips, so a
        // kernel on any stream cannot observe active=1 with stale scales.
        // SAFETY: All destination symbols are resolved from `tq_plus_innerq`
        // with verified byte sizes >= each host slice (`gs <= MAX_CHANNELS`),
        // and `stream` is live.
        unsafe {
            reg.copy_h2d_group(
                &[
                    calibration_off,
                    (scale_ptr, scale_slice),
                    (scale_inv_ptr, scale_inv_slice),
                    (active_ptr, one_i32_bytes),
                ],
                stream,
            )?;
        }

        self.calibrating.store(false, Ordering::Release);
        self.finalized.store(true, Ordering::Release);
        tracing::info!(
            "InnerQ scales activated (group_size={group_size}, max_ratio={max_ratio:.3}, \
             strength={:.2})",
            self.strength,
        );
        Ok(true)
    }
}

/// Configuration for Theorem #14 online `GL(d_nope)` symplectic/whitening gauge.
#[derive(Debug, Clone, Copy)]
pub struct InnerQGlConfig {
    pub d_nope: u32,
    pub nope_offset: u32,
    pub reg_eps: f32,
}

impl InnerQGlConfig {
    #[must_use]
    pub fn from_env(head_dim: u32, rotary_dim: u32) -> Option<Self> {
        let raw = std::env::var("TURBO_INNERQ_GL").ok()?;
        let on = raw == "1" || raw.eq_ignore_ascii_case("true") || raw.eq_ignore_ascii_case("on");
        if !on {
            return None;
        }
        let d_nope = head_dim.saturating_sub(rotary_dim);
        if d_nope == 0 || d_nope > 256 || rotary_dim + d_nope > head_dim {
            return None;
        }
        let reg_eps = std::env::var("TURBO_INNERQ_GL_EPS")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1e-3);
        Some(Self {
            d_nope,
            nope_offset: rotary_dim,
            reg_eps,
        })
    }
}

/// Computes a symmetric bi-orthogonal gauge pair `(M^T, M^{-1})` from a `[d, d]`
/// empirical K covariance matrix `cov` (`cov = L L^T` Cholesky with Tikhonov `reg_eps * I`),
/// returning `(L^T, L^{-1})` where `(L^T)^T L^{-1} = L L^{-1} = I`, preserving `<q, k>` identically.
pub fn compute_whitening_gauge_pair(
    cov: &[f32],
    d: usize,
    reg_eps: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    anyhow::ensure!(d > 0 && d <= 256, "GL d_nope={d} must be in 1..=256");
    anyhow::ensure!(
        cov.len() == d * d,
        "cov length {} does not match {}x{}",
        cov.len(),
        d,
        d
    );
    anyhow::ensure!(
        reg_eps.is_finite() && reg_eps > 0.0,
        "reg_eps={reg_eps} must be finite and > 0"
    );
    // Symmetrize & regularize in f64 for Cholesky stability: A = L * L^T.
    let mut lower = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let sym = 0.5 * (f64::from(cov[i * d + j]) + f64::from(cov[j * d + i]));
            let mut sum = if i == j {
                sym + f64::from(reg_eps)
            } else {
                sym
            };
            for k in 0..j {
                sum -= lower[i * d + k] * lower[j * d + k];
            }
            if i == j {
                anyhow::ensure!(
                    sum > 0.0 && sum.is_finite(),
                    "non-SPD covariance at diag {i}"
                );
                lower[i * d + j] = sum.sqrt();
            } else {
                lower[i * d + j] = sum / lower[j * d + j];
            }
        }
    }
    // Invert lower-triangular `L` by forward substitution so `L * L^{-1} = I`.
    let mut inv_l = vec![0.0f64; d * d];
    for i in 0..d {
        let diag = lower[i * d + i];
        inv_l[i * d + i] = 1.0 / diag;
        for j in 0..i {
            let mut acc = 0.0f64;
            for k in j..i {
                acc += lower[i * d + k] * inv_l[k * d + j];
            }
            inv_l[i * d + j] = -acc / diag;
        }
    }
    // M = L => kernel applies `mat_mt = M^T = L^T` to Q and `mat_minv = L^{-1}` to K.
    // Check: <M^T q, M^{-1} k> = q^T M M^{-1} k = <q, k>.
    let mut mat_mt = vec![0.0f32; d * d];
    let mut mat_minv = vec![0.0f32; d * d];
    for i in 0..d {
        for j in 0..d {
            mat_mt[i * d + j] = lower[j * d + i] as f32;
            mat_minv[i * d + j] = inv_l[i * d + j] as f32;
        }
    }
    Ok((mat_mt, mat_minv))
}

/// GPU-resident state for Theorem #14 online `GL(d_nope)` Q/K gauge transforms.
pub struct InnerQGlDriver {
    pub config: InnerQGlConfig,
    pub mat_mt_ptr: spark_runtime::gpu::DevicePtr,
    pub mat_minv_ptr: spark_runtime::gpu::DevicePtr,
    pub active_ptr: spark_runtime::gpu::DevicePtr,
}

impl InnerQGlDriver {
    pub fn allocate_identity(
        gpu: &dyn spark_runtime::gpu::GpuBackend,
        config: InnerQGlConfig,
    ) -> Result<Self> {
        let d = config.d_nope as usize;
        let elems = d.checked_mul(d).context("GL matrix size overflow")?;
        let mat_bytes = elems.checked_mul(4).context("GL matrix byte overflow")?;
        let mat_mt_ptr = gpu.alloc(mat_bytes)?;
        let mat_minv_ptr = match gpu.alloc(mat_bytes) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.free(mat_mt_ptr);
                return Err(e);
            }
        };
        let active_ptr = match gpu.alloc(4) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.free(mat_mt_ptr);
                let _ = gpu.free(mat_minv_ptr);
                return Err(e);
            }
        };
        let mut eye = vec![0.0f32; elems];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        let res = (|| -> Result<()> {
            gpu.copy_h2d(f32_bytes(&eye), mat_mt_ptr)?;
            gpu.copy_h2d(f32_bytes(&eye), mat_minv_ptr)?;
            gpu.copy_h2d(i32_bytes(&0), active_ptr)?;
            Ok(())
        })();
        if let Err(e) = res {
            let _ = gpu.free(mat_mt_ptr);
            let _ = gpu.free(mat_minv_ptr);
            let _ = gpu.free(active_ptr);
            return Err(e);
        }
        Ok(Self {
            config,
            mat_mt_ptr,
            mat_minv_ptr,
            active_ptr,
        })
    }

    pub fn activate_from_covariance(
        &self,
        gpu: &dyn spark_runtime::gpu::GpuBackend,
        cov: &[f32],
    ) -> Result<()> {
        let (mt, minv) =
            compute_whitening_gauge_pair(cov, self.config.d_nope as usize, self.config.reg_eps)?;
        gpu.copy_h2d(f32_bytes(&mt), self.mat_mt_ptr)?;
        gpu.copy_h2d(f32_bytes(&minv), self.mat_minv_ptr)?;
        gpu.copy_h2d(i32_bytes(&1), self.active_ptr)?;
        Ok(())
    }

    pub fn launch_apply_q(
        &self,
        gpu: &dyn spark_runtime::gpu::GpuBackend,
        kernel: spark_runtime::gpu::KernelHandle,
        q_ptr: spark_runtime::gpu::DevicePtr,
        total_q_heads: u32,
        head_dim: u32,
        stream: u64,
    ) -> Result<()> {
        if kernel.0 == 0 || total_q_heads == 0 {
            return Ok(());
        }
        if self.config.nope_offset + self.config.d_nope > head_dim {
            return Ok(());
        }
        spark_runtime::kernel_args::KernelLaunch::new(gpu, kernel)
            .grid([total_q_heads, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(q_ptr)
            .arg_u32(head_dim)
            .arg_u32(self.config.d_nope)
            .arg_u32(self.config.nope_offset)
            .arg_ptr(self.mat_mt_ptr)
            .arg_ptr(self.active_ptr)
            .launch(stream)
    }

    pub fn launch_apply_k(
        &self,
        gpu: &dyn spark_runtime::gpu::GpuBackend,
        kernel: spark_runtime::gpu::KernelHandle,
        k_ptr: spark_runtime::gpu::DevicePtr,
        total_kv_heads: u32,
        head_dim: u32,
        stream: u64,
    ) -> Result<()> {
        if kernel.0 == 0 || total_kv_heads == 0 {
            return Ok(());
        }
        if self.config.nope_offset + self.config.d_nope > head_dim {
            return Ok(());
        }
        spark_runtime::kernel_args::KernelLaunch::new(gpu, kernel)
            .grid([total_kv_heads, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(k_ptr)
            .arg_u32(head_dim)
            .arg_u32(self.config.d_nope)
            .arg_u32(self.config.nope_offset)
            .arg_ptr(self.mat_minv_ptr)
            .arg_ptr(self.active_ptr)
            .launch(stream)
    }
}

#[cfg(test)]
mod gl_tests {
    use super::*;

    #[test]
    fn whitening_gauge_pair_preserves_inner_product_to_fp32_precision() {
        let d = 4usize;
        // Correlated SPD covariance matrix.
        let mut cov = vec![
            4.0f32, 1.5, 0.5, 0.2, //
            1.5, 2.0, 0.4, 0.1, //
            0.5, 0.4, 1.5, 0.3, //
            0.2, 0.1, 0.3, 0.8,
        ];
        // Symmetrize exact.
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] = cov[j * d + i];
            }
        }
        let (mt, minv) = compute_whitening_gauge_pair(&cov, d, 1e-4).unwrap();
        let q = [0.7f32, -1.2, 0.3, 2.1];
        let k = [-0.5f32, 0.8, 1.9, -0.4];
        let mut q_prime = [0.0f32; 4];
        let mut k_prime = [0.0f32; 4];
        for r in 0..d {
            for c in 0..d {
                q_prime[r] += mt[r * d + c] * q[c];
                k_prime[r] += minv[r * d + c] * k[c];
            }
        }
        let orig_dot: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
        let xform_dot: f32 = q_prime.iter().zip(k_prime.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (orig_dot - xform_dot).abs() < 1e-5,
            "{orig_dot} vs {xform_dot}"
        );
    }
}
