// SPDX-License-Identifier: AGPL-3.0-only

#![deny(clippy::all)]
// Kernel-launch helpers and trait-impl wide signatures legitimately exceed
// clippy's 7-argument default. The same goes for the indexing-loop patterns
// that mirror the kernel grids we dispatch.
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]
// Some FP/integer special-case branches return the same value but have
// distinct semantic meanings (NaN vs zero, etc.). Audit shows these are
// intentional.
#![allow(clippy::if_same_then_else)]
// The HSS / disk-spill plumbing threads `Vec<u32>` through trait methods so
// callers can grow them in place; converting to slices breaks the contract.
#![allow(clippy::ptr_arg)]
// HF safetensors index tuples are wide on purpose.
#![allow(clippy::type_complexity)]

pub use atlas_quant;

mod device_allocations;
pub mod dflash_sampling;
pub mod direction_vector;
pub mod engine;
pub mod factory;
pub mod forward;
pub mod full_profile;
pub mod gatesight;
mod gpu_lifetime;
pub mod layer;
pub mod layer_skip_self_verify;
pub mod layers;
pub mod loop_adapter;
pub mod memlean;
pub mod mistral_loader;
pub mod model;
pub mod precision_schedule;
pub mod preflight;
pub mod quant_format;
pub mod qwen4_batch_policy;
pub(crate) mod qwen4_native_selectors;
pub(crate) mod source_pins;
pub mod speculative;
pub mod speculative_quant_verify;
pub mod speculative_self;
pub mod tp_shard;
pub mod traits;
pub mod vision_preprocess;
pub mod weight_loader;
pub mod weight_map;

pub use crate::model::trait_impl::device_topk::{
    HOST_POLICY_FALLBACK_TOKEN, PackedRejectionWord, REJECTION_BONUS_Q_ROW_IDX, REJECTION_MAX_ROWS,
    REJECTION_NO_MASK_TOKEN, REJECTION_Q_ROW_CAP, REJECTION_Q_STRIDE, RejectionVerifyRowSpec,
};

/// Whether `spark-model` can execute 16-bit chunked GDN prefill (`2 B/elem`
/// `ssm_conv_out_f32` staging), either via compiled FlashInfer GDN AOT objects
/// (`cfg(atlas_fi_gdn)`) or the clean-room native Tensor-Core Chunk-WY GDN kernel.
pub fn qwen4_fi_gdn_compiled() -> bool {
    cfg!(atlas_fi_gdn) || layers::qwen3_ssm::native_tc_gdn_enabled()
}

/// RAII guard for [`cuda_default_stream_test_lock`].
///
/// Passed by reference to live-CUDA test helpers so Rust's type system proves
/// the caller holds the process-wide default-stream lock across the entire test.
#[cfg(all(test, feature = "cuda"))]
pub(crate) struct CudaDefaultStreamTestGuard(
    #[allow(dead_code)] parking_lot::MutexGuard<'static, ()>,
);

/// Process-wide mutex serializing live CUDA unit tests inside `spark-model`.
///
/// CUDA graph capture on the legacy default stream (stream 0) puts stream 0
/// into capture mode process-wide; concurrent test threads calling
/// `cuStreamSynchronize(0)` or default-stream launches fail with
/// `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)` and invalidate the active
/// capture with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED (901)`. Every live
/// CUDA test in `crates/spark-model/src/` acquires this guard before creating
/// an `AtlasCudaBackend` and holds it for the entire test body.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn cuda_default_stream_test_lock() -> CudaDefaultStreamTestGuard {
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    CudaDefaultStreamTestGuard(LOCK.lock())
}

#[cfg(test)]
mod cuda_test_lock_contract_tests {
    use std::path::{Path, PathBuf};

    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
            .map(|r| r.expect("dir entry"))
            .collect();
        entries.sort_by_key(|e| e.path());
        for entry in entries {
            let path = entry.path();
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn strip_line_comment(line: &str) -> &str {
        line.split("//").next().unwrap_or(line)
    }

    /// Every `AtlasCudaBackend::new` call under `crates/spark-model/src/` must
    /// either live inside a `#[test]` that acquires `cuda_default_stream_test_lock()`
    /// before constructing the backend, or inside a helper that requires
    /// `&CudaDefaultStreamTestGuard` so every caller holds the lock for the full test.
    #[test]
    fn all_spark_model_cuda_tests_hold_default_stream_lock() {
        let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let self_path = src_root.join("lib.rs");
        let mut files = Vec::new();
        collect_rs_files(&src_root, &mut files);

        let mut direct_test_sites = 0usize;
        let mut guarded_helper_sites = 0usize;
        let mut violations = Vec::new();

        for path in files {
            if path == self_path {
                continue;
            }
            let src = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            if !src.contains("AtlasCudaBackend::new") {
                continue;
            }
            let lines: Vec<&str> = src.lines().collect();
            for (idx, line) in lines.iter().enumerate() {
                let code = strip_line_comment(line);
                if !code.contains("AtlasCudaBackend::new") {
                    continue;
                }

                // Scan backward to the nearest enclosing `fn <name>(` declaration.
                let mut fn_idx = None;
                for j in (0..=idx).rev() {
                    let trimmed = strip_line_comment(lines[j]).trim_start();
                    if trimmed.starts_with("fn ")
                        || trimmed.starts_with("pub fn ")
                        || trimmed.starts_with("pub(crate) fn ")
                        || trimmed.starts_with("async fn ")
                    {
                        fn_idx = Some(j);
                        break;
                    }
                }
                let Some(fn_start) = fn_idx else {
                    violations.push(format!(
                        "{}:{}: AtlasCudaBackend::new outside any fn",
                        path.display(),
                        idx + 1
                    ));
                    continue;
                };

                // Collect attributes immediately above `fn_start`.
                let attr_lo = fn_start.saturating_sub(10);
                let attr_window = lines[attr_lo..fn_start].join("\n");
                let is_test_fn = attr_window.contains("#[test]");

                // Collect signature + body up to `AtlasCudaBackend::new`.
                let pre_body = lines[fn_start..=idx]
                    .iter()
                    .map(|l| strip_line_comment(l))
                    .collect::<Vec<_>>()
                    .join("\n");

                if is_test_fn {
                    direct_test_sites += 1;
                    if !pre_body.contains("cuda_default_stream_test_lock()") {
                        violations.push(format!(
                            "{}:{} ({}): #[test] calls AtlasCudaBackend::new without acquiring cuda_default_stream_test_lock() first",
                            path.display(),
                            idx + 1,
                            lines[fn_start].trim(),
                        ));
                    }
                } else {
                    guarded_helper_sites += 1;
                    // Helper signature must take `CudaDefaultStreamTestGuard` by reference
                    // so the caller holds the guard across the full test body.
                    let sig_end = (fn_start + 6).min(idx + 1);
                    let sig = lines[fn_start..sig_end]
                        .iter()
                        .map(|l| strip_line_comment(l))
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !sig.contains("CudaDefaultStreamTestGuard") {
                        violations.push(format!(
                            "{}:{} ({}): helper calls AtlasCudaBackend::new without taking &CudaDefaultStreamTestGuard",
                            path.display(),
                            idx + 1,
                            lines[fn_start].trim(),
                        ));
                    }
                }
            }
        }

        assert!(
            violations.is_empty(),
            "Found unlocked live-CUDA test sites in crates/spark-model/src/:\n{}",
            violations.join("\n")
        );
        assert!(
            direct_test_sites >= 22,
            "anti-vacuity: expected >= 22 direct CUDA test sites, found {direct_test_sites}"
        );
        assert!(
            guarded_helper_sites >= 3,
            "anti-vacuity: expected >= 3 guarded CUDA helper sites, found {guarded_helper_sites}"
        );
    }
}
