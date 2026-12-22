// SPDX-License-Identifier: AGPL-3.0-only

//! `ATLAS_QWEN4_LMHEAD_BF16=1`: opt-in LM-head implementation/precision
//! control for qwen4_exp (default-off diagnostic).
//!
//! Absent or `0` defers to `ModelConfig::skip_lm_head_quantization`, so every
//! model keeps today's head. With the selector set, a qwen4_exp target keeps
//! the checkpoint's BF16 `lm_head.weight` (no runtime NVFP4 copy, no
//! per-tensor scale2) and the target head takes its existing dense branch
//! (`impl_a3.rs` `lm_head` / `lm_head_batched`), which also changes the GEMV
//! arithmetic and reduction order. The control is qualified only for the
//! fixed C1, no-speculation, no-n-gram recipe. The refusals below cover the
//! routes this factory can see; n-gram drafting and batch width are decided
//! outside it and are not covered here.

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::{WeightDtype, WeightStore};

pub(crate) const QWEN4_LMHEAD_BF16_ENV: &str = "ATLAS_QWEN4_LMHEAD_BF16";
/// Optional EYM spectral spike tensors (`Theorem #2`) on LM head.
pub(crate) const LM_HEAD_SPIKE_U: &str = "lm_head.spike_u";
pub(crate) const LM_HEAD_SPIKE_VT: &str = "lm_head.spike_vt";
/// Optional Kronecker peel correction tensors (`Theorem #19`) on LM head.
pub(crate) const LM_HEAD_KRON_A: &str = "lm_head.kron_a";
pub(crate) const LM_HEAD_KRON_B: &str = "lm_head.kron_b";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LmHeadPrecision {
    Nvfp4,
    Bf16,
}

/// Every input the rule reads, captured once so the rule itself is pure.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LmHeadInputs {
    pub(crate) is_qwen4: bool,
    /// `ModelConfig::skip_lm_head_quantization()` (MLA, dense gemma4).
    pub(crate) skip_quant: bool,
    pub(crate) use_native_mtp: bool,
    pub(crate) has_dflash: bool,
    pub(crate) self_speculative: bool,
    /// `ATLAS_QWEN4_NATIVE_BATCH=1`: native C2-C32 decode asserts NVFP4.
    pub(crate) native_batch: bool,
    /// `ATLAS_LM_HEAD_TC=1` / `ATLAS_LM_HEAD_T=1` / `ATLAS_DECODE_TC_PARITY=1`:
    /// transposed-NVFP4 routes that go inert without an NVFP4 head.
    pub(crate) lm_head_tc: bool,
    pub(crate) lm_head_t: bool,
    pub(crate) decode_tc_parity: bool,
    /// `ATLAS_GEMMA4_FP32_LMHEAD`: would also change the logits dtype.
    pub(crate) fp32_logits: bool,
    /// `ATLAS_TARGET_LMHEAD_VOCAB` present with any value other than `0`
    /// (after trim; empty or unparsable values also refuse): verify-only cap.
    pub(crate) verify_vocab_cap: bool,
}

/// Kept for the module's tests; the live read goes through
/// `qwen4_native_selectors`, which applies the same 0/1 rule.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn parse_selector(raw: Option<&str>) -> Result<bool> {
    match raw {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => bail!("{QWEN4_LMHEAD_BF16_ENV} must be exactly 0 or 1"),
    }
}

pub(crate) fn decide_lm_head_precision(
    selected: bool,
    inputs: LmHeadInputs,
) -> Result<LmHeadPrecision> {
    if !selected {
        return Ok(if inputs.skip_quant {
            LmHeadPrecision::Bf16
        } else {
            LmHeadPrecision::Nvfp4
        });
    }
    if !inputs.is_qwen4 {
        bail!("{QWEN4_LMHEAD_BF16_ENV}=1 is a qwen4_exp control; unset it for this model");
    }
    let refusals = [
        (
            inputs.use_native_mtp,
            "native/legacy MTP shares the NVFP4 LM head; disable speculation",
        ),
        (
            inputs.has_dflash,
            "DFlash is not qualified with a BF16 target head (conservative refusal); drop --dflash",
        ),
        (
            inputs.self_speculative,
            "self-speculative verify is not qualified on a BF16 LM head",
        ),
        (
            inputs.native_batch,
            "native Qwen4 batch decode requires an NVFP4 LM head; unset ATLAS_QWEN4_NATIVE_BATCH",
        ),
        (
            inputs.lm_head_tc,
            "ATLAS_LM_HEAD_TC routes need the NVFP4-T head; unset it",
        ),
        (
            inputs.lm_head_t,
            "ATLAS_LM_HEAD_T builds from the NVFP4 head; unset it",
        ),
        (
            inputs.decode_tc_parity,
            "ATLAS_DECODE_TC_PARITY needs the NVFP4-T head; unset it",
        ),
        (
            inputs.fp32_logits,
            "keep BF16 logits so the head weights are the only variable; unset ATLAS_GEMMA4_FP32_LMHEAD",
        ),
        (
            inputs.verify_vocab_cap,
            "verify-side vocab truncation is not part of this control; unset ATLAS_TARGET_LMHEAD_VOCAB",
        ),
    ];
    if let Some((_, reason)) = refusals.iter().find(|(blocked, _)| *blocked) {
        bail!("{QWEN4_LMHEAD_BF16_ENV}=1 refused: {reason}");
    }
    Ok(LmHeadPrecision::Bf16)
}

/// The checkpoint head as the `WeightStore` holds it. `dtype` is the stored
/// safetensors dtype (`weights/loader/load_fns.rs:76,160`,
/// `fast_weights/header.rs:118-130`), recorded before any loader runs.
/// `loaded_ptr` is what `load_lm_head` returned. The BF16 branch is a pointer
/// alias (`qwen35_mixed_precision.rs:111`, `dense()`); the FP8 (:72-75) and
/// ModelOpt NVFP4 (:76-103) branches return a fresh dequantized allocation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StoredHead<'a> {
    pub(crate) dtype: WeightDtype,
    pub(crate) shape: &'a [usize],
    pub(crate) stored_ptr: u64,
    pub(crate) loaded_ptr: u64,
}

/// The control is only meaningful for a head that is BF16 *in the
/// checkpoint*. A shape-compatible FP8 or packed head would otherwise pass
/// as a dequantized BF16 copy.
pub(crate) fn validate_stored_bf16_head(
    key: &str,
    head: StoredHead<'_>,
    vocab: usize,
    hidden: usize,
) -> Result<()> {
    ensure!(
        head.dtype == WeightDtype::BF16,
        "{QWEN4_LMHEAD_BF16_ENV}=1 refused: {key} is stored as {:?}, not BF16; \
         a dequantized head is not a BF16 control",
        head.dtype
    );
    ensure!(
        head.loaded_ptr == head.stored_ptr,
        "{QWEN4_LMHEAD_BF16_ENV}=1 refused: the loaded head is not the stored {key} tensor"
    );
    ensure!(
        head.shape.len() == 2 && head.shape[0] >= vocab && head.shape[1] == hidden,
        "{QWEN4_LMHEAD_BF16_ENV}=1 refused: {key} shape {:?} does not cover vocab {vocab} x hidden {hidden}",
        head.shape
    );
    ensure!(
        head.loaded_ptr != 0 && head.loaded_ptr.is_multiple_of(16),
        "{QWEN4_LMHEAD_BF16_ENV}=1 refused: {key} is not 16-byte aligned for dense_gemv_bf16"
    );
    Ok(())
}

fn env_is_one(name: &str) -> bool {
    std::env::var(name).ok().as_deref() == Some("1")
}

/// Reads the selector first and touches no other variable unless it is set,
/// so the default path is the unmodified `skip_lm_head_quantization` answer.
pub(crate) fn lm_head_precision_from_env(
    is_qwen4: bool,
    skip_quant: bool,
    use_native_mtp: bool,
    has_dflash: bool,
    self_speculative: bool,
) -> Result<LmHeadPrecision> {
    // Routed through `qwen4_native_selectors`: `ATLAS_QWEN4_DENSE_NATIVE=1`
    // implies this control unless the env is explicitly `0`.
    let selected =
        crate::qwen4_native_selectors::selected(crate::qwen4_native_selectors::Knob::LmHead)?;
    let mut inputs = LmHeadInputs {
        is_qwen4,
        skip_quant,
        ..LmHeadInputs::default()
    };
    if selected {
        inputs = LmHeadInputs {
            use_native_mtp,
            has_dflash,
            self_speculative,
            native_batch: env_is_one("ATLAS_QWEN4_NATIVE_BATCH"),
            lm_head_tc: env_is_one("ATLAS_LM_HEAD_TC"),
            lm_head_t: env_is_one("ATLAS_LM_HEAD_T"),
            decode_tc_parity: env_is_one("ATLAS_DECODE_TC_PARITY"),
            fp32_logits: matches!(
                std::env::var("ATLAS_GEMMA4_FP32_LMHEAD").ok().as_deref(),
                Some("1") | Some("true")
            ),
            verify_vocab_cap: std::env::var("ATLAS_TARGET_LMHEAD_VOCAB")
                .ok()
                .is_some_and(|raw| raw.trim() != "0"),
            ..inputs
        };
    }
    decide_lm_head_precision(selected, inputs)
}

/// Optional EYM spectral spike (`Theorem #2`) and Kronecker peel (`Theorem #19`)
/// BF16 low-rank residual hooks on `lm_head`. Absent tensors yield `Ok(None)`
/// with zero runtime overhead.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LmHeadPeelHook {
    pub(crate) spike_u: Option<(DevicePtr, DevicePtr, usize)>,
    pub(crate) kron_ab: Option<(DevicePtr, DevicePtr, usize, usize, usize, usize)>,
    eym_vt_k: KernelHandle,
    eym_u_add_k: KernelHandle,
    kron_s1_k: KernelHandle,
    kron_s2_add_k: KernelHandle,
}

impl LmHeadPeelHook {
    pub(crate) fn from_store(
        store: &WeightStore,
        vocab: usize,
        hidden: usize,
        gpu: &dyn GpuBackend,
    ) -> Result<Option<Self>> {
        let has_spike = store.contains(LM_HEAD_SPIKE_U) || store.contains(LM_HEAD_SPIKE_VT);
        let has_kron = store.contains(LM_HEAD_KRON_A) || store.contains(LM_HEAD_KRON_B);
        if !has_spike && !has_kron {
            return Ok(None);
        }

        let spike_u = if has_spike {
            let u = store.get(LM_HEAD_SPIKE_U)?;
            let vt = store.get(LM_HEAD_SPIKE_VT)?;
            ensure!(
                u.dtype == WeightDtype::BF16 && !u.ptr.is_null(),
                "{LM_HEAD_SPIKE_U} must be non-null BF16, got dtype={:?}, null={}",
                u.dtype,
                u.ptr.is_null()
            );
            ensure!(
                vt.dtype == WeightDtype::BF16 && !vt.ptr.is_null(),
                "{LM_HEAD_SPIKE_VT} must be non-null BF16, got dtype={:?}, null={}",
                vt.dtype,
                vt.ptr.is_null()
            );
            ensure!(
                u.shape.len() == 2
                    && vt.shape.len() == 2
                    && u.shape[0] == vocab
                    && vt.shape[1] == hidden,
                "invalid LM head spike shapes: u={:?}, vt={:?}, expected [{vocab}, R] & [R, {hidden}]",
                u.shape,
                vt.shape
            );
            let rank = u.shape[1];
            ensure!(
                rank > 0 && rank <= 64 && vt.shape[0] == rank,
                "invalid spike rank {rank}"
            );
            Some((u.ptr, vt.ptr, rank))
        } else {
            None
        };

        let kron_ab = if has_kron {
            let a = store.get(LM_HEAD_KRON_A)?;
            let b = store.get(LM_HEAD_KRON_B)?;
            ensure!(
                a.dtype == WeightDtype::BF16 && !a.ptr.is_null(),
                "{LM_HEAD_KRON_A} must be non-null BF16, got dtype={:?}, null={}",
                a.dtype,
                a.ptr.is_null()
            );
            ensure!(
                b.dtype == WeightDtype::BF16 && !b.ptr.is_null(),
                "{LM_HEAD_KRON_B} must be non-null BF16, got dtype={:?}, null={}",
                b.dtype,
                b.ptr.is_null()
            );
            ensure!(
                a.shape.len() == 2 && b.shape.len() == 2,
                "invalid Kronecker peel tensor ranks: a={:?}, b={:?}",
                a.shape,
                b.shape
            );
            let (m1, n1) = (a.shape[0], a.shape[1]);
            let (m2, n2) = (b.shape[0], b.shape[1]);
            let kron_vocab = m1
                .checked_mul(m2)
                .context("Kronecker peel m1 * m2 overflow")?;
            let kron_hidden = n1
                .checked_mul(n2)
                .context("Kronecker peel n1 * n2 overflow")?;
            let kron_tmp = n1
                .checked_mul(m2)
                .context("Kronecker peel n1 * m2 overflow")?;
            ensure!(
                kron_vocab == vocab && kron_hidden == hidden && kron_tmp > 0 && kron_tmp <= 4096,
                "invalid Kronecker dims ({m1}x{n1})x({m2}x{n2}) for [{vocab}, {hidden}]"
            );
            Some((a.ptr, b.ptr, m1, n1, m2, n2))
        } else {
            None
        };

        let eym_vt_k = if spike_u.is_some() {
            gpu.kernel("eym_spike_gemm", "eym_spike_vt_proj_bf16")?
        } else {
            KernelHandle(0)
        };
        let eym_u_add_k = if spike_u.is_some() {
            gpu.kernel("eym_spike_gemm", "eym_spike_u_add_bf16")?
        } else {
            KernelHandle(0)
        };
        let kron_s1_k = if kron_ab.is_some() {
            gpu.kernel("kronecker_peel_gemm", "kronecker_peel_stage1_bf16")?
        } else {
            KernelHandle(0)
        };
        let kron_s2_add_k = if kron_ab.is_some() {
            gpu.kernel("kronecker_peel_gemm", "kronecker_peel_stage2_add_bf16")?
        } else {
            KernelHandle(0)
        };

        Ok(Some(Self {
            spike_u,
            kron_ab,
            eym_vt_k,
            eym_u_add_k,
            kron_s1_k,
            kron_s2_add_k,
        }))
    }

    /// Launches EYM spike (`U @ (V^T @ X)`) and/or Kronecker (`(A kron B) @ X`)
    /// additive BF16 residual corrections into logits `y`.
    pub(crate) fn dispatch_add_peel(
        &self,
        gpu: &dyn GpuBackend,
        x: DevicePtr,
        y: DevicePtr,
        tmp_f32: DevicePtr,
        m: u32,
        vocab: u32,
        hidden: u32,
        stream: u64,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if let Some((u_ptr, vt_ptr, rank)) = self.spike_u {
            let r_u32 = u32::try_from(rank)?;
            KernelLaunch::new(gpu, self.eym_vt_k)
                .grid([r_u32, m, 1])
                .block([256, 1, 1])
                .arg_ptr(x)
                .arg_ptr(vt_ptr)
                .arg_ptr(tmp_f32)
                .arg_u32(m)
                .arg_u32(hidden)
                .arg_u32(r_u32)
                .launch(stream)?;
            KernelLaunch::new(gpu, self.eym_u_add_k)
                .grid([vocab.div_ceil(256), m, 1])
                .block([256, 1, 1])
                .arg_ptr(tmp_f32)
                .arg_ptr(u_ptr)
                .arg_ptr(y)
                .arg_u32(m)
                .arg_u32(vocab)
                .arg_u32(r_u32)
                .arg_f32(1.0)
                .launch(stream)?;
        }
        if let Some((a_ptr, b_ptr, m1, n1, m2, n2)) = self.kron_ab {
            let (m1_u, n1_u, m2_u, n2_u) = (
                u32::try_from(m1)?,
                u32::try_from(n1)?,
                u32::try_from(m2)?,
                u32::try_from(n2)?,
            );
            let s1_grid_x = n1_u
                .checked_mul(m2_u)
                .context("Kronecker peel stage1 grid overflow")?;
            KernelLaunch::new(gpu, self.kron_s1_k)
                .grid([s1_grid_x, m, 1])
                .block([128, 1, 1])
                .arg_ptr(x)
                .arg_ptr(b_ptr)
                .arg_ptr(tmp_f32)
                .arg_u32(m)
                .arg_u32(n1_u)
                .arg_u32(m2_u)
                .arg_u32(n2_u)
                .launch(stream)?;
            KernelLaunch::new(gpu, self.kron_s2_add_k)
                .grid([vocab.div_ceil(256), m, 1])
                .block([256, 1, 1])
                .arg_ptr(tmp_f32)
                .arg_ptr(a_ptr)
                .arg_ptr(y)
                .arg_u32(m)
                .arg_u32(m1_u)
                .arg_u32(n1_u)
                .arg_u32(m2_u)
                .arg_f32(1.0)
                .launch(stream)?;
        }
        Ok(())
    }

    /// Minimum FP32 scratch elements per row required by `tmp_f32` in [`Self::dispatch_add_peel`].
    #[must_use]
    pub(crate) fn min_tmp_f32_elems(&self) -> usize {
        let spike_r = self.spike_u.map_or(0, |(_, _, r)| r);
        let kron_tmp = self
            .kron_ab
            .and_then(|(_, _, _, n1, m2, _)| n1.checked_mul(m2))
            .unwrap_or(0);
        spike_r.max(kron_tmp)
    }
}

/// Plans row chunks `(row_offset, chunk_len)` for `LmHeadPeelHook` so `tmp_f32`
/// never exceeds `ws_bytes`, failing closed on overflow or sub-row workspace.
pub(crate) fn plan_lm_head_peel_chunks(
    ws_bytes: usize,
    per_row_elems: usize,
    num_tokens: u32,
) -> Result<Vec<(u32, u32)>> {
    if num_tokens == 0 {
        return Ok(Vec::new());
    }
    let per_row_bytes = per_row_elems
        .checked_mul(std::mem::size_of::<f32>())
        .context("LmHeadPeelHook row temp byte overflow")?;
    ensure!(
        per_row_bytes > 0,
        "LmHeadPeelHook per_row_elems must be positive"
    );
    let max_chunk_rows = ws_bytes / per_row_bytes;
    ensure!(
        max_chunk_rows > 0,
        "splitk_workspace ({ws_bytes} B) smaller than single-row LmHeadPeelHook requirement ({per_row_bytes} B)"
    );
    let max_chunk_u32 = u32::try_from(max_chunk_rows).unwrap_or(u32::MAX);
    let mut plan = Vec::new();
    let mut row_off = 0u32;
    while row_off < num_tokens {
        let chunk = (num_tokens - row_off).min(max_chunk_u32);
        plan.push((row_off, chunk));
        row_off += chunk;
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::{
        LmHeadInputs, LmHeadPrecision, StoredHead, WeightDtype, decide_lm_head_precision,
        parse_selector, validate_stored_bf16_head,
    };

    const SHAPE: [usize; 2] = [248_320, 2_560];

    fn stored(dtype: WeightDtype) -> StoredHead<'static> {
        StoredHead {
            dtype,
            shape: &SHAPE,
            stored_ptr: 0x1000,
            loaded_ptr: 0x1000,
        }
    }

    #[test]
    fn stored_head_must_be_checkpoint_bf16_alias() {
        let check = |head| validate_stored_bf16_head("lm_head.weight", head, 248_077, 2_560);
        assert!(check(stored(WeightDtype::BF16)).is_ok());
        for dtype in [
            WeightDtype::FP8E4M3,
            WeightDtype::UInt8,
            WeightDtype::FP32,
            WeightDtype::FP8E8M0,
        ] {
            assert!(check(stored(dtype)).is_err(), "{dtype:?}");
        }
        let dequantized = StoredHead {
            loaded_ptr: 0x2000,
            ..stored(WeightDtype::BF16)
        };
        assert!(check(dequantized).is_err());
        let short = StoredHead {
            shape: &[248_000, 2_560],
            ..stored(WeightDtype::BF16)
        };
        assert!(check(short).is_err());
        let misaligned = StoredHead {
            stored_ptr: 0x1008,
            loaded_ptr: 0x1008,
            ..stored(WeightDtype::BF16)
        };
        assert!(check(misaligned).is_err());
    }

    fn qwen4() -> LmHeadInputs {
        LmHeadInputs {
            is_qwen4: true,
            ..LmHeadInputs::default()
        }
    }

    #[test]
    fn default_defers_to_skip_lm_head_quantization() {
        for skip_quant in [false, true] {
            for is_qwen4 in [false, true] {
                let inputs = LmHeadInputs {
                    is_qwen4,
                    skip_quant,
                    use_native_mtp: true,
                    native_batch: true,
                    ..LmHeadInputs::default()
                };
                let want = if skip_quant {
                    LmHeadPrecision::Bf16
                } else {
                    LmHeadPrecision::Nvfp4
                };
                assert_eq!(decide_lm_head_precision(false, inputs).unwrap(), want);
            }
        }
    }

    #[test]
    fn selector_parse_is_exact() {
        assert!(!parse_selector(None).unwrap());
        assert!(!parse_selector(Some("0")).unwrap());
        assert!(parse_selector(Some("1")).unwrap());
        for bad in ["", "true", "01", " 1"] {
            assert!(parse_selector(Some(bad)).is_err());
        }
    }

    #[test]
    fn plain_qwen4_selects_bf16() {
        assert_eq!(
            decide_lm_head_precision(true, qwen4()).unwrap(),
            LmHeadPrecision::Bf16
        );
    }

    #[test]
    fn selector_refuses_other_models_and_nvfp4_only_consumers() {
        assert!(decide_lm_head_precision(true, LmHeadInputs::default()).is_err());
        let blocked = [
            LmHeadInputs {
                use_native_mtp: true,
                ..qwen4()
            },
            LmHeadInputs {
                has_dflash: true,
                ..qwen4()
            },
            LmHeadInputs {
                self_speculative: true,
                ..qwen4()
            },
            LmHeadInputs {
                native_batch: true,
                ..qwen4()
            },
            LmHeadInputs {
                lm_head_tc: true,
                ..qwen4()
            },
            LmHeadInputs {
                lm_head_t: true,
                ..qwen4()
            },
            LmHeadInputs {
                decode_tc_parity: true,
                ..qwen4()
            },
            LmHeadInputs {
                fp32_logits: true,
                ..qwen4()
            },
            LmHeadInputs {
                verify_vocab_cap: true,
                ..qwen4()
            },
        ];
        for inputs in blocked {
            assert!(
                decide_lm_head_precision(true, inputs).is_err(),
                "{inputs:?}"
            );
        }
    }

    #[test]
    fn lm_head_peel_hook_validates_checked_dims_and_absent_tensors() {
        use super::{
            LM_HEAD_KRON_A, LM_HEAD_KRON_B, LM_HEAD_SPIKE_U, LM_HEAD_SPIKE_VT, LmHeadPeelHook,
        };
        use spark_runtime::gpu::GpuBackend;
        use spark_runtime::gpu::mock::MockGpuBackend;
        use spark_runtime::weights::{WeightStore, WeightTensor};
        use std::collections::HashMap;

        let gpu = MockGpuBackend::new();
        let empty = WeightStore::empty();
        assert!(
            LmHeadPeelHook::from_store(&empty, 128, 64, &gpu)
                .unwrap()
                .is_none()
        );

        let ptr = gpu.alloc(256).unwrap();
        let mut overflow_map = HashMap::new();
        overflow_map.insert(
            LM_HEAD_KRON_A.to_string(),
            WeightTensor {
                ptr,
                shape: vec![usize::MAX, 2],
                dtype: WeightDtype::BF16,
            },
        );
        overflow_map.insert(
            LM_HEAD_KRON_B.to_string(),
            WeightTensor {
                ptr,
                shape: vec![2, 32],
                dtype: WeightDtype::BF16,
            },
        );
        let overflow_store = WeightStore::from_map(overflow_map);
        assert!(LmHeadPeelHook::from_store(&overflow_store, 128, 64, &gpu).is_err());

        let mut bad_spike_map = HashMap::new();
        bad_spike_map.insert(
            LM_HEAD_SPIKE_U.to_string(),
            WeightTensor {
                ptr,
                shape: vec![128, 65],
                dtype: WeightDtype::BF16,
            },
        );
        bad_spike_map.insert(
            LM_HEAD_SPIKE_VT.to_string(),
            WeightTensor {
                ptr,
                shape: vec![65, 64],
                dtype: WeightDtype::BF16,
            },
        );
        let bad_spike = WeightStore::from_map(bad_spike_map);
        assert!(LmHeadPeelHook::from_store(&bad_spike, 128, 64, &gpu).is_err());

        let mut ok_map = HashMap::new();
        ok_map.insert(
            LM_HEAD_SPIKE_U.to_string(),
            WeightTensor {
                ptr,
                shape: vec![128, 8],
                dtype: WeightDtype::BF16,
            },
        );
        ok_map.insert(
            LM_HEAD_SPIKE_VT.to_string(),
            WeightTensor {
                ptr,
                shape: vec![8, 64],
                dtype: WeightDtype::BF16,
            },
        );
        ok_map.insert(
            LM_HEAD_KRON_A.to_string(),
            WeightTensor {
                ptr,
                shape: vec![16, 4],
                dtype: WeightDtype::BF16,
            },
        );
        ok_map.insert(
            LM_HEAD_KRON_B.to_string(),
            WeightTensor {
                ptr,
                shape: vec![8, 16],
                dtype: WeightDtype::BF16,
            },
        );
        let ok_store = WeightStore::from_map(ok_map);
        let hook = LmHeadPeelHook::from_store(&ok_store, 128, 64, &gpu)
            .unwrap()
            .expect("hook present");
        assert_eq!(hook.min_tmp_f32_elems(), 32);
        hook.dispatch_add_peel(&gpu, ptr, ptr, ptr, 0, 128, 64, 0)
            .unwrap();
        hook.dispatch_add_peel(&gpu, ptr, ptr, ptr, 1, 128, 64, 0)
            .unwrap();
        gpu.free(ptr).unwrap();
    }

    #[test]
    fn peel_chunk_planner_chunks_small_workspaces_and_fails_closed() {
        use super::plan_lm_head_peel_chunks;

        assert!(plan_lm_head_peel_chunks(0, 32, 0).unwrap().is_empty());
        assert!(plan_lm_head_peel_chunks(127, 32, 1).is_err());
        assert!(plan_lm_head_peel_chunks(4096, usize::MAX, 1).is_err());
        assert!(plan_lm_head_peel_chunks(4096, 0, 1).is_err());

        // 128 bytes per row -> 300 bytes fits 2 rows per chunk -> 5 rows = [2, 2, 1].
        let chunks = plan_lm_head_peel_chunks(300, 32, 5).unwrap();
        assert_eq!(chunks, vec![(0, 2), (2, 2), (4, 1)]);
    }

    #[test]
    fn lm_head_peel_hook_rejects_non_bf16_and_null_tensors() {
        use super::{
            LM_HEAD_KRON_A, LM_HEAD_KRON_B, LM_HEAD_SPIKE_U, LM_HEAD_SPIKE_VT, LmHeadPeelHook,
        };
        use spark_runtime::gpu::mock::MockGpuBackend;
        use spark_runtime::gpu::{DevicePtr, GpuBackend};
        use spark_runtime::weights::{WeightStore, WeightTensor};
        use std::collections::HashMap;

        let gpu = MockGpuBackend::new();
        let ptr = gpu.alloc(256).unwrap();

        let base_map = || -> HashMap<String, WeightTensor> {
            let mut m = HashMap::new();
            m.insert(
                LM_HEAD_SPIKE_U.to_string(),
                WeightTensor {
                    ptr,
                    shape: vec![128, 8],
                    dtype: WeightDtype::BF16,
                },
            );
            m.insert(
                LM_HEAD_SPIKE_VT.to_string(),
                WeightTensor {
                    ptr,
                    shape: vec![8, 64],
                    dtype: WeightDtype::BF16,
                },
            );
            m.insert(
                LM_HEAD_KRON_A.to_string(),
                WeightTensor {
                    ptr,
                    shape: vec![16, 4],
                    dtype: WeightDtype::BF16,
                },
            );
            m.insert(
                LM_HEAD_KRON_B.to_string(),
                WeightTensor {
                    ptr,
                    shape: vec![8, 16],
                    dtype: WeightDtype::BF16,
                },
            );
            m
        };

        for key in [
            LM_HEAD_SPIKE_U,
            LM_HEAD_SPIKE_VT,
            LM_HEAD_KRON_A,
            LM_HEAD_KRON_B,
        ] {
            for bad_dtype in [WeightDtype::FP8E4M3, WeightDtype::UInt8, WeightDtype::FP32] {
                let mut m = base_map();
                m.get_mut(key).unwrap().dtype = bad_dtype;
                let store = WeightStore::from_map(m);
                assert!(
                    LmHeadPeelHook::from_store(&store, 128, 64, &gpu).is_err(),
                    "{key} with dtype {bad_dtype:?} must fail"
                );
            }
            let mut m = base_map();
            m.get_mut(key).unwrap().ptr = DevicePtr::NULL;
            let store = WeightStore::from_map(m);
            assert!(
                LmHeadPeelHook::from_store(&store, 128, 64, &gpu).is_err(),
                "{key} with NULL ptr must fail"
            );
        }

        gpu.free(ptr).unwrap();
    }
}
