// SPDX-License-Identifier: AGPL-3.0-only

//! Admission for the original-layout Qwen4 grouped-FFN experiment.
//! Config/arena admission is separate; this checks the actual loaded layer.

use anyhow::{Result, ensure};
use spark_runtime::gpu::DevicePtr;

use super::{ExpertPtrTable, ExpertWeight, MoeLayer, QuantizedWeight};

fn weight_valid(weight: &QuantizedWeight) -> bool {
    weight.weight != DevicePtr::NULL
        && weight.weight_scale != DevicePtr::NULL
        && weight.weight_scale_2.is_finite()
        && weight.weight_scale_2 > 0.0
}

fn expert_valid(expert: &ExpertWeight) -> bool {
    [&expert.gate_proj, &expert.up_proj, &expert.down_proj]
        .into_iter()
        .all(weight_valid)
}

fn table_valid(table: &ExpertPtrTable) -> bool {
    table.packed_ptrs != DevicePtr::NULL
        && table.scale_ptrs != DevicePtr::NULL
        && table.scale2_vals != DevicePtr::NULL
}

fn projection_bundle_valid(
    predequant: [Option<u64>; 4],
    fp8_gemm: u64,
    nvfp4_valid: bool,
    nvfp4_gemm: u64,
) -> bool {
    if predequant.iter().all(Option::is_none) {
        nvfp4_valid && nvfp4_gemm != 0
    } else {
        predequant.iter().all(|p| p.is_some_and(|p| p != 0)) && fp8_gemm != 0
    }
}

impl MoeLayer {
    /// No device effects or fallback: require the grouped NVFP4 expert route.
    pub(crate) fn validate_qwen4_prefill_moe(&self) -> Result<()> {
        super::qwen4_prefill_compact::validate_handles(self.qwen4_compact)?;
        let transposed = self.qwen4_compact.is_some_and(|kernels| kernels.transposed);
        let streamed = self.qwen4_compact.is_some_and(|kernels| kernels.streamed);
        if self.has_fq4_routed() || self.has_qtip_prefill() || self.has_fp8_routed() {
            ensure!(
                self.weights.router_pre_norm.is_none()
                    && self.pre_expert_norm.is_none()
                    && self.correction_bias_dev.is_none()
                    && self.weights.correction_bias.is_none()
                    && !self.gelu_activation,
                "Qwen4 MoE-only prefill rejects alternate routing/activation"
            );
            ensure!(
                self.weights.shared_expert_gate.weight != DevicePtr::NULL,
                "Qwen4 MoE-only prefill requires the shared expert gate"
            );
            ensure!(
                [
                    self.moe_topk_batched.0,
                    self.moe_sort_by_expert.0,
                    self.moe_unpermute_reduce.0,
                    self.moe_batched_blend.0,
                ]
                .into_iter()
                .all(|k| k != 0),
                "Qwen4 FQ4/QTIP/FP8 prefill requires routing, sort, reduce, and blend kernels"
            );
            return Ok(());
        }
        ensure!(
            self.fp8_gate_weight_ptrs.is_none()
                && self.fp8_up_weight_ptrs.is_none()
                && self.fp8_down_weight_ptrs.is_none()
                && self.fp8_shared_expert.is_none(),
            "Qwen4 MoE-only prefill rejects native FP8 expert fallback"
        );
        if transposed {
            let tables = self.gate_ptrs_t.as_ref().is_some_and(table_valid)
                && self.up_ptrs_t.as_ref().is_some_and(table_valid)
                && self.down_ptrs_t.as_ref().is_some_and(table_valid);
            if streamed {
                ensure!(
                    !self.unified_layout
                        && !self.hybrid_layout
                        && tables
                        && self.stream_t_scratch.is_some()
                        && self.down_t_scratch_packed.is_none()
                        && self.down_t_scratch_scale.is_none()
                        && !self.nvfp4_moe_worklist,
                    "Qwen4 stream compact prefill requires complete scratch and originals"
                );
            } else {
                ensure!(
                    self.unified_layout
                        && !self.hybrid_layout
                        && tables
                        && self.stream_t_scratch.is_none()
                        && self.down_t_scratch_packed.is_none()
                        && self.down_t_scratch_scale.is_none()
                        && !self.nvfp4_moe_worklist,
                    "Qwen4 transposed compact prefill requires a complete unified replacement"
                );
            }
        } else {
            ensure!(
                self.gate_ptrs_t.is_none()
                    && self.up_ptrs_t.is_none()
                    && self.down_ptrs_t.is_none()
                    && self.shared_gate_t.is_none()
                    && self.shared_up_t.is_none()
                    && self.shared_down_t.is_none()
                    && self.stream_t_scratch.is_none()
                    && self.down_t_scratch_packed.is_none()
                    && self.down_t_scratch_scale.is_none()
                    && !self.nvfp4_moe_worklist,
                "Qwen4 MoE-only prefill requires original-layout grouped experts"
            );
        }
        ensure!(
            self.weights.router_pre_norm.is_none()
                && self.pre_expert_norm.is_none()
                && self.correction_bias_dev.is_none()
                && self.weights.correction_bias.is_none()
                && !self.gelu_activation,
            "Qwen4 MoE-only prefill rejects alternate routing/activation"
        );
        ensure!(
            self.weights.experts.len() == 512 || self.weights.experts.len() == 256,
            "Qwen4 MoE-only prefill requires 512 or 256 experts"
        );
        if !transposed || streamed {
            ensure!(
                self.weights.experts.iter().all(expert_valid)
                    && table_valid(&self.gate_ptrs)
                    && table_valid(&self.up_ptrs)
                    && table_valid(&self.down_ptrs),
                "Qwen4 MoE-only prefill requires resident original NVFP4 experts"
            );
        }
        ensure!(
            ((!streamed && transposed) || expert_valid(&self.weights.shared_expert))
                && self.weights.shared_expert_gate.weight != DevicePtr::NULL,
            "Qwen4 MoE-only prefill requires the shared expert gate"
        );
        ensure!(
            [
                self.moe_topk_batched.0,
                self.moe_sort_by_expert.0,
                self.moe_grouped_gemm.0,
                self.moe_act_mul.0,
                self.moe_unpermute_reduce.0,
                self.moe_batched_blend.0,
            ]
            .into_iter()
            .all(|k| k != 0),
            "Qwen4 MoE-only prefill requires all selected grouped kernels"
        );
        // The existing loader normally predequants router/shared weights to
        // FP8 for prefill. Admit that COMPLETE bundle explicitly; it is a
        // numerical delta from decode, not evidence of GEMV/GEMM parity.
        // With no predequant bundle, admit only the complete NVFP4 path.
        let gate_fp8 = self.gate_fp8.map(|p| p.0);
        let shared_v7 = self.qwen4_compact.is_some() && super::qwen4_shared_v7::selected();
        if self.gate_nvfp4.is_none() {
            return self.validate_bf16_router_prefill(gate_fp8, shared_v7);
        }
        let (sg, su, sd) = if shared_v7 {
            (gate_fp8, gate_fp8, gate_fp8)
        } else {
            (
                self.shared_gate_fp8.map(|p| p.0),
                self.shared_up_fp8.map(|p| p.0),
                self.shared_down_fp8.map(|p| p.0),
            )
        };
        ensure!(
            projection_bundle_valid(
                [gate_fp8, sg, su, sd],
                self.fp8_gemm_k.0,
                self.gate_nvfp4.as_ref().is_some_and(weight_valid),
                self.w4a16_gemm.0,
            ),
            "Qwen4 MoE-only prefill requires a complete router/shared projection bundle"
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "qwen4_prefill_admission_tests.rs"]
mod tests;
