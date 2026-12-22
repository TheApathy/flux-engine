// SPDX-License-Identifier: AGPL-3.0-only

//! Weight name mapping from HuggingFace safetensors to typed layer structures.
//!
//! Maps the 72 unique weight patterns from Qwen3-Next-80B-A3B-Instruct-NVFP4
//! into structured per-layer weight references.
//!
//! Refactor wave 4a (2026-05-03): split into `weight_map/` sub-modules.

#[path = "weight_map/cutlass_scale_layout.rs"]
pub mod cutlass_scale_layout;
#[path = "weight_map/dual_plane.rs"]
pub mod dual_plane;
#[path = "weight_map/dyadic_gpu.rs"]
pub mod dyadic_gpu;
#[path = "weight_map/expert.rs"]
mod expert;
#[path = "weight_map/eym_sidecar.rs"]
pub mod eym_sidecar;
#[path = "weight_map/flashinfer_ffn_admission.rs"]
pub mod flashinfer_ffn_admission;
#[path = "weight_map/flashinfer_projection_admission.rs"]
pub mod flashinfer_projection_admission;
#[path = "weight_map/fp8_lut.rs"]
mod fp8_lut;
#[path = "weight_map/loaders_fp8.rs"]
mod loaders_fp8;
#[path = "weight_map/loaders_moe.rs"]
mod loaders_moe;
#[path = "weight_map/loaders_mtp.rs"]
mod loaders_mtp;
#[path = "weight_map/loaders_mtp_dense.rs"]
mod loaders_mtp_dense;
#[path = "weight_map/model_a.rs"]
mod model_a;
#[path = "weight_map/model_b.rs"]
mod model_b;
#[path = "weight_map/modelopt_scale_admission.rs"]
pub mod modelopt_scale_admission;
#[path = "weight_map/moe.rs"]
mod moe;
#[path = "weight_map/nemotron.rs"]
mod nemotron;
#[path = "weight_map/nvfp4_detect.rs"]
mod nvfp4_detect;
#[path = "weight_map/quant_helpers.rs"]
mod quant_helpers;
#[path = "weight_map/quantize_fns.rs"]
mod quantize_fns;
#[path = "weight_map/quantized.rs"]
mod quantized;
#[path = "weight_map/qwen4_mtp_packed_cache.rs"]
mod qwen4_mtp_packed_cache;
#[path = "weight_map/ssm_qwen35.rs"]
mod ssm_qwen35;
#[path = "weight_map/ssm_qwen35_more.rs"]
mod ssm_qwen35_more;
#[path = "weight_map/tans_lossless.rs"]
pub mod tans_lossless;
#[path = "weight_map/tans_prefill_bridge.rs"]
pub mod tans_prefill_bridge;
#[path = "weight_map/variant_delta.rs"]
pub mod variant_delta;
#[path = "weight_map/w3_sidecar.rs"]
pub mod w3_sidecar;

#[cfg(test)]
#[path = "weight_map/tests.rs"]
mod tests;

pub use dual_plane::*;
pub use dyadic_gpu::{
    DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL, DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL,
    DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL, DyadicBf16GpuWeight, DyadicBf16Kernels,
    DyadicDecodeStage,
};
pub use expert::*;
pub use loaders_fp8::*;
pub use loaders_mtp::*;
pub use loaders_mtp_dense::*;
pub use model_a::*;
pub use moe::*;
pub use nemotron::*;
pub use nvfp4_detect::*;
pub use quantize_fns::*;
pub use quantized::*;
pub use ssm_qwen35::*;
pub use tans_lossless::{
    DenseFfnWeightsTansBf16, FLXL_MAGIC, FLXL_MAX_HEADER_BYTES, FLXL_MAX_TENSORS, FLXL_VERSION,
    FlxlTensorEntry, TANS_BF16_DENSE_ENV, TANS_BF16_DEQUANT_KERNEL, TANS_BF16_GEMV_BF16_KERNEL,
    TANS_BF16_GEMV_FP32OUT_KERNEL, TANS_BF16_KERNEL_MODULE, TANS_BF16_PACK_ENV,
    TANS_FP8_DEQUANT_KERNEL, TANS_FP8_GEMV_BF16_KERNEL, TANS_FP8_GEMV_FP32OUT_KERNEL,
    TANS_FP8_KERNEL_MODULE, TANS_FP8_WEIGHTS_ENV, TansBf16GpuWeight, TansFp8GpuWeight,
    TansLosslessPackReader, TansLosslessPackWriter, TensorCodecTag, tans_bf16_dense_enabled,
    tans_bf16_pack_path, tans_fp8_weights_enabled,
};
pub use tans_prefill_bridge::{
    DYADIC_BF16_KERNEL_MODULE, DYADIC_BF16_RECONSTRUCT_KERNEL, LOSSLESS_TC_PREFILL_MIN_M,
    LosslessPrefillScratch, PASCAL_SHELL16_KERNEL_MODULE, PASCAL_SHELL16_UNPACK_E2M1_KERNEL,
    PrefillDequantRoute, select_lossless_route,
};
pub use variant_delta::{
    DecodedTensorDelta, DeltaDirection, FLXD_MAGIC, FLXD_MAX_HEADER_BYTES, FLXD_MAX_NAME_BYTES,
    FLXD_MAX_TENSORS, FLXD_SHA256_BYTES, FLXD_VERSION, FlxdTensorEntry, MODULAR_DELTA_BF16_KERNEL,
    MODULAR_DELTA_KERNEL_MODULE, MODULAR_DELTA_U4_KERNEL, MODULAR_DELTA_U8_KERNEL,
    VariantDeltaDtype, VariantDeltaHeader, VariantDeltaHotSwapper, VariantDeltaPackReader,
    VariantDeltaPackWriter, VariantDeltaSummary, VariantTensorMode, compute_checkpoint_merkle_root,
    format_sha256_hex,
};

// Modules whose only exports are `pub(crate)` / `pub(super)` helpers.
#[allow(unused_imports)]
pub(crate) use {
    fp8_lut::*, loaders_moe::*, model_b::*, quant_helpers::*, qwen4_mtp_packed_cache::*,
    ssm_qwen35_more::*,
};
