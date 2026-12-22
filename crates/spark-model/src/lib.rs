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
