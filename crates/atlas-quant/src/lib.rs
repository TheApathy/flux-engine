// SPDX-License-Identifier: AGPL-3.0-only

//! Quantization helpers (NVFP4, FP8, W4A16, DFloat4, E8-NVFP4) and pure-Rust theorem engines.
//!
//! Scaffolding crate that names the quant formats Atlas supports and
//! exposes type-level descriptors (e.g. group sizes, scale dtypes) along with
//! host-side theorem engines (`#1`–`#23`) for offline calibration, lattice
//! coding, entropy coding, and linear-algebraic gauge optimization.

#![deny(clippy::all)]

pub(crate) mod linalg;

pub use linalg::LinalgError;

pub mod admm;
pub mod bennett_codebook;
pub mod bit_budget;
pub mod bregman_softmax;
pub mod channel_perm;
pub mod csf_nvfp4;
pub mod dfloat4;
pub mod dict_moe_sub2bit;
pub mod dither_decorr;
pub mod e8_nvfp4;
pub mod entropy_moe_2p5bpw;
pub mod exlr8_manifest;
pub mod eym_spike_peel;
pub mod fluxquant4_zero_prune;
pub mod fp8;
pub mod fq15_ternary;
pub mod gl_whitening;
pub mod kfac_fisher;
pub mod kronecker_peel;
pub mod lattice_d4_e8;
pub mod lattice_polish;
pub mod leverage_oas;
pub mod nullspace_comp;
pub mod nvfp4;
pub mod procrustes;
pub mod progressive_bf16;
pub mod proof_codecs;
pub mod renyi_margin;
pub mod reverse_water_filling;
pub mod ruiz;
pub mod sigma_delta;
pub mod sparse_nvfp4_eora;
pub mod stiefel_gauge;
pub mod swiglu_gauge;
pub mod tans;
pub mod tans_bf16;
pub mod tans_fp8;
pub mod traits;
pub mod trellis;
pub mod weight_cert;
