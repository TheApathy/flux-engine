// SPDX-License-Identifier: AGPL-3.0-only

//! Quantization helpers (NVFP4, FP8, W4A16, DFloat4, E8-NVFP4).
//!
//! Scaffolding crate that names the quant formats Atlas supports and
//! exposes type-level descriptors (e.g. group sizes, scale dtypes).
//! Detection of a model's quant format from its `config.json` lives in
//! `crates/atlas-core/src/config.rs`; per-format weight loading lives
//! under `crates/spark-model/src/weight_map/`.

#![deny(clippy::all)]

pub mod bit_budget;
pub mod csf_nvfp4;
pub mod dfloat4;
pub mod e8_nvfp4;
pub mod exlr8_manifest;
pub mod fluxquant4_zero_prune;
pub mod fp8;
pub mod nvfp4;
pub mod sparse_nvfp4_eora;
pub mod swiglu_gauge;
pub mod traits;
pub mod trellis;
