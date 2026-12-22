// SPDX-License-Identifier: AGPL-3.0-only

//! `flux-cli verify-weights`: proof-carrying checkpoint verification and Merkle attestation.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::mem::size_of;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use spark_model::atlas_quant::progressive_bf16::{
    ProgressiveBf16Matrix, TansByteStream, f32_to_bf16_rne,
};
use spark_model::atlas_quant::tans::TANS_TABLE_SIZE;
use spark_model::atlas_quant::tans_bf16::TansBf16Matrix;
use spark_model::atlas_quant::tans_fp8::{TANS_FP8_DEFAULT_SCALE_BLOCK, TansFp8Matrix};
use spark_model::weight_map::{TansLosslessPackReader, TansLosslessPackWriter};
use spark_runtime::weights::progressive_store::{
    ProgressiveBacking, ProgressivePackWriter, ProgressiveTensorSpec, ProgressiveWeightStore,
    bf16_bits_to_f32,
};
use spark_runtime::weights::weight_cert::{
    DEFAULT_DEFLATE_RANK, EymExtractOptions, EymSidecarReport, VerifyWeightsOptions,
    WeightAttestationCertificate, extract_eym_sidecar, verify_checkpoint_weights,
    verify_weight_certificate,
};

use super::spark_single_planner::{
    SingleSparkPlan, format_single_spark_plan, plan_single_spark_setup,
    scan_checkpoint_for_spark_plan,
};

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;
const BYTES_PER_GB: f64 = 1_000_000_000.0;
const DEFAULT_EYM_RANK: usize = 1;
const DEFAULT_MIN_REL_FROB: f64 = 1e-4;
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const PROGRESSIVE_ESCALATION_RATE_10PCT: f64 = 0.10;
const PROGRESSIVE_PLANE0_MAGIC: &[u8; 4] = b"NVP0";
const PROGRESSIVE_PLANE1_MAGIC: &[u8; 4] = b"TR16";

/// CLI arguments for `flux-cli verify-weights`.
#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct VerifyWeightsArgs {
    /// Local checkpoint directory containing safetensors shards (indexed, single, or unindexed).
    #[arg(value_name = "MODEL_DIR")]
    pub model_dir: PathBuf,

    /// Write the tamper-evident SHA-256 Merkle certificate JSON (e.g. `weights.cert.json`).
    #[arg(long, value_name = "CERT_JSON_PATH", conflicts_with = "verify_cert")]
    pub output: Option<PathBuf>,

    /// Verify the checkpoint offline against an existing certificate JSON (exits non-zero on any mismatch).
    #[arg(long, value_name = "CERT_JSON_PATH")]
    pub verify_cert: Option<PathBuf>,

    /// Optional reference BF16/F16/F32/NVFP4/MXFP8 checkpoint directory for Tier W2 spectral/Frobenius drift certification.
    #[arg(long, value_name = "BF16_DIR", conflicts_with = "verify_cert")]
    pub reference: Option<PathBuf>,

    /// Rank-r Weyl deflation depth used when `--reference` is supplied.
    #[arg(long, default_value_t = DEFAULT_DEFLATE_RANK, value_name = "RANK")]
    pub deflate_rank: usize,

    /// Emit machine-readable JSON output instead of the human-readable summary.
    #[arg(long, default_value_t = false)]
    pub json: bool,

    /// Fail closed if any BF16 normal value lies in the FTZ-danger range [0x0080..=0x04DF].
    #[arg(long, default_value_t = false)]
    pub fail_on_ftz_risk: bool,

    /// Extract a BF16 CEGIS EYM low-rank repair sidecar `.safetensors` against `--reference`.
    #[arg(
        long,
        value_name = "SIDECAR_SAFETENSORS_PATH",
        requires = "reference",
        conflicts_with = "verify_cert"
    )]
    pub extract_eym_sidecar: Option<PathBuf>,

    /// Low-rank factor rank `R` used with `--extract-eym-sidecar`.
    #[arg(long, default_value_t = DEFAULT_EYM_RANK, value_name = "R")]
    pub eym_rank: usize,

    /// Project `-(U^T W_ref)` for zero-requant-loss edit/abliteration recovery with `--extract-eym-sidecar`.
    #[arg(long, default_value_t = false)]
    pub orthogonal_project: bool,

    /// Minimum relative Frobenius drift required to include a module in `--extract-eym-sidecar`.
    #[arg(long, default_value_t = DEFAULT_MIN_REL_FROB, value_name = "F64")]
    pub min_rel_frob: f64,

    /// Benchmark bit-exact lossless `tANS-BF16`, `Progressive-BF16`, and `tANS-FP8` compression on 2D weights.
    #[arg(long, default_value_t = false, conflicts_with = "verify_cert")]
    pub benchmark_lossless: bool,

    /// Emit a fast metadata-only Single-Spark (128 GiB GB10 UMA) lossless & hybrid setup plan.
    #[arg(long, default_value_t = false)]
    pub spark_plan: bool,

    /// Maximum number of eligible 2D weight tensors to benchmark under `--benchmark-lossless` (`0` = all).
    #[arg(long, default_value_t = 0, value_name = "N")]
    pub max_benchmark_tensors: usize,

    /// Pack verified 2D BF16 weight tensors into a SHA-256-authenticated `FLXL01` `tANS-BF16` archive.
    #[arg(long, value_name = "OUT_FLXL", conflicts_with = "verify_cert")]
    pub pack_tans_bf16: Option<PathBuf>,

    /// Pack verified 2D `F8_E4M3` weight tensors (attaching 128x128 block scales if present) into a SHA-256-authenticated `FLXL01` `tANS-FP8` archive.
    #[arg(long, value_name = "OUT_FLXL", conflicts_with = "verify_cert")]
    pub pack_tans_fp8: Option<PathBuf>,

    /// Pack verified 2D BF16 weight tensors into a SHA-256-authenticated `FLXP01` `Progressive-BF16` archive.
    #[arg(long, value_name = "OUT_FLXP", conflicts_with = "verify_cert")]
    pub pack_progressive: Option<PathBuf>,

    /// When packing MoE checkpoints (`--pack-*`), include only the non-routed dense spine (attention/GDN/MLA/shared/router/embed/lm_head).
    #[arg(long, default_value_t = false)]
    pub pack_dense_spine_only: bool,
}

/// Summary report emitted by `--benchmark-lossless` across 2D `BF16` and `F8_E4M3` checkpoint weights.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct LosslessBenchmarkReport {
    /// Number of 2D `BF16` tensors (`K % 32 == 0`) compressed and bit-exact verified with `tANS-BF16`.
    pub tans_tensors_tested: usize,
    /// Total `BF16` elements benchmarked with `tANS-BF16`.
    pub tans_total_elements: u64,
    /// Total uncompressed raw `BF16` bytes (`2 B/element`) across `tANS-BF16` tensors.
    pub tans_raw_bytes: u64,
    /// Total compressed `tANS-BF16` bytes across tested tensors.
    pub tans_compressed_bytes: u64,
    /// Aggregate `tANS-BF16` compressed rate in bits per weight.
    pub tans_bits_per_weight: f64,
    /// Aggregate `tANS-BF16` compression ratio (`raw_bytes / compressed_bytes`).
    pub tans_compression_ratio: f64,
    /// Total differing bits observed during `tANS-BF16` round-trip verification (must be `0`).
    pub tans_bit_diffs: u64,
    /// Number of 2D `BF16` tensors (`K % 16 == 0`) encoded and bit-exact verified with `Progressive-BF16`.
    pub progressive_tensors_tested: usize,
    /// Total `BF16` elements benchmarked with `Progressive-BF16`.
    pub progressive_total_elements: u64,
    /// Total `Progressive-BF16` Plane 0 (`NVFP4`) bytes across tested tensors.
    pub progressive_plane0_bytes: u64,
    /// Total `Progressive-BF16` Plane 1 (`tANS` residual) bytes across tested tensors.
    pub progressive_plane1_bytes: u64,
    /// Combined `Progressive-BF16` Plane 0 + Plane 1 bytes across tested tensors.
    pub progressive_total_bytes: u64,
    /// Aggregate `Progressive-BF16` Plane 0 rate in bits per weight.
    pub progressive_plane0_bpw: f64,
    /// Aggregate `Progressive-BF16` Plane 1 rate in bits per weight.
    pub progressive_plane1_bpw: f64,
    /// Aggregate `Progressive-BF16` total rate in bits per weight (`Plane0 + Plane1`).
    pub progressive_total_bpw: f64,
    /// Effective `Progressive-BF16` bits per weight at 10% Plane-1 escalation rate.
    pub progressive_effective_bpw_10pct: f64,
    /// Total differing bits observed during `Progressive-BF16` round-trip verification (must be `0`).
    pub progressive_bit_diffs: u64,
    /// Number of 2D `F8_E4M3` weight tensors compressed and bit-exact verified with `tANS-FP8`.
    pub tans_fp8_tensors_tested: usize,
    /// Total `F8_E4M3` elements benchmarked with `tANS-FP8`.
    pub tans_fp8_total_elements: u64,
    /// Total uncompressed raw `FP8` bytes (`1 B/element`) across `tANS-FP8` tensors.
    pub tans_fp8_raw_bytes: u64,
    /// Total compressed `tANS-FP8` bytes across tested tensors.
    pub tans_fp8_compressed_bytes: u64,
    /// Aggregate `tANS-FP8` compressed rate in bits per weight.
    pub tans_fp8_bits_per_weight: f64,
    /// Aggregate `tANS-FP8` compression ratio (`raw_bytes / compressed_bytes`).
    pub tans_fp8_compression_ratio: f64,
    /// Total differing bits observed during `tANS-FP8` round-trip verification (must be `0`).
    pub tans_fp8_bit_diffs: u64,
    /// Number of checkpoint tensors skipped (auxiliary scales, non-2D, unsupported dtype, or `BF16 K % 16 != 0`).
    pub tensors_skipped: usize,
    /// Configured tensor sampling cap (`0` = all eligible tensors).
    pub max_benchmark_tensors: usize,
    /// `true` if benchmarking stopped early after hitting `max_benchmark_tensors`.
    pub reached_tensor_limit: bool,
}

/// Summary report emitted by `--pack-tans-bf16` and `--pack-tans-fp8`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct TansPackReport {
    /// Codec label (`"tans_bf16"` or `"tans_fp8"`).
    pub codec: &'static str,
    /// Output `FLXL01` archive path.
    pub output_path: String,
    /// Whether routed MoE experts were excluded (`--pack-dense-spine-only`).
    pub dense_spine_only: bool,
    /// Number of verified 2D weight tensors written and round-trip checked.
    pub tensors_packed: usize,
    /// Number of checkpoint tensors skipped.
    pub tensors_skipped: usize,
    /// Number of `tANS-FP8` tensors that attached matching `128x128` BF16 block scales.
    pub block_scaled_tensors: usize,
    /// Total logical weight elements packed.
    pub total_elements: u64,
    /// Uncompressed raw weight byte count (`2 B/elem` for BF16, `1 B/elem` for FP8).
    pub raw_bytes: u64,
    /// Final on-disk `FLXL01` archive byte length.
    pub packed_bytes: u64,
    /// Bytes saved (`raw_bytes.saturating_sub(packed_bytes)`).
    pub saved_bytes: u64,
    /// Aggregate packed archive rate in bits per weight (`packed_bytes * 8.0 / total_elements`).
    pub bits_per_weight: f64,
    /// Aggregate compression ratio (`raw_bytes / packed_bytes`).
    pub compression_ratio: f64,
    /// Total differing bits across all verified tensors (must be `0`).
    pub bit_diffs: u64,
}

/// Summary report emitted by `--pack-progressive`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct ProgressivePackReport {
    /// Output `FLXP01` archive path.
    pub output_path: String,
    /// Whether routed MoE experts were excluded (`--pack-dense-spine-only`).
    pub dense_spine_only: bool,
    /// Total 2D `BF16` tensors packed and verified.
    pub tensors_packed: usize,
    /// Non-expert (dense/global) tensors packed.
    pub dense_tensors_packed: usize,
    /// Routed MoE expert tensors packed with parsed `(layer_idx, expert_id)`.
    pub moe_expert_tensors_packed: usize,
    /// Number of checkpoint tensors skipped.
    pub tensors_skipped: usize,
    /// Total `BF16` weight elements packed.
    pub total_elements: u64,
    /// Equivalent uncompressed `BF16` byte count (`2 B/elem`).
    pub raw_bf16_bytes: u64,
    /// Total authenticated Plane-0 (`NVFP4`) payload bytes in the archive.
    pub plane0_bytes: u64,
    /// Total authenticated Plane-1 (`tANS` residual) payload bytes in the archive.
    pub plane1_bytes: u64,
    /// Final on-disk `FLXP01` archive byte length.
    pub archive_bytes: u64,
    /// Aggregate Plane-0 rate in bits per weight.
    pub plane0_bpw: f64,
    /// Aggregate Plane-1 rate in bits per weight.
    pub plane1_bpw: f64,
    /// Combined Plane-0 + Plane-1 rate in bits per weight.
    pub total_bpw: f64,
    /// Effective decode bits per weight at 10% Plane-1 escalation rate.
    pub effective_bpw_10pct: f64,
    /// Total differing bits across all verified tensors (must be `0`).
    pub bit_diffs: u64,
}

#[derive(Debug, Serialize)]
struct SparkPlanJsonOutput {
    mode: &'static str,
    elapsed_secs: f64,
    spark_plan: SingleSparkPlan,
}

#[derive(Debug, Serialize)]
struct VerifyWeightsJsonOutput {
    mode: &'static str,
    verified: bool,
    elapsed_secs: f64,
    throughput_gb_per_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_path: Option<String>,
    certificate: WeightAttestationCertificate,
    #[serde(skip_serializing_if = "Option::is_none")]
    eym_sidecar: Option<EymSidecarReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lossless_benchmark: Option<LosslessBenchmarkReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pack_tans_bf16: Option<TansPackReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pack_tans_fp8: Option<TansPackReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pack_progressive: Option<ProgressivePackReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spark_plan: Option<SingleSparkPlan>,
}

/// CLI arguments for `flux-cli verify-receipt`.
#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub struct VerifyReceiptArgs {
    /// Path to a `flux.inference_receipt.v1` JSON receipt file to verify offline.
    #[arg(value_name = "RECEIPT_JSON")]
    pub receipt_path: PathBuf,

    /// Emit machine-readable JSON output instead of the human-readable summary.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct VerifyReceiptJsonOutput {
    verified: bool,
    receipt_path: String,
    receipt: spark_server::proof_receipt::InferenceProofReceipt,
}

/// Execute `flux-cli verify-receipt` offline against a `flux.inference_receipt.v1` JSON artifact.
///
/// # Errors
/// Returns an error if the file cannot be read/parsed or fails fail-closed cryptographic/invariant
/// verification via [`spark_server::proof_receipt::verify_inference_receipt`].
pub(crate) fn run_verify_receipt(args: VerifyReceiptArgs) -> Result<()> {
    let raw = fs::read_to_string(&args.receipt_path).with_context(|| {
        format!(
            "failed to read inference receipt {}",
            args.receipt_path.display()
        )
    })?;
    let receipt: spark_server::proof_receipt::InferenceProofReceipt = serde_json::from_str(&raw)
        .with_context(|| {
            format!(
                "failed to parse inference receipt {}",
                args.receipt_path.display()
            )
        })?;
    spark_server::proof_receipt::verify_inference_receipt(&receipt)
        .map_err(|err| anyhow::anyhow!("inference receipt verification failed: {err}"))?;

    if args.json {
        let payload = VerifyReceiptJsonOutput {
            verified: true,
            receipt_path: args.receipt_path.display().to_string(),
            receipt,
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&payload)
                .context("failed to serialize receipt verification output")?
        );
    } else {
        println!("Flux Engine — Inference Proof Receipt Verification");
        println!("  Status:          VERIFIED ({})", receipt.schema);
        println!("  Model:           {}", receipt.model_id);
        if let Some(root) = &receipt.weight_merkle_root {
            println!("  Weight Merkle:   {root}");
        }
        if let Some(fsm) = &receipt.grammar_fsm_sha256 {
            println!("  Grammar FSM:     {fsm}");
        }
        println!(
            "  Tokens:          {} total ({} certified-exact, {} refined, {} uncertifiable, {} spec-accepted)",
            receipt.token_count,
            receipt.certified_bf16_exact_tokens,
            receipt.needs_refinement_tokens,
            receipt.uncertifiable_tokens,
            receipt.speculative_accepted_tokens,
        );
        println!(
            "  Max Logit Bound: {:.6e}",
            receipt.max_logit_error_radius_upper
        );
        println!(
            "  Grammar Admitted:{}",
            if receipt.all_tokens_grammar_admitted {
                " YES (all tokens)"
            } else {
                " NO / unconstrained"
            }
        );
        println!("  Transcript Hash: {}", receipt.token_transcript_sha256);
        println!("  Receipt SHA-256: {}", receipt.receipt_sha256);
    }
    Ok(())
}

/// Execute `flux-cli verify-weights`.
///
/// # Errors
/// Returns an error if the checkpoint is missing/malformed, contains any non-finite/NaN
/// weight or scale element, violates `--fail-on-ftz-risk`, or fails offline certificate
/// verification (`--verify-cert`).
pub(crate) fn run(args: VerifyWeightsArgs) -> Result<()> {
    let start = Instant::now();

    // Fast metadata-only Single-Spark setup planner: runs in <100ms even on 300B checkpoints
    // when no full-checkpoint verification, benchmark, or packing flag is requested.
    let spark_plan_only = args.spark_plan
        && args.output.is_none()
        && args.verify_cert.is_none()
        && args.reference.is_none()
        && args.extract_eym_sidecar.is_none()
        && !args.benchmark_lossless
        && args.pack_tans_bf16.is_none()
        && args.pack_tans_fp8.is_none()
        && args.pack_progressive.is_none()
        && !args.fail_on_ftz_risk;

    if spark_plan_only {
        let spec = scan_checkpoint_for_spark_plan(&args.model_dir)?;
        let plan = plan_single_spark_setup(&spec);
        let elapsed_secs = start.elapsed().as_secs_f64();
        if args.json {
            let payload = SparkPlanJsonOutput {
                mode: "spark_plan",
                elapsed_secs,
                spark_plan: plan,
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&payload)
                    .context("failed to serialize --spark-plan JSON output")?
            );
        } else {
            print!("{}", format_single_spark_plan(&plan));
        }
        return Ok(());
    }

    if let Some(cert_path) = &args.verify_cert {
        let raw = fs::read_to_string(cert_path).with_context(|| {
            format!("failed to read weight certificate {}", cert_path.display())
        })?;
        let cert: WeightAttestationCertificate = serde_json::from_str(&raw).with_context(|| {
            format!("failed to parse weight certificate {}", cert_path.display())
        })?;
        verify_weight_certificate(&args.model_dir, &cert)?;
        if args.fail_on_ftz_risk && cert.bf16_ftz_danger_count > 0 {
            bail!(
                "verified certificate records {} BF16 FTZ-danger element(s) ({} on scale/norm tensors) and --fail-on-ftz-risk is enabled",
                cert.bf16_ftz_danger_count,
                cert.bf16_ftz_danger_scale_count
            );
        }
        let spark_plan = if args.spark_plan {
            let spec = scan_checkpoint_for_spark_plan(&args.model_dir)?;
            Some(plan_single_spark_setup(&spec))
        } else {
            None
        };
        let elapsed_secs = start.elapsed().as_secs_f64();
        let throughput = throughput_gb_per_sec(cert.total_bytes, elapsed_secs);
        emit_output(
            OutputPayload {
                mode: "verify",
                cert: &cert,
                eym_sidecar: None,
                lossless_benchmark: None,
                pack_tans_bf16: None,
                pack_tans_fp8: None,
                pack_progressive: None,
                spark_plan,
                elapsed_secs,
                throughput,
                output_path: None,
            },
            args.json,
        )?;
        return Ok(());
    }

    let options = VerifyWeightsOptions {
        reference_dir: args.reference.clone(),
        deflate_rank: args.deflate_rank,
        fail_on_ftz_risk: args.fail_on_ftz_risk,
    };
    let cert = verify_checkpoint_weights(&args.model_dir, &options)?;
    let shard_names: Vec<&str> = cert.shards.iter().map(|s| s.shard_name.as_str()).collect();

    let eym_sidecar = if let Some(sidecar_path) = &args.extract_eym_sidecar {
        let Some(ref_dir) = &args.reference else {
            bail!("--extract-eym-sidecar requires --reference <REF_DIR>");
        };
        let eym_opts = EymExtractOptions {
            rank: args.eym_rank,
            orthogonal_project: args.orthogonal_project,
            min_rel_frob: args.min_rel_frob,
            max_modules: None,
        };
        Some(extract_eym_sidecar(
            ref_dir,
            &args.model_dir,
            sidecar_path,
            &eym_opts,
        )?)
    } else {
        None
    };

    let lossless_benchmark = if args.benchmark_lossless {
        Some(benchmark_lossless_checkpoint_with_limit(
            &args.model_dir,
            &shard_names,
            args.max_benchmark_tensors,
        )?)
    } else {
        None
    };

    let pack_tans_bf16 = if let Some(out_path) = &args.pack_tans_bf16 {
        Some(pack_checkpoint_tans_bf16(
            &args.model_dir,
            &shard_names,
            out_path,
            args.pack_dense_spine_only,
        )?)
    } else {
        None
    };

    let pack_tans_fp8 = if let Some(out_path) = &args.pack_tans_fp8 {
        Some(pack_checkpoint_tans_fp8(
            &args.model_dir,
            &shard_names,
            out_path,
            args.pack_dense_spine_only,
        )?)
    } else {
        None
    };

    let pack_progressive = if let Some(out_path) = &args.pack_progressive {
        Some(pack_checkpoint_progressive(
            &args.model_dir,
            &shard_names,
            out_path,
            args.pack_dense_spine_only,
        )?)
    } else {
        None
    };

    let spark_plan = if args.spark_plan {
        let spec = scan_checkpoint_for_spark_plan(&args.model_dir)?;
        Some(plan_single_spark_setup(&spec))
    } else if args.benchmark_lossless {
        scan_checkpoint_for_spark_plan(&args.model_dir)
            .ok()
            .map(|spec| plan_single_spark_setup(&spec))
    } else {
        None
    };

    let elapsed_secs = start.elapsed().as_secs_f64();
    let throughput = throughput_gb_per_sec(cert.total_bytes, elapsed_secs);

    let output_path_str = if let Some(out_path) = &args.output {
        let serialized = serde_json::to_string_pretty(&cert)
            .context("failed to serialize weight attestation certificate")?;
        fs::write(out_path, format!("{serialized}\n"))
            .with_context(|| format!("failed to write certificate to {}", out_path.display()))?;
        Some(out_path.display().to_string())
    } else {
        None
    };

    emit_output(
        OutputPayload {
            mode: "attest",
            cert: &cert,
            eym_sidecar,
            lossless_benchmark,
            pack_tans_bf16,
            pack_tans_fp8,
            pack_progressive,
            spark_plan,
            elapsed_secs,
            throughput,
            output_path: output_path_str,
        },
        args.json,
    )
}

struct OutputPayload<'a> {
    mode: &'static str,
    cert: &'a WeightAttestationCertificate,
    eym_sidecar: Option<EymSidecarReport>,
    lossless_benchmark: Option<LosslessBenchmarkReport>,
    pack_tans_bf16: Option<TansPackReport>,
    pack_tans_fp8: Option<TansPackReport>,
    pack_progressive: Option<ProgressivePackReport>,
    spark_plan: Option<SingleSparkPlan>,
    elapsed_secs: f64,
    throughput: f64,
    output_path: Option<String>,
}

fn emit_output(payload: OutputPayload<'_>, json: bool) -> Result<()> {
    if json {
        let json_payload = VerifyWeightsJsonOutput {
            mode: payload.mode,
            verified: true,
            elapsed_secs: payload.elapsed_secs,
            throughput_gb_per_sec: payload.throughput,
            output_path: payload.output_path,
            certificate: payload.cert.clone(),
            eym_sidecar: payload.eym_sidecar,
            lossless_benchmark: payload.lossless_benchmark,
            pack_tans_bf16: payload.pack_tans_bf16,
            pack_tans_fp8: payload.pack_tans_fp8,
            pack_progressive: payload.pack_progressive,
            spark_plan: payload.spark_plan,
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&json_payload)
                .context("failed to serialize verify-weights JSON output")?
        );
    } else {
        let mut rendered = format_human_summary(
            payload.mode,
            payload.cert,
            payload.eym_sidecar.as_ref(),
            payload.lossless_benchmark.as_ref(),
            payload.elapsed_secs,
            payload.throughput,
            payload.output_path.as_deref(),
        );
        if let Some(pack) = payload.pack_tans_bf16.as_ref() {
            append_tans_pack_summary(&mut rendered, "Packed tANS-BF16 (FLXL01)", pack);
        }
        if let Some(pack) = payload.pack_tans_fp8.as_ref() {
            append_tans_pack_summary(&mut rendered, "Packed tANS-FP8 (FLXL01)", pack);
        }
        if let Some(pack) = payload.pack_progressive.as_ref() {
            append_progressive_pack_summary(&mut rendered, pack);
        }
        if let Some(plan) = payload.spark_plan.as_ref() {
            let _ = writeln!(rendered);
            rendered.push_str(&format_single_spark_plan(plan));
        }
        print!("{rendered}");
    }
    Ok(())
}

fn validate_single_component_shard(model_dir: &Path, shard_name: &str) -> Result<PathBuf> {
    let mut comps = Path::new(shard_name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => {}
        _ => bail!("invalid shard filename {shard_name:?}: must be a single path component"),
    }
    let path = model_dir.join(shard_name);
    let meta = fs::symlink_metadata(&path)
        .with_context(|| format!("failed to inspect shard {}", path.display()))?;
    ensure!(
        meta.file_type().is_file(),
        "shard {} must be a regular file (symlinks rejected)",
        path.display()
    );
    Ok(path)
}

#[derive(Clone, serde::Deserialize)]
struct SafetensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct ShardHeaderIndex {
    shard_name: String,
    path: PathBuf,
    file_len: u64,
    data_base: u64,
    entries: BTreeMap<String, SafetensorEntry>,
}

fn parse_shard_header(model_dir: &Path, shard_name: &str) -> Result<ShardHeaderIndex> {
    let shard_path = validate_single_component_shard(model_dir, shard_name)?;
    let mut file = File::open(&shard_path)
        .with_context(|| format!("failed to open shard {}", shard_path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("failed to stat shard {}", shard_path.display()))?
        .len();

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .with_context(|| format!("failed to read safetensors header length in {shard_name}"))?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len > 0 && header_len <= MAX_SAFETENSORS_HEADER_BYTES,
        "invalid safetensors header length {header_len} in {shard_name}"
    );
    let data_base = 8u64
        .checked_add(header_len)
        .context("safetensors data base overflow")?;
    ensure!(
        data_base <= file_len,
        "safetensors header exceeds file length in {shard_name}"
    );

    let header_len_usize =
        usize::try_from(header_len).context("safetensors header length exceeds usize")?;
    let mut header_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut header_bytes)
        .with_context(|| format!("failed to read safetensors header in {shard_name}"))?;
    let header_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("failed to parse safetensors header JSON in {shard_name}"))?;

    let mut entries = BTreeMap::new();
    for (tensor_name, raw_meta) in header_map {
        if tensor_name == "__metadata__" {
            continue;
        }
        let entry: SafetensorEntry = serde_json::from_value(raw_meta).with_context(|| {
            format!("malformed safetensors metadata for {tensor_name} in {shard_name}")
        })?;
        entries.insert(tensor_name, entry);
    }

    Ok(ShardHeaderIndex {
        shard_name: shard_name.to_owned(),
        path: shard_path,
        file_len,
        data_base,
        entries,
    })
}

fn read_tensor_bytes(
    file: &mut File,
    shard: &ShardHeaderIndex,
    tensor_name: &str,
    entry: &SafetensorEntry,
    expected_bytes: usize,
) -> Result<Vec<u8>> {
    let [start, end] = entry.data_offsets;
    ensure!(
        start <= end && end - start == expected_bytes as u64,
        "invalid {} data_offsets [{start}, {end}] for {tensor_name} (expected {expected_bytes} bytes)",
        entry.dtype
    );
    let abs_start = shard
        .data_base
        .checked_add(start)
        .context("tensor start offset overflow")?;
    let abs_end = shard
        .data_base
        .checked_add(end)
        .context("tensor end offset overflow")?;
    ensure!(
        abs_end <= shard.file_len,
        "tensor {tensor_name} extends past EOF in {}",
        shard.shard_name
    );

    file.seek(SeekFrom::Start(abs_start))
        .with_context(|| format!("failed to seek to {tensor_name} in {}", shard.shard_name))?;
    let mut raw_bytes = vec![0u8; expected_bytes];
    file.read_exact(&mut raw_bytes)
        .with_context(|| format!("failed to read {tensor_name} in {}", shard.shard_name))?;
    Ok(raw_bytes)
}

fn is_auxiliary_scale_or_metadata_tensor(name: &str) -> bool {
    name.ends_with("_scale")
        || name.ends_with("_scale_2")
        || name.ends_with("_scale_inv")
        || name.ends_with(".weight_scale")
        || name.ends_with(".weight_scale_2")
        || name.ends_with(".input_scale")
        || name.ends_with(".k_scale")
        || name.ends_with(".v_scale")
        || name.ends_with("_rs")
        || name.contains("hyb2048_lut")
        || name.contains("codebook")
}

/// Returns `true` if `name` refers to a routed MoE expert tensor (excluding shared experts).
pub(crate) fn is_routed_expert_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("shared_expert") || lower.contains("shared_experts") {
        return false;
    }
    lower.contains(".experts.")
        || lower.contains(".routed_experts.")
        || lower.contains(".switch_mlp.")
        || lower.contains("qtip_w13_q")
        || lower.contains("qtip_w2_q")
}

/// Parse `(layer_idx, expert_id)` from standard HuggingFace tensor names such as
/// `model.layers.{L}.mlp.experts.{E}.gate_proj.weight` or `model.layers.{L}.self_attn.q_proj.weight`.
pub(crate) fn parse_layer_and_expert_ids(name: &str) -> (Option<u32>, Option<u32>) {
    let parts: Vec<&str> = name.split('.').collect();
    let mut layer_idx = None;
    let mut expert_id = None;
    for (i, &part) in parts.iter().enumerate() {
        if layer_idx.is_none()
            && matches!(part, "layers" | "blocks" | "h")
            && let Some(next) = parts.get(i + 1)
            && let Ok(parsed) = next.parse::<u32>()
        {
            layer_idx = Some(parsed);
        }
        if expert_id.is_none()
            && matches!(part, "experts" | "routed_experts")
            && let Some(next) = parts.get(i + 1)
            && let Ok(parsed) = next.parse::<u32>()
        {
            expert_id = Some(parsed);
        }
    }
    if name.to_ascii_lowercase().contains("shared_expert") {
        expert_id = None;
    }
    (layer_idx, expert_id)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    match exp {
        0 => {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let val = (f32::from(mant)) * f32::from_bits(0x3380_0000); // 2^-24
                if sign != 0 { -val } else { val }
            }
        }
        31 => f32::from_bits(sign | 0x7F80_0000 | (u32::from(mant) << 13)),
        _ => f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13)),
    }
}

fn count_u16_bit_diffs(a: &[u16], b: &[u16]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
        .sum()
}

fn count_u8_bit_diffs(a: &[u8], b: &[u8]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
        .sum()
}

fn ensure_parent_dir(out_path: &Path) -> Result<()> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create parent directory for {}",
                out_path.display()
            )
        })?;
    }
    Ok(())
}

/// Scan verified checkpoint shards and benchmark bit-exact lossless `tANS-BF16`,
/// `Progressive-BF16`, and `tANS-FP8` compression across all eligible 2D weight tensors.
pub(crate) fn benchmark_lossless_checkpoint(
    model_dir: &Path,
    shard_names: &[&str],
) -> Result<LosslessBenchmarkReport> {
    benchmark_lossless_checkpoint_with_limit(model_dir, shard_names, 0)
}

/// Scan verified checkpoint shards and benchmark bit-exact lossless `tANS-BF16`,
/// `Progressive-BF16`, and `tANS-FP8` compression across up to `max_benchmark_tensors`
/// eligible 2D weight tensors (`0` = all tensors).
pub(crate) fn benchmark_lossless_checkpoint_with_limit(
    model_dir: &Path,
    shard_names: &[&str],
    max_benchmark_tensors: usize,
) -> Result<LosslessBenchmarkReport> {
    let mut tans_tensors_tested = 0usize;
    let mut tans_total_elements = 0u64;
    let mut tans_raw_bytes = 0u64;
    let mut tans_compressed_bytes = 0u64;
    let mut tans_bit_diffs = 0u64;

    let mut progressive_tensors_tested = 0usize;
    let mut progressive_total_elements = 0u64;
    let mut progressive_plane0_bytes = 0u64;
    let mut progressive_plane1_bytes = 0u64;
    let mut progressive_total_bytes = 0u64;
    let mut progressive_bit_diffs = 0u64;

    let mut tans_fp8_tensors_tested = 0usize;
    let mut tans_fp8_total_elements = 0u64;
    let mut tans_fp8_raw_bytes = 0u64;
    let mut tans_fp8_compressed_bytes = 0u64;
    let mut tans_fp8_bit_diffs = 0u64;

    let mut tensors_skipped = 0usize;
    let mut benchmarked_tensors = 0usize;
    let mut reached_tensor_limit = false;

    'shards: for &shard_name in shard_names {
        let shard = parse_shard_header(model_dir, shard_name)?;
        let mut file = File::open(&shard.path)
            .with_context(|| format!("failed to open shard {}", shard.path.display()))?;

        for (tensor_name, entry) in &shard.entries {
            if is_auxiliary_scale_or_metadata_tensor(tensor_name) || entry.shape.len() != 2 {
                tensors_skipped += 1;
                continue;
            }
            let rows = entry.shape[0];
            let cols = entry.shape[1];
            if rows == 0 || cols == 0 {
                tensors_skipped += 1;
                continue;
            }

            if entry.dtype == "BF16" {
                if !cols.is_multiple_of(16) {
                    tensors_skipped += 1;
                    continue;
                }
                if max_benchmark_tensors > 0 && benchmarked_tensors >= max_benchmark_tensors {
                    reached_tensor_limit = true;
                    break 'shards;
                }

                let num_elems = rows.checked_mul(cols).with_context(|| {
                    format!("shape overflow for {tensor_name}: [{rows}, {cols}]")
                })?;
                let expected_bytes = num_elems
                    .checked_mul(2)
                    .with_context(|| format!("byte size overflow for {tensor_name}"))?;
                let raw_bytes =
                    read_tensor_bytes(&mut file, &shard, tensor_name, entry, expected_bytes)?;

                let mut bf16_bits = Vec::with_capacity(num_elems);
                for chunk in raw_bytes.chunks_exact(2) {
                    bf16_bits.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }

                if cols.is_multiple_of(32) {
                    let mat = TansBf16Matrix::compress_bf16_bits(&bf16_bits, rows, cols)
                        .with_context(|| {
                            format!("tANS-BF16 compression failed for {tensor_name}")
                        })?;
                    let decoded = mat.decompress_bf16_bits().with_context(|| {
                        format!("tANS-BF16 decompression failed for {tensor_name}")
                    })?;
                    ensure!(
                        decoded.len() == bf16_bits.len(),
                        "tANS-BF16 decoded length mismatch for {tensor_name}"
                    );
                    let diffs = count_u16_bit_diffs(&bf16_bits, &decoded);
                    ensure!(
                        diffs == 0,
                        "tANS-BF16 bit-exactness violation on {tensor_name}: {diffs} differing bit(s)"
                    );
                    tans_tensors_tested += 1;
                    tans_total_elements += num_elems as u64;
                    tans_raw_bytes += expected_bytes as u64;
                    tans_compressed_bytes += mat.compressed_bytes() as u64;
                    tans_bit_diffs += diffs;
                }

                let prog = ProgressiveBf16Matrix::encode_bf16_bits(&bf16_bits, rows, cols)
                    .with_context(|| format!("Progressive-BF16 encode failed for {tensor_name}"))?;
                let recon = prog.reconstruct_exact_bf16_bits().with_context(|| {
                    format!("Progressive-BF16 reconstruct failed for {tensor_name}")
                })?;
                ensure!(
                    recon.len() == bf16_bits.len(),
                    "Progressive-BF16 reconstructed length mismatch for {tensor_name}"
                );
                let prog_diffs = count_u16_bit_diffs(&bf16_bits, &recon);
                ensure!(
                    prog_diffs == 0,
                    "Progressive-BF16 bit-exactness violation on {tensor_name}: {prog_diffs} differing bit(s)"
                );
                progressive_tensors_tested += 1;
                progressive_total_elements += num_elems as u64;
                progressive_plane0_bytes += prog.plane0_bytes() as u64;
                progressive_plane1_bytes += prog.plane1_bytes() as u64;
                progressive_total_bytes += prog.total_bytes() as u64;
                progressive_bit_diffs += prog_diffs;
                benchmarked_tensors += 1;
            } else if entry.dtype == "F8_E4M3" {
                if super::spark_single_planner::is_nvme_offloaded_embed_tensor(tensor_name) {
                    tensors_skipped += 1;
                    continue;
                }
                if max_benchmark_tensors > 0 && benchmarked_tensors >= max_benchmark_tensors {
                    reached_tensor_limit = true;
                    break 'shards;
                }

                let num_elems = rows.checked_mul(cols).with_context(|| {
                    format!("shape overflow for {tensor_name}: [{rows}, {cols}]")
                })?;
                let raw_bytes =
                    read_tensor_bytes(&mut file, &shard, tensor_name, entry, num_elems)?;

                let mat = TansFp8Matrix::encode_fp8(&raw_bytes, rows, cols).map_err(|err| {
                    anyhow::anyhow!("tANS-FP8 encode failed for {tensor_name}: {err}")
                })?;
                let decoded = mat.decode_fp8().map_err(|err| {
                    anyhow::anyhow!("tANS-FP8 decode failed for {tensor_name}: {err}")
                })?;
                ensure!(
                    decoded.len() == raw_bytes.len(),
                    "tANS-FP8 decoded length mismatch for {tensor_name}"
                );
                let diffs = count_u8_bit_diffs(&raw_bytes, &decoded);
                ensure!(
                    diffs == 0,
                    "tANS-FP8 bit-exactness violation on {tensor_name}: {diffs} differing bit(s)"
                );

                tans_fp8_tensors_tested += 1;
                tans_fp8_total_elements += num_elems as u64;
                tans_fp8_raw_bytes += num_elems as u64;
                tans_fp8_compressed_bytes += mat.compressed_bytes() as u64;
                tans_fp8_bit_diffs += diffs;
                benchmarked_tensors += 1;
            } else {
                tensors_skipped += 1;
            }
        }
    }

    let tans_bits_per_weight = if tans_total_elements > 0 {
        (tans_compressed_bytes as f64 * 8.0) / (tans_total_elements as f64)
    } else {
        0.0
    };
    let tans_compression_ratio = if tans_compressed_bytes > 0 {
        (tans_raw_bytes as f64) / (tans_compressed_bytes as f64)
    } else {
        1.0
    };

    let (progressive_plane0_bpw, progressive_plane1_bpw, progressive_total_bpw) =
        if progressive_total_elements > 0 {
            let elems = progressive_total_elements as f64;
            let p0 = (progressive_plane0_bytes as f64 * 8.0) / elems;
            let p1 = (progressive_plane1_bytes as f64 * 8.0) / elems;
            (p0, p1, p0 + p1)
        } else {
            (0.0, 0.0, 0.0)
        };
    let progressive_effective_bpw_10pct =
        progressive_plane0_bpw + PROGRESSIVE_ESCALATION_RATE_10PCT * progressive_plane1_bpw;

    let tans_fp8_bits_per_weight = if tans_fp8_total_elements > 0 {
        (tans_fp8_compressed_bytes as f64 * 8.0) / (tans_fp8_total_elements as f64)
    } else {
        0.0
    };
    let tans_fp8_compression_ratio = if tans_fp8_compressed_bytes > 0 {
        (tans_fp8_raw_bytes as f64) / (tans_fp8_compressed_bytes as f64)
    } else {
        1.0
    };

    Ok(LosslessBenchmarkReport {
        tans_tensors_tested,
        tans_total_elements,
        tans_raw_bytes,
        tans_compressed_bytes,
        tans_bits_per_weight,
        tans_compression_ratio,
        tans_bit_diffs,
        progressive_tensors_tested,
        progressive_total_elements,
        progressive_plane0_bytes,
        progressive_plane1_bytes,
        progressive_total_bytes,
        progressive_plane0_bpw,
        progressive_plane1_bpw,
        progressive_total_bpw,
        progressive_effective_bpw_10pct,
        progressive_bit_diffs,
        tans_fp8_tensors_tested,
        tans_fp8_total_elements,
        tans_fp8_raw_bytes,
        tans_fp8_compressed_bytes,
        tans_fp8_bits_per_weight,
        tans_fp8_compression_ratio,
        tans_fp8_bit_diffs,
        tensors_skipped,
        max_benchmark_tensors,
        reached_tensor_limit,
    })
}

/// Pack verified 2D `BF16` weight tensors (`K % 32 == 0`) into a SHA-256-authenticated `FLXL01`
/// archive, verifying every tensor round-trips with `0` differing bits before finalizing and
/// re-authenticating every entry via [`TansLosslessPackReader::open`].
pub(crate) fn pack_checkpoint_tans_bf16(
    model_dir: &Path,
    shard_names: &[&str],
    out_path: &Path,
    dense_spine_only: bool,
) -> Result<TansPackReport> {
    ensure_parent_dir(out_path)?;
    let result = (|| -> Result<TansPackReport> {
        let mut writer = TansLosslessPackWriter::create(out_path)?;
        let mut packed_names = Vec::new();
        let mut tensors_skipped = 0usize;
        let mut total_elements = 0u64;
        let mut raw_bytes = 0u64;

        for &shard_name in shard_names {
            let shard = parse_shard_header(model_dir, shard_name)?;
            let mut file = File::open(&shard.path)
                .with_context(|| format!("failed to open shard {}", shard.path.display()))?;

            for (tensor_name, entry) in &shard.entries {
                if is_auxiliary_scale_or_metadata_tensor(tensor_name)
                    || (dense_spine_only && is_routed_expert_tensor(tensor_name))
                    || entry.dtype != "BF16"
                    || entry.shape.len() != 2
                {
                    tensors_skipped += 1;
                    continue;
                }
                let rows = entry.shape[0];
                let cols = entry.shape[1];
                if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
                    tensors_skipped += 1;
                    continue;
                }

                let num_elems = rows.checked_mul(cols).with_context(|| {
                    format!("shape overflow for {tensor_name}: [{rows}, {cols}]")
                })?;
                let expected_bytes = num_elems
                    .checked_mul(2)
                    .with_context(|| format!("byte size overflow for {tensor_name}"))?;
                let raw = read_tensor_bytes(&mut file, &shard, tensor_name, entry, expected_bytes)?;
                let mut bf16_bits = Vec::with_capacity(num_elems);
                for chunk in raw.chunks_exact(2) {
                    bf16_bits.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }

                let mat = TansBf16Matrix::compress_bf16_bits(&bf16_bits, rows, cols)
                    .with_context(|| format!("tANS-BF16 compression failed for {tensor_name}"))?;
                let decoded = mat
                    .decompress_bf16_bits()
                    .with_context(|| format!("tANS-BF16 decompression failed for {tensor_name}"))?;
                ensure!(
                    decoded.len() == bf16_bits.len()
                        && count_u16_bit_diffs(&bf16_bits, &decoded) == 0,
                    "tANS-BF16 bit-exactness verification failed on {tensor_name}"
                );

                writer.add_tans_bf16(tensor_name, &mat)?;
                packed_names.push(tensor_name.clone());
                total_elements = total_elements
                    .checked_add(num_elems as u64)
                    .context("tANS-BF16 packed element count overflow")?;
                raw_bytes = raw_bytes
                    .checked_add(expected_bytes as u64)
                    .context("tANS-BF16 raw byte count overflow")?;
            }
        }

        ensure!(
            !packed_names.is_empty(),
            "no eligible 2D BF16 weight tensors (K % 32 == 0) found to pack into {}",
            out_path.display()
        );
        let _ = writer.finish()?;

        // Authenticate the finalized archive from disk: directory SHA-256 + per-tensor SHA-256 + decode.
        let mut reader = TansLosslessPackReader::open(out_path)?;
        ensure!(
            reader.len() == packed_names.len(),
            "FLXL01 archive tensor count mismatch: expected {}, got {}",
            packed_names.len(),
            reader.len()
        );
        for name in &packed_names {
            let _ = reader.read_tans_bf16(name)?;
        }

        let packed_bytes = fs::metadata(out_path)
            .with_context(|| format!("failed to stat {}", out_path.display()))?
            .len();
        let saved_bytes = raw_bytes.saturating_sub(packed_bytes);
        let bits_per_weight = (packed_bytes as f64 * 8.0) / (total_elements as f64);
        let compression_ratio = if packed_bytes > 0 {
            (raw_bytes as f64) / (packed_bytes as f64)
        } else {
            1.0
        };

        Ok(TansPackReport {
            codec: "tans_bf16",
            output_path: out_path.display().to_string(),
            dense_spine_only,
            tensors_packed: packed_names.len(),
            tensors_skipped,
            block_scaled_tensors: 0,
            total_elements,
            raw_bytes,
            packed_bytes,
            saved_bytes,
            bits_per_weight,
            compression_ratio,
            bit_diffs: 0,
        })
    })();

    if result.is_err() {
        let _ = fs::remove_file(out_path);
    }
    result
}

fn load_matching_fp8_128x128_scales(
    shards: &[ShardHeaderIndex],
    global_index: &HashMap<String, (usize, SafetensorEntry)>,
    tensor_name: &str,
    rows: usize,
    cols: usize,
) -> Result<Option<Vec<u16>>> {
    let sn = rows.div_ceil(TANS_FP8_DEFAULT_SCALE_BLOCK);
    let sk = cols.div_ceil(TANS_FP8_DEFAULT_SCALE_BLOCK);
    let expected_scales = sn
        .checked_mul(sk)
        .with_context(|| format!("FP8 block-scale count overflow for {tensor_name}"))?;

    let mut candidates = Vec::with_capacity(4);
    candidates.push(format!("{tensor_name}_scale_inv"));
    candidates.push(format!("{tensor_name}.weight_scale_inv"));
    if let Some(stem) = tensor_name.strip_suffix(".weight") {
        candidates.push(format!("{stem}.scale_inv"));
    }
    candidates.push(format!("{tensor_name}_scale"));

    for candidate in &candidates {
        let Some((shard_idx, scale_entry)) = global_index.get(candidate) else {
            continue;
        };
        let shape_matches = (scale_entry.shape.len() == 2
            && scale_entry.shape[0] == sn
            && scale_entry.shape[1] == sk)
            || (scale_entry.shape.len() == 1 && scale_entry.shape[0] == expected_scales);
        if !shape_matches {
            continue;
        }
        let elem_bytes = match scale_entry.dtype.as_str() {
            "BF16" | "F16" => 2usize,
            "F32" => 4usize,
            _ => continue,
        };
        let expected_bytes = expected_scales
            .checked_mul(elem_bytes)
            .with_context(|| format!("scale byte size overflow for {candidate}"))?;
        let scale_shard = &shards[*shard_idx];
        let mut scale_file = File::open(&scale_shard.path).with_context(|| {
            format!("failed to open scale shard {}", scale_shard.path.display())
        })?;
        let raw = read_tensor_bytes(
            &mut scale_file,
            scale_shard,
            candidate,
            scale_entry,
            expected_bytes,
        )?;

        let mut scales_bf16 = Vec::with_capacity(expected_scales);
        match scale_entry.dtype.as_str() {
            "BF16" => {
                for chunk in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    ensure!(
                        bf16_bits_to_f32(bits).is_finite(),
                        "non-finite BF16 block scale in {candidate}"
                    );
                    scales_bf16.push(bits);
                }
            }
            "F32" => {
                for chunk in raw.chunks_exact(4) {
                    let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    ensure!(val.is_finite(), "non-finite F32 block scale in {candidate}");
                    scales_bf16.push(f32_to_bf16_rne(val));
                }
            }
            "F16" => {
                for chunk in raw.chunks_exact(2) {
                    let val = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    ensure!(val.is_finite(), "non-finite F16 block scale in {candidate}");
                    scales_bf16.push(f32_to_bf16_rne(val));
                }
            }
            _ => unreachable!("dtype checked above"),
        }
        return Ok(Some(scales_bf16));
    }

    Ok(None)
}

/// Pack verified 2D `F8_E4M3` weight tensors (automatically attaching matching `128x128` BF16
/// block scales when present) into a SHA-256-authenticated `FLXL01` archive.
pub(crate) fn pack_checkpoint_tans_fp8(
    model_dir: &Path,
    shard_names: &[&str],
    out_path: &Path,
    dense_spine_only: bool,
) -> Result<TansPackReport> {
    ensure_parent_dir(out_path)?;
    let result = (|| -> Result<TansPackReport> {
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut global_index: HashMap<String, (usize, SafetensorEntry)> = HashMap::new();
        for (idx, &shard_name) in shard_names.iter().enumerate() {
            let parsed = parse_shard_header(model_dir, shard_name)?;
            for (name, entry) in &parsed.entries {
                global_index.insert(name.clone(), (idx, entry.clone()));
            }
            shards.push(parsed);
        }

        let mut writer = TansLosslessPackWriter::create(out_path)?;
        let mut packed_names = Vec::new();
        let mut tensors_skipped = 0usize;
        let mut block_scaled_tensors = 0usize;
        let mut total_elements = 0u64;
        let mut raw_bytes = 0u64;

        for shard in &shards {
            let mut file = File::open(&shard.path)
                .with_context(|| format!("failed to open shard {}", shard.path.display()))?;

            for (tensor_name, entry) in &shard.entries {
                if is_auxiliary_scale_or_metadata_tensor(tensor_name)
                    || super::spark_single_planner::is_nvme_offloaded_embed_tensor(tensor_name)
                    || (dense_spine_only && is_routed_expert_tensor(tensor_name))
                    || entry.dtype != "F8_E4M3"
                    || entry.shape.len() != 2
                {
                    tensors_skipped += 1;
                    continue;
                }
                let rows = entry.shape[0];
                let cols = entry.shape[1];
                if rows == 0 || cols == 0 {
                    tensors_skipped += 1;
                    continue;
                }

                let num_elems = rows.checked_mul(cols).with_context(|| {
                    format!("shape overflow for {tensor_name}: [{rows}, {cols}]")
                })?;
                let raw = read_tensor_bytes(&mut file, shard, tensor_name, entry, num_elems)?;

                let scales = load_matching_fp8_128x128_scales(
                    &shards,
                    &global_index,
                    tensor_name,
                    rows,
                    cols,
                )?;
                let mat = match scales.as_deref() {
                    Some(sc) => {
                        block_scaled_tensors += 1;
                        TansFp8Matrix::encode_fp8_blockscaled(
                            &raw,
                            rows,
                            cols,
                            sc,
                            TANS_FP8_DEFAULT_SCALE_BLOCK,
                            TANS_FP8_DEFAULT_SCALE_BLOCK,
                        )
                        .map_err(|err| {
                            anyhow::anyhow!(
                                "tANS-FP8 block-scaled encode failed for {tensor_name}: {err}"
                            )
                        })?
                    }
                    None => TansFp8Matrix::encode_fp8(&raw, rows, cols).map_err(|err| {
                        anyhow::anyhow!("tANS-FP8 encode failed for {tensor_name}: {err}")
                    })?,
                };

                let decoded = mat.decode_fp8().map_err(|err| {
                    anyhow::anyhow!("tANS-FP8 decode failed for {tensor_name}: {err}")
                })?;
                ensure!(
                    decoded.len() == raw.len() && count_u8_bit_diffs(&raw, &decoded) == 0,
                    "tANS-FP8 bit-exactness verification failed on {tensor_name}"
                );

                writer.add_tans_fp8_tensor(tensor_name, &mat)?;
                packed_names.push(tensor_name.clone());
                total_elements = total_elements
                    .checked_add(num_elems as u64)
                    .context("tANS-FP8 packed element count overflow")?;
                raw_bytes = raw_bytes
                    .checked_add(num_elems as u64)
                    .context("tANS-FP8 raw byte count overflow")?;
            }
        }

        ensure!(
            !packed_names.is_empty(),
            "no eligible 2D F8_E4M3 weight tensors found to pack into {}",
            out_path.display()
        );
        let _ = writer.finish()?;

        // Authenticate the finalized archive from disk: directory SHA-256 + per-tensor SHA-256 + decode.
        let mut reader = TansLosslessPackReader::open(out_path)?;
        ensure!(
            reader.len() == packed_names.len(),
            "FLXL01 FP8 archive tensor count mismatch: expected {}, got {}",
            packed_names.len(),
            reader.len()
        );
        for name in &packed_names {
            let _ = reader.read_tans_fp8_tensor(name)?;
        }

        let packed_bytes = fs::metadata(out_path)
            .with_context(|| format!("failed to stat {}", out_path.display()))?
            .len();
        let saved_bytes = raw_bytes.saturating_sub(packed_bytes);
        let bits_per_weight = (packed_bytes as f64 * 8.0) / (total_elements as f64);
        let compression_ratio = if packed_bytes > 0 {
            (raw_bytes as f64) / (packed_bytes as f64)
        } else {
            1.0
        };

        Ok(TansPackReport {
            codec: "tans_fp8",
            output_path: out_path.display().to_string(),
            dense_spine_only,
            tensors_packed: packed_names.len(),
            tensors_skipped,
            block_scaled_tensors,
            total_elements,
            raw_bytes,
            packed_bytes,
            saved_bytes,
            bits_per_weight,
            compression_ratio,
            bit_diffs: 0,
        })
    })();

    if result.is_err() {
        let _ = fs::remove_file(out_path);
    }
    result
}

fn encode_progressive_plane0_payload(prog: &ProgressiveBf16Matrix) -> Result<Vec<u8>> {
    let header_len: usize = 4 + 4 + 8 + 8;
    let total_len = header_len
        .checked_add(prog.w_packed.len())
        .and_then(|b| b.checked_add(prog.block_scales.len()))
        .context("Progressive-BF16 Plane-0 payload length overflow")?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(PROGRESSIVE_PLANE0_MAGIC);
    out.extend_from_slice(&prog.scale2.to_bits().to_le_bytes());
    out.extend_from_slice(&(prog.w_packed.len() as u64).to_le_bytes());
    out.extend_from_slice(&(prog.block_scales.len() as u64).to_le_bytes());
    out.extend_from_slice(&prog.w_packed);
    out.extend_from_slice(&prog.block_scales);
    Ok(out)
}

fn append_tans_byte_stream(out: &mut Vec<u8>, stream: &TansByteStream) {
    for &entry in &stream.tans_table {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    out.extend_from_slice(&(stream.tile_offsets.len() as u64).to_le_bytes());
    out.extend_from_slice(&(stream.blob.len() as u64).to_le_bytes());
    for &off in &stream.tile_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&stream.blob);
}

fn encode_progressive_plane1_payload(prog: &ProgressiveBf16Matrix) -> Result<Vec<u8>> {
    let total_len = 4usize
        .checked_add(prog.plane1_bytes())
        .and_then(|b| b.checked_add(4 * size_of::<u64>()))
        .context("Progressive-BF16 Plane-1 payload length overflow")?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(PROGRESSIVE_PLANE1_MAGIC);
    append_tans_byte_stream(&mut out, &prog.zz_lo);
    append_tans_byte_stream(&mut out, &prog.zz_hi);
    Ok(out)
}

fn read_tans_byte_stream(buf: &[u8], cursor: &mut usize) -> Result<TansByteStream> {
    let lut_bytes = TANS_TABLE_SIZE * size_of::<u32>();
    let header_end = cursor
        .checked_add(lut_bytes)
        .and_then(|c| c.checked_add(16))
        .filter(|&e| e <= buf.len())
        .context("truncated Progressive-BF16 tANS residual stream header")?;
    let mut tans_table = [0u32; TANS_TABLE_SIZE];
    for (slot, chunk) in tans_table
        .iter_mut()
        .zip(buf[*cursor..*cursor + lut_bytes].chunks_exact(4))
    {
        *slot = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let meta = &buf[*cursor + lut_bytes..header_end];
    let num_offsets = usize::try_from(u64::from_le_bytes(
        meta[0..8].try_into().expect("8-byte slice"),
    ))
    .context("Progressive-BF16 num_offsets exceeds usize")?;
    let blob_len = usize::try_from(u64::from_le_bytes(
        meta[8..16].try_into().expect("8-byte slice"),
    ))
    .context("Progressive-BF16 blob_len exceeds usize")?;
    *cursor = header_end;

    let offsets_bytes = num_offsets
        .checked_mul(size_of::<u64>())
        .context("Progressive-BF16 offsets byte size overflow")?;
    let data_end = cursor
        .checked_add(offsets_bytes)
        .and_then(|c| c.checked_add(blob_len))
        .filter(|&e| e <= buf.len())
        .context("truncated Progressive-BF16 tANS residual stream body")?;
    let mut tile_offsets = Vec::with_capacity(num_offsets);
    for chunk in buf[*cursor..*cursor + offsets_bytes].chunks_exact(8) {
        tile_offsets.push(u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    *cursor += offsets_bytes;
    let blob = buf[*cursor..data_end].to_vec();
    *cursor = data_end;
    Ok(TansByteStream {
        tans_table,
        blob,
        tile_offsets,
    })
}

/// Decode serialized `FLXP01` Plane-0 (`NVP0`) and Plane-1 (`TR16`) payloads back into a
/// [`ProgressiveBf16Matrix`] for bit-exact BF16 reconstruction.
pub(crate) fn decode_progressive_planes(
    rows: usize,
    cols: usize,
    plane0: &[u8],
    plane1: &[u8],
) -> Result<ProgressiveBf16Matrix> {
    ensure!(
        plane0.len() >= 24 && &plane0[0..4] == PROGRESSIVE_PLANE0_MAGIC,
        "invalid Progressive-BF16 Plane-0 payload header"
    );
    let scale2 = f32::from_bits(u32::from_le_bytes(
        plane0[4..8].try_into().expect("4-byte scale2"),
    ));
    let w_len = usize::try_from(u64::from_le_bytes(
        plane0[8..16].try_into().expect("8-byte w_len"),
    ))
    .context("Progressive-BF16 w_packed length exceeds usize")?;
    let s_len = usize::try_from(u64::from_le_bytes(
        plane0[16..24].try_into().expect("8-byte s_len"),
    ))
    .context("Progressive-BF16 block_scales length exceeds usize")?;
    let p0_expected = 24usize
        .checked_add(w_len)
        .and_then(|b| b.checked_add(s_len))
        .context("Progressive-BF16 Plane-0 section overflow")?;
    ensure!(
        p0_expected == plane0.len(),
        "Progressive-BF16 Plane-0 length mismatch: expected {p0_expected}, got {}",
        plane0.len()
    );
    let w_packed = plane0[24..24 + w_len].to_vec();
    let block_scales = plane0[24 + w_len..p0_expected].to_vec();

    ensure!(
        plane1.len() >= 4 && &plane1[0..4] == PROGRESSIVE_PLANE1_MAGIC,
        "invalid Progressive-BF16 Plane-1 payload header"
    );
    let mut cursor = 4usize;
    let zz_lo = read_tans_byte_stream(plane1, &mut cursor)?;
    let zz_hi = read_tans_byte_stream(plane1, &mut cursor)?;
    ensure!(
        cursor == plane1.len(),
        "Progressive-BF16 Plane-1 has {} trailing bytes",
        plane1.len() - cursor
    );

    Ok(ProgressiveBf16Matrix {
        rows,
        cols,
        w_packed,
        block_scales,
        scale2,
        zz_lo,
        zz_hi,
    })
}

/// Pack verified 2D `BF16` weight tensors (`K % 16 == 0`) into a SHA-256-authenticated `FLXP01`
/// Progressive-BF16 archive, parsing `(layer_idx, expert_id)` from HF tensor names and verifying
/// `0` differing bits plus full `ProgressiveWeightStore` manifest/SHA-256 read-back.
pub(crate) fn pack_checkpoint_progressive(
    model_dir: &Path,
    shard_names: &[&str],
    out_path: &Path,
    dense_spine_only: bool,
) -> Result<ProgressivePackReport> {
    ensure_parent_dir(out_path)?;
    let result = (|| -> Result<ProgressivePackReport> {
        let mut writer = ProgressivePackWriter::create(out_path)?;
        let mut tensors_packed = 0usize;
        let mut dense_tensors_packed = 0usize;
        let mut moe_expert_tensors_packed = 0usize;
        let mut tensors_skipped = 0usize;
        let mut total_elements = 0u64;
        let mut raw_bf16_bytes = 0u64;

        for &shard_name in shard_names {
            let shard = parse_shard_header(model_dir, shard_name)?;
            let mut file = File::open(&shard.path)
                .with_context(|| format!("failed to open shard {}", shard.path.display()))?;

            for (tensor_name, entry) in &shard.entries {
                if is_auxiliary_scale_or_metadata_tensor(tensor_name)
                    || (dense_spine_only && is_routed_expert_tensor(tensor_name))
                    || entry.dtype != "BF16"
                    || entry.shape.len() != 2
                {
                    tensors_skipped += 1;
                    continue;
                }
                let rows = entry.shape[0];
                let cols = entry.shape[1];
                if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
                    tensors_skipped += 1;
                    continue;
                }

                let rows_u32 = u32::try_from(rows)
                    .with_context(|| format!("rows exceeds u32 for {tensor_name}"))?;
                let cols_u32 = u32::try_from(cols)
                    .with_context(|| format!("cols exceeds u32 for {tensor_name}"))?;
                let num_elems = rows.checked_mul(cols).with_context(|| {
                    format!("shape overflow for {tensor_name}: [{rows}, {cols}]")
                })?;
                let expected_bytes = num_elems
                    .checked_mul(2)
                    .with_context(|| format!("byte size overflow for {tensor_name}"))?;
                let raw = read_tensor_bytes(&mut file, &shard, tensor_name, entry, expected_bytes)?;
                let mut bf16_bits = Vec::with_capacity(num_elems);
                for chunk in raw.chunks_exact(2) {
                    bf16_bits.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }

                let prog = ProgressiveBf16Matrix::encode_bf16_bits(&bf16_bits, rows, cols)
                    .with_context(|| format!("Progressive-BF16 encode failed for {tensor_name}"))?;
                let recon = prog.reconstruct_exact_bf16_bits().with_context(|| {
                    format!("Progressive-BF16 reconstruct failed for {tensor_name}")
                })?;
                ensure!(
                    recon.len() == bf16_bits.len() && count_u16_bit_diffs(&bf16_bits, &recon) == 0,
                    "Progressive-BF16 bit-exactness verification failed on {tensor_name}"
                );

                // Compute Plane-0 l_inf and Frobenius drift bounds for margin certification metadata.
                let p0_f32 = prog.dequantize_plane0_f32().with_context(|| {
                    format!("Progressive-BF16 Plane-0 dequant failed for {tensor_name}")
                })?;
                let mut delta_inf = 0.0_f32;
                let mut delta_frob_sq = 0.0_f64;
                for (&orig_bits, &p0_val) in bf16_bits.iter().zip(&p0_f32) {
                    let orig_val = bf16_bits_to_f32(orig_bits);
                    if orig_val.is_finite() && p0_val.is_finite() {
                        let err = (orig_val - p0_val).abs();
                        if err > delta_inf {
                            delta_inf = err;
                        }
                        delta_frob_sq += f64::from(err) * f64::from(err);
                    }
                }
                let delta_frob = delta_frob_sq.sqrt() as f32;

                let plane0_payload = encode_progressive_plane0_payload(&prog)?;
                let plane1_payload = encode_progressive_plane1_payload(&prog)?;
                let p0_bpw = ((plane0_payload.len() as f64 * 8.0) / (num_elems as f64)) as f32;
                let p1_bpw = ((plane1_payload.len() as f64 * 8.0) / (num_elems as f64)) as f32;

                let (layer_idx, expert_id) = parse_layer_and_expert_ids(tensor_name);
                let spec = match (layer_idx, expert_id) {
                    (Some(l), Some(e)) => {
                        moe_expert_tensors_packed += 1;
                        ProgressiveTensorSpec::moe_expert(tensor_name, rows_u32, cols_u32, l, e)
                    }
                    _ => {
                        dense_tensors_packed += 1;
                        ProgressiveTensorSpec::dense(tensor_name, rows_u32, cols_u32, layer_idx)
                    }
                }
                .with_bpw(p0_bpw, p1_bpw)
                .with_certified_drift(delta_inf, delta_frob);

                writer.append_tensor(spec, &plane0_payload, &plane1_payload)?;
                tensors_packed += 1;
                total_elements = total_elements
                    .checked_add(num_elems as u64)
                    .context("Progressive-BF16 element count overflow")?;
                raw_bf16_bytes = raw_bf16_bytes
                    .checked_add(expected_bytes as u64)
                    .context("Progressive-BF16 raw byte count overflow")?;
            }
        }

        ensure!(
            tensors_packed > 0,
            "no eligible 2D BF16 weight tensors (K % 16 == 0) found to pack into {}",
            out_path.display()
        );
        let manifest = writer.finish()?;

        // Authenticate the finalized FLXP01 archive from disk: preamble + manifest SHA-256 +
        // every Plane-0 and Plane-1 payload SHA-256.
        let store = ProgressiveWeightStore::open(out_path, ProgressiveBacking::InRam)?;
        ensure!(
            store.len() == tensors_packed,
            "FLXP01 archive tensor count mismatch: expected {tensors_packed}, got {}",
            store.len()
        );

        let plane0_bytes = manifest.total_plane0_bytes()?;
        let plane1_bytes = manifest.total_plane1_bytes()?;
        let archive_bytes = manifest.file_len();
        let elems_f64 = total_elements as f64;
        let plane0_bpw = (plane0_bytes as f64 * 8.0) / elems_f64;
        let plane1_bpw = (plane1_bytes as f64 * 8.0) / elems_f64;
        let total_bpw = plane0_bpw + plane1_bpw;
        let effective_bpw_10pct = plane0_bpw + PROGRESSIVE_ESCALATION_RATE_10PCT * plane1_bpw;

        Ok(ProgressivePackReport {
            output_path: out_path.display().to_string(),
            dense_spine_only,
            tensors_packed,
            dense_tensors_packed,
            moe_expert_tensors_packed,
            tensors_skipped,
            total_elements,
            raw_bf16_bytes,
            plane0_bytes,
            plane1_bytes,
            archive_bytes,
            plane0_bpw,
            plane1_bpw,
            total_bpw,
            effective_bpw_10pct,
            bit_diffs: 0,
        })
    })();

    if result.is_err() {
        let _ = fs::remove_file(out_path);
    }
    result
}

fn append_tans_pack_summary(out: &mut String, heading: &str, pack: &TansPackReport) {
    let spine_tag = if pack.dense_spine_only {
        " [dense-spine-only]"
    } else {
        ""
    };
    let _ = writeln!(out, "{heading}{spine_tag}:");
    let _ = writeln!(out, "  Output Archive:             {}", pack.output_path);
    let _ = writeln!(
        out,
        "  Tensors Packed:             {} ({} skipped, {} block-scaled)",
        pack.tensors_packed, pack.tensors_skipped, pack.block_scaled_tensors
    );
    let _ = writeln!(
        out,
        "  Raw -> Packed:              {:.6} GiB -> {:.6} GiB (saved {:.6} GiB)",
        pack.raw_bytes as f64 / BYTES_PER_GIB,
        pack.packed_bytes as f64 / BYTES_PER_GIB,
        pack.saved_bytes as f64 / BYTES_PER_GIB
    );
    let _ = writeln!(
        out,
        "  Rate / Fidelity:            {:.3} bpw ({:.3}x, {} bit diffs verified)",
        pack.bits_per_weight, pack.compression_ratio, pack.bit_diffs
    );
}

fn append_progressive_pack_summary(out: &mut String, pack: &ProgressivePackReport) {
    let spine_tag = if pack.dense_spine_only {
        " [dense-spine-only]"
    } else {
        ""
    };
    let _ = writeln!(out, "Packed Progressive-BF16 (FLXP01){spine_tag}:");
    let _ = writeln!(out, "  Output Archive:             {}", pack.output_path);
    let _ = writeln!(
        out,
        "  Tensors Packed:             {} ({} dense, {} routed-MoE, {} skipped)",
        pack.tensors_packed,
        pack.dense_tensors_packed,
        pack.moe_expert_tensors_packed,
        pack.tensors_skipped
    );
    let _ = writeln!(
        out,
        "  Plane-0 (NVFP4):            {:.6} GiB ({:.3} bpw)",
        pack.plane0_bytes as f64 / BYTES_PER_GIB,
        pack.plane0_bpw
    );
    let _ = writeln!(
        out,
        "  Plane-1 (tANS Residual):    {:.6} GiB ({:.3} bpw)",
        pack.plane1_bytes as f64 / BYTES_PER_GIB,
        pack.plane1_bpw
    );
    let _ = writeln!(
        out,
        "  Total / Fidelity:           {:.6} GiB ({:.3} bpw total, {:.3} bpw @ 10% esc, {} bit diffs verified)",
        pack.archive_bytes as f64 / BYTES_PER_GIB,
        pack.total_bpw,
        pack.effective_bpw_10pct,
        pack.bit_diffs
    );
}

fn throughput_gb_per_sec(total_bytes: u64, elapsed_secs: f64) -> f64 {
    if elapsed_secs > 0.0 {
        (total_bytes as f64 / BYTES_PER_GB) / elapsed_secs
    } else {
        0.0
    }
}

/// Format an element count into human-friendly parameter units (`30.4B`, `125.0M`, `4.2K`, `512`).
#[must_use]
pub(crate) fn format_param_count(elements: u64) -> String {
    if elements >= 1_000_000_000 {
        format!("{:.1}B", elements as f64 / 1e9)
    } else if elements >= 1_000_000 {
        format!("{:.1}M", elements as f64 / 1e6)
    } else if elements >= 1_000 {
        format!("{:.1}K", elements as f64 / 1e3)
    } else {
        elements.to_string()
    }
}

/// Format a crisp human-readable verification/attestation summary.
#[must_use]
pub(crate) fn format_human_summary(
    mode: &str,
    cert: &WeightAttestationCertificate,
    eym_sidecar: Option<&EymSidecarReport>,
    lossless_benchmark: Option<&LosslessBenchmarkReport>,
    elapsed_secs: f64,
    throughput_gb_s: f64,
    output_path: Option<&str>,
) -> String {
    let mut out = String::with_capacity(768);
    let banner = if mode == "verify" {
        "Flux Weight Verification — CERTIFICATE VERIFIED"
    } else {
        "Flux Weight Verification — ATTESTED"
    };
    let _ = writeln!(out, "{banner}");
    let _ = writeln!(out, "====================================================");
    let _ = writeln!(out, "Schema:        {}", cert.schema);
    let _ = writeln!(out, "Shards:        {}", cert.total_shards);
    let _ = writeln!(out, "Tensors:       {}", cert.total_tensors);
    let _ = writeln!(
        out,
        "Parameters:    {} ({} elements)",
        format_param_count(cert.total_elements),
        cert.total_elements
    );
    let _ = writeln!(
        out,
        "Scanned:       {:.3} GiB in {:.2}s ({:.2} GB/s)",
        cert.total_bytes as f64 / BYTES_PER_GIB,
        elapsed_secs,
        throughput_gb_s
    );
    let p = &cert.poison_summary;
    let _ = writeln!(
        out,
        "Zero-Poison:   {} NaN / {} Inf / {} FP8-NaN / {} E8M0-NaN (E5M2 non-finite: {})",
        p.nan_count,
        p.inf_count,
        p.fp8_e4m3_nan_count,
        p.fp8_e8m0_nan_count,
        p.fp8_e5m2_non_finite_count
    );
    let _ = writeln!(
        out,
        "BF16 FTZ Risk: {} element(s) in [0x0080..=0x04DF] ({} on scale/norm tensors)",
        cert.bf16_ftz_danger_count, cert.bf16_ftz_danger_scale_count
    );
    let _ = writeln!(out, "Merkle Root:   {}", cert.merkle_root);
    if let Some(path) = output_path {
        let _ = writeln!(out, "Certificate:   {path}");
    }
    if let Some(audit) = &cert.nvfp4_scale_audit {
        let _ = writeln!(
            out,
            "NVFP4 Scale Audit: {} module(s), {} block scale(s)",
            audit.nvfp4_module_count, audit.total_block_scales
        );
        let _ = writeln!(
            out,
            "  Saturated 448.0 Scales:     {}",
            audit.saturated_448_block_scales
        );
        let _ = writeln!(
            out,
            "  Subnormal (2^-9) / Zero:    {} / {}",
            audit.min_subnormal_block_scales, audit.zero_block_scales
        );
        if let (Some(min_s2), Some(max_s2)) = (audit.min_weight_scale_2, audit.max_weight_scale_2) {
            let _ = writeln!(
                out,
                "  weight_scale_2 Range:       {min_s2:.6e} ..= {max_s2:.6e}"
            );
        }
        if let Some(max_norm) = audit.max_norm_weight_inf {
            let _ = writeln!(out, "  Max RMSNorm |w|_inf:        {max_norm:.6e}");
        }
    }
    if let Some(drift) = &cert.drift_report {
        let _ = writeln!(
            out,
            "W2 Drift:      {} 2D tensor(s) certified (rank-{} Weyl deflation, {} skipped)",
            drift.tensors_compared, drift.deflate_rank, drift.tensors_skipped
        );
        let _ = writeln!(
            out,
            "  Max Weyl Spectral Upper:    {:.6e}",
            drift.max_weyl_spectral_upper
        );
        let _ = writeln!(
            out,
            "  Max Schur Spectral Upper:   {:.6e}",
            drift.max_schur_spectral_upper
        );
        let _ = writeln!(
            out,
            "  Max Frobenius Upper:        {:.6e}",
            drift.max_frobenius_upper
        );
        let _ = writeln!(
            out,
            "  Max Relative Frob Upper:    {:.6e}",
            drift.max_relative_frobenius_upper
        );
        let _ = writeln!(
            out,
            "  Max Element Abs Error:      {:.6e}",
            drift.max_abs_error
        );
    }
    if let Some(eym) = eym_sidecar {
        let mode_label = if eym.orthogonal_project {
            "orthogonal-project"
        } else {
            "standard"
        };
        let _ = writeln!(
            out,
            "EYM Sidecar:   {} module(s) extracted ({} unchanged, {} below threshold, rank={}, mode={mode_label})",
            eym.modules_extracted, eym.modules_unchanged, eym.modules_below_threshold, eym.rank
        );
        let _ = writeln!(
            out,
            "  Output Artifact:            {} ({:.3} MiB)",
            eym.output_path,
            eym.output_bytes as f64 / BYTES_PER_MIB
        );
        if let Some(gap) = eym.mean_spectral_gap_ratio {
            let _ = writeln!(out, "  Mean sv1/sv2 Spectral Gap:  {gap:.3}x");
        }
        let _ = writeln!(
            out,
            "  Max Spectral (Raw->Rep):    {:.6e} -> {:.6e} (BF16: {:.6e})",
            eym.max_raw_spectral_upper,
            eym.max_repaired_spectral_upper,
            eym.max_bf16_repaired_spectral_upper
        );
        let _ = writeln!(
            out,
            "  Mean Spectral (Raw->Rep):   {:.6e} -> {:.6e} (BF16: {:.6e})",
            eym.mean_raw_spectral_upper,
            eym.mean_repaired_spectral_upper,
            eym.mean_bf16_repaired_spectral_upper
        );
        let _ = writeln!(
            out,
            "  Mean Frobenius (Raw->BF16): {:.6e} -> {:.6e}",
            eym.mean_raw_frobenius_upper, eym.mean_bf16_repaired_frobenius_upper
        );
        if let Some(leak) = eym.max_orthogonal_complement_leak_upper {
            let _ = writeln!(out, "  Max Ortho Complement Leak:  {leak:.6e}");
        }
    }
    if let Some(bench) = lossless_benchmark {
        let sample_note = if bench.max_benchmark_tensors > 0 {
            format!(" [sample limit: {}]", bench.max_benchmark_tensors)
        } else {
            String::new()
        };
        if bench.tans_tensors_tested > 0
            || bench.progressive_tensors_tested > 0
            || bench.tans_fp8_tensors_tested == 0
        {
            let _ = writeln!(out, "Lossless BF16 Benchmark{sample_note}:");
            let _ = writeln!(
                out,
                "  Tensors Tested:             {} tANS-BF16 / {} Progressive-BF16 ({} skipped)",
                bench.tans_tensors_tested, bench.progressive_tensors_tested, bench.tensors_skipped
            );
            let _ = writeln!(
                out,
                "  Raw BF16 Size:              {:.6} GiB ({} elements)",
                bench.tans_raw_bytes as f64 / BYTES_PER_GIB,
                bench.tans_total_elements
            );
            let _ = writeln!(
                out,
                "  tANS-BF16 Compressed:       {:.6} GiB ({:.3} bpw, {:.3}x, {} bit diffs verified)",
                bench.tans_compressed_bytes as f64 / BYTES_PER_GIB,
                bench.tans_bits_per_weight,
                bench.tans_compression_ratio,
                bench.tans_bit_diffs
            );
            let _ = writeln!(
                out,
                "  Progressive-BF16:           Plane0 {:.3} bpw + Plane1 {:.3} bpw = {:.3} bpw ({} bit diffs verified)",
                bench.progressive_plane0_bpw,
                bench.progressive_plane1_bpw,
                bench.progressive_total_bpw,
                bench.progressive_bit_diffs
            );
            let _ = writeln!(
                out,
                "  Progressive Eff (10% esc):  {:.3} bpw",
                bench.progressive_effective_bpw_10pct
            );
        }
        if bench.tans_fp8_tensors_tested > 0 {
            let _ = writeln!(out, "Lossless FP8 Benchmark{sample_note}:");
            let _ = writeln!(
                out,
                "  Tensors Tested:             {} tANS-FP8 ({} skipped)",
                bench.tans_fp8_tensors_tested, bench.tensors_skipped
            );
            let _ = writeln!(
                out,
                "  Raw FP8 Size:               {:.6} GiB ({} elements)",
                bench.tans_fp8_raw_bytes as f64 / BYTES_PER_GIB,
                bench.tans_fp8_total_elements
            );
            let _ = writeln!(
                out,
                "  tANS-FP8 Compressed:        {:.6} GiB ({:.3} bpw, {:.3}x, {} bit diffs verified)",
                bench.tans_fp8_compressed_bytes as f64 / BYTES_PER_GIB,
                bench.tans_fp8_bits_per_weight,
                bench.tans_fp8_compression_ratio,
                bench.tans_fp8_bit_diffs
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{EntryCli, EntryCommand};
    use clap::Parser;
    use serde_json::{Map, Value, json};
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEST_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "flux-cli-verify-weights-{tag}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn default_verify_args(model_dir: PathBuf) -> VerifyWeightsArgs {
        VerifyWeightsArgs {
            model_dir,
            output: None,
            verify_cert: None,
            reference: None,
            deflate_rank: DEFAULT_DEFLATE_RANK,
            json: false,
            fail_on_ftz_risk: false,
            extract_eym_sidecar: None,
            eym_rank: DEFAULT_EYM_RANK,
            orthogonal_project: false,
            min_rel_frob: DEFAULT_MIN_REL_FROB,
            benchmark_lossless: false,
            spark_plan: false,
            max_benchmark_tensors: 0,
            pack_tans_bf16: None,
            pack_tans_fp8: None,
            pack_progressive: None,
            pack_dense_spine_only: false,
        }
    }

    fn write_f32_model(dir: &Path, values: &[f32]) {
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut header = Map::new();
        header.insert(
            "layer0.weight".to_owned(),
            json!({
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, raw.len()]
            }),
        );
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&raw);
        fs::write(dir.join("model.safetensors"), out).unwrap();
    }

    #[test]
    fn cli_parses_verify_weights_flags_and_conflicts() {
        let parsed = EntryCli::try_parse_from([
            "flux-cli",
            "verify-weights",
            "/tmp/ckpt",
            "--output",
            "/tmp/weights.cert.json",
            "--reference",
            "/tmp/bf16",
            "--deflate-rank",
            "6",
            "--json",
            "--fail-on-ftz-risk",
            "--extract-eym-sidecar",
            "/tmp/eym.safetensors",
            "--eym-rank",
            "2",
            "--orthogonal-project",
            "--min-rel-frob",
            "0.005",
            "--benchmark-lossless",
            "--spark-plan",
            "--max-benchmark-tensors",
            "24",
            "--pack-tans-bf16",
            "/tmp/out_bf16.flxl",
            "--pack-tans-fp8",
            "/tmp/out_fp8.flxl",
            "--pack-progressive",
            "/tmp/out_prog.flxp",
            "--pack-dense-spine-only",
        ])
        .unwrap();
        let EntryCommand::VerifyWeights(args) = parsed.command else {
            panic!("expected VerifyWeights subcommand");
        };
        assert_eq!(args.model_dir, PathBuf::from("/tmp/ckpt"));
        assert_eq!(args.output, Some(PathBuf::from("/tmp/weights.cert.json")));
        assert_eq!(args.reference, Some(PathBuf::from("/tmp/bf16")));
        assert_eq!(args.deflate_rank, 6);
        assert!(args.json);
        assert!(args.fail_on_ftz_risk);
        assert_eq!(args.verify_cert, None);
        assert_eq!(
            args.extract_eym_sidecar,
            Some(PathBuf::from("/tmp/eym.safetensors"))
        );
        assert_eq!(args.eym_rank, 2);
        assert!(args.orthogonal_project);
        assert!((args.min_rel_frob - 0.005).abs() < 1e-12);
        assert!(args.benchmark_lossless);
        assert!(args.spark_plan);
        assert_eq!(args.max_benchmark_tensors, 24);
        assert_eq!(
            args.pack_tans_bf16,
            Some(PathBuf::from("/tmp/out_bf16.flxl"))
        );
        assert_eq!(args.pack_tans_fp8, Some(PathBuf::from("/tmp/out_fp8.flxl")));
        assert_eq!(
            args.pack_progressive,
            Some(PathBuf::from("/tmp/out_prog.flxp"))
        );
        assert!(args.pack_dense_spine_only);

        // Verify defaults when optional flags are omitted.
        let minimal =
            EntryCli::try_parse_from(["flux-cli", "verify-weights", "/tmp/ckpt"]).unwrap();
        let EntryCommand::VerifyWeights(min_args) = minimal.command else {
            panic!("expected VerifyWeights subcommand");
        };
        assert_eq!(min_args.extract_eym_sidecar, None);
        assert_eq!(min_args.eym_rank, 1);
        assert!(!min_args.orthogonal_project);
        assert!((min_args.min_rel_frob - 1e-4).abs() < 1e-12);
        assert!(!min_args.benchmark_lossless);
        assert!(!min_args.spark_plan);
        assert_eq!(min_args.max_benchmark_tensors, 0);
        assert_eq!(min_args.pack_tans_bf16, None);
        assert_eq!(min_args.pack_tans_fp8, None);
        assert_eq!(min_args.pack_progressive, None);
        assert!(!min_args.pack_dense_spine_only);

        // --pack-* flags conflict with --verify-cert.
        for flag in ["--pack-tans-bf16", "--pack-tans-fp8", "--pack-progressive"] {
            assert!(
                EntryCli::try_parse_from([
                    "flux-cli",
                    "verify-weights",
                    "/tmp/ckpt",
                    flag,
                    "/tmp/out.pack",
                    "--verify-cert",
                    "/tmp/in.json",
                ])
                .is_err(),
                "{flag} must conflict with --verify-cert"
            );
        }

        // --benchmark-lossless conflicts with --verify-cert.
        assert!(
            EntryCli::try_parse_from([
                "flux-cli",
                "verify-weights",
                "/tmp/ckpt",
                "--benchmark-lossless",
                "--verify-cert",
                "/tmp/in.json",
            ])
            .is_err()
        );

        // --extract-eym-sidecar requires --reference.
        assert!(
            EntryCli::try_parse_from([
                "flux-cli",
                "verify-weights",
                "/tmp/ckpt",
                "--extract-eym-sidecar",
                "/tmp/eym.safetensors",
            ])
            .is_err()
        );

        // --output conflicts with --verify-cert.
        assert!(
            EntryCli::try_parse_from([
                "flux-cli",
                "verify-weights",
                "/tmp/ckpt",
                "--output",
                "/tmp/out.json",
                "--verify-cert",
                "/tmp/in.json",
            ])
            .is_err()
        );
    }

    #[test]
    fn end_to_end_attest_write_verify_and_tamper_reject() {
        let model = TempDir::new("e2e-model");
        let ref_model = TempDir::new("e2e-ref");
        write_f32_model(ref_model.path(), &[1.0, 2.0, -1.0, 0.5]);
        write_f32_model(model.path(), &[1.01, 1.99, -1.02, 0.51]);

        let cert_path = model.path().join("weights.cert.json");
        run(VerifyWeightsArgs {
            output: Some(cert_path.clone()),
            reference: Some(ref_model.path().to_path_buf()),
            deflate_rank: 2,
            fail_on_ftz_risk: true,
            ..default_verify_args(model.path().to_path_buf())
        })
        .unwrap();
        assert!(cert_path.is_file());

        // Offline verify succeeds.
        run(VerifyWeightsArgs {
            verify_cert: Some(cert_path.clone()),
            json: true,
            fail_on_ftz_risk: true,
            ..default_verify_args(model.path().to_path_buf())
        })
        .unwrap();

        // Tamper 1 byte in model.safetensors -> verify fails closed.
        let shard = model.path().join("model.safetensors");
        let mut bytes = fs::read(&shard).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&shard, bytes).unwrap();

        assert!(
            run(VerifyWeightsArgs {
                verify_cert: Some(cert_path),
                ..default_verify_args(model.path().to_path_buf())
            })
            .is_err()
        );
    }

    fn write_nvfp4_model(dir: &Path, o_proj_packed: &[u8], scales: &[u8], scale2: f32) {
        let mut header = Map::new();
        let mut data = Vec::new();
        let s2_bytes = scale2.to_le_bytes();
        let norm_bytes: Vec<u8> = [0x3f80u16, 0x4000u16]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let entries: &[(&str, &str, &[usize], &[u8])] = &[
            (
                "layers.0.self_attn.o_proj.weight",
                "U8",
                &[4, 16],
                o_proj_packed,
            ),
            (
                "layers.0.self_attn.o_proj.weight_scale",
                "F8_E4M3",
                &[4, 2],
                scales,
            ),
            (
                "layers.0.self_attn.o_proj.weight_scale_2",
                "F32",
                &[1],
                &s2_bytes,
            ),
            ("layers.0.input_layernorm.weight", "BF16", &[2], &norm_bytes),
        ];
        for &(name, dtype, shape, raw) in entries {
            let start = data.len();
            data.extend_from_slice(raw);
            header.insert(
                name.to_owned(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, data.len()]
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        fs::write(dir.join("model.safetensors"), out).unwrap();
    }

    #[test]
    fn end_to_end_nvfp4_scale_audit_and_eym_sidecar_extraction() {
        let ref_dir = TempDir::new("nvfp4-cli-ref");
        let cand_dir = TempDir::new("nvfp4-cli-cand");
        let out_dir = TempDir::new("nvfp4-cli-out");

        let ref_packed = vec![0x22u8; 4 * 16];
        let mut cand_packed = ref_packed.clone();
        for b in &mut cand_packed[0..16] {
            *b = 0x66;
        }
        let scales = vec![0x7eu8, 0x38, 0x01, 0x00, 0x38, 0x38, 0x38, 0x38];
        write_nvfp4_model(ref_dir.path(), &ref_packed, &scales, 0.01);
        write_nvfp4_model(cand_dir.path(), &cand_packed, &scales, 0.01);

        let cert_path = out_dir.path().join("weights.cert.json");
        let sidecar_path = out_dir.path().join("ablit.eym.safetensors");

        run(VerifyWeightsArgs {
            output: Some(cert_path.clone()),
            reference: Some(ref_dir.path().to_path_buf()),
            deflate_rank: 2,
            json: true,
            extract_eym_sidecar: Some(sidecar_path.clone()),
            eym_rank: 1,
            orthogonal_project: true,
            min_rel_frob: 1e-4,
            ..default_verify_args(cand_dir.path().to_path_buf())
        })
        .unwrap();

        assert!(cert_path.is_file());
        assert!(sidecar_path.is_file());

        let cert: WeightAttestationCertificate =
            serde_json::from_str(&fs::read_to_string(&cert_path).unwrap()).unwrap();
        let audit = cert.nvfp4_scale_audit.expect("NVFP4 scale audit populated");
        assert_eq!(audit.nvfp4_module_count, 1);
        assert_eq!(audit.saturated_448_block_scales, 1);
        assert_eq!(audit.min_subnormal_block_scales, 1);
        assert_eq!(audit.zero_block_scales, 1);
        assert_eq!(audit.max_norm_weight_inf, Some(2.0));

        // Verify human summary renders both NVFP4 Scale Audit and EYM Sidecar sections cleanly.
        let sidecar_report = extract_eym_sidecar(
            ref_dir.path(),
            cand_dir.path(),
            &sidecar_path,
            &EymExtractOptions {
                rank: 1,
                orthogonal_project: true,
                min_rel_frob: 1e-4,
                max_modules: None,
            },
        )
        .unwrap();
        let summary =
            format_human_summary("attest", &cert, Some(&sidecar_report), None, 0.1, 1.0, None);
        assert!(summary.contains("NVFP4 Scale Audit:"));
        assert!(summary.contains("Saturated 448.0 Scales:"));
        assert!(summary.contains("EYM Sidecar:"));
        assert!(summary.contains("Max Ortho Complement Leak:"));
    }

    #[test]
    fn end_to_end_benchmark_lossless_bf16_checkpoint_zero_bit_diffs() {
        use spark_model::atlas_quant::progressive_bf16::f32_to_bf16_rne;

        let dir = TempDir::new("e2e-lossless-bf16");

        // Deterministic PRNG generating Gaussian-like BF16 weights centered around ~0.02.
        let mut state: u64 = 0x7A45_BF16_CAFE_1234;
        let mut next_bf16 = || -> u16 {
            let mut sum = 0.0_f64;
            for _ in 0..6 {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let u = ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
                sum += u - 0.5;
            }
            f32_to_bf16_rne((sum * 0.03) as f32)
        };

        let w0: Vec<u16> = (0..(128 * 256)).map(|_| next_bf16()).collect();
        let w1: Vec<u16> = (0..(7 * 288)).map(|_| next_bf16()).collect();
        let w_prog_only: Vec<u16> = (0..(4 * 48)).map(|_| next_bf16()).collect();
        let norm_1d: Vec<u16> = vec![0x3F80; 64];

        let mut header = Map::new();
        let mut data = Vec::new();
        let entries: &[(&str, &[usize], &[u16])] = &[
            ("layers.0.mlp.gate_proj.weight", &[128, 256], &w0),
            ("layers.0.self_attn.o_proj.weight", &[7, 288], &w1),
            ("layers.0.proj_k48.weight", &[4, 48], &w_prog_only),
            ("layers.0.input_layernorm.weight", &[64], &norm_1d),
        ];
        for &(name, shape, vals) in entries {
            let start = data.len();
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                name.to_owned(),
                json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [start, data.len()]
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        fs::write(dir.path().join("model.safetensors"), out).unwrap();

        // Direct benchmark report verification.
        let report = benchmark_lossless_checkpoint(dir.path(), &["model.safetensors"]).unwrap();
        assert_eq!(report.tans_tensors_tested, 2);
        assert_eq!(report.tans_total_elements, (128 * 256 + 7 * 288) as u64);
        assert_eq!(report.tans_raw_bytes, report.tans_total_elements * 2);
        assert_eq!(report.tans_bit_diffs, 0);
        assert!(report.tans_bits_per_weight > 8.0 && report.tans_bits_per_weight < 16.0);
        assert!(report.tans_compression_ratio > 1.0);

        assert_eq!(report.progressive_tensors_tested, 3);
        assert_eq!(
            report.progressive_total_elements,
            (128 * 256 + 7 * 288 + 4 * 48) as u64
        );
        assert_eq!(report.progressive_bit_diffs, 0);
        assert!(report.progressive_plane0_bpw > 4.4 && report.progressive_plane0_bpw < 4.7);
        assert!(report.progressive_effective_bpw_10pct < report.progressive_total_bpw);
        assert_eq!(report.tensors_skipped, 1);

        // Full CLI `run()` path in both human and JSON modes.
        run(VerifyWeightsArgs {
            benchmark_lossless: true,
            ..default_verify_args(dir.path().to_path_buf())
        })
        .unwrap();

        run(VerifyWeightsArgs {
            json: true,
            benchmark_lossless: true,
            ..default_verify_args(dir.path().to_path_buf())
        })
        .unwrap();

        let cert = verify_checkpoint_weights(
            dir.path(),
            &VerifyWeightsOptions {
                reference_dir: None,
                deflate_rank: DEFAULT_DEFLATE_RANK,
                fail_on_ftz_risk: false,
            },
        )
        .unwrap();
        let summary = format_human_summary("attest", &cert, None, Some(&report), 0.1, 1.0, None);
        assert!(summary.contains("Lossless BF16 Benchmark:"));
        assert!(summary.contains("tANS-BF16 Compressed:"));
        assert!(summary.contains("0 bit diffs verified"));
        assert!(summary.contains("Progressive-BF16:"));
        assert!(summary.contains("Progressive Eff (10% esc):"));
    }

    #[test]
    fn param_count_and_human_summary_formatting() {
        assert_eq!(format_param_count(30_400_000_000), "30.4B");
        assert_eq!(format_param_count(125_000_000), "125.0M");
        assert_eq!(format_param_count(4_200), "4.2K");
        assert_eq!(format_param_count(512), "512");
    }

    #[test]
    fn verify_receipt_cli_accepts_valid_and_rejects_tampered_json() {
        use spark_server::proof_receipt::{
            GrammarAdmission, ProofReceiptBuilder, TokenAttestation, TokenMarginOutcome,
            TokenProvenance, sha256_hex,
        };

        let parsed =
            EntryCli::try_parse_from(["flux-cli", "verify-receipt", "/tmp/r.json", "--json"])
                .unwrap();
        let EntryCommand::VerifyReceipt(args) = parsed.command else {
            panic!("expected VerifyReceipt subcommand");
        };
        assert_eq!(args.receipt_path, PathBuf::from("/tmp/r.json"));
        assert!(args.json);

        let dir = TempDir::new("e2e-receipt");
        let receipt_path = dir.path().join("receipt.json");
        let mut builder = ProofReceiptBuilder::new("muse-glimmer-1.5-30b-nvfp4");
        builder
            .weight_merkle_root(sha256_hex(b"merkle"))
            .grammar_fsm_sha256(sha256_hex(b"fsm"))
            .record_token(TokenAttestation {
                token_id: 42,
                grammar: GrammarAdmission::Admitted,
                margin: TokenMarginOutcome::CertifiedBf16Exact {
                    error_radius_upper: 1e-4,
                },
                provenance: TokenProvenance::TargetDirect,
            });
        let receipt = builder.finish();
        fs::write(
            &receipt_path,
            serde_json::to_string_pretty(&receipt).unwrap(),
        )
        .unwrap();

        run_verify_receipt(VerifyReceiptArgs {
            receipt_path: receipt_path.clone(),
            json: true,
        })
        .unwrap();

        // Tamper 1 character in the serialized model_id -> fail-closed error.
        let tampered = fs::read_to_string(&receipt_path)
            .unwrap()
            .replace("muse-glimmer-1.5-30b-nvfp4", "muse-glimmer-1.5-30b-nvfp5");
        fs::write(&receipt_path, tampered).unwrap();
        assert!(
            run_verify_receipt(VerifyReceiptArgs {
                receipt_path,
                json: false,
            })
            .is_err()
        );
    }

    fn write_safetensors_fixture(
        dir: &Path,
        shard_name: &str,
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) {
        let mut header = Map::new();
        let mut data = Vec::new();
        for &(name, dtype, shape, raw) in tensors {
            let start = data.len();
            data.extend_from_slice(raw);
            header.insert(
                name.to_owned(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, data.len()]
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        fs::write(dir.join(shard_name), out).unwrap();
    }

    fn synthetic_bf16_bits(seed: u64, len: usize) -> Vec<u16> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let mut sum = 0.0_f64;
            for _ in 0..6 {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let u = ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
                sum += u - 0.5;
            }
            out.push(f32_to_bf16_rne((sum * 0.04) as f32));
        }
        out
    }

    fn bf16_to_le_bytes(bits: &[u16]) -> Vec<u8> {
        bits.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn synthetic_fp8_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let bucket = ((x >> 56) & 0x7) as u8;
            let exp4: u8 = match bucket {
                0..=3 => 6,
                4..=5 => 7,
                6 => 5,
                _ => 8,
            };
            let sign = ((x >> 63) & 1) as u8;
            let mant = ((x >> 48) & 0x7) as u8;
            out.push((sign << 7) | (exp4 << 3) | mant);
        }
        out
    }

    #[test]
    fn spark_plan_fast_metadata_only_mode_runs_human_and_json() {
        let dir = TempDir::new("spark-plan-fast");
        // Write config.json ONLY (no weight payloads required, proving <100ms metadata-only path
        // bypasses verify_checkpoint_weights completely).
        let cfg = json!({
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "intermediate_size": 14336,
            "vocab_size": 151936
        });
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec_pretty(&cfg).unwrap(),
        )
        .unwrap();

        // Both human and JSON --spark-plan succeed even with zero safetensors shards on disk.
        run(VerifyWeightsArgs {
            spark_plan: true,
            json: false,
            ..default_verify_args(dir.path().to_path_buf())
        })
        .unwrap();

        run(VerifyWeightsArgs {
            spark_plan: true,
            json: true,
            ..default_verify_args(dir.path().to_path_buf())
        })
        .unwrap();
    }

    #[test]
    fn fp8_benchmark_lossless_and_max_tensor_sampling_zero_bit_diffs() {
        let dir = TempDir::new("e2e-fp8-bench");
        let w_attn = synthetic_fp8_bytes(0xF800_0001, 256 * 512);
        let w_ffn = synthetic_fp8_bytes(0xF800_0002, 135 * 259);
        let w_scale_inv = bf16_to_le_bytes(&[0x3F80u16; 2 * 4]);
        let w_bf16 = bf16_to_le_bytes(&synthetic_bf16_bits(0xBF16_0001, 32 * 64));

        write_safetensors_fixture(
            dir.path(),
            "model.safetensors",
            &[
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "F8_E4M3",
                    &[256, 512],
                    &w_attn,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight_scale_inv",
                    "BF16",
                    &[2, 4],
                    &w_scale_inv,
                ),
                (
                    "model.layers.0.mlp.gate_proj.weight",
                    "F8_E4M3",
                    &[135, 259],
                    &w_ffn,
                ),
                ("lm_head.weight", "BF16", &[32, 64], &w_bf16),
            ],
        );

        let full = benchmark_lossless_checkpoint(dir.path(), &["model.safetensors"]).unwrap();
        assert_eq!(full.tans_fp8_tensors_tested, 2);
        assert_eq!(full.tans_fp8_total_elements, (256 * 512 + 135 * 259) as u64);
        assert_eq!(full.tans_fp8_raw_bytes, full.tans_fp8_total_elements);
        assert_eq!(full.tans_fp8_bit_diffs, 0);
        assert!(full.tans_fp8_bits_per_weight > 4.0 && full.tans_fp8_bits_per_weight < 8.0);
        assert!(full.tans_fp8_compression_ratio > 1.0);
        assert_eq!(full.tans_tensors_tested, 1);
        assert_eq!(full.progressive_tensors_tested, 1);
        assert_eq!(full.tensors_skipped, 1); // weight_scale_inv skipped
        assert!(!full.reached_tensor_limit);

        // Sampling cap `--max-benchmark-tensors 1` stops after 1 eligible tensor.
        let sampled =
            benchmark_lossless_checkpoint_with_limit(dir.path(), &["model.safetensors"], 1)
                .unwrap();
        assert_eq!(
            sampled.tans_fp8_tensors_tested + sampled.progressive_tensors_tested,
            1
        );
        assert!(sampled.reached_tensor_limit);
        assert_eq!(sampled.max_benchmark_tensors, 1);

        let cert = verify_checkpoint_weights(
            dir.path(),
            &VerifyWeightsOptions {
                reference_dir: None,
                deflate_rank: DEFAULT_DEFLATE_RANK,
                fail_on_ftz_risk: false,
            },
        )
        .unwrap();
        let summary = format_human_summary("attest", &cert, None, Some(&full), 0.1, 1.0, None);
        assert!(summary.contains("Lossless FP8 Benchmark:"));
        assert!(summary.contains("tANS-FP8 Compressed:"));
        assert!(summary.contains("0 bit diffs verified"));

        // Full CLI run with --benchmark-lossless --spark-plan --max-benchmark-tensors 2.
        run(VerifyWeightsArgs {
            benchmark_lossless: true,
            spark_plan: true,
            max_benchmark_tensors: 2,
            json: true,
            ..default_verify_args(dir.path().to_path_buf())
        })
        .unwrap();
    }

    #[test]
    fn pack_tans_bf16_roundtrip_and_dense_spine_only_filter() {
        let dir = TempDir::new("e2e-pack-tans-bf16");
        let w_attn = synthetic_bf16_bits(0x1001, 256 * 512);
        let w_shared = synthetic_bf16_bits(0x1002, 128 * 256);
        let w_expert = synthetic_bf16_bits(0x1003, 128 * 256);
        let norm_1d = vec![0x3F80u16; 64];

        write_safetensors_fixture(
            dir.path(),
            "model.safetensors",
            &[
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "BF16",
                    &[256, 512],
                    &bf16_to_le_bytes(&w_attn),
                ),
                (
                    "model.layers.0.mlp.shared_expert.gate_proj.weight",
                    "BF16",
                    &[128, 256],
                    &bf16_to_le_bytes(&w_shared),
                ),
                (
                    "model.layers.0.mlp.experts.0.gate_proj.weight",
                    "BF16",
                    &[128, 256],
                    &bf16_to_le_bytes(&w_expert),
                ),
                (
                    "model.layers.0.input_layernorm.weight",
                    "BF16",
                    &[64],
                    &bf16_to_le_bytes(&norm_1d),
                ),
            ],
        );

        let full_out = dir.path().join("packed_full.flxl");
        let report =
            pack_checkpoint_tans_bf16(dir.path(), &["model.safetensors"], &full_out, false)
                .unwrap();
        assert_eq!(report.codec, "tans_bf16");
        assert_eq!(report.tensors_packed, 3);
        assert_eq!(report.tensors_skipped, 1);
        assert_eq!(report.bit_diffs, 0);
        assert!(!report.dense_spine_only);
        assert!(report.bits_per_weight < 16.0);
        assert!(report.saved_bytes > 0);

        let mut reader = TansLosslessPackReader::open(&full_out).unwrap();
        assert_eq!(reader.len(), 3);
        assert_eq!(
            reader
                .read_tans_bf16("model.layers.0.self_attn.q_proj.weight")
                .unwrap()
                .decompress_bf16_bits()
                .unwrap(),
            w_attn
        );
        assert_eq!(
            reader
                .read_tans_bf16("model.layers.0.mlp.experts.0.gate_proj.weight")
                .unwrap()
                .decompress_bf16_bits()
                .unwrap(),
            w_expert
        );

        // Dense-spine-only pack excludes routed expert while keeping attention + shared_expert.
        let spine_out = dir.path().join("packed_spine.flxl");
        run(VerifyWeightsArgs {
            pack_tans_bf16: Some(spine_out.clone()),
            pack_dense_spine_only: true,
            ..default_verify_args(dir.path().to_path_buf())
        })
        .unwrap();
        let spine_reader = TansLosslessPackReader::open(&spine_out).unwrap();
        assert_eq!(spine_reader.len(), 2);
        assert!(spine_reader.contains("model.layers.0.self_attn.q_proj.weight"));
        assert!(spine_reader.contains("model.layers.0.mlp.shared_expert.gate_proj.weight"));
        assert!(!spine_reader.contains("model.layers.0.mlp.experts.0.gate_proj.weight"));
    }

    #[test]
    fn pack_tans_fp8_roundtrip_attaches_128x128_scales_and_filters_dense_spine() {
        let dir = TempDir::new("e2e-pack-tans-fp8");
        let w_attn = synthetic_fp8_bytes(0x2001, 256 * 512);
        let s_attn_bf16 = vec![
            0x3F80u16, 0x3C00, 0x4000, 0x3E00, 0x3B80, 0x3F00, 0x3D00, 0x3E80,
        ];

        let w_expert = synthetic_fp8_bytes(0x2002, 135 * 259);
        let s_expert_f32: Vec<f32> = vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5];
        let s_expert_f32_bytes: Vec<u8> =
            s_expert_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

        let w_shared = synthetic_fp8_bytes(0x2003, 64 * 129);

        write_safetensors_fixture(
            dir.path(),
            "model.safetensors",
            &[
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "F8_E4M3",
                    &[256, 512],
                    &w_attn,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight_scale_inv",
                    "BF16",
                    &[2, 4],
                    &bf16_to_le_bytes(&s_attn_bf16),
                ),
                (
                    "model.layers.0.mlp.experts.3.gate_proj.weight",
                    "F8_E4M3",
                    &[135, 259],
                    &w_expert,
                ),
                (
                    "model.layers.0.mlp.experts.3.gate_proj.weight_scale_inv",
                    "F32",
                    &[2, 3],
                    &s_expert_f32_bytes,
                ),
                (
                    "model.layers.0.mlp.shared_expert.down_proj.weight",
                    "F8_E4M3",
                    &[64, 129],
                    &w_shared,
                ),
            ],
        );

        let full_out = dir.path().join("fp8_full.flxl");
        let report =
            pack_checkpoint_tans_fp8(dir.path(), &["model.safetensors"], &full_out, false).unwrap();
        assert_eq!(report.codec, "tans_fp8");
        assert_eq!(report.tensors_packed, 3);
        assert_eq!(report.block_scaled_tensors, 2);
        assert_eq!(report.tensors_skipped, 2); // two _scale_inv tensors
        assert_eq!(report.bit_diffs, 0);
        assert!(report.bits_per_weight < 8.0);
        assert!(report.saved_bytes > 0);

        let mut reader = TansLosslessPackReader::open(&full_out).unwrap();
        assert_eq!(reader.len(), 3);

        let dec_attn = reader
            .read_tans_fp8_tensor("model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!(dec_attn.decode_fp8().unwrap(), w_attn);
        assert_eq!(
            dec_attn.block_scales.as_deref(),
            Some(s_attn_bf16.as_slice())
        );
        assert_eq!((dec_attn.scale_block_n, dec_attn.scale_block_k), (128, 128));

        let dec_exp = reader
            .read_tans_fp8_tensor("model.layers.0.mlp.experts.3.gate_proj.weight")
            .unwrap();
        assert_eq!(dec_exp.decode_fp8().unwrap(), w_expert);
        let expected_exp_scales: Vec<u16> =
            s_expert_f32.iter().copied().map(f32_to_bf16_rne).collect();
        assert_eq!(
            dec_exp.block_scales.as_deref(),
            Some(expected_exp_scales.as_slice())
        );

        let dec_shared = reader
            .read_tans_fp8_tensor("model.layers.0.mlp.shared_expert.down_proj.weight")
            .unwrap();
        assert_eq!(dec_shared.decode_fp8().unwrap(), w_shared);
        assert_eq!(dec_shared.block_scales, None);

        // Dense-spine-only CLI run excludes routed expert 3.
        let spine_out = dir.path().join("fp8_spine.flxl");
        run(VerifyWeightsArgs {
            pack_tans_fp8: Some(spine_out.clone()),
            pack_dense_spine_only: true,
            json: true,
            ..default_verify_args(dir.path().to_path_buf())
        })
        .unwrap();
        let spine_reader = TansLosslessPackReader::open(&spine_out).unwrap();
        assert_eq!(spine_reader.len(), 2);
        assert!(spine_reader.contains("model.layers.0.self_attn.q_proj.weight"));
        assert!(spine_reader.contains("model.layers.0.mlp.shared_expert.down_proj.weight"));
        assert!(!spine_reader.contains("model.layers.0.mlp.experts.3.gate_proj.weight"));
    }

    #[test]
    fn pack_progressive_flxp01_roundtrip_layer_expert_parsing_and_zero_bit_diffs() {
        assert_eq!(
            parse_layer_and_expert_ids("model.embed_tokens.weight"),
            (None, None)
        );
        assert_eq!(
            parse_layer_and_expert_ids("model.layers.12.self_attn.q_proj.weight"),
            (Some(12), None)
        );
        assert_eq!(
            parse_layer_and_expert_ids("model.layers.4.mlp.shared_expert.up_proj.weight"),
            (Some(4), None)
        );
        assert_eq!(
            parse_layer_and_expert_ids("model.layers.2.mlp.experts.7.gate_proj.weight"),
            (Some(2), Some(7))
        );

        let dir = TempDir::new("e2e-pack-progressive");
        let w_embed = synthetic_bf16_bits(0x3001, 32 * 64);
        let w_attn = synthetic_bf16_bits(0x3002, 64 * 128);
        let w_shared = synthetic_bf16_bits(0x3003, 32 * 64);
        let w_expert = synthetic_bf16_bits(0x3004, 64 * 128);

        write_safetensors_fixture(
            dir.path(),
            "model.safetensors",
            &[
                (
                    "model.embed_tokens.weight",
                    "BF16",
                    &[32, 64],
                    &bf16_to_le_bytes(&w_embed),
                ),
                (
                    "model.layers.2.self_attn.q_proj.weight",
                    "BF16",
                    &[64, 128],
                    &bf16_to_le_bytes(&w_attn),
                ),
                (
                    "model.layers.2.mlp.shared_expert.up_proj.weight",
                    "BF16",
                    &[32, 64],
                    &bf16_to_le_bytes(&w_shared),
                ),
                (
                    "model.layers.2.mlp.experts.7.gate_proj.weight",
                    "BF16",
                    &[64, 128],
                    &bf16_to_le_bytes(&w_expert),
                ),
            ],
        );

        let flxp_out = dir.path().join("model.flxp");
        let report =
            pack_checkpoint_progressive(dir.path(), &["model.safetensors"], &flxp_out, false)
                .unwrap();
        assert_eq!(report.tensors_packed, 4);
        assert_eq!(report.dense_tensors_packed, 3);
        assert_eq!(report.moe_expert_tensors_packed, 1);
        assert_eq!(report.tensors_skipped, 0);
        assert_eq!(report.bit_diffs, 0);
        assert!(report.plane0_bpw > 4.4 && report.plane0_bpw < 4.7);
        assert!(report.effective_bpw_10pct < report.total_bpw);

        // Open written FLXP01 in NvmeSparseMoE mode and verify exact sparse expert routing & 0 bit diffs!
        let mut store = ProgressiveWeightStore::open(
            &flxp_out,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: 1024 * 1024,
            },
        )
        .unwrap();
        assert_eq!(store.len(), 4);
        let e_embed = store.entry("model.embed_tokens.weight").unwrap();
        assert_eq!((e_embed.layer_idx, e_embed.expert_id), (None, None));
        let e_attn = store
            .entry("model.layers.2.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!((e_attn.layer_idx, e_attn.expert_id), (Some(2), None));
        let e_exp = store
            .entry("model.layers.2.mlp.experts.7.gate_proj.weight")
            .unwrap();
        assert_eq!((e_exp.layer_idx, e_exp.expert_id), (Some(2), Some(7)));

        let fetched = store.fetch_active_moe_plane1(2, &[7]).unwrap();
        assert_eq!(fetched.len(), 1);
        assert_eq!(
            fetched[0].0,
            "model.layers.2.mlp.experts.7.gate_proj.weight"
        );
        let p0_exp = store
            .plane0_bytes("model.layers.2.mlp.experts.7.gate_proj.weight")
            .unwrap();
        let decoded_mat = decode_progressive_planes(64, 128, p0_exp, &fetched[0].1).unwrap();
        let recon_bits = decoded_mat.reconstruct_exact_bf16_bits().unwrap();
        assert_eq!(recon_bits, w_expert);

        // Full CLI run with --pack-progressive --pack-dense-spine-only excludes routed expert 7.
        let spine_flxp = dir.path().join("model_spine.flxp");
        run(VerifyWeightsArgs {
            pack_progressive: Some(spine_flxp.clone()),
            pack_dense_spine_only: true,
            ..default_verify_args(dir.path().to_path_buf())
        })
        .unwrap();
        let spine_store =
            ProgressiveWeightStore::open(&spine_flxp, ProgressiveBacking::InRam).unwrap();
        assert_eq!(spine_store.len(), 3);
        assert!(!spine_store.contains("model.layers.2.mlp.experts.7.gate_proj.weight"));
    }
}
