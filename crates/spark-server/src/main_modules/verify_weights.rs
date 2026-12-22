// SPDX-License-Identifier: AGPL-3.0-only

//! `flux-cli verify-weights`: proof-carrying checkpoint verification and Merkle attestation.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use spark_model::atlas_quant::progressive_bf16::ProgressiveBf16Matrix;
use spark_model::atlas_quant::tans_bf16::TansBf16Matrix;
use spark_runtime::weights::weight_cert::{
    DEFAULT_DEFLATE_RANK, EymExtractOptions, EymSidecarReport, VerifyWeightsOptions,
    WeightAttestationCertificate, extract_eym_sidecar, verify_checkpoint_weights,
    verify_weight_certificate,
};

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;
const BYTES_PER_GB: f64 = 1_000_000_000.0;
const DEFAULT_EYM_RANK: usize = 1;
const DEFAULT_MIN_REL_FROB: f64 = 1e-4;
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const PROGRESSIVE_ESCALATION_RATE_10PCT: f64 = 0.10;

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

    /// Benchmark bit-exact lossless `tANS-BF16` and `Progressive-BF16` compression on 2D BF16 weights.
    #[arg(long, default_value_t = false, conflicts_with = "verify_cert")]
    pub benchmark_lossless: bool,
}

/// Summary report emitted by `--benchmark-lossless` across 2D `BF16` checkpoint weights.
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
    /// Number of checkpoint tensors skipped (non-BF16, non-2D, or `K % 16 != 0`).
    pub tensors_skipped: usize,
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
        let elapsed_secs = start.elapsed().as_secs_f64();
        let throughput = throughput_gb_per_sec(cert.total_bytes, elapsed_secs);
        emit_output(
            OutputPayload {
                mode: "verify",
                cert: &cert,
                eym_sidecar: None,
                lossless_benchmark: None,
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
        let shard_names: Vec<&str> = cert.shards.iter().map(|s| s.shard_name.as_str()).collect();
        Some(benchmark_lossless_checkpoint(
            &args.model_dir,
            &shard_names,
        )?)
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
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&json_payload)
                .context("failed to serialize verify-weights JSON output")?
        );
    } else {
        print!(
            "{}",
            format_human_summary(
                payload.mode,
                payload.cert,
                payload.eym_sidecar.as_ref(),
                payload.lossless_benchmark.as_ref(),
                payload.elapsed_secs,
                payload.throughput,
                payload.output_path.as_deref(),
            )
        );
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

#[derive(serde::Deserialize)]
struct SafetensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn count_u16_bit_diffs(a: &[u16], b: &[u16]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
        .sum()
}

/// Scan verified checkpoint shards and benchmark bit-exact lossless `tANS-BF16` and
/// `Progressive-BF16` compression across all 2D `BF16` weight tensors.
pub(crate) fn benchmark_lossless_checkpoint(
    model_dir: &Path,
    shard_names: &[&str],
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
    let mut tensors_skipped = 0usize;

    for &shard_name in shard_names {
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

        for (tensor_name, raw_meta) in header_map {
            if tensor_name == "__metadata__" {
                continue;
            }
            let entry: SafetensorEntry = serde_json::from_value(raw_meta).with_context(|| {
                format!("malformed safetensors metadata for {tensor_name} in {shard_name}")
            })?;
            if entry.dtype != "BF16" || entry.shape.len() != 2 {
                tensors_skipped += 1;
                continue;
            }
            let rows = entry.shape[0];
            let cols = entry.shape[1];
            if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
                tensors_skipped += 1;
                continue;
            }

            let num_elems = rows
                .checked_mul(cols)
                .with_context(|| format!("shape overflow for {tensor_name}: [{rows}, {cols}]"))?;
            let expected_bytes = num_elems
                .checked_mul(2)
                .with_context(|| format!("byte size overflow for {tensor_name}"))?;
            let [start, end] = entry.data_offsets;
            ensure!(
                start <= end && end - start == expected_bytes as u64,
                "invalid BF16 data_offsets [{start}, {end}] for {tensor_name} (expected {expected_bytes} bytes)"
            );
            let abs_start = data_base
                .checked_add(start)
                .context("tensor start offset overflow")?;
            let abs_end = data_base
                .checked_add(end)
                .context("tensor end offset overflow")?;
            ensure!(
                abs_end <= file_len,
                "tensor {tensor_name} extends past EOF in {shard_name}"
            );

            file.seek(SeekFrom::Start(abs_start))
                .with_context(|| format!("failed to seek to {tensor_name} in {shard_name}"))?;
            let mut raw_bytes = vec![0u8; expected_bytes];
            file.read_exact(&mut raw_bytes)
                .with_context(|| format!("failed to read {tensor_name} in {shard_name}"))?;

            let mut bf16_bits = Vec::with_capacity(num_elems);
            for chunk in raw_bytes.chunks_exact(2) {
                bf16_bits.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }

            if cols.is_multiple_of(32) {
                let mat = TansBf16Matrix::compress_bf16_bits(&bf16_bits, rows, cols)
                    .with_context(|| format!("tANS-BF16 compression failed for {tensor_name}"))?;
                let decoded = mat
                    .decompress_bf16_bits()
                    .with_context(|| format!("tANS-BF16 decompression failed for {tensor_name}"))?;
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
        tensors_skipped,
    })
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
        let _ = writeln!(out, "Lossless BF16 Benchmark:");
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
            model_dir: model.path().to_path_buf(),
            output: Some(cert_path.clone()),
            verify_cert: None,
            reference: Some(ref_model.path().to_path_buf()),
            deflate_rank: 2,
            json: false,
            fail_on_ftz_risk: true,
            extract_eym_sidecar: None,
            eym_rank: DEFAULT_EYM_RANK,
            orthogonal_project: false,
            min_rel_frob: DEFAULT_MIN_REL_FROB,
            benchmark_lossless: false,
        })
        .unwrap();
        assert!(cert_path.is_file());

        // Offline verify succeeds.
        run(VerifyWeightsArgs {
            model_dir: model.path().to_path_buf(),
            output: None,
            verify_cert: Some(cert_path.clone()),
            reference: None,
            deflate_rank: DEFAULT_DEFLATE_RANK,
            json: true,
            fail_on_ftz_risk: true,
            extract_eym_sidecar: None,
            eym_rank: DEFAULT_EYM_RANK,
            orthogonal_project: false,
            min_rel_frob: DEFAULT_MIN_REL_FROB,
            benchmark_lossless: false,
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
                model_dir: model.path().to_path_buf(),
                output: None,
                verify_cert: Some(cert_path),
                reference: None,
                deflate_rank: DEFAULT_DEFLATE_RANK,
                json: false,
                fail_on_ftz_risk: false,
                extract_eym_sidecar: None,
                eym_rank: DEFAULT_EYM_RANK,
                orthogonal_project: false,
                min_rel_frob: DEFAULT_MIN_REL_FROB,
                benchmark_lossless: false,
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
            model_dir: cand_dir.path().to_path_buf(),
            output: Some(cert_path.clone()),
            verify_cert: None,
            reference: Some(ref_dir.path().to_path_buf()),
            deflate_rank: 2,
            json: true,
            fail_on_ftz_risk: false,
            extract_eym_sidecar: Some(sidecar_path.clone()),
            eym_rank: 1,
            orthogonal_project: true,
            min_rel_frob: 1e-4,
            benchmark_lossless: false,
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
            model_dir: dir.path().to_path_buf(),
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
            benchmark_lossless: true,
        })
        .unwrap();

        run(VerifyWeightsArgs {
            model_dir: dir.path().to_path_buf(),
            output: None,
            verify_cert: None,
            reference: None,
            deflate_rank: DEFAULT_DEFLATE_RANK,
            json: true,
            fail_on_ftz_risk: false,
            extract_eym_sidecar: None,
            eym_rank: DEFAULT_EYM_RANK,
            orthogonal_project: false,
            min_rel_frob: DEFAULT_MIN_REL_FROB,
            benchmark_lossless: true,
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
}
