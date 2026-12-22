// SPDX-License-Identifier: AGPL-3.0-only

//! `flux-cli verify-weights`: proof-carrying checkpoint verification and Merkle attestation.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Serialize;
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
            "verify",
            &cert,
            None,
            elapsed_secs,
            throughput,
            None,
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
        "attest",
        &cert,
        eym_sidecar,
        elapsed_secs,
        throughput,
        output_path_str,
        args.json,
    )
}

fn emit_output(
    mode: &'static str,
    cert: &WeightAttestationCertificate,
    eym_sidecar: Option<EymSidecarReport>,
    elapsed_secs: f64,
    throughput: f64,
    output_path: Option<String>,
    json: bool,
) -> Result<()> {
    if json {
        let payload = VerifyWeightsJsonOutput {
            mode,
            verified: true,
            elapsed_secs,
            throughput_gb_per_sec: throughput,
            output_path,
            certificate: cert.clone(),
            eym_sidecar,
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&payload)
                .context("failed to serialize verify-weights JSON output")?
        );
    } else {
        print!(
            "{}",
            format_human_summary(
                mode,
                cert,
                eym_sidecar.as_ref(),
                elapsed_secs,
                throughput,
                output_path.as_deref(),
            )
        );
    }
    Ok(())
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

        // Verify defaults when EYM flags are omitted.
        let minimal =
            EntryCli::try_parse_from(["flux-cli", "verify-weights", "/tmp/ckpt"]).unwrap();
        let EntryCommand::VerifyWeights(min_args) = minimal.command else {
            panic!("expected VerifyWeights subcommand");
        };
        assert_eq!(min_args.extract_eym_sidecar, None);
        assert_eq!(min_args.eym_rank, 1);
        assert!(!min_args.orthogonal_project);
        assert!((min_args.min_rel_frob - 1e-4).abs() < 1e-12);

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
        let summary = format_human_summary("attest", &cert, Some(&sidecar_report), 0.1, 1.0, None);
        assert!(summary.contains("NVFP4 Scale Audit:"));
        assert!(summary.contains("Saturated 448.0 Scales:"));
        assert!(summary.contains("EYM Sidecar:"));
        assert!(summary.contains("Max Ortho Complement Leak:"));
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
