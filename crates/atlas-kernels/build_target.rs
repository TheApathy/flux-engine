// SPDX-License-Identifier: AGPL-3.0-only
//
// Compute-target abstraction for build.rs. Included via
// `#[path = "build_target.rs"] mod build_target;` so the public
// surface (`ComputeTarget` trait + `resolve_compute_target` factory)
// is reachable through `super::build_target::*`.

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// KERNEL.toml `extra_nvcc_flags` sentinel: build this target without
/// `--use_fast_math`. Consumed here, never forwarded to nvcc.
#[allow(dead_code)]
pub(crate) const IEEE_MATH_SENTINEL: &str = "--atlas-ieee-math";
use std::process::Command;

#[path = "../../build-support/native_command_trace.rs"]
mod native_command_trace;
#[path = "../../build-support/release_path_remap.rs"]
mod release_path_remap;

#[cfg(not(test))]
use super::build_codegen::find_cuda_dir;
use super::build_parse::{ParsedKernelSignature, parse_slang_kernel_signatures};

// ── Compute target abstraction ─────────────────────────────────────────

/// Build-time kernel compilation target. Abstracts away the specific
/// compiler and output format so the same build.rs works for NVIDIA
/// (nvcc → PTX text), Apple (xcrun → metallib binary), AMD (hipcc →
/// HSACO binary), or Intel (icpx → SPIR-V binary).
pub(super) trait ComputeTarget: Sync {
    fn source_extension(&self) -> &str;
    fn output_extension(&self) -> &str;
    /// Whether the compiled output is human-readable text (PTX) or an
    /// opaque binary blob (metallib / HSACO / SPIR-V). Drives whether
    /// the codegen emits `include_str!` or `include_bytes!`.
    fn output_is_text(&self) -> bool;
    fn allow_cached_output(&self) -> bool {
        true
    }
    fn compile(
        &self,
        source: &std::path::Path,
        output: &std::path::Path,
        arch: &str,
        extra_flags: &[String],
    ) -> Result<(), String>;
}

struct NvidiaTarget {
    nvcc: PathBuf,
}

impl ComputeTarget for NvidiaTarget {
    fn source_extension(&self) -> &str {
        "cu"
    }
    fn output_extension(&self) -> &str {
        "ptx"
    }
    fn output_is_text(&self) -> bool {
        true
    }

    fn allow_cached_output(&self) -> bool {
        !native_command_trace::enabled()
    }

    fn compile(
        &self,
        source: &std::path::Path,
        output: &std::path::Path,
        arch: &str,
        extra_flags: &[String],
    ) -> Result<(), String> {
        // --use_fast_math enables: ftz=true, fmad=true, prec-div=false,
        // prec-sqrt=false. KERNEL.md documents this as the canonical build
        // command. Safe for NVFP4-quantized weights where numerical noise
        // floor is far above fast-math drift. -Xptxas -O3 forces PTX-level
        // optimization too. Adds ~5-15% throughput on math-heavy kernels
        // (gated_delta_rule, l2_norm, rms_norm, gdn_decode).
        //
        // A target whose KERNEL.toml lists the sentinel `--atlas-ieee-math`
        // opts out of --use_fast_math entirely (the sentinel itself is not
        // passed to nvcc). GLM-5.3 uses it: its kernels were developed and
        // gated under upstream's IEEE build (no ftz, precise div/sqrt), and
        // fast math moved its 2047-token prefill logits by rel-L2 0.13.
        let ieee = extra_flags.iter().any(|f| f == IEEE_MATH_SENTINEL);
        let mut args: Vec<String> = vec!["--ptx".into(), format!("-arch={arch}"), "-O3".into()];
        if !ieee {
            args.push("--use_fast_math".into());
        }
        args.push("-Xptxas".into());
        args.push("-O3".into());
        args.extend(
            extra_flags
                .iter()
                .filter(|f| *f != IEEE_MATH_SENTINEL)
                .cloned(),
        );
        args.push(source.to_str().unwrap().into());
        args.push("-o".into());
        args.push(output.to_str().unwrap().into());

        let mut command = release_path_remap::compiler(&self.nvcc, true);
        command.args(&args);
        let trace = native_command_trace::prepare(&mut command, source, output, "nvcc");
        let status = command
            .status()
            .map_err(|e| format!("Failed to run nvcc: {e}"))?;
        native_command_trace::finish(trace, &command, status.success());
        if status.success() {
            Ok(())
        } else {
            Err(format!("nvcc --ptx failed for {}", source.display()))
        }
    }
}

/// Apple Metal compilation target: `.metal` → `.metallib` via the
/// two-step `xcrun -sdk macosx metal -c` (→ AIR) then
/// `xcrun -sdk macosx metallib` (→ metallib) pipeline.
struct AppleTarget {
    xcrun: PathBuf,
}

impl ComputeTarget for AppleTarget {
    fn source_extension(&self) -> &str {
        "metal"
    }
    fn output_extension(&self) -> &str {
        "metallib"
    }
    fn output_is_text(&self) -> bool {
        false
    }

    fn compile(
        &self,
        source: &std::path::Path,
        output: &std::path::Path,
        arch: &str,
        extra_flags: &[String],
    ) -> Result<(), String> {
        // Two-step pipeline: source.metal → tmp.air → output.metallib.
        // The intermediate AIR file lives next to the metallib in OUT_DIR
        // so cargo's incremental cache treats it as a build artifact.
        let air_path = output.with_extension("air");

        let mut metal_args: Vec<String> = vec!["-sdk".into(), "macosx".into(), "metal".into()];
        // arch maps directly to `-std=` (e.g. metal3.1, metal3.0, metal2.4).
        if !arch.is_empty() {
            metal_args.push(format!("-std={arch}"));
        }
        metal_args.push("-c".into());
        metal_args.push("-O3".into());
        metal_args.extend(extra_flags.iter().cloned());
        metal_args.push(source.to_str().unwrap().into());
        metal_args.push("-o".into());
        metal_args.push(air_path.to_str().unwrap().into());

        let status = Command::new(&self.xcrun)
            .args(&metal_args)
            .status()
            .map_err(|e| format!("Failed to run xcrun metal: {e}"))?;
        if !status.success() {
            return Err(format!(
                "xcrun metal compile failed for {}",
                source.display()
            ));
        }

        let metallib_args: Vec<&str> = vec![
            "-sdk",
            "macosx",
            "metallib",
            air_path.to_str().unwrap(),
            "-o",
            output.to_str().unwrap(),
        ];
        let status = Command::new(&self.xcrun)
            .args(&metallib_args)
            .status()
            .map_err(|e| format!("Failed to run xcrun metallib: {e}"))?;
        if !status.success() {
            return Err(format!(
                "xcrun metallib link failed for {}",
                source.display()
            ));
        }
        Ok(())
    }
}

fn find_xcrun() -> PathBuf {
    // Cargo's macOS hosts always have `/usr/bin/xcrun`; PATH lookup is a
    // safety net for unusual toolchain layouts (CI runners with custom
    // Xcode roots, nix shells, etc.).
    let canonical = PathBuf::from("/usr/bin/xcrun");
    if canonical.exists() {
        return canonical;
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join("xcrun");
            if p.exists() {
                return p;
            }
        }
    }
    panic!(
        "xcrun not found — install Xcode Command Line Tools \
         (xcode-select --install) or set PATH to a directory containing xcrun."
    );
}

/// Distinct ASCII header tag emitted for SPIR-V source-signature fallbacks
/// when `slangc` is absent (intentionally distinct from SPIR-V magic `0x07230203`).
pub(crate) const SLANG_SPIRV_FALLBACK_HEADER: &str = "FLUX_SLANG_FALLBACK_V1";

/// Comment marker emitted at the top of WGSL source-signature fallbacks when
/// `slangc` is absent.
pub(crate) const SLANG_WGSL_FALLBACK_HEADER: &str = "// flux:slang-source-signature-fallback v1";

/// Slang backend output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SlangOutputFormat {
    /// Vulkan SPIR-V 1.6 binary (`.spv`).
    Spirv,
    /// WebGPU WGSL text (`.wgsl`).
    Wgsl,
}

impl SlangOutputFormat {
    fn target_flag(self) -> &'static str {
        match self {
            Self::Spirv => "spirv",
            Self::Wgsl => "wgsl",
        }
    }

    fn default_profile(self) -> &'static str {
        match self {
            Self::Spirv => "spirv_1_6",
            Self::Wgsl => "wgsl",
        }
    }

    fn output_extension(self) -> &'static str {
        match self {
            Self::Spirv => "spv",
            Self::Wgsl => "wgsl",
        }
    }

    fn output_is_text(self) -> bool {
        match self {
            Self::Spirv => false,
            Self::Wgsl => true,
        }
    }
}

/// Compilation mode resolved for a [`SlangTarget`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SlangCompilerMode {
    /// Invoke the discovered `slangc` binary to emit real SPIR-V / WGSL.
    Slangc(PathBuf),
    /// `slangc` was not found; emit deterministic parsed source-signature metadata.
    SourceSignatureFallback,
}

/// Slang multi-target compute shader backend (`Vulkan` SPIR-V 1.6 / `WebGPU` WGSL).
pub(crate) struct SlangTarget {
    format: SlangOutputFormat,
    mode: SlangCompilerMode,
}

impl SlangTarget {
    /// Construct a `slang-vulkan` (`spirv_1_6`) target.
    pub(crate) fn vulkan(slangc: Option<PathBuf>) -> Self {
        Self::new(SlangOutputFormat::Spirv, slangc)
    }

    /// Construct a `slang-webgpu` (`wgsl`) target.
    pub(crate) fn webgpu(slangc: Option<PathBuf>) -> Self {
        Self::new(SlangOutputFormat::Wgsl, slangc)
    }

    fn new(format: SlangOutputFormat, slangc: Option<PathBuf>) -> Self {
        let mode = match slangc {
            Some(path) => SlangCompilerMode::Slangc(path),
            None => SlangCompilerMode::SourceSignatureFallback,
        };
        Self { format, mode }
    }

    /// Active compiler mode (`Slangc` or `SourceSignatureFallback`).
    #[allow(dead_code)]
    pub(crate) fn mode(&self) -> &SlangCompilerMode {
        &self.mode
    }

    /// Output format targeted by this backend.
    #[allow(dead_code)]
    pub(crate) fn format(&self) -> SlangOutputFormat {
        self.format
    }

    /// Build the CLI argument list passed to `slangc`.
    pub(crate) fn build_slangc_args(
        source: &Path,
        output: &Path,
        arch: &str,
        extra_flags: &[String],
        format: SlangOutputFormat,
    ) -> Result<Vec<String>, String> {
        let source_str = source
            .to_str()
            .ok_or_else(|| format!("non-UTF-8 source path: {}", source.display()))?;
        let output_str = output
            .to_str()
            .ok_or_else(|| format!("non-UTF-8 output path: {}", output.display()))?;
        let profile = if arch.trim().is_empty() {
            format.default_profile()
        } else {
            arch.trim()
        };

        let mut args = vec![
            source_str.to_owned(),
            "-target".to_owned(),
            format.target_flag().to_owned(),
            "-profile".to_owned(),
            profile.to_owned(),
            "-O3".to_owned(),
        ];
        args.extend(extra_flags.iter().cloned());
        args.push("-o".to_owned());
        args.push(output_str.to_owned());
        Ok(args)
    }
}

/// Render deterministic source-signature fallback artifact content when `slangc` is absent.
pub(crate) fn render_slang_fallback_artifact(
    source: &Path,
    arch: &str,
    format: SlangOutputFormat,
    signatures: &[ParsedKernelSignature],
) -> Vec<u8> {
    let profile = if arch.trim().is_empty() {
        format.default_profile()
    } else {
        arch.trim()
    };
    let file_name = source
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("unknown.slang");

    let mut text = String::new();
    match format {
        SlangOutputFormat::Wgsl => {
            let _ = writeln!(text, "{SLANG_WGSL_FALLBACK_HEADER}");
            let _ = writeln!(text, "// target: wgsl profile: {profile}");
            let _ = writeln!(text, "// source: {file_name}");
            let _ = writeln!(
                text,
                "// note: install `slangc` on PATH (or set FLUX_SLANGC) to emit executable WGSL"
            );
            for sig in signatures {
                let params = format_fallback_params(sig);
                let _ = writeln!(
                    text,
                    "// entry {}({params}) [arity={}]",
                    sig.name, sig.arity
                );
            }
        }
        SlangOutputFormat::Spirv => {
            let _ = writeln!(text, "{SLANG_SPIRV_FALLBACK_HEADER}");
            let _ = writeln!(text, "target=spirv");
            let _ = writeln!(text, "profile={profile}");
            let _ = writeln!(text, "source={file_name}");
            for sig in signatures {
                let params = format_fallback_params(sig);
                let _ = writeln!(text, "entry={}({params}) arity={}", sig.name, sig.arity);
            }
        }
    }
    text.into_bytes()
}

fn format_fallback_params(sig: &ParsedKernelSignature) -> String {
    sig.params
        .iter()
        .map(|p| {
            if p.name.is_empty() {
                p.kind.label().to_owned()
            } else {
                format!("{}: {}", p.name, p.kind.label())
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

impl ComputeTarget for SlangTarget {
    fn source_extension(&self) -> &str {
        "slang"
    }

    fn output_extension(&self) -> &str {
        self.format.output_extension()
    }

    fn output_is_text(&self) -> bool {
        self.format.output_is_text()
    }

    fn compile(
        &self,
        source: &Path,
        output: &Path,
        arch: &str,
        extra_flags: &[String],
    ) -> Result<(), String> {
        match &self.mode {
            SlangCompilerMode::Slangc(slangc) => {
                let args = Self::build_slangc_args(source, output, arch, extra_flags, self.format)?;
                let out = Command::new(slangc)
                    .args(&args)
                    .output()
                    .map_err(|e| format!("Failed to run slangc ({}): {e}", slangc.display()))?;
                if out.status.success() {
                    Ok(())
                } else {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let detail = stderr
                        .lines()
                        .find(|line| !line.trim().is_empty())
                        .unwrap_or("(no stderr)")
                        .trim();
                    Err(format!(
                        "slangc ({}) failed for {} with {}: {detail}",
                        self.format.target_flag(),
                        source.display(),
                        out.status
                    ))
                }
            }
            SlangCompilerMode::SourceSignatureFallback => {
                let src = std::fs::read_to_string(source)
                    .map_err(|e| format!("Failed to read {}: {e}", source.display()))?;
                let signatures = parse_slang_kernel_signatures(&src);
                let payload =
                    render_slang_fallback_artifact(source, arch, self.format, &signatures);
                std::fs::write(output, payload)
                    .map_err(|e| format!("Failed to write {}: {e}", output.display()))?;
                println!(
                    "cargo:warning=atlas-kernels: slangc not found; wrote source-signature fallback for {} ({}, {} entries)",
                    source.display(),
                    if arch.trim().is_empty() {
                        self.format.default_profile()
                    } else {
                        arch.trim()
                    },
                    signatures.len(),
                );
                Ok(())
            }
        }
    }
}

/// Locate `slangc` using an optional explicit override and `PATH` value.
///
/// Returns `None` when no `slangc` executable exists so callers fall back
/// cleanly to source-signature extraction without failing standard builds.
pub(crate) fn find_slangc_in(
    explicit_env: Option<&str>,
    path_var: Option<&OsStr>,
) -> Option<PathBuf> {
    if let Some(explicit) = explicit_env.map(str::trim).filter(|v| !v.is_empty()) {
        let candidate = PathBuf::from(explicit);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let path_var = path_var?;
    for dir in std::env::split_paths(path_var) {
        let candidate = dir.join("slangc");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Discover `slangc` from `ATLAS_SLANGC`, `FLUX_SLANGC`, or `PATH`.
pub(crate) fn find_slangc() -> Option<PathBuf> {
    let explicit = std::env::var("ATLAS_SLANGC")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            std::env::var("FLUX_SLANGC")
                .ok()
                .filter(|v| !v.trim().is_empty())
        });
    find_slangc_in(explicit.as_deref(), std::env::var_os("PATH").as_deref())
}

/// Resolve a Slang compute target directly for the given vendor string and optional `slangc` path.
#[allow(dead_code)]
pub(crate) fn resolve_slang_target(vendor: &str, slangc: Option<PathBuf>) -> Option<SlangTarget> {
    match vendor.trim().to_ascii_lowercase().as_str() {
        "slang-vulkan" | "vulkan" | "spirv" | "spirv_1_6" => Some(SlangTarget::vulkan(slangc)),
        "slang-webgpu" | "webgpu" | "wgsl" => Some(SlangTarget::webgpu(slangc)),
        _ => None,
    }
}

/// Resolve the compilation target from the HARDWARE.toml vendor field.
/// Falls back to NVIDIA if no vendor is specified.
#[cfg(not(test))]
pub(super) fn resolve_compute_target(vendor: Option<&str>) -> Box<dyn ComputeTarget> {
    let remapping = release_path_remap::configure();
    native_command_trace::configure();
    match vendor.unwrap_or("nvidia") {
        "nvidia" | "cuda" => {
            let nvcc = if native_command_trace::enabled() {
                native_command_trace::pinned_tool("ATLAS_NVCC")
            } else if let Ok(explicit) = std::env::var("ATLAS_NVCC")
                && !explicit.trim().is_empty()
            {
                PathBuf::from(explicit.trim())
            } else {
                find_cuda_dir().join("bin/nvcc")
            };
            Box::new(NvidiaTarget { nvcc })
        }
        "apple" | "metal" => {
            assert!(
                !remapping,
                "release path-remap HOLD: Metal is outside CUDA policy"
            );
            assert!(
                !native_command_trace::enabled(),
                "native trace HOLD: Metal is outside CUDA policy"
            );
            let xcrun = find_xcrun();
            Box::new(AppleTarget { xcrun })
        }
        v if resolve_slang_target(v, None).is_some() => {
            assert!(
                !remapping,
                "release path-remap HOLD: Slang is outside CUDA policy"
            );
            assert!(
                !native_command_trace::enabled(),
                "native trace HOLD: Slang is outside CUDA policy"
            );
            let target = resolve_slang_target(v, find_slangc())
                .expect("guard confirmed vendor is a Slang target");
            Box::new(target)
        }
        other => panic!(
            "Unsupported compute vendor '{other}'. Supported: nvidia, apple, slang-vulkan, slang-webgpu.\n\
             To add support for a new vendor, implement the ComputeTarget trait \n\
             in atlas-kernels/build_target.rs and atlas-core/src/compute.rs."
        ),
    }
}

#[cfg(test)]
mod native_trace_cache_tests {
    use super::*;

    #[test]
    fn actual_nvidia_cache_admission_changes_only_for_enabled_trace() {
        let target = NvidiaTarget {
            nvcc: PathBuf::from("/never-executed"),
        };
        native_command_trace::tests::with_policy(None, || assert!(target.allow_cached_output()));
        native_command_trace::tests::with_policy(Some("flux.native-command/1"), || {
            assert!(!target.allow_cached_output())
        });
    }
}
