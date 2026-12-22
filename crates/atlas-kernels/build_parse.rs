// SPDX-License-Identifier: AGPL-3.0-only
//
// Parse helpers for build.rs. Included via `#[path = "build_parse.rs"] mod build_parse;`
// so types defined in build.rs (`SamplingCat`, `ModelTypeMatch`,
// `DflashRaw`) are reachable via `super::`.

#[cfg(not(test))]
use std::collections::HashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[cfg(not(test))]
use super::{DflashRaw, ModelTypeMatch, SamplingCat};

// One literal shared with `ModelBehavior::default()`; see the source file.
#[cfg(not(test))]
include!("src/behavior_defaults.rs");

#[cfg(not(test))]
pub(super) fn parse_kernel_toml(
    kernel_dir: &std::path::Path,
    vendor: &str,
) -> (Vec<String>, HashMap<String, String>) {
    let kernel_toml_path = kernel_dir.join("KERNEL.toml");
    let kernel_toml: toml::Value = toml::from_str(
        &std::fs::read_to_string(&kernel_toml_path)
            .unwrap_or_else(|e| panic!("{}: {e}", kernel_toml_path.display())),
    )
    .unwrap_or_else(|e| panic!("Bad TOML in {}: {e}", kernel_toml_path.display()));
    println!("cargo:rerun-if-changed={}", kernel_toml_path.display());

    // Per-vendor extra flag keys. NVIDIA reads `extra_nvcc_flags`; Apple
    // reads `extra_metal_flags`. KERNEL.toml may declare both — only the
    // vendor-matching list is forwarded so flags don't bleed across
    // toolchains (e.g. nvcc's `--fmad=false` is invalid for xcrun metal).
    let flag_key = match vendor {
        "apple" | "metal" => "extra_metal_flags",
        "slang-vulkan" | "slang-webgpu" | "slang" | "vulkan" | "webgpu" | "spirv" | "wgsl" => {
            "extra_slang_flags"
        }
        _ => "extra_nvcc_flags",
    };
    let extra_flags: Vec<String> = kernel_toml
        .get("build")
        .and_then(|b| b.get(flag_key))
        .and_then(|f| f.as_array())
        .map(|arr| {
            arr.iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect()
        })
        .unwrap_or_default();

    let module_overrides: HashMap<String, String> = kernel_toml
        .get("modules")
        .and_then(|m| m.as_table())
        .map(|t| {
            t.iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
                .collect()
        })
        .unwrap_or_default();

    (extra_flags, module_overrides)
}

/// Convert a TOML `i64` integer to `u32`, rejecting negative or out-of-range values.
#[allow(dead_code)]
pub(crate) fn toml_int_to_u32(field: &str, value: i64) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| {
        format!(
            "invalid TOML integer for `{field}`: {value} (expected 0..={})",
            u32::MAX
        )
    })
}

/// Convert a TOML `i64` integer to `usize`, rejecting negative or out-of-range values.
#[allow(dead_code)]
pub(crate) fn toml_int_to_usize(field: &str, value: i64) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| {
        format!("invalid TOML integer for `{field}`: {value} (expected non-negative usize)")
    })
}

#[cfg(not(test))]
fn parse_toml_u32(table: &toml::Value, key: &str, default: u32, path: &Path) -> u32 {
    match table.get(key).and_then(|v| v.as_integer()) {
        Some(raw) => {
            toml_int_to_u32(key, raw).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        }
        None => default,
    }
}

#[cfg(not(test))]
fn parse_toml_usize(table: &toml::Value, key: &str, default: usize, path: &Path) -> usize {
    match table.get(key).and_then(|v| v.as_integer()) {
        Some(raw) => {
            toml_int_to_usize(key, raw).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        }
        None => default,
    }
}

/// Parse sampling presets from MODEL.toml `[sampling.*]` sections.
#[cfg(not(test))]
pub(super) fn parse_sampling_presets(
    model_dir: &std::path::Path,
) -> (SamplingCat, SamplingCat, SamplingCat, SamplingCat) {
    let model_toml_path = model_dir.join("MODEL.toml");
    if !model_toml_path.exists() {
        return (
            SamplingCat::default(),
            SamplingCat::default(),
            SamplingCat::default(),
            SamplingCat::default(),
        );
    }
    println!("cargo:rerun-if-changed={}", model_toml_path.display());
    let content = std::fs::read_to_string(&model_toml_path)
        .unwrap_or_else(|e| panic!("{}: {e}", model_toml_path.display()));
    let toml: toml::Value = toml::from_str(&content)
        .unwrap_or_else(|e| panic!("Bad TOML in {}: {e}", model_toml_path.display()));

    let parse_cat = |key: &str, default_temp: f32| -> SamplingCat {
        let section = toml.get("sampling").and_then(|s| s.get(key));
        match section {
            Some(v) => SamplingCat {
                temperature: v
                    .get("temperature")
                    .and_then(|t| t.as_float())
                    .map_or(default_temp, |t| t as f32),
                top_p: v.get("top_p").and_then(|t| t.as_float()).unwrap_or(0.95) as f32,
                top_k: parse_toml_u32(v, "top_k", 20, &model_toml_path),
                presence_penalty: v
                    .get("presence_penalty")
                    .and_then(|t| t.as_float())
                    .unwrap_or(0.0) as f32,
                frequency_penalty: v
                    .get("frequency_penalty")
                    .and_then(|t| t.as_float())
                    .unwrap_or(0.0) as f32,
                repetition_penalty: v
                    .get("repetition_penalty")
                    .and_then(|t| t.as_float())
                    .unwrap_or(1.0) as f32,
                dry_multiplier: v
                    .get("dry_multiplier")
                    .and_then(|t| t.as_float())
                    .unwrap_or(0.0) as f32,
                dry_base: v.get("dry_base").and_then(|t| t.as_float()).unwrap_or(1.75) as f32,
                dry_allowed_length: parse_toml_u32(v, "dry_allowed_length", 2, &model_toml_path),
                lz_penalty: v
                    .get("lz_penalty")
                    .and_then(|t| t.as_float())
                    .unwrap_or(0.0) as f32,
                // Do not unwrap: explicit zero must remain distinguishable
                // from an absent model-level override.
                min_p: v.get("min_p").and_then(|t| t.as_float()).map(|p| p as f32),
                top_n_sigma: v
                    .get("top_n_sigma")
                    .and_then(|t| t.as_float())
                    .map(|s| s as f32),
            },
            None => SamplingCat {
                temperature: default_temp,
                ..SamplingCat::default()
            },
        }
    };

    (
        parse_cat("thinking_text", 0.7),
        parse_cat("thinking_coding", 0.7),
        parse_cat("non_thinking", 0.7),
        parse_cat("tools", 0.6),
    )
}

/// Parsed `[behavior]` table from a model's MODEL.toml. Field defaults
/// match `ModelBehavior::default()` so an absent table / absent field is
/// behavior-neutral.
#[cfg(not(test))]
#[derive(Clone)]
pub(super) struct ParsedBehavior {
    pub thinking_in_tools: bool,
    pub max_thinking_budget: u32,
    pub thinking_default: bool,
    pub honor_eos_inside_thinking: bool,
    pub fp8_kv_calibration_tokens: usize,
    pub default_kv_dtype: String,
    pub default_num_drafts: u32,
    pub disable_tool_steering: bool,
    pub tool_call_parser: String,
    pub enable_loop_watchdog: bool,
    pub think_loop_min_repeats: u32,
    pub think_loop_scan_window: u32,
    pub confidence_early_stop: bool,
    pub confidence_run_length: u32,
    pub fuzzy_repeat_tolerance_div: u32,
    pub max_inter_tool_prose: u32,
    pub tscg: bool,
    pub disable_tool_grammar: bool,
    pub rollback_resteer: bool,
    pub rom_head: String,
    pub preserve_thinking: Option<bool>,
    pub thinking_answer_reserve: u32,
    pub thinking_sampling_in_tools: bool,
}

#[cfg(not(test))]
impl Default for ParsedBehavior {
    fn default() -> Self {
        Self {
            thinking_in_tools: true,
            max_thinking_budget: 262144,
            thinking_default: false,
            honor_eos_inside_thinking: false,
            fp8_kv_calibration_tokens: 0,
            default_kv_dtype: String::new(),
            default_num_drafts: 0,
            disable_tool_steering: false,
            tool_call_parser: String::new(),
            enable_loop_watchdog: false,
            think_loop_min_repeats: 3,
            think_loop_scan_window: 160,
            confidence_early_stop: false,
            confidence_run_length: 30,
            fuzzy_repeat_tolerance_div: 12,
            max_inter_tool_prose: DEFAULT_MAX_INTER_TOOL_PROSE,
            tscg: false,
            disable_tool_grammar: false,
            rollback_resteer: true,
            rom_head: String::new(),
            preserve_thinking: None,
            thinking_answer_reserve: 0,
            thinking_sampling_in_tools: false,
        }
    }
}

/// Parse `[behavior]` from MODEL.toml. Absent table or parse error →
/// `ParsedBehavior::default()`.
#[cfg(not(test))]
pub(super) fn parse_behavior(model_dir: &std::path::Path) -> ParsedBehavior {
    let model_toml_path = model_dir.join("MODEL.toml");
    if !model_toml_path.exists() {
        return ParsedBehavior::default();
    }
    let content = std::fs::read_to_string(&model_toml_path).unwrap_or_default();
    let toml: toml::Value = match toml::from_str(&content) {
        Ok(v) => v,
        Err(_) => return ParsedBehavior::default(),
    };
    let b = toml.get("behavior");
    let thinking_in_tools = b
        .and_then(|v| v.get("thinking_in_tools"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let max_thinking_budget = b.map_or(262_144, |t| {
        parse_toml_u32(t, "max_thinking_budget", 262_144, &model_toml_path)
    });
    let thinking_default = b
        .and_then(|v| v.get("thinking_default"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let honor_eos_inside_thinking = b
        .and_then(|v| v.get("honor_eos_inside_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let fp8_kv_calibration_tokens = b.map_or(0, |t| {
        parse_toml_usize(t, "fp8_kv_calibration_tokens", 0, &model_toml_path)
    });
    let default_kv_dtype = b
        .and_then(|v| v.get("default_kv_dtype"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let default_num_drafts = b.map_or(0, |t| {
        parse_toml_u32(t, "default_num_drafts", 0, &model_toml_path)
    });
    let disable_tool_steering = b
        .and_then(|v| v.get("disable_tool_steering"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let tool_call_parser = b
        .and_then(|v| v.get("tool_call_parser"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let enable_loop_watchdog = b
        .and_then(|v| v.get("enable_loop_watchdog"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let think_loop_min_repeats = b.map_or(3, |t| {
        parse_toml_u32(t, "think_loop_min_repeats", 3, &model_toml_path)
    });
    let think_loop_scan_window = b.map_or(160, |t| {
        parse_toml_u32(t, "think_loop_scan_window", 160, &model_toml_path)
    });
    let confidence_early_stop = b
        .and_then(|v| v.get("confidence_early_stop"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let confidence_run_length = b.map_or(30, |t| {
        parse_toml_u32(t, "confidence_run_length", 30, &model_toml_path)
    });
    let fuzzy_repeat_tolerance_div = b.map_or(12, |t| {
        parse_toml_u32(t, "fuzzy_repeat_tolerance_div", 12, &model_toml_path)
    });
    let max_inter_tool_prose = b.map_or(DEFAULT_MAX_INTER_TOOL_PROSE, |t| {
        parse_toml_u32(
            t,
            "max_inter_tool_prose",
            DEFAULT_MAX_INTER_TOOL_PROSE,
            &model_toml_path,
        )
    });
    let tscg = b
        .and_then(|v| v.get("tscg"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let disable_tool_grammar = b
        .and_then(|v| v.get("disable_tool_grammar"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let rollback_resteer = b
        .and_then(|v| v.get("rollback_resteer"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let rom_head = b
        .and_then(|v| v.get("rom_head"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let preserve_thinking = b
        .and_then(|v| v.get("preserve_thinking"))
        .and_then(|v| v.as_bool());
    let thinking_answer_reserve = b.map_or(0, |t| {
        parse_toml_u32(t, "thinking_answer_reserve", 0, &model_toml_path)
    });
    let thinking_sampling_in_tools = b
        .and_then(|v| v.get("thinking_sampling_in_tools"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    ParsedBehavior {
        thinking_in_tools,
        max_thinking_budget,
        thinking_default,
        honor_eos_inside_thinking,
        fp8_kv_calibration_tokens,
        default_kv_dtype,
        default_num_drafts,
        disable_tool_steering,
        tool_call_parser,
        enable_loop_watchdog,
        think_loop_min_repeats,
        think_loop_scan_window,
        confidence_early_stop,
        confidence_run_length,
        fuzzy_repeat_tolerance_div,
        max_inter_tool_prose,
        tscg,
        disable_tool_grammar,
        rollback_resteer,
        rom_head,
        preserve_thinking,
        thinking_answer_reserve,
        thinking_sampling_in_tools,
    }
}

/// Parse `[[model_types]]` from MODEL.toml.
///
/// Each entry maps a `(model_type, optional hidden_size)` pair to this kernel target.
/// Missing `hidden_size` = wildcard (matches any hidden_size not caught by a more specific entry).
#[cfg(not(test))]
pub(super) fn parse_model_types(model_dir: &std::path::Path) -> Vec<ModelTypeMatch> {
    let model_toml_path = model_dir.join("MODEL.toml");
    if !model_toml_path.exists() {
        return Vec::new();
    }
    let content = std::fs::read_to_string(&model_toml_path).unwrap_or_default();
    let toml: toml::Value = match toml::from_str(&content) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let Some(entries) = toml.get("model_types").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    entries
        .iter()
        .filter_map(|entry| {
            let mt = entry.get("model_type")?.as_str()?.to_string();
            let hs = entry
                .get("hidden_size")
                .and_then(|v| v.as_integer())
                .map(|raw| {
                    toml_int_to_usize("hidden_size", raw)
                        .unwrap_or_else(|e| panic!("{}: {e}", model_toml_path.display()))
                });
            Some(ModelTypeMatch {
                model_type: mt,
                hidden_size: hs,
            })
        })
        .collect()
}

/// Parse `[dflash]` from MODEL.toml. Returns `None` when the section is
/// absent (model has no DFlash drafter pairing). The build emits the parsed
/// values into the static `TargetPtxSet::dflash` field that spark-server
/// reads at runtime to satisfy `--dflash` without an explicit `--draft-model`.
#[cfg(not(test))]
pub(super) fn parse_dflash(model_dir: &std::path::Path) -> Option<DflashRaw> {
    let model_toml_path = model_dir.join("MODEL.toml");
    if !model_toml_path.exists() {
        return None;
    }
    let content = std::fs::read_to_string(&model_toml_path).unwrap_or_default();
    let toml: toml::Value = toml::from_str(&content).ok()?;
    let dflash = toml.get("dflash")?;
    let draft_model = dflash.get("draft_model")?.as_str()?.to_string();
    let gamma = parse_toml_usize(dflash, "gamma", 16, &model_toml_path);
    let window_size = parse_toml_usize(dflash, "window_size", 0, &model_toml_path);
    let mask_token_id = parse_toml_u32(dflash, "mask_token_id", 0, &model_toml_path);
    let target_layer_ids: Vec<usize> = dflash
        .get("target_layer_ids")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| {
                    v.as_integer().map(|raw| {
                        toml_int_to_usize("target_layer_ids", raw)
                            .unwrap_or_else(|e| panic!("{}: {e}", model_toml_path.display()))
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Some(DflashRaw {
        draft_model,
        gamma,
        window_size,
        mask_token_id,
        target_layer_ids,
    })
}

// ── Compile-time typed kernel signature parser ─────────────────────────

/// Source compute language for compile-time kernel signature extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ParsedKernelLanguage {
    Cuda,
    Metal,
    Slang,
}

impl ParsedKernelLanguage {
    /// Map a source file extension (without leading dot) to its kernel language.
    #[allow(dead_code)]
    pub(crate) fn from_extension(ext: &str) -> Option<Self> {
        match ext.trim().to_ascii_lowercase().as_str() {
            "cu" => Some(Self::Cuda),
            "metal" => Some(Self::Metal),
            "slang" => Some(Self::Slang),
            _ => None,
        }
    }

    /// Map a `HARDWARE.toml` compute vendor string to its kernel language.
    pub(crate) fn from_vendor(vendor: Option<&str>) -> Self {
        match vendor
            .unwrap_or("nvidia")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "apple" | "metal" => Self::Metal,
            "slang-vulkan" | "slang-webgpu" | "slang" | "vulkan" | "webgpu" | "spirv" | "wgsl" => {
                Self::Slang
            }
            _ => Self::Cuda,
        }
    }

    /// Canonical source file extension (without leading dot) for this language.
    pub(crate) fn source_extension(self) -> &'static str {
        match self {
            Self::Cuda => "cu",
            Self::Metal => "metal",
            Self::Slang => "slang",
        }
    }

    /// Path of the matching runtime `KernelSourceLanguage` variant for codegen.
    pub(crate) fn rust_variant(self) -> &'static str {
        match self {
            Self::Cuda => "KernelSourceLanguage::Cuda",
            Self::Metal => "KernelSourceLanguage::Metal",
            Self::Slang => "KernelSourceLanguage::Slang",
        }
    }
}

/// Build-time mirror of `atlas_kernels::KernelParamKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ParsedParamKind {
    DevicePtr,
    ScalarI32,
    ScalarU32,
    ScalarI64,
    ScalarU64,
    ScalarF32,
    ScalarF64,
    ScalarBool,
    ByValStruct,
    Unknown,
}

impl ParsedParamKind {
    /// Path of the matching runtime `KernelParamKind` variant for codegen.
    pub(crate) fn rust_variant(self) -> &'static str {
        match self {
            Self::DevicePtr => "KernelParamKind::DevicePtr",
            Self::ScalarI32 => "KernelParamKind::ScalarI32",
            Self::ScalarU32 => "KernelParamKind::ScalarU32",
            Self::ScalarI64 => "KernelParamKind::ScalarI64",
            Self::ScalarU64 => "KernelParamKind::ScalarU64",
            Self::ScalarF32 => "KernelParamKind::ScalarF32",
            Self::ScalarF64 => "KernelParamKind::ScalarF64",
            Self::ScalarBool => "KernelParamKind::ScalarBool",
            Self::ByValStruct => "KernelParamKind::ByValStruct",
            Self::Unknown => "KernelParamKind::Unknown",
        }
    }

    /// Short human-readable label used in Slang source-signature fallback files.
    #[allow(dead_code)]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::DevicePtr => "DevicePtr",
            Self::ScalarI32 => "ScalarI32",
            Self::ScalarU32 => "ScalarU32",
            Self::ScalarI64 => "ScalarI64",
            Self::ScalarU64 => "ScalarU64",
            Self::ScalarF32 => "ScalarF32",
            Self::ScalarF64 => "ScalarF64",
            Self::ScalarBool => "ScalarBool",
            Self::ByValStruct => "ByValStruct",
            Self::Unknown => "Unknown",
        }
    }
}

/// Single parsed formal launch parameter of a GPU kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedKernelParam {
    pub name: String,
    pub kind: ParsedParamKind,
    pub raw_type: String,
}

/// Parsed signature of a single GPU kernel entry point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedKernelSignature {
    pub name: String,
    pub arity: usize,
    pub params: Vec<ParsedKernelParam>,
}

/// Parsed kernel signature tagged with its module stem and source language.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedModuleSignature {
    pub module: String,
    pub language: ParsedKernelLanguage,
    pub signature: ParsedKernelSignature,
}

/// Extract typed kernel signatures from source text in the specified language.
pub(crate) fn parse_kernel_signatures(
    source: &str,
    language: ParsedKernelLanguage,
) -> Vec<ParsedKernelSignature> {
    let cleaned = strip_comments_and_macros(source);
    let declared_structs = collect_declared_structs(&cleaned);
    match language {
        ParsedKernelLanguage::Cuda => parse_cuda_cleaned(&cleaned, &declared_structs),
        ParsedKernelLanguage::Metal => parse_metal_cleaned(&cleaned, &declared_structs),
        ParsedKernelLanguage::Slang => parse_slang_cleaned(&cleaned, &declared_structs),
    }
}

/// Extract CUDA `extern "C" __global__ void name(...)` signatures from source text.
#[allow(dead_code)]
pub(crate) fn parse_cuda_kernel_signatures(source: &str) -> Vec<ParsedKernelSignature> {
    parse_kernel_signatures(source, ParsedKernelLanguage::Cuda)
}

/// Extract Metal `kernel void name(...)` launch signatures from source text.
#[allow(dead_code)]
pub(crate) fn parse_metal_kernel_signatures(source: &str) -> Vec<ParsedKernelSignature> {
    parse_kernel_signatures(source, ParsedKernelLanguage::Metal)
}

/// Extract Slang `[shader("compute")] void name(...)` launch signatures from source text.
#[allow(dead_code)]
pub(crate) fn parse_slang_kernel_signatures(source: &str) -> Vec<ParsedKernelSignature> {
    parse_kernel_signatures(source, ParsedKernelLanguage::Slang)
}

/// Read a kernel source file and extract its signatures based on extension.
#[allow(dead_code)]
pub(crate) fn parse_kernel_signatures_from_file(
    path: &Path,
) -> Result<Vec<ParsedKernelSignature>, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .ok_or_else(|| format!("missing file extension on {}", path.display()))?;
    let language = ParsedKernelLanguage::from_extension(ext)
        .ok_or_else(|| format!("unsupported kernel source extension '.{ext}'"))?;
    let source = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    Ok(parse_kernel_signatures(&source, language))
}

/// Strip `//` and `/* */` comments and non-conditional preprocessor directive
/// lines (`#define`, `#include`, `#pragma`, `#error`, `#warning`), preserving
/// string/char literals and newlines so token offsets stay well-formed.
fn strip_comments_and_macros(source: &str) -> String {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;
    let mut at_line_start = true;

    while i < len {
        let b = bytes[i];

        if at_line_start && (b == b' ' || b == b'\t' || b == b'\r') {
            out.push(b as char);
            i += 1;
            continue;
        }

        if at_line_start && b == b'#' {
            // Skip preprocessor directive lines (including `\`-continued `#define`
            // macro bodies) while keeping conditional branch bodies intact.
            i = skip_logical_line(bytes, i, &mut out);
            at_line_start = true;
            continue;
        }

        if b == b'"' || b == b'\'' {
            let quote = b;
            out.push(quote as char);
            i += 1;
            while i < len {
                let c = bytes[i];
                if c == b'\\' && i + 1 < len {
                    out.push('\\');
                    let esc = source[i + 1..].chars().next().unwrap_or(' ');
                    out.push(esc);
                    i += 1 + esc.len_utf8();
                    continue;
                }
                let ch = source[i..].chars().next().unwrap_or(' ');
                out.push(ch);
                i += ch.len_utf8();
                if c == quote {
                    break;
                }
            }
            at_line_start = false;
            continue;
        }

        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            out.push(' ');
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            out.push(' ');
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }

        if b == b'\n' {
            out.push('\n');
            i += 1;
            at_line_start = true;
            continue;
        }

        let ch = source[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
        at_line_start = false;
    }

    out
}

fn skip_logical_line(bytes: &[u8], mut i: usize, out: &mut String) -> usize {
    let len = bytes.len();
    while i < len {
        if bytes[i] == b'\\' {
            if i + 1 < len && bytes[i + 1] == b'\n' {
                out.push('\n');
                i += 2;
                continue;
            }
            if i + 2 < len && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                out.push('\n');
                i += 3;
                continue;
            }
        }
        if bytes[i] == b'\n' {
            out.push('\n');
            return i + 1;
        }
        i += 1;
    }
    len
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn scan_ident_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    if i < bytes.len() && is_ident_start(bytes[i]) {
        i += 1;
        while i < bytes.len() && is_ident_continue(bytes[i]) {
            i += 1;
        }
    }
    i
}

fn has_word_boundary_before(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 {
        return true;
    }
    let prev = bytes[pos - 1];
    !is_ident_continue(prev) && prev != b'.' && prev != b':'
}

fn find_matching_delim(bytes: &[u8], open_pos: usize, open: u8, close: u8) -> Option<usize> {
    if bytes.get(open_pos).copied() != Some(open) {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_pos;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            i = skip_quoted(bytes, i);
            continue;
        }
        if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn skip_quoted(bytes: &[u8], start: usize) -> usize {
    let quote = bytes[start];
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == quote {
            return i + 1;
        }
        i += 1;
    }
    bytes.len()
}

/// Skip optional C/CUDA/Metal function qualifiers and attributes between keywords.
fn skip_c_qualifiers(src: &str, mut i: usize) -> usize {
    let bytes = src.as_bytes();
    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() {
            return i;
        }
        // C++11 / Metal `[[...]]` attribute
        if i + 1 < bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            if let Some(close) = find_matching_delim(bytes, i, b'[', b']') {
                i = close + 1;
                continue;
            }
            return i;
        }
        if !is_ident_start(bytes[i]) {
            return i;
        }
        let end = scan_ident_end(bytes, i);
        let word = &src[i..end];
        match word {
            "__launch_bounds__" | "__cluster_dims__" | "__attribute__" | "__declspec"
            | "alignas" => {
                let paren = skip_ws(bytes, end);
                if let Some(close) = find_matching_delim(bytes, paren, b'(', b')') {
                    i = close + 1;
                } else {
                    return i;
                }
            }
            "static" | "inline" | "__forceinline__" | "__noinline__" | "constexpr"
            | "CUDA_KERNEL" => {
                i = end;
            }
            _ => return i,
        }
    }
}

/// Collect `struct Name { ... }` and `typedef struct [Tag] { ... } Alias;`
/// identifiers declared in the same translation unit.
fn collect_declared_structs(cleaned: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let bytes = cleaned.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            i = skip_quoted(bytes, i);
            continue;
        }
        if is_ident_start(b) && has_word_boundary_before(bytes, i) {
            let end = scan_ident_end(bytes, i);
            let word = &cleaned[i..end];
            if word == "typedef" {
                let next = skip_ws(bytes, end);
                let next_end = scan_ident_end(bytes, next);
                if &cleaned[next..next_end] == "struct" {
                    let mut p = skip_ws(bytes, next_end);
                    if p < bytes.len() && is_ident_start(bytes[p]) {
                        let tag_end = scan_ident_end(bytes, p);
                        names.insert(cleaned[p..tag_end].to_owned());
                        p = skip_ws(bytes, tag_end);
                    }
                    if bytes.get(p) == Some(&b'{')
                        && let Some(close) = find_matching_delim(bytes, p, b'{', b'}')
                    {
                        let alias_start = skip_ws(bytes, close + 1);
                        let alias_end = scan_ident_end(bytes, alias_start);
                        if alias_end > alias_start {
                            names.insert(cleaned[alias_start..alias_end].to_owned());
                        }
                    }
                }
            } else if word == "struct" {
                let p = skip_c_qualifiers(cleaned, end);
                let name_end = scan_ident_end(bytes, p);
                if name_end > p {
                    let after = skip_ws(bytes, name_end);
                    if matches!(bytes.get(after), Some(b'{' | b':')) {
                        names.insert(cleaned[p..name_end].to_owned());
                    }
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }
    names
}

/// Record a parsed signature, keeping first-seen order and preferring a
/// definition (`is_definition == true`) over an earlier forward prototype.
fn insert_signature(
    order: &mut Vec<String>,
    map: &mut BTreeMap<String, (bool, ParsedKernelSignature)>,
    sig: ParsedKernelSignature,
    is_definition: bool,
) {
    match map.get_mut(&sig.name) {
        Some((existing_is_def, existing_sig)) => {
            if is_definition && !*existing_is_def {
                *existing_is_def = true;
                *existing_sig = sig;
            }
        }
        None => {
            order.push(sig.name.clone());
            map.insert(sig.name.clone(), (is_definition, sig));
        }
    }
}

fn finalize_signatures(
    order: Vec<String>,
    mut map: BTreeMap<String, (bool, ParsedKernelSignature)>,
) -> Vec<ParsedKernelSignature> {
    order
        .into_iter()
        .filter_map(|name| map.remove(&name).map(|(_, sig)| sig))
        .collect()
}

fn parse_cuda_cleaned(
    cleaned: &str,
    declared_structs: &BTreeSet<String>,
) -> Vec<ParsedKernelSignature> {
    let bytes = cleaned.as_bytes();
    let mut order = Vec::new();
    let mut map = BTreeMap::new();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            i = skip_quoted(bytes, i);
            continue;
        }
        if is_ident_start(b) && has_word_boundary_before(bytes, i) {
            let end = scan_ident_end(bytes, i);
            if &cleaned[i..end] == "extern" {
                let q = skip_ws(bytes, end);
                if cleaned[q..].starts_with("\"C\"") {
                    let after_c = skip_ws(bytes, q + 3);
                    if bytes.get(after_c) == Some(&b'{')
                        && let Some(block_end) = find_matching_delim(bytes, after_c, b'{', b'}')
                    {
                        parse_cuda_global_region(
                            &cleaned[after_c + 1..block_end],
                            declared_structs,
                            &mut order,
                            &mut map,
                        );
                        i = block_end + 1;
                        continue;
                    }
                    if let Some((sig, is_def, next_pos)) =
                        try_parse_cuda_global_after(cleaned, after_c, declared_structs)
                    {
                        insert_signature(&mut order, &mut map, sig, is_def);
                        i = next_pos;
                        continue;
                    }
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }

    finalize_signatures(order, map)
}

fn parse_cuda_global_region(
    region: &str,
    declared_structs: &BTreeSet<String>,
    order: &mut Vec<String>,
    map: &mut BTreeMap<String, (bool, ParsedKernelSignature)>,
) {
    let bytes = region.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            i = skip_quoted(bytes, i);
            continue;
        }
        if is_ident_start(b) && has_word_boundary_before(bytes, i) {
            let end = scan_ident_end(bytes, i);
            if &region[i..end] == "__global__"
                && let Some((sig, is_def, next_pos)) =
                    try_parse_cuda_global_after(region, i, declared_structs)
            {
                insert_signature(order, map, sig, is_def);
                i = next_pos;
                continue;
            }
            i = end;
            continue;
        }
        i += 1;
    }
}

fn try_parse_cuda_global_after(
    src: &str,
    start: usize,
    declared_structs: &BTreeSet<String>,
) -> Option<(ParsedKernelSignature, bool, usize)> {
    let bytes = src.as_bytes();
    let p = skip_c_qualifiers(src, start);
    let kw_end = scan_ident_end(bytes, p);
    if &src[p..kw_end] != "__global__" {
        return None;
    }
    let p = skip_c_qualifiers(src, kw_end);
    let void_end = scan_ident_end(bytes, p);
    if &src[p..void_end] != "void" {
        return None;
    }
    let name_start = skip_c_qualifiers(src, void_end);
    let name_end = scan_ident_end(bytes, name_start);
    if name_end == name_start {
        return None;
    }
    let name = src[name_start..name_end].to_owned();
    let open_paren = skip_ws(bytes, name_end);
    let close_paren = find_matching_delim(bytes, open_paren, b'(', b')')?;
    let after_paren = skip_c_qualifiers(src, close_paren + 1);
    let is_def = match bytes.get(after_paren).copied() {
        Some(b'{') => true,
        Some(b';') => false,
        _ => return None,
    };

    let param_list = &src[open_paren + 1..close_paren];
    let params = parse_cuda_params(param_list, declared_structs);
    let next_pos = if is_def {
        find_matching_delim(bytes, after_paren, b'{', b'}')
            .map_or(after_paren + 1, |close_brace| close_brace + 1)
    } else {
        after_paren + 1
    };

    Some((
        ParsedKernelSignature {
            name,
            arity: params.len(),
            params,
        },
        is_def,
        next_pos,
    ))
}

fn parse_metal_cleaned(
    cleaned: &str,
    declared_structs: &BTreeSet<String>,
) -> Vec<ParsedKernelSignature> {
    let bytes = cleaned.as_bytes();
    let mut order = Vec::new();
    let mut map = BTreeMap::new();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            i = skip_quoted(bytes, i);
            continue;
        }
        if is_ident_start(b) && has_word_boundary_before(bytes, i) {
            let end = scan_ident_end(bytes, i);
            if &cleaned[i..end] == "kernel" {
                let p = skip_c_qualifiers(cleaned, end);
                let void_end = scan_ident_end(bytes, p);
                if &cleaned[p..void_end] == "void" {
                    let name_start = skip_c_qualifiers(cleaned, void_end);
                    let name_end = scan_ident_end(bytes, name_start);
                    if name_end > name_start {
                        let open_paren = skip_ws(bytes, name_end);
                        if let Some(close_paren) =
                            find_matching_delim(bytes, open_paren, b'(', b')')
                        {
                            let after_paren = skip_c_qualifiers(cleaned, close_paren + 1);
                            let is_def = match bytes.get(after_paren).copied() {
                                Some(b'{') => Some(true),
                                Some(b';') => Some(false),
                                _ => None,
                            };
                            if let Some(is_def) = is_def {
                                let name = cleaned[name_start..name_end].to_owned();
                                let params = parse_metal_params(
                                    &cleaned[open_paren + 1..close_paren],
                                    declared_structs,
                                );
                                insert_signature(
                                    &mut order,
                                    &mut map,
                                    ParsedKernelSignature {
                                        name,
                                        arity: params.len(),
                                        params,
                                    },
                                    is_def,
                                );
                                i = if is_def {
                                    find_matching_delim(bytes, after_paren, b'{', b'}')
                                        .map_or(after_paren + 1, |c| c + 1)
                                } else {
                                    after_paren + 1
                                };
                                continue;
                            }
                        }
                    }
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }

    finalize_signatures(order, map)
}

fn parse_slang_cleaned(
    cleaned: &str,
    declared_structs: &BTreeSet<String>,
) -> Vec<ParsedKernelSignature> {
    let bytes = cleaned.as_bytes();
    let mut order = Vec::new();
    let mut map = BTreeMap::new();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            i = skip_quoted(bytes, i);
            continue;
        }
        if b == b'['
            && let Some(attr_close) = find_matching_delim(bytes, i, b'[', b']')
        {
            let attr_inner = &cleaned[i + 1..attr_close];
            if is_slang_compute_shader_attr(attr_inner) {
                let mut p = skip_ws(bytes, attr_close + 1);
                // Consume additional entry-point attributes such as `[numthreads(256, 1, 1)]`.
                while bytes.get(p) == Some(&b'[') {
                    let Some(next_close) = find_matching_delim(bytes, p, b'[', b']') else {
                        break;
                    };
                    p = skip_ws(bytes, next_close + 1);
                }
                // Consume optional visibility/linkage modifiers before `void`.
                loop {
                    let w_end = scan_ident_end(bytes, p);
                    if w_end == p {
                        break;
                    }
                    let word = &cleaned[p..w_end];
                    if matches!(
                        word,
                        "public" | "internal" | "private" | "export" | "extern"
                    ) {
                        p = skip_ws(bytes, w_end);
                    } else {
                        break;
                    }
                }
                let void_end = scan_ident_end(bytes, p);
                if &cleaned[p..void_end] == "void" {
                    let name_start = skip_ws(bytes, void_end);
                    let name_end = scan_ident_end(bytes, name_start);
                    if name_end > name_start {
                        let open_paren = skip_ws(bytes, name_end);
                        if let Some(close_paren) =
                            find_matching_delim(bytes, open_paren, b'(', b')')
                        {
                            let after_paren = skip_ws(bytes, close_paren + 1);
                            let is_def = match bytes.get(after_paren).copied() {
                                Some(b'{') => Some(true),
                                Some(b';') => Some(false),
                                _ => None,
                            };
                            if let Some(is_def) = is_def {
                                let name = cleaned[name_start..name_end].to_owned();
                                let params = parse_slang_params(
                                    &cleaned[open_paren + 1..close_paren],
                                    declared_structs,
                                );
                                insert_signature(
                                    &mut order,
                                    &mut map,
                                    ParsedKernelSignature {
                                        name,
                                        arity: params.len(),
                                        params,
                                    },
                                    is_def,
                                );
                                i = if is_def {
                                    find_matching_delim(bytes, after_paren, b'{', b'}')
                                        .map_or(after_paren + 1, |c| c + 1)
                                } else {
                                    after_paren + 1
                                };
                                continue;
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }

    finalize_signatures(order, map)
}

fn is_slang_compute_shader_attr(inner: &str) -> bool {
    let trimmed = inner.trim();
    let Some(rest) = trimmed.strip_prefix("shader") else {
        return false;
    };
    let rest = rest.trim_start();
    let Some(rest) = rest.strip_prefix('(') else {
        return false;
    };
    let Some(arg) = rest.strip_suffix(')') else {
        return false;
    };
    arg.trim() == "\"compute\""
}

fn split_top_level_commas(list: &str) -> Vec<&str> {
    let bytes = list.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut angle = 0usize;
    let mut brace = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            i = skip_quoted(bytes, i);
            continue;
        }
        match b {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b'{' => brace += 1,
            b'}' => brace = brace.saturating_sub(1),
            b',' if paren == 0 && bracket == 0 && angle == 0 && brace == 0 => {
                parts.push(list[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = list[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn strip_default_initializer(param: &str) -> &str {
    let bytes = param.as_bytes();
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut angle = 0usize;
    let mut brace = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            i = skip_quoted(bytes, i);
            continue;
        }
        match b {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b'{' => brace += 1,
            b'}' => brace = brace.saturating_sub(1),
            b'=' if paren == 0 && bracket == 0 && angle == 0 && brace == 0 => {
                return param[..i].trim();
            }
            _ => {}
        }
        i += 1;
    }
    param.trim()
}

fn parse_cuda_params(
    param_list: &str,
    declared_structs: &BTreeSet<String>,
) -> Vec<ParsedKernelParam> {
    let trimmed = param_list.trim();
    if trimmed.is_empty() || trimmed == "void" {
        return Vec::new();
    }
    split_top_level_commas(trimmed)
        .into_iter()
        .filter(|s| !s.is_empty())
        .map(|raw| {
            let no_default = strip_default_initializer(raw);
            let stripped_attrs = strip_double_bracket_attrs(no_default).0;
            let (raw_type, name, is_array) = split_type_and_name(&stripped_attrs, declared_structs);
            let kind = if is_array {
                ParsedParamKind::DevicePtr
            } else {
                classify_cuda_type(&raw_type, declared_structs)
            };
            ParsedKernelParam {
                name,
                kind,
                raw_type: normalize_type_spacing(&raw_type),
            }
        })
        .collect()
}

fn parse_metal_params(
    param_list: &str,
    declared_structs: &BTreeSet<String>,
) -> Vec<ParsedKernelParam> {
    let trimmed = param_list.trim();
    if trimmed.is_empty() || trimmed == "void" {
        return Vec::new();
    }
    let mut entries: Vec<(Option<usize>, usize, ParsedKernelParam)> = Vec::new();
    for (order_idx, raw) in split_top_level_commas(trimmed).into_iter().enumerate() {
        if raw.is_empty() {
            continue;
        }
        let no_default = strip_default_initializer(raw);
        let (decl, attrs) = strip_double_bracket_attrs(no_default);

        // Exclude Metal system-injected thread/simd/grid/shared-memory parameters.
        if attrs.iter().any(|a| is_metal_system_attr(a)) {
            continue;
        }
        let decl_tokens = whitespace_words(&decl);
        if decl_tokens.first().copied() == Some("threadgroup") {
            continue;
        }

        let buffer_slot = attrs.iter().find_map(|a| parse_metal_buffer_index(a));
        let is_texture = attrs.iter().any(|a| a.starts_with("texture("));
        let (raw_type, name, is_array) = split_type_and_name(&decl, declared_structs);
        let kind = if is_array || is_texture {
            ParsedParamKind::DevicePtr
        } else {
            classify_metal_type(&raw_type, declared_structs)
        };
        entries.push((
            buffer_slot,
            order_idx,
            ParsedKernelParam {
                name,
                kind,
                raw_type: normalize_type_spacing(&raw_type),
            },
        ));
    }

    if !entries.is_empty() && entries.iter().all(|(slot, _, _)| slot.is_some()) {
        entries.sort_by_key(|(slot, order_idx, _)| (slot.unwrap_or(usize::MAX), *order_idx));
    }
    entries.into_iter().map(|(_, _, param)| param).collect()
}

fn parse_slang_params(
    param_list: &str,
    declared_structs: &BTreeSet<String>,
) -> Vec<ParsedKernelParam> {
    let trimmed = param_list.trim();
    if trimmed.is_empty() || trimmed == "void" {
        return Vec::new();
    }
    let mut params = Vec::new();
    for raw in split_top_level_commas(trimmed) {
        if raw.is_empty() {
            continue;
        }
        let no_default = strip_default_initializer(raw);
        let no_leading_attrs = strip_leading_single_bracket_attrs(no_default);
        let (decl, semantic) = split_slang_semantic(no_leading_attrs);
        if let Some(sem) = semantic
            && is_slang_system_semantic(sem)
        {
            continue;
        }
        let (raw_type, name, is_array) = split_type_and_name(decl, declared_structs);
        let kind = if is_array {
            ParsedParamKind::DevicePtr
        } else {
            classify_slang_type(&raw_type, declared_structs)
        };
        params.push(ParsedKernelParam {
            name,
            kind,
            raw_type: normalize_type_spacing(&raw_type),
        });
    }
    params
}

fn strip_double_bracket_attrs(input: &str) -> (String, Vec<String>) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut attrs = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len()
            && bytes[i] == b'['
            && bytes[i + 1] == b'['
            && let Some(close) = find_matching_delim(bytes, i, b'[', b']')
        {
            let inner = input[i + 2..close].trim();
            let inner = inner.strip_suffix(']').unwrap_or(inner).trim();
            for attr in split_top_level_commas(inner) {
                if !attr.is_empty() {
                    attrs.push(attr.chars().filter(|c| !c.is_whitespace()).collect());
                }
            }
            out.push(' ');
            i = close + 1;
            continue;
        }
        let ch = input[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    (out.trim().to_owned(), attrs)
}

fn is_metal_system_attr(compact_attr: &str) -> bool {
    if compact_attr.starts_with("buffer(")
        || compact_attr.starts_with("texture(")
        || compact_attr.starts_with("sampler(")
    {
        return false;
    }
    matches!(
        compact_attr,
        "thread_position_in_grid"
            | "threadgroup_position_in_grid"
            | "thread_position_in_threadgroup"
            | "threads_per_threadgroup"
            | "threadgroups_per_grid"
            | "thread_index_in_simdgroup"
            | "simdgroup_index_in_threadgroup"
            | "simdgroups_per_threadgroup"
            | "threads_per_simdgroup"
            | "dispatch_threads_per_threadgroup"
            | "dispatch_quadgroups_per_threadgroup"
            | "quadgroup_index_in_threadgroup"
            | "quadgroups_per_threadgroup"
            | "thread_index_in_quadgroup"
            | "grid_origin"
            | "grid_size"
            | "thread_execution_width"
    ) || compact_attr.starts_with("threadgroup(")
}

fn parse_metal_buffer_index(compact_attr: &str) -> Option<usize> {
    let inner = compact_attr.strip_prefix("buffer(")?.strip_suffix(')')?;
    inner.parse::<usize>().ok()
}

fn strip_leading_single_bracket_attrs(mut input: &str) -> &str {
    loop {
        let trimmed = input.trim_start();
        let bytes = trimmed.as_bytes();
        if bytes.first() == Some(&b'[')
            && let Some(close) = find_matching_delim(bytes, 0, b'[', b']')
        {
            input = &trimmed[close + 1..];
            continue;
        }
        return trimmed;
    }
}

fn split_slang_semantic(param: &str) -> (&str, Option<&str>) {
    let bytes = param.as_bytes();
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut angle = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b':' if paren == 0 && bracket == 0 && angle == 0 => {
                if bytes.get(i + 1) == Some(&b':') {
                    i += 2;
                    continue;
                }
                return (param[..i].trim(), Some(param[i + 1..].trim()));
            }
            _ => {}
        }
        i += 1;
    }
    (param.trim(), None)
}

fn is_slang_system_semantic(semantic: &str) -> bool {
    let first = semantic
        .split(|c: char| c.is_whitespace() || c == ':' || c == '(')
        .next()
        .unwrap_or("");
    first
        .get(..3)
        .is_some_and(|p| p.eq_ignore_ascii_case("sv_"))
}

fn whitespace_words(s: &str) -> Vec<&str> {
    s.split_whitespace().collect()
}

/// Split a single parameter declaration into `(raw_type, param_name, is_array)`.
fn split_type_and_name(decl: &str, declared_structs: &BTreeSet<String>) -> (String, String, bool) {
    let mut s = decl.trim();
    let mut is_array = false;
    // Strip trailing array bounds such as `x[4]` or `x[]`.
    while s.ends_with(']') {
        let Some(open) = s.rfind('[') else {
            break;
        };
        is_array = true;
        s = s[..open].trim_end();
    }

    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return (String::new(), String::new(), is_array);
    }

    // If the declaration ends with a pointer/ref/template token (`*`, `&`, `>`),
    // the parameter is unnamed.
    let last = bytes[bytes.len() - 1];
    if !is_ident_continue(last) {
        return (s.to_owned(), String::new(), is_array);
    }

    // Locate the trailing identifier token.
    let mut ident_start = bytes.len();
    while ident_start > 0 && is_ident_continue(bytes[ident_start - 1]) {
        ident_start -= 1;
    }
    let tail_ident = &s[ident_start..];
    let prefix = s[..ident_start].trim_end();

    if prefix.is_empty() {
        return (s.to_owned(), String::new(), is_array);
    }
    // Qualified type with no parameter name (e.g. `cuda::std::uint32_t`).
    if prefix.ends_with("::") {
        return (s.to_owned(), String::new(), is_array);
    }
    // Unnamed declaration whose last token is itself a type keyword or qualifier
    // (e.g. `unsigned int`, `const float* __restrict__`, `struct Foo`).
    let prefix_last_word = prefix.split_whitespace().last().unwrap_or("");
    if is_type_keyword_or_qualifier(tail_ident)
        || prefix_last_word == "struct"
        || prefix_last_word == "enum"
        || prefix_last_word == "union"
        || (declared_structs.contains(tail_ident) && is_only_qualifiers(prefix))
    {
        return (s.to_owned(), String::new(), is_array);
    }

    (prefix.to_owned(), tail_ident.to_owned(), is_array)
}

fn is_only_qualifiers(prefix: &str) -> bool {
    let words: Vec<&str> = prefix.split_whitespace().collect();
    !words.is_empty() && words.iter().all(|w| is_qualifier_word(w))
}

fn is_qualifier_word(w: &str) -> bool {
    matches!(
        w,
        "const"
            | "volatile"
            | "restrict"
            | "__restrict__"
            | "__restrict"
            | "__grid_constant__"
            | "register"
            | "typename"
            | "uniform"
            | "in"
            | "out"
            | "inout"
            | "no_diff"
            | "device"
            | "constant"
            | "thread"
            | "threadgroup"
            | "groupshared"
            | "coherent"
            | "globallycoherent"
            | "precise"
            | "row_major"
            | "column_major"
            | "static"
            | "constexpr"
            | "inline"
    )
}

fn is_trailing_type_qualifier(word: &str) -> bool {
    matches!(
        word,
        "const" | "volatile" | "restrict" | "__restrict__" | "__restrict"
    )
}

fn is_type_keyword_or_qualifier(word: &str) -> bool {
    is_trailing_type_qualifier(word)
        || matches!(
            word,
            "void"
                | "bool"
                | "char"
                | "short"
                | "int"
                | "long"
                | "signed"
                | "unsigned"
                | "float"
                | "double"
                | "uint"
                | "ulong"
                | "ulonglong"
                | "dword"
                | "int8_t"
                | "int16_t"
                | "int32_t"
                | "int64_t"
                | "uint8_t"
                | "uint16_t"
                | "uint32_t"
                | "uint64_t"
                | "size_t"
                | "ssize_t"
                | "ptrdiff_t"
                | "intptr_t"
                | "uintptr_t"
                | "float16_t"
                | "float32_t"
                | "float64_t"
                | "half"
                | "__half"
                | "bfloat"
                | "nv_bfloat16"
                | "__nv_bfloat16"
                | "CUtensorMap"
                | "dim3"
                | "ByteAddressBuffer"
                | "RWByteAddressBuffer"
        )
}

fn normalize_type_spacing(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for word in raw.split_whitespace() {
        if matches!(word, "__restrict__" | "__restrict" | "restrict") {
            continue;
        }
        if !out.is_empty() && !matches!(word, "*" | "&" | "**") && !out.ends_with('<') {
            out.push(' ');
        }
        out.push_str(word);
    }
    out.replace(" *", "*")
        .replace(" &", "&")
        .replace(" <", "<")
        .replace(" >", ">")
}

fn strip_pointer_and_qualifiers(raw: &str) -> (bool, bool, bool, bool, String) {
    let has_ptr = raw.contains('*');
    let has_ref = raw.contains('&');
    let mut has_grid_constant = false;
    let mut explicit_struct = false;
    let cleaned = raw.replace(['*', '&'], " ");
    let mut core_tokens = Vec::new();
    for tok in cleaned.split_whitespace() {
        if tok == "__grid_constant__" {
            has_grid_constant = true;
            continue;
        }
        if tok == "struct" {
            explicit_struct = true;
            continue;
        }
        if is_qualifier_word(tok) {
            continue;
        }
        core_tokens.push(tok);
    }
    (
        has_ptr,
        has_ref,
        has_grid_constant,
        explicit_struct,
        core_tokens.join(" "),
    )
}

fn classify_cuda_type(raw_type: &str, declared_structs: &BTreeSet<String>) -> ParsedParamKind {
    let (has_ptr, _has_ref, has_grid_constant, explicit_struct, core) =
        strip_pointer_and_qualifiers(raw_type);
    if has_ptr {
        return ParsedParamKind::DevicePtr;
    }
    classify_value_type(&core, explicit_struct, has_grid_constant, declared_structs)
}

fn classify_metal_type(raw_type: &str, declared_structs: &BTreeSet<String>) -> ParsedParamKind {
    let has_device_space = raw_type.split_whitespace().any(|w| w == "device");
    let (has_ptr, has_ref, _grid, explicit_struct, core) = strip_pointer_and_qualifiers(raw_type);
    if has_ptr || (has_device_space && has_ref) {
        return ParsedParamKind::DevicePtr;
    }
    // `constant T&` binds scalar/struct parameters via `setBytes:length:atIndex:`.
    classify_value_type(&core, explicit_struct, false, declared_structs)
}

fn classify_slang_type(raw_type: &str, declared_structs: &BTreeSet<String>) -> ParsedParamKind {
    let (has_ptr, _has_ref, _grid, explicit_struct, core) = strip_pointer_and_qualifiers(raw_type);
    if has_ptr {
        return ParsedParamKind::DevicePtr;
    }
    let head = core
        .split('<')
        .next()
        .unwrap_or("")
        .trim()
        .rsplit("::")
        .next()
        .unwrap_or("");
    if matches!(
        head,
        "StructuredBuffer"
            | "RWStructuredBuffer"
            | "RasterizerOrderedStructuredBuffer"
            | "AppendStructuredBuffer"
            | "ConsumeStructuredBuffer"
            | "ByteAddressBuffer"
            | "RWByteAddressBuffer"
            | "RasterizerOrderedByteAddressBuffer"
            | "Buffer"
            | "RWBuffer"
            | "Ptr"
            | "ConstPtr"
            | "NativeRef"
            | "Texture1D"
            | "Texture2D"
            | "Texture3D"
            | "RWTexture1D"
            | "RWTexture2D"
            | "RWTexture3D"
    ) {
        return ParsedParamKind::DevicePtr;
    }
    if matches!(head, "ConstantBuffer" | "ParameterBlock") {
        return ParsedParamKind::ByValStruct;
    }
    classify_value_type(&core, explicit_struct, false, declared_structs)
}

fn classify_value_type(
    core: &str,
    explicit_struct: bool,
    has_grid_constant: bool,
    declared_structs: &BTreeSet<String>,
) -> ParsedParamKind {
    if core.is_empty() {
        return ParsedParamKind::Unknown;
    }
    if explicit_struct {
        return ParsedParamKind::ByValStruct;
    }
    match core {
        "int" | "signed" | "signed int" | "int32_t" | "std::int32_t" | "cuda::std::int32_t"
        | "i32" => ParsedParamKind::ScalarI32,

        "unsigned"
        | "unsigned int"
        | "uint"
        | "uint32_t"
        | "std::uint32_t"
        | "cuda::std::uint32_t"
        | "dword"
        | "u32" => ParsedParamKind::ScalarU32,

        "long"
        | "long int"
        | "signed long"
        | "signed long int"
        | "long long"
        | "long long int"
        | "signed long long"
        | "signed long long int"
        | "int64_t"
        | "std::int64_t"
        | "cuda::std::int64_t"
        | "ptrdiff_t"
        | "std::ptrdiff_t"
        | "ssize_t"
        | "intptr_t"
        | "i64" => ParsedParamKind::ScalarI64,

        "unsigned long"
        | "unsigned long int"
        | "ulong"
        | "unsigned long long"
        | "unsigned long long int"
        | "ulonglong"
        | "uint64_t"
        | "std::uint64_t"
        | "cuda::std::uint64_t"
        | "size_t"
        | "std::size_t"
        | "uintptr_t"
        | "u64" => ParsedParamKind::ScalarU64,

        "float" | "float32_t" | "f32" => ParsedParamKind::ScalarF32,
        "double" | "float64_t" | "f64" => ParsedParamKind::ScalarF64,
        "bool" => ParsedParamKind::ScalarBool,
        "CUdeviceptr" => ParsedParamKind::DevicePtr,

        _ => {
            let base = core
                .split('<')
                .next()
                .unwrap_or("")
                .trim()
                .rsplit("::")
                .next()
                .unwrap_or("");
            if is_known_by_val_struct(base)
                || declared_structs.contains(base)
                || (has_grid_constant && is_valid_ident(base))
            {
                ParsedParamKind::ByValStruct
            } else {
                ParsedParamKind::Unknown
            }
        }
    }
}

fn is_known_by_val_struct(base: &str) -> bool {
    matches!(
        base,
        "CUtensorMap"
            | "dim3"
            | "uint2"
            | "uint3"
            | "uint4"
            | "int2"
            | "int3"
            | "int4"
            | "float2"
            | "float3"
            | "float4"
            | "double2"
            | "double3"
            | "double4"
            | "half2"
            | "__half2"
            | "bfloat2"
            | "bfloat4"
            | "nv_bfloat162"
            | "__nv_bfloat162"
            | "ulonglong2"
            | "longlong2"
            | "char4"
            | "uchar4"
            | "short2"
            | "short4"
            | "ushort2"
            | "ushort4"
    )
}

fn is_valid_ident(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && is_ident_start(bytes[0])
        && bytes[1..].iter().copied().all(is_ident_continue)
}
