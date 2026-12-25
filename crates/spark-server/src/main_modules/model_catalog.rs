// SPDX-License-Identifier: AGPL-3.0-only

//! Local model catalog discovery, symlink-safe logical weight sizing,
//! quantization labeling, standalone drafter classification & auto-pairing,
//! and unambiguous model query resolution.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::tui::data::library::LibraryEntry;

/// Maximum directory depth walked when computing logical weight sizes
/// (covers `<model>/fq15-k384/layers/*.qtipa`, `<model>/fq15-k384/mtp/*.qtipa`,
/// `<model>/fq4-k288/layers/*.safetensors`, `<model>/spine/*.safetensors`, etc.).
const MAX_WEIGHT_WALK_DEPTH: usize = 4;

/// Weight file extensions included in [`logical_model_bytes`] (including lossless `.flxl`
/// `tANS` packs and `.flxp` Progressive-BF16 two-plane packs).
const WEIGHT_EXTENSIONS: &[&str] = &["safetensors", "qtipa", "gguf", "bin", "flxl", "flxp"];

/// Summary of lossless `.flxl` (`tANS`) and/or `.flxp` (Progressive-BF16) pack files
/// discovered in a checkpoint directory.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct LosslessPackInfo {
    /// Number of `.flxl` (`tANS-BF16` / `tANS-FP8`) lossless pack files detected.
    pub flxl_files: usize,
    /// Number of `.flxp` (Progressive-BF16 two-plane) pack files detected.
    pub flxp_files: usize,
    /// Logical byte size across all detected `.flxl` and `.flxp` pack files.
    pub total_bytes: u64,
}

impl LosslessPackInfo {
    /// True when at least one `.flxl` or `.flxp` lossless pack file is present.
    #[must_use]
    pub(crate) const fn is_present(&self) -> bool {
        self.flxl_files > 0 || self.flxp_files > 0
    }
}

/// Detect lossless `.flxl` (`tANS`) and `.flxp` (Progressive-BF16) packs in `dir`
/// (top-level and optional `lossless/` or `tans/` subdirectories, symlink-safe).
#[must_use]
pub(crate) fn detect_lossless_pack(dir: &Path) -> Option<LosslessPackInfo> {
    let mut info = LosslessPackInfo::default();
    let mut scan_dir = |candidate: &Path| {
        let Ok(rd) = fs::read_dir(candidate) else {
            return;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            let is_flxl = ext.eq_ignore_ascii_case("flxl");
            let is_flxp = ext.eq_ignore_ascii_case("flxp");
            if !is_flxl && !is_flxp {
                continue;
            }
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            if is_flxl {
                info.flxl_files += 1;
            } else {
                info.flxp_files += 1;
            }
            info.total_bytes = info.total_bytes.saturating_add(meta.len());
        }
    };
    scan_dir(dir);
    for sub in ["lossless", "tans"] {
        let subdir = dir.join(sub);
        if subdir.is_dir() {
            scan_dir(&subdir);
        }
    }
    info.is_present().then_some(info)
}

/// How a target launch should choose a speculative drafter.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) enum DrafterSelection {
    /// Automatically attach the paired standalone drafter when one exists
    /// (never passes `--dflash` for built-in DeepSeek-V4.1 DSpark).
    #[default]
    Auto,
    /// Explicitly disable external drafter attachment (`--no-drafter` / `"none"`).
    None,
    /// Use an explicit drafter checkpoint path or HF model id.
    Explicit(PathBuf),
}

impl DrafterSelection {
    /// Parse the optional HTTP `draft_model` string field (`"auto"` / `"none"` / `<path>`).
    #[must_use]
    pub(crate) fn parse_request_field(raw: Option<&str>) -> Self {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::Auto;
        };
        if trimmed.eq_ignore_ascii_case("auto") {
            Self::Auto
        } else if trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("false")
        {
            Self::None
        } else {
            Self::Explicit(PathBuf::from(trimmed))
        }
    }
}

/// A standalone speculative drafter checkpoint discovered in local model roots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrafterEntry {
    pub name: String,
    pub path: PathBuf,
    pub model_type: String,
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub size_bytes: u64,
    pub has_weights: bool,
}

/// A primary servable model entry in the unified catalog (plain local dirs + HF cache).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub name: String,
    /// Checkpoint directory on disk (local directory or HF snapshot directory).
    pub path: PathBuf,
    /// Specifier passed as positional `MODEL` to `flux-cli serve`
    /// (absolute path for plain directories; HF `org/name` for HF cache entries).
    pub serve_spec: String,
    /// Origin: `"local"` or `"hf_cache"`.
    pub source: String,
    pub model_type: String,
    pub architectures: Vec<String>,
    pub quant: String,
    pub size_bytes: u64,
    pub has_weights: bool,
    pub kernel_supported: bool,
    pub layers: usize,
    pub hidden_size: usize,
    pub experts: usize,
    pub context: usize,
    /// External drafter directory to pass via `--dflash --draft-model <path>`, if any.
    /// Always `None` for built-in DeepSeek-V4.1 DSpark checkpoints.
    pub drafter_path: Option<PathBuf>,
    /// Human-readable drafter label (paired drafter name or built-in DSpark label).
    pub drafter_label: Option<String>,
    /// True when this checkpoint is an uncensored / abliterated / dealigned variant.
    #[serde(default)]
    pub uncensored: bool,
    /// True when this entry corresponds to the model currently serving on the host.
    #[serde(default)]
    pub active: bool,
}

/// Complete catalog snapshot separating primary models from standalone drafters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogSnapshot {
    pub roots: Vec<PathBuf>,
    pub models: Vec<CatalogEntry>,
    pub drafters: Vec<DrafterEntry>,
}

/// Resolve local model root directories in precedence order, deduplicated by canonical path:
/// 1. Explicit `--models-dir` path if passed
/// 2. Colon-separated `FLUX_MODEL_DIRS`
/// 3. Colon-separated `ATLAS_MODEL_DIRS`
/// 4. Single-path `FLUX_MODELS_ROOT`
/// 5. `$HOME/models` if it exists as a directory
#[must_use]
pub(crate) fn resolve_model_roots(explicit: Option<&Path>) -> Vec<PathBuf> {
    let flux_dirs = std::env::var("FLUX_MODEL_DIRS").ok();
    let atlas_dirs = std::env::var("ATLAS_MODEL_DIRS").ok();
    let flux_root = std::env::var("FLUX_MODELS_ROOT").ok();
    let home = std::env::var("HOME").ok();
    resolve_model_roots_with(
        explicit,
        flux_dirs.as_deref(),
        atlas_dirs.as_deref(),
        flux_root.as_deref(),
        home.as_deref(),
    )
}

/// Pure, testable variant of [`resolve_model_roots`] that reads no process environment.
#[must_use]
pub(crate) fn resolve_model_roots_with(
    explicit: Option<&Path>,
    flux_model_dirs: Option<&str>,
    atlas_model_dirs: Option<&str>,
    flux_models_root: Option<&str>,
    home: Option<&str>,
) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    let mut push_dir = |candidate: PathBuf| {
        if !candidate.is_dir() {
            return;
        }
        let canon = fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone());
        if seen.insert(canon) {
            roots.push(candidate);
        }
    };

    if let Some(dir) = explicit {
        push_dir(dir.to_path_buf());
    }
    if let Some(raw) = flux_model_dirs {
        for part in raw.split(':').map(str::trim).filter(|s| !s.is_empty()) {
            push_dir(PathBuf::from(part));
        }
    }
    if let Some(raw) = atlas_model_dirs {
        for part in raw.split(':').map(str::trim).filter(|s| !s.is_empty()) {
            push_dir(PathBuf::from(part));
        }
    }
    if let Some(raw) = flux_models_root.map(str::trim).filter(|s| !s.is_empty()) {
        push_dir(PathBuf::from(raw));
    }
    if let Some(home_dir) = home.map(str::trim).filter(|s| !s.is_empty()) {
        push_dir(PathBuf::from(home_dir).join("models"));
    }

    roots
}

/// Read host `MemAvailable` and `MemTotal` in MiB from `/proc/meminfo`.
#[must_use]
pub(crate) fn read_host_meminfo_mib() -> (Option<u64>, Option<u64>) {
    let Ok(contents) = fs::read_to_string("/proc/meminfo") else {
        return (None, None);
    };
    let Some(info) = crate::main_modules::doctor::parse_meminfo(&contents) else {
        return (None, None);
    };
    const MIB: u64 = 1024 * 1024;
    (
        Some(info.mem_available_bytes / MIB),
        Some(info.mem_total_bytes / MIB),
    )
}

#[cfg(unix)]
#[derive(Hash, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
}

#[cfg(not(unix))]
#[derive(Hash, PartialEq, Eq)]
struct FileIdentity {
    canonical: PathBuf,
}

fn identity_for(path: &Path, meta: &fs::Metadata) -> FileIdentity {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let _ = path;
        FileIdentity {
            dev: meta.dev(),
            ino: meta.ino(),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        FileIdentity {
            canonical: fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        }
    }
}

fn is_weight_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            WEIGHT_EXTENSIONS
                .iter()
                .any(|w| ext.eq_ignore_ascii_case(w))
        })
}

/// Compute the true logical weight footprint of a model directory in bytes.
///
/// Walks `dir` up to depth 4, following symlinks to both files and subdirectories
/// while tracking visited `(dev, ino)` identities (canonical paths on non-Unix)
/// so circular symlinks cannot loop and shared targets are never double-counted.
/// Sums sizes of `.safetensors`, `.qtipa`, `.gguf`, and `.bin` weight files so
/// symlink-stitched checkpoints (e.g. QTIP-APEX `82G-V3` / `78G-V2`) report
/// their true weight size instead of only symlink lengths.
#[must_use]
pub(crate) fn logical_model_bytes(dir: &Path) -> u64 {
    let Ok(root_meta) = fs::metadata(dir) else {
        return 0;
    };
    if !root_meta.is_dir() {
        return 0;
    }
    let mut visited_dirs: HashSet<FileIdentity> = HashSet::new();
    let mut visited_files: HashSet<FileIdentity> = HashSet::new();
    visited_dirs.insert(identity_for(dir, &root_meta));
    walk_logical_weight_bytes(dir, 0, &mut visited_dirs, &mut visited_files)
}

fn walk_logical_weight_bytes(
    dir: &Path,
    depth: usize,
    visited_dirs: &mut HashSet<FileIdentity>,
    visited_files: &mut HashSet<FileIdentity>,
) -> u64 {
    if depth > MAX_WEIGHT_WALK_DEPTH {
        return 0;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let path = entry.path();
        // `fs::metadata` follows symlinks so symlinked shards & subdirs report real target sizes.
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            if depth < MAX_WEIGHT_WALK_DEPTH {
                let id = identity_for(&path, &meta);
                if visited_dirs.insert(id) {
                    total = total.saturating_add(walk_logical_weight_bytes(
                        &path,
                        depth + 1,
                        visited_dirs,
                        visited_files,
                    ));
                }
            }
        } else if meta.is_file() && is_weight_extension(&path) {
            let id = identity_for(&path, &meta);
            if visited_files.insert(id) {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Maximum bytes read from `README.md` when inspecting YAML frontmatter `base_model:`.
const README_FRONTMATTER_MAX_BYTES: usize = 2048;

/// Optional launch-flag overrides shared by local CLI launches and live HTTP switches.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct LaunchOverrides<'a> {
    pub max_seq_len: Option<usize>,
    pub max_batch_size: Option<usize>,
    pub kv_cache_dtype: Option<&'a str>,
}

/// True when `dir` contains servable model weights: a QTIP-APEX
/// (`fq15-k384/manifest.json`) or FluxQuant-4 (`fq4-k288/manifest.json`) manifest,
/// a lossless `.flxl` / `.flxp` pack, a complete `model.safetensors.index.json` where
/// every referenced shard exists, or any `.safetensors` / `.gguf` file (following symlinks).
#[must_use]
pub(crate) fn dir_has_weights(dir: &Path) -> bool {
    if dir.join("fq15-k384/manifest.json").is_file()
        || dir.join("fq4-k288/manifest.json").is_file()
        || detect_lossless_pack(dir).is_some()
    {
        return true;
    }
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        return safetensors_index_is_complete(dir, &index_path);
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|entry| {
        let path = entry.path();
        let matches_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("gguf")
            });
        matches_ext && fs::metadata(&path).is_ok_and(|m| m.is_file())
    })
}

fn safetensors_index_is_complete(dir: &Path, index_path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(index_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let Some(weight_map) = val.get("weight_map").and_then(serde_json::Value::as_object) else {
        return false;
    };
    if weight_map.is_empty() {
        return false;
    }
    let mut shards: HashSet<&str> = HashSet::new();
    for v in weight_map.values() {
        let Some(shard) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
            return false;
        };
        shards.insert(shard);
    }
    shards
        .into_iter()
        .all(|shard| fs::metadata(dir.join(shard)).is_ok_and(|m| m.is_file()))
}

fn infer_quant_from_name(name: &str) -> Option<&'static str> {
    let upper = name.to_ascii_uppercase();
    if upper.contains("TANS-FP8") || upper.contains("TANS_FP8") {
        Some("tans-fp8")
    } else if upper.contains("TANS-BF16") || upper.contains("TANS_BF16") || upper.contains("TANS") {
        Some("tans-bf16")
    } else if upper.contains("PROGRESSIVE-BF16") || upper.contains("PROGRESSIVE_BF16") {
        Some("progressive-bf16")
    } else if upper.contains("FQ4") {
        Some("fq4")
    } else if upper.contains("NVFP4") {
        Some("nvfp4")
    } else if upper.contains("FP8") {
        Some("fp8")
    } else if upper.contains("QTIP") {
        Some("qtip")
    } else if upper.contains("EXL3") {
        Some("exl3")
    } else if upper.contains("GGUF") {
        Some("gguf")
    } else if upper.contains("BF16") {
        Some("bf16")
    } else {
        None
    }
}

/// Determine a clean human-readable quantization label for a checkpoint directory.
#[must_use]
pub(crate) fn detect_quant_label(
    dir: &Path,
    dir_name: &str,
    config: Option<&atlas_core::config::ModelConfig>,
) -> String {
    let lossless = detect_lossless_pack(dir);
    let qtip_manifest = dir.join("fq15-k384/manifest.json");
    if qtip_manifest.is_file() {
        let base = if let Ok(raw) = fs::read_to_string(&qtip_manifest)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(bpw) = val
                .get("mean_effective_bpw")
                .and_then(serde_json::Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
        {
            format!("qtip-apex {bpw:.2}bpw")
        } else {
            "qtip-apex".to_string()
        };
        if lossless.as_ref().is_some_and(|p| p.flxl_files > 0) {
            return format!("{base} +tans");
        }
        return base;
    }
    if dir.join("fq4-k288/manifest.json").is_file() {
        if lossless.as_ref().is_some_and(|p| p.flxl_files > 0) {
            return "fq4+tans".to_string();
        }
        return "fq4".to_string();
    }
    if let Some(pack) = lossless {
        if pack.flxp_files > 0 {
            return "progressive-bf16".to_string();
        }
        let is_fp8 = dir_name.to_ascii_uppercase().contains("FP8")
            || config
                .and_then(|c| c.quantization_config.as_ref())
                .is_some_and(|q| {
                    q.quant_algo.to_ascii_uppercase().contains("FP8")
                        || q.quant_method.to_ascii_uppercase().contains("FP8")
                });
        return if is_fp8 {
            "tans-fp8".to_string()
        } else {
            "tans-bf16".to_string()
        };
    }
    if let Some(q) = config.and_then(|c| c.quantization_config.as_ref()) {
        if !q.quant_algo.is_empty() {
            if q.quant_algo.eq_ignore_ascii_case("MIXED_PRECISION")
                && let Some(inferred) = infer_quant_from_name(dir_name)
            {
                return inferred.to_string();
            }
            return q.quant_algo.to_ascii_lowercase();
        }
        if !q.quant_method.is_empty() {
            return q.quant_method.to_ascii_lowercase();
        }
    }
    infer_quant_from_name(dir_name)
        .unwrap_or("bf16")
        .to_string()
}

/// Return the built-in single-Spark (`128 GiB` GB10 UMA) lossless/hybrid recipe id matching
/// a discovered [`CatalogEntry`], when one ships with the binary.
#[must_use]
pub(crate) fn recommended_single_spark_recipe_id(entry: &CatalogEntry) -> Option<&'static str> {
    let lower = entry.name.to_ascii_lowercase();
    match entry.model_type.as_str() {
        "deepseek_v41"
            if entry.path.join("fq15-k384/manifest.json").is_file()
                || entry.quant.starts_with("qtip-apex")
                || lower.contains("qtip-apex") =>
        {
            Some("deepseek/deepseek-v4.1-qtip-apex-tans-spine-single-spark")
        }
        "deepseek_v41"
            if spark_model::weight_loader::deepseek_v41::native_index::serves_native_experts(
                &entry.path,
            ) =>
        {
            Some("deepseek/deepseek-v4.1-flash-1214-single-spark")
        }
        "qwen4_moe" | "qwen4_exp" if entry.hidden_size == 2048 => {
            Some("qwen4/qwen4-35b-a3b-tans-bf16-single-spark")
        }
        "muse_glimmer" if entry.hidden_size == 6656 => {
            Some("muse/muse-glimmer-1.5-30b-tans-bf16-single-spark")
        }
        "qwen3_8_flash_next" | "qwen4_exp" if entry.hidden_size == 2560 => {
            Some("qwen3.8/qwen3.8-flash-next-tans-fp8-single-spark")
        }
        _ => None,
    }
}

/// Detect whether a checkpoint is an uncensored / abliterated / dealigned variant
/// from its display name or `config.json` `_name_or_path` metadata.
#[must_use]
pub(crate) fn detect_uncensored(display_name: &str, config_name_or_path: Option<&str>) -> bool {
    fn text_is_uncensored(raw: &str) -> bool {
        raw.split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|tok| !tok.is_empty())
            .any(|tok| {
                let lower = tok.to_ascii_lowercase();
                matches!(lower.as_str(), "ablated" | "heretic" | "abl")
                    || lower.contains("uncensored")
                    || lower.contains("abliterated")
                    || lower.contains("obliterated")
                    || lower.contains("dealign")
            })
    }
    text_is_uncensored(display_name) || config_name_or_path.is_some_and(text_is_uncensored)
}

/// Read optional `base_model:` value(s) from the first 2 KiB of `dir/README.md` YAML frontmatter
/// so renamed local checkpoint directories preserve provenance metadata.
fn read_readme_base_model(dir: &Path) -> Option<String> {
    use std::io::Read as _;

    let mut file = fs::File::open(dir.join("README.md")).ok()?;
    let mut buf = Vec::with_capacity(README_FRONTMATTER_MAX_BYTES);
    file.by_ref()
        .take(README_FRONTMATTER_MAX_BYTES as u64)
        .read_to_end(&mut buf)
        .ok()?;
    let head = String::from_utf8_lossy(&buf);
    parse_readme_frontmatter_base_model(&head)
}

fn parse_readme_frontmatter_base_model(head: &str) -> Option<String> {
    let head = head.strip_prefix('\u{feff}').unwrap_or(head);
    let mut lines = head.lines();
    if lines.next()?.trim() != "---" {
        return None;
    }
    let mut values = Vec::new();
    let mut in_base_model_list = false;
    for line in lines {
        let trimmed = line.trim();
        if trimmed == "---" || trimmed == "..." {
            break;
        }
        if in_base_model_list {
            if let Some(item) = trimmed.strip_prefix('-') {
                let raw = item.split(" #").next().unwrap_or(item).trim();
                let cleaned = raw.trim_matches(|c| c == '"' || c == '\'').trim();
                if !cleaned.is_empty() {
                    values.push(cleaned.to_string());
                }
                continue;
            }
            if !trimmed.is_empty() && !line.starts_with([' ', '\t']) {
                in_base_model_list = false;
            } else {
                continue;
            }
        }
        if !line.starts_with([' ', '\t'])
            && let Some(rest) = line.strip_prefix("base_model:")
        {
            let rest = rest.split(" #").next().unwrap_or(rest).trim();
            if rest.is_empty() {
                in_base_model_list = true;
            } else {
                let cleaned = rest
                    .trim_matches(|c| matches!(c, '[' | ']' | '"' | '\''))
                    .trim();
                if !cleaned.is_empty() {
                    values.push(cleaned.to_string());
                }
            }
        }
    }
    if values.is_empty() {
        None
    } else {
        Some(values.join(" "))
    }
}

/// Classify whether a checkpoint config describes a standalone speculative drafter.
#[must_use]
pub(crate) fn is_drafter_config(
    dir_name: &str,
    model_type: &str,
    architectures: &[String],
    has_dflash_config: bool,
) -> bool {
    if architectures
        .iter()
        .any(|a| a.contains("DraftModel") || a.contains("DFlash") || a.contains("DSpark"))
    {
        return true;
    }
    if model_type == "aldrise_q4_dspark16" {
        return true;
    }
    if model_type == "qwen3" {
        if has_dflash_config {
            return true;
        }
        let lower = dir_name.to_ascii_lowercase();
        if lower.ends_with("-assistant")
            || lower.ends_with("-dflash2")
            || lower.ends_with("-dflash")
            || lower.ends_with("-dspark16")
        {
            return true;
        }
    }
    false
}

/// Raw JSON metadata extracted directly from `config.json` beyond `ModelConfig`
/// (`architectures`, presence of `dflash_config`, and fallback fields).
#[derive(Default)]
struct RawConfigMeta {
    architectures: Vec<String>,
    has_dflash_config: bool,
    raw_model_type: Option<String>,
    raw_name_or_path: Option<String>,
    raw_text_name_or_path: Option<String>,
    raw_hidden_size: Option<usize>,
    raw_num_layers: Option<usize>,
}

fn read_raw_config_meta(raw_json: &str) -> RawConfigMeta {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw_json) else {
        return RawConfigMeta::default();
    };
    let text_cfg = val
        .get("text_config")
        .and_then(serde_json::Value::as_object);
    let architectures = val
        .get("architectures")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let has_dflash_config = val.get("dflash_config").is_some();
    let raw_model_type = val
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            text_cfg
                .and_then(|tc| tc.get("model_type"))
                .and_then(serde_json::Value::as_str)
        })
        .map(str::to_owned);
    let raw_name_or_path = val
        .get("_name_or_path")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    let raw_text_name_or_path = text_cfg
        .and_then(|tc| tc.get("_name_or_path"))
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    let lookup_usize = |key: &str| -> Option<usize> {
        val.get(key)
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                text_cfg
                    .and_then(|tc| tc.get(key))
                    .and_then(serde_json::Value::as_u64)
            })
            .and_then(|v| usize::try_from(v).ok())
    };
    RawConfigMeta {
        architectures,
        has_dflash_config,
        raw_model_type,
        raw_name_or_path,
        raw_text_name_or_path,
        raw_hidden_size: lookup_usize("hidden_size"),
        raw_num_layers: lookup_usize("num_hidden_layers"),
    }
}

enum ScannedItem {
    Model(CatalogEntry),
    Drafter(DrafterEntry),
}

/// Inspect a single checkpoint directory into either a primary [`CatalogEntry`]
/// or a standalone [`DrafterEntry`]. Returns `None` if no `config.json` or
/// `params.json` exists in `dir`.
fn inspect_checkpoint_dir(
    dir: &Path,
    display_name: String,
    serve_spec: String,
    source: &str,
    size_override: Option<u64>,
    has_weights_override: Option<bool>,
) -> Option<ScannedItem> {
    let config_path = dir.join("config.json");
    let params_path = dir.join("params.json");
    if !config_path.is_file() && !params_path.is_file() {
        return None;
    }

    let raw_json = if config_path.is_file() {
        fs::read_to_string(&config_path).ok()
    } else {
        fs::read_to_string(&params_path).ok()
    };
    let raw_meta = raw_json
        .as_deref()
        .map(read_raw_config_meta)
        .unwrap_or_default();
    let parsed_cfg = raw_json.as_deref().and_then(|json| {
        if !config_path.is_file() && params_path.is_file() {
            atlas_core::config::parse_mistral_params(json).ok()
        } else {
            atlas_core::config::parse_config(json).ok()
        }
    });

    let model_type = parsed_cfg
        .as_ref()
        .map(|c| c.model_type.clone())
        .filter(|s| !s.is_empty())
        .or(raw_meta.raw_model_type)
        .unwrap_or_else(|| "?".to_string());
    let hidden_size = parsed_cfg
        .as_ref()
        .map(|c| c.hidden_size)
        .filter(|&h| h > 0)
        .or(raw_meta.raw_hidden_size)
        .unwrap_or(0);
    let layers = parsed_cfg
        .as_ref()
        .map(|c| c.num_hidden_layers)
        .filter(|&l| l > 0)
        .or(raw_meta.raw_num_layers)
        .unwrap_or(0);
    let experts = parsed_cfg.as_ref().map_or(0, |c| c.num_experts);
    let context = parsed_cfg.as_ref().map_or(0, |c| c.max_position_embeddings);

    let has_weights = has_weights_override.unwrap_or_else(|| dir_has_weights(dir));
    let logical_bytes = logical_model_bytes(dir);
    let size_bytes = match size_override {
        Some(n) if n > logical_bytes => n,
        _ => logical_bytes,
    };

    if is_drafter_config(
        &display_name,
        &model_type,
        &raw_meta.architectures,
        raw_meta.has_dflash_config,
    ) {
        return Some(ScannedItem::Drafter(DrafterEntry {
            name: display_name,
            path: dir.to_path_buf(),
            model_type,
            architectures: raw_meta.architectures,
            hidden_size,
            num_hidden_layers: layers,
            size_bytes,
            has_weights,
        }));
    }

    let quant = detect_quant_label(dir, &display_name, parsed_cfg.as_ref());
    let readme_base_model = read_readme_base_model(dir);
    let uncensored = detect_uncensored(&display_name, raw_meta.raw_name_or_path.as_deref())
        || raw_meta
            .raw_text_name_or_path
            .as_deref()
            .is_some_and(|s| detect_uncensored(s, None))
        || readme_base_model
            .as_deref()
            .is_some_and(|s| detect_uncensored(s, None));
    let kernel_mt = canonical_kernel_model_type(&model_type);
    let kernel_supported =
        hidden_size > 0 && atlas_kernels::ptx_for_config(kernel_mt, hidden_size).is_some();

    Some(ScannedItem::Model(CatalogEntry {
        name: display_name,
        path: dir.to_path_buf(),
        serve_spec,
        source: source.to_string(),
        model_type,
        architectures: raw_meta.architectures,
        quant,
        size_bytes,
        has_weights,
        kernel_supported,
        layers,
        hidden_size,
        experts,
        context,
        drafter_path: None,
        drafter_label: None,
        uncensored,
        active: false,
    }))
}

fn canonical_kernel_model_type(model_type: &str) -> &str {
    match model_type {
        "qwen3_8_flash_next" | "qwen4_moe" | "qwen4" | "qwen4_text" => "qwen4_exp",
        other => other,
    }
}

pub(crate) fn is_qwen4_family(model_type: &str) -> bool {
    matches!(
        model_type,
        "qwen4_exp" | "qwen3_8_flash_next" | "qwen4_moe" | "qwen4" | "qwen4_text"
    )
}

/// Inspect a single direct local checkpoint directory and pair it against `drafters`.
pub(crate) fn inspect_direct_model_dir(
    dir: &Path,
    drafters: &[DrafterEntry],
) -> Option<CatalogEntry> {
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model")
        .to_string();
    let serve_spec = dir.to_string_lossy().into_owned();
    let ScannedItem::Model(mut entry) =
        inspect_checkpoint_dir(dir, name, serve_spec, "local", None, None)?
    else {
        return None;
    };
    let (dp, label) = pair_drafter(&entry, drafters);
    entry.drafter_path = dp;
    entry.drafter_label = label;
    Some(entry)
}

fn pick_best_drafter<F: Fn(&DrafterEntry) -> u8>(
    candidates: Vec<&DrafterEntry>,
    score: F,
) -> (Option<PathBuf>, Option<String>) {
    candidates
        .into_iter()
        .min_by(|a, b| score(a).cmp(&score(b)).then_with(|| a.name.cmp(&b.name)))
        .map_or((None, None), |d| {
            (Some(d.path.clone()), Some(d.name.clone()))
        })
}

/// Auto-pair a drafter onto a primary model entry.
fn pair_drafter(
    entry: &CatalogEntry,
    drafters: &[DrafterEntry],
) -> (Option<PathBuf>, Option<String>) {
    let glm53_spec_admitted = spark_model::model::glm53::Glm53Model::admit(
        spark_model::model::glm53::Glm53AdmissionScope::Speculative,
    )
    .is_ok();
    pair_drafter_with(entry, drafters, glm53_spec_admitted)
}

fn pair_drafter_with(
    entry: &CatalogEntry,
    drafters: &[DrafterEntry],
    glm53_spec_admitted: bool,
) -> (Option<PathBuf>, Option<String>) {
    if entry.model_type == "deepseek_v41" {
        if entry.path.join("fq15-k384/mtp").is_dir() {
            return (None, Some("DSpark MTP-QTIP-APEX (built-in)".to_string()));
        }
        return (None, None);
    }

    let usable: Vec<&DrafterEntry> = drafters.iter().filter(|d| d.has_weights).collect();
    let model_lower = entry.name.to_ascii_lowercase();

    match entry.model_type.as_str() {
        "muse_glimmer" if entry.hidden_size == 6656 => {
            let exact_assistant = format!("{model_lower}-assistant");
            let candidates: Vec<&DrafterEntry> = usable
                .into_iter()
                .filter(|d| {
                    if d.hidden_size != 6656 {
                        return false;
                    }
                    let dl = d.name.to_ascii_lowercase();
                    dl == exact_assistant || dl.contains("glimmer") || dl.contains("muse")
                })
                .collect();
            pick_best_drafter(candidates, |d| {
                let dl = d.name.to_ascii_lowercase();
                if dl == exact_assistant {
                    0
                } else if dl.contains("muse-glimmer")
                    || dl.contains("muse_glimmer")
                    || dl.contains("glimmer")
                {
                    1
                } else {
                    2
                }
            })
        }
        "glm5_next" if entry.hidden_size == 4096 => {
            if !glm53_spec_admitted {
                return (None, None);
            }
            let candidates: Vec<&DrafterEntry> = usable
                .into_iter()
                .filter(|d| d.hidden_size == 4096 && d.name.to_ascii_lowercase().contains("glm"))
                .collect();
            pick_best_drafter(candidates, |d| {
                let dl = d.name.to_ascii_lowercase();
                if dl.contains("dflash2") { 0 } else { 1 }
            })
        }
        "qwen3_8_flash_next" | "qwen4_exp" if entry.hidden_size == 2560 => {
            let wants_pixelml = model_lower.contains("pixelml");
            let candidates: Vec<&DrafterEntry> = usable
                .into_iter()
                .filter(|d| {
                    if d.hidden_size != 2560 {
                        return false;
                    }
                    let dl = d.name.to_ascii_lowercase();
                    dl.contains("qwen3.8") || dl.contains("flash-next") || dl.contains("flash_next")
                })
                .collect();
            pick_best_drafter(candidates, |d| {
                let dl = d.name.to_ascii_lowercase();
                let is_pixelml = dl.contains("pixelml");
                let is_dflash2 = dl.contains("dflash2");
                if wants_pixelml && is_pixelml {
                    0
                } else if is_dflash2 && !is_pixelml {
                    1
                } else if !is_pixelml {
                    2
                } else {
                    3
                }
            })
        }
        "qwen4_moe" | "qwen4_exp" if entry.hidden_size == 2048 => {
            let candidates: Vec<&DrafterEntry> = usable
                .into_iter()
                .filter(|d| {
                    if d.hidden_size != 2048 {
                        return false;
                    }
                    let dl = d.name.to_ascii_lowercase();
                    dl.contains("qwen4-35b") || dl.contains("qwen4_35b")
                })
                .collect();
            pick_best_drafter(candidates, |d| {
                let dl = d.name.to_ascii_lowercase();
                if dl == "qwen4-35b-a3b-dflash2" {
                    0
                } else if dl.contains("dflash2") {
                    1
                } else {
                    2
                }
            })
        }
        _ => (None, None),
    }
}

/// Scan all discovered local model roots plus the HuggingFace hub cache into a
/// unified [`CatalogSnapshot`].
#[must_use]
pub(crate) fn scan_catalog(
    explicit_models_dir: Option<&Path>,
    cache_dir: Option<&Path>,
) -> CatalogSnapshot {
    let roots = resolve_model_roots(explicit_models_dir);
    let hf_entries = crate::tui::data::library::scan(cache_dir);
    scan_catalog_in_roots(&roots, &hf_entries)
}

/// Pure scan helper operating on explicit `roots` and pre-scanned `hf_entries`,
/// enabling deterministic unit tests without touching `$HOME/models` or host HF cache.
#[must_use]
pub(crate) fn scan_catalog_in_roots(
    roots: &[PathBuf],
    hf_entries: &[LibraryEntry],
) -> CatalogSnapshot {
    let mut models = Vec::new();
    let mut drafters = Vec::new();
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();

    // 1. Scan plain local model roots first so they get full local-path `serve_spec`
    //    and symlink-safe logical sizing.
    for root in roots {
        let Ok(rd) = fs::read_dir(root) else {
            continue;
        };
        let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        children.sort();
        for dir in children {
            if !dir.is_dir() {
                continue;
            }
            let canon = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
            if !seen_paths.insert(canon) {
                continue;
            }
            let Some(name) = dir.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
                continue;
            };
            let serve_spec = dir.to_string_lossy().into_owned();
            if let Some(item) = inspect_checkpoint_dir(&dir, name, serve_spec, "local", None, None)
            {
                match item {
                    ScannedItem::Model(m) => models.push(m),
                    ScannedItem::Drafter(d) => drafters.push(d),
                }
            }
        }
    }

    // 2. Merge HuggingFace cache entries not already represented by a scanned local root.
    for hf in hf_entries {
        if hf.snapshot_dir.as_os_str().is_empty() || !hf.snapshot_dir.is_dir() {
            continue;
        }
        let canon = fs::canonicalize(&hf.snapshot_dir).unwrap_or_else(|_| hf.snapshot_dir.clone());
        if !seen_paths.insert(canon) {
            continue;
        }
        let is_hf_id = hf.id.contains('/');
        let source = if is_hf_id { "hf_cache" } else { "local" };
        let serve_spec = if is_hf_id {
            hf.id.clone()
        } else {
            hf.snapshot_dir.to_string_lossy().into_owned()
        };
        if let Some(item) = inspect_checkpoint_dir(
            &hf.snapshot_dir,
            hf.id.clone(),
            serve_spec,
            source,
            Some(hf.size_bytes),
            Some(hf.has_weights && dir_has_weights(&hf.snapshot_dir)),
        ) {
            match item {
                ScannedItem::Model(m) => models.push(m),
                ScannedItem::Drafter(d) => drafters.push(d),
            }
        }
    }

    drafters.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.name.cmp(&b.name))
    });

    for model in &mut models {
        let (drafter_path, drafter_label) = pair_drafter(model, &drafters);
        model.drafter_path = drafter_path;
        model.drafter_label = drafter_label;
    }

    models.sort_by(|a, b| {
        b.has_weights
            .cmp(&a.has_weights)
            .then_with(|| b.kernel_supported.cmp(&a.kernel_supported))
            .then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
            .then_with(|| a.name.cmp(&b.name))
    });

    CatalogSnapshot {
        roots: roots.to_vec(),
        models,
        drafters,
    }
}

/// Resolve a user model query against a catalog slice.
///
/// Accepts:
/// 1. 1-based catalog index (`"1"`, `"2"`, ...)
/// 2. Exact filesystem path (including canonical path equivalence)
/// 3. Exact case-insensitive name or `serve_spec`
/// 4. Unambiguous case-insensitive substring match
///
/// # Errors
/// Returns an error if the query is empty, out of range, matches nothing, or is ambiguous
/// (listing every matching index and model name).
pub(crate) fn resolve_model_query<'a>(
    models: &'a [CatalogEntry],
    query: &str,
) -> Result<&'a CatalogEntry> {
    let q = query.trim();
    if q.is_empty() {
        bail!("model query must not be empty");
    }
    if models.is_empty() {
        bail!("no models available in catalog to match {q:?}");
    }

    // 1. 1-based index
    if q.bytes().all(|b| b.is_ascii_digit())
        && let Ok(idx) = q.parse::<usize>()
    {
        if idx >= 1 && idx <= models.len() {
            return Ok(&models[idx - 1]);
        }
        bail!(
            "model index {idx} is out of range (valid: 1..={})",
            models.len()
        );
    }

    // 2. Exact path match (raw or canonical)
    let q_path = Path::new(q);
    let q_canon = fs::canonicalize(q_path).ok();
    for m in models {
        if m.path == q_path || m.serve_spec == q {
            return Ok(m);
        }
        if let Some(ref qc) = q_canon {
            let m_canon = fs::canonicalize(&m.path).unwrap_or_else(|_| m.path.clone());
            if &m_canon == qc {
                return Ok(m);
            }
        }
    }

    // 3. Exact case-insensitive name or serve_spec
    if let Some(exact) = models
        .iter()
        .find(|m| m.name.eq_ignore_ascii_case(q) || m.serve_spec.eq_ignore_ascii_case(q))
    {
        return Ok(exact);
    }

    // 4. Unambiguous case-insensitive substring match
    let q_lower = q.to_ascii_lowercase();
    let matches: Vec<(usize, &CatalogEntry)> = models
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            m.name.to_ascii_lowercase().contains(&q_lower)
                || m.serve_spec.to_ascii_lowercase().contains(&q_lower)
        })
        .collect();

    match matches.len() {
        0 => bail!("no model matched {q:?} (run `flux-cli models` to list available checkpoints)"),
        1 => Ok(matches[0].1),
        _ => {
            let listed: Vec<String> = matches
                .iter()
                .map(|(i, m)| format!("[#{}] {}", i + 1, m.name))
                .collect();
            bail!(
                "ambiguous model query {q:?} matched {} models: {}",
                matches.len(),
                listed.join(", ")
            );
        }
    }
}

/// Synthesize the model-scoped `flux-cli serve <spec> ...` argv shared by
/// [`build_local_launch_argv`], `switch_cmd::build_direct_serve_argv`, and
/// `model_swap::build_switch_argv` so family defaults (`--qwen4-qsa`, DFlash flags,
/// `max_seq_len`, `max_batch_size`, and `kv_cache_dtype`) stay unified.
#[must_use]
pub(crate) fn build_model_serve_argv(
    model_spec: &str,
    model_type: &str,
    drafter_path: Option<&Path>,
    overrides: &LaunchOverrides<'_>,
) -> Vec<String> {
    let mut argv = vec![
        "flux-cli".to_string(),
        "serve".to_string(),
        model_spec.to_string(),
    ];

    if let Some(dp) = drafter_path {
        argv.push("--dflash".to_string());
        argv.push("--draft-model".to_string());
        argv.push(dp.to_string_lossy().into_owned());
        match model_type {
            "muse_glimmer" => {
                argv.extend([
                    "--dflash-gamma".to_string(),
                    "15".to_string(),
                    "--dflash-window-size".to_string(),
                    "2048".to_string(),
                    "--dflash-quantization".to_string(),
                    "nvfp4".to_string(),
                    "--mtp-vocab".to_string(),
                    "202048".to_string(),
                ]);
            }
            "glm5_next" => {
                argv.extend([
                    "--dflash-gamma".to_string(),
                    "8".to_string(),
                    "--dflash-window-size".to_string(),
                    "2048".to_string(),
                ]);
            }
            mt if is_qwen4_family(mt) => {
                argv.extend(["--mtp-vocab".to_string(), "0".to_string()]);
            }
            _ => {}
        }
    }

    let qwen4_family = is_qwen4_family(model_type);
    let effective_max_seq_len = overrides
        .max_seq_len
        .or_else(|| (model_type == "glm5_next" && drafter_path.is_some()).then_some(2048));
    if let Some(max_seq) = effective_max_seq_len {
        argv.push("--max-seq-len".to_string());
        argv.push(max_seq.to_string());
    }
    let effective_max_batch = overrides.max_batch_size.or_else(|| {
        if (qwen4_family && drafter_path.is_some()) || model_type == "glm5_next" {
            Some(1)
        } else if model_type == "deepseek_v41" {
            Some(2)
        } else {
            None
        }
    });
    if let Some(max_batch) = effective_max_batch {
        argv.push("--max-batch-size".to_string());
        argv.push(max_batch.to_string());
    }
    let effective_kv_dtype = overrides.kv_cache_dtype.or_else(|| {
        (model_type == "muse_glimmer" || model_type == "glm5_next" || qwen4_family)
            .then_some("bf16")
    });
    if let Some(kv) = effective_kv_dtype {
        argv.push("--kv-cache-dtype".to_string());
        argv.push(kv.to_string());
    }
    if qwen4_family && effective_max_seq_len.is_none_or(|n| n > 2048) {
        argv.push("--qwen4-qsa".to_string());
    }
    argv
}

/// Synthesize a clean zero-flag `flux-cli serve <spec> [--dflash --draft-model <path>]`
/// argv for launching a cataloged local model directly (used by TUI quick-switch and CLI).
#[must_use]
pub(crate) fn build_local_launch_argv(
    entry: &CatalogEntry,
    drafter: &DrafterSelection,
) -> Vec<String> {
    build_local_launch_argv_with_overrides(entry, drafter, &LaunchOverrides::default())
}

/// Variant of [`build_local_launch_argv`] applying explicit launch overrides before
/// computing family defaults (such as `--qwen4-qsa` when `max_seq_len > 2048`).
#[must_use]
pub(crate) fn build_local_launch_argv_with_overrides(
    entry: &CatalogEntry,
    drafter: &DrafterSelection,
    overrides: &LaunchOverrides<'_>,
) -> Vec<String> {
    let resolved_drafter = match drafter {
        DrafterSelection::Auto => entry.drafter_path.as_deref(),
        DrafterSelection::None => None,
        DrafterSelection::Explicit(p) => Some(p.as_path()),
    };
    build_model_serve_argv(
        &entry.serve_spec,
        &entry.model_type,
        resolved_drafter,
        overrides,
    )
}

/// Find a [`CatalogEntry`] (including auto-paired drafter) for a local `LibraryEntry`.
#[must_use]
pub(crate) fn find_entry_for_local(
    local: &LibraryEntry,
    cache_dir: Option<&Path>,
) -> Option<CatalogEntry> {
    let snapshot = scan_catalog(None, cache_dir);
    let target_canon =
        fs::canonicalize(&local.snapshot_dir).unwrap_or_else(|_| local.snapshot_dir.clone());
    if let Some(found) = snapshot.models.into_iter().find(|m| {
        let m_canon = fs::canonicalize(&m.path).unwrap_or_else(|_| m.path.clone());
        m_canon == target_canon || m.name == local.id
    }) {
        return Some(found);
    }
    if local.snapshot_dir.is_dir() {
        return inspect_direct_model_dir(&local.snapshot_dir, &snapshot.drafters);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_json(path: &Path, body: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, body).expect("write json");
    }

    fn write_bytes(path: &Path, n: usize) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, vec![0u8; n]).expect("write bytes");
    }

    #[test]
    fn resolve_model_roots_preserves_precedence_and_deduplicates_canonical_paths() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let a = tmp.path().join("explicit");
        let b = tmp.path().join("flux_dir");
        let c = tmp.path().join("atlas_dir");
        let d = tmp.path().join("root_dir");
        let home = tmp.path().join("home");
        let home_models = home.join("models");
        for dir in [&a, &b, &c, &d, &home_models] {
            fs::create_dir_all(dir).expect("mkdir");
        }
        let flux_dirs = format!("{}:{}", b.display(), a.display());
        let atlas_dirs = format!("{}:{}", c.display(), b.display());
        let roots = resolve_model_roots_with(
            Some(&a),
            Some(&flux_dirs),
            Some(&atlas_dirs),
            Some(&d.to_string_lossy()),
            Some(&home.to_string_lossy()),
        );
        assert_eq!(roots, vec![a, b, c, d, home_models]);
    }

    #[cfg(unix)]
    #[test]
    fn logical_model_bytes_follows_symlinks_counts_qtipa_and_breaks_cycles() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().expect("tempdir");
        let donor = tmp.path().join("DeepSeek-72G-V2");
        let stitched = tmp.path().join("DeepSeek-82G-V3");
        fs::create_dir_all(donor.join("fq15-k384/mtp")).expect("mkdir donor");
        fs::create_dir_all(stitched.join("fq15-k384/layers")).expect("mkdir stitched");

        write_bytes(&donor.join("model-00001-of-00048.safetensors"), 4096);
        write_bytes(&donor.join("fq15-k384/mtp/mtp-0.qtipa"), 2048);
        write_bytes(&stitched.join("fq15-k384/layers/layer-00.qtipa"), 8192);
        write_bytes(&stitched.join("fq15-k384/qtip_lut4096_f16.bin"), 512);
        write_json(
            &stitched.join("fq15-k384/manifest.json"),
            r#"{"format":"dsv41-qtip-apex-k384","mean_effective_bpw":1.2957}"#,
        );

        // Symlinked dense shard and symlinked mtp subdirectory + a circular symlink back to root.
        symlink(
            donor.join("model-00001-of-00048.safetensors"),
            stitched.join("model-00001-of-00048.safetensors"),
        )
        .expect("symlink shard");
        symlink(donor.join("fq15-k384/mtp"), stitched.join("fq15-k384/mtp")).expect("symlink mtp");
        symlink(&stitched, stitched.join("fq15-k384/self_loop")).expect("symlink cycle");
        // Duplicate symlink to same shard must not double-count.
        symlink(
            donor.join("model-00001-of-00048.safetensors"),
            stitched.join("duplicate-alias.safetensors"),
        )
        .expect("symlink dup");

        let bytes = logical_model_bytes(&stitched);
        assert_eq!(bytes, 4096 + 2048 + 8192 + 512);
        assert!(dir_has_weights(&stitched));
        assert_eq!(
            detect_quant_label(&stitched, "DeepSeek-82G-V3", None),
            "qtip-apex 1.30bpw"
        );
    }

    #[test]
    fn scan_catalog_classifies_drafters_and_auto_pairs_all_families() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();

        // 1. Muse Glimmer Official + Uncensored sharing one -assistant drafter
        for name in [
            "Muse-Glimmer-1.5-30B-NVFP4",
            "Muse-Glimmer-1.5-30B-Uncensored-NVFP4",
        ] {
            let d = root.join(name);
            write_json(
                &d.join("config.json"),
                r#"{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","hidden_size":6656,"num_hidden_layers":40,"quantization_config":{"quant_algo":"MIXED_PRECISION","quant_method":"modelopt"}}"#,
            );
            write_bytes(&d.join("model.safetensors"), 1024);
        }
        let mg_draft = root.join("Muse-Glimmer-1.5-30B-NVFP4-assistant");
        write_json(
            &mg_draft.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":6656,"num_hidden_layers":5}"#,
        );
        write_bytes(&mg_draft.join("model.safetensors"), 512);

        // 2. DeepSeek-V4.1 QTIP-APEX with built-in MTP
        let ds = root.join("DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3");
        write_json(
            &ds.join("config.json"),
            r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41","hidden_size":5120,"num_hidden_layers":40}"#,
        );
        write_json(
            &ds.join("fq15-k384/manifest.json"),
            r#"{"format":"dsv41-qtip-apex-k384","mean_effective_bpw":1.30}"#,
        );
        fs::create_dir_all(ds.join("fq15-k384/mtp")).expect("mkdir mtp");

        // 3. GLM-5.3-Flash-FQ4 + DFlash2 drafter
        let glm = root.join("GLM-5.3-Flash-FQ4");
        write_json(
            &glm.join("config.json"),
            r#"{"architectures":["Glm5NextForConditionalGeneration"],"model_type":"glm5_next","hidden_size":4096,"num_hidden_layers":45}"#,
        );
        write_json(&glm.join("fq4-k288/manifest.json"), r#"{"format":"fq4"}"#);
        let glm_draft = root.join("GLM-5.3-Flash-DFlash2-bf582e4");
        write_json(
            &glm_draft.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":4096,"num_hidden_layers":5}"#,
        );
        write_bytes(&glm_draft.join("model.safetensors"), 512);

        // 4. Qwen3.8-Flash-Next + DFlash2 (preferred over PixelML DSpark)
        let q38 = root.join("Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid");
        write_json(
            &q38.join("config.json"),
            r#"{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp","hidden_size":2560,"num_hidden_layers":48}"#,
        );
        write_bytes(&q38.join("model.safetensors"), 1024);
        let q38_dflash2 = root.join("Qwen3.8-Flash-Next-DFlash2");
        write_json(
            &q38_dflash2.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2560,"num_hidden_layers":5}"#,
        );
        write_bytes(&q38_dflash2.join("model.safetensors"), 512);
        let q38_pixel = root.join("PixelML-Qwen3.8-Flash-Next-NVFP4-DFlash");
        write_json(
            &q38_pixel.join("config.json"),
            r#"{"architectures":["Qwen3DSparkModel"],"model_type":"qwen3","hidden_size":2560,"num_hidden_layers":5}"#,
        );
        write_bytes(&q38_pixel.join("model.safetensors"), 512);

        // 5. Qwen4-35B-A3B + DFlash2 + aldrise_q4_dspark16
        let q4 = root.join("Qwen4-35B-A3B-NVFP4-Hybrid");
        write_json(
            &q4.join("config.json"),
            r#"{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40}"#,
        );
        write_bytes(&q4.join("model.safetensors"), 1024);
        let q4_dflash2 = root.join("Qwen4-35B-A3B-DFlash2");
        write_json(
            &q4_dflash2.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":5}"#,
        );
        write_bytes(&q4_dflash2.join("model.safetensors"), 512);
        let q4_dspark = root.join("Qwen4-35B-A3B-DSpark16");
        write_json(
            &q4_dspark.join("config.json"),
            r#"{"architectures":["AldriseQ4DSpark16Model"],"model_type":"aldrise_q4_dspark16","hidden_size":2048,"num_hidden_layers":5}"#,
        );
        write_bytes(&q4_dspark.join("model.safetensors"), 512);

        let snap = scan_catalog_in_roots(&[root.to_path_buf()], &[]);
        assert_eq!(snap.models.len(), 6, "6 primary models: {:?}", snap.models);
        assert_eq!(
            snap.drafters.len(),
            6,
            "6 standalone drafters: {:?}",
            snap.drafters
        );

        let find_model = |name: &str| {
            snap.models
                .iter()
                .find(|m| m.name == name)
                .unwrap_or_else(|| panic!("missing model {name}"))
        };

        let mg_off = find_model("Muse-Glimmer-1.5-30B-NVFP4");
        let mg_unc = find_model("Muse-Glimmer-1.5-30B-Uncensored-NVFP4");
        assert_eq!(mg_off.drafter_path.as_deref(), Some(mg_draft.as_path()));
        assert_eq!(mg_unc.drafter_path.as_deref(), Some(mg_draft.as_path()));
        assert_eq!(mg_off.quant, "nvfp4");

        let ds_entry = find_model("DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3");
        assert_eq!(ds_entry.drafter_path, None);
        assert_eq!(
            ds_entry.drafter_label.as_deref(),
            Some("DSpark MTP-QTIP-APEX (built-in)")
        );
        assert_eq!(ds_entry.quant, "qtip-apex 1.30bpw");
        let ds_argv = build_local_launch_argv(ds_entry, &DrafterSelection::Auto);
        assert!(!ds_argv.iter().any(|a| a == "--dflash"));
        let batch_pos = ds_argv
            .iter()
            .position(|a| a == "--max-batch-size")
            .expect("deepseek_v41 default switch argv must cap --max-batch-size");
        assert_eq!(ds_argv.get(batch_pos + 1).map(String::as_str), Some("2"));

        let glm_entry = find_model("GLM-5.3-Flash-FQ4");
        // Without speculative admission (e.g. ATLAS_GLM53_UNVALIDATED_BRINGUP=1),
        // default switch must stay target-only rather than pairing an un-admitted drafter.
        assert_eq!(
            pair_drafter_with(glm_entry, &snap.drafters, false),
            (None, None)
        );
        assert_eq!(
            pair_drafter_with(glm_entry, &snap.drafters, true),
            (
                Some(glm_draft.clone()),
                Some("GLM-5.3-Flash-DFlash2-bf582e4".to_string())
            )
        );
        assert_eq!(glm_entry.quant, "fq4");

        let q38_entry = find_model("Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid");
        assert_eq!(
            q38_entry.drafter_path.as_deref(),
            Some(q38_dflash2.as_path())
        );

        let q4_entry = find_model("Qwen4-35B-A3B-NVFP4-Hybrid");
        assert_eq!(q4_entry.drafter_path.as_deref(), Some(q4_dflash2.as_path()));
    }

    #[test]
    fn resolve_model_query_handles_index_exact_substring_and_ambiguity() {
        let entry = |name: &str| CatalogEntry {
            name: name.to_string(),
            path: PathBuf::from(format!("/models/{name}")),
            serve_spec: format!("/models/{name}"),
            source: "local".to_string(),
            model_type: "muse_glimmer".to_string(),
            architectures: vec![],
            quant: "nvfp4".to_string(),
            size_bytes: 100,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 6656,
            experts: 0,
            context: 32768,
            drafter_path: None,
            drafter_label: None,
            uncensored: detect_uncensored(name, None),
            active: false,
        };
        let models = vec![
            entry("DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3"),
            entry("Muse-Glimmer-1.5-30B-NVFP4"),
            entry("Muse-Glimmer-1.5-30B-Uncensored-NVFP4"),
        ];

        // 1-based index
        assert_eq!(
            resolve_model_query(&models, "1").expect("idx 1").name,
            "DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3"
        );
        assert_eq!(
            resolve_model_query(&models, "3").expect("idx 3").name,
            "Muse-Glimmer-1.5-30B-Uncensored-NVFP4"
        );
        assert!(resolve_model_query(&models, "0").is_err());
        assert!(resolve_model_query(&models, "4").is_err());

        // Exact case-insensitive name & exact path
        assert_eq!(
            resolve_model_query(&models, "muse-glimmer-1.5-30b-nvfp4")
                .expect("exact")
                .name,
            "Muse-Glimmer-1.5-30B-NVFP4"
        );
        assert_eq!(
            resolve_model_query(&models, "/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4")
                .expect("exact path")
                .name,
            "Muse-Glimmer-1.5-30B-Uncensored-NVFP4"
        );

        // Unambiguous substring
        assert_eq!(
            resolve_model_query(&models, "82g-v3")
                .expect("substr 82g-v3")
                .name,
            "DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3"
        );
        assert_eq!(
            resolve_model_query(&models, "uncensored")
                .expect("substr uncensored")
                .name,
            "Muse-Glimmer-1.5-30B-Uncensored-NVFP4"
        );

        // Ambiguous substring must list matching indices and names
        let err = resolve_model_query(&models, "glimmer")
            .expect_err("ambiguous")
            .to_string();
        assert!(err.contains("[#2] Muse-Glimmer-1.5-30B-NVFP4"), "{err}");
        assert!(
            err.contains("[#3] Muse-Glimmer-1.5-30B-Uncensored-NVFP4"),
            "{err}"
        );
    }

    #[test]
    fn detect_uncensored_identifies_variants_without_false_positives() {
        assert!(detect_uncensored(
            "Muse-Glimmer-1.5-30B-Uncensored-NVFP4",
            None
        ));
        assert!(detect_uncensored("SuperGemma4-26B-abl-NVFP4", None));
        assert!(detect_uncensored("Qwen2.5-0.5B-Instruct-abliterated", None));
        assert!(detect_uncensored("Qwen2.5-0.5B-refusal-ablated", None));
        assert!(detect_uncensored(
            "custom-renamed-dir",
            Some("org/model-dealigned-nvfp4")
        ));
        assert!(!detect_uncensored("Muse-Glimmer-1.5-30B-NVFP4", None));
        assert!(!detect_uncensored(
            "DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3",
            None
        ));
        assert!(!detect_uncensored("stable-table-enable-v2", None));
    }

    #[test]
    fn qwen3_5_moe_does_not_pair_qwen4_drafter_and_muse_glimmer_filters_drafter_names() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();

        // qwen3_5_moe shares hidden_size=2048 with qwen4_moe but is NOT compatible with Qwen4 DFlash2.
        let q35 = root.join("Qwen3.5-35B-A3B-NVFP4");
        write_json(
            &q35.join("config.json"),
            r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","hidden_size":2048,"num_hidden_layers":40}"#,
        );
        write_bytes(&q35.join("model.safetensors"), 1024);

        let q4_dflash2 = root.join("Qwen4-35B-A3B-DFlash2");
        write_json(
            &q4_dflash2.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":5}"#,
        );
        write_bytes(&q4_dflash2.join("model.safetensors"), 512);

        // muse_glimmer must NOT pair an unrelated hidden_size=6656 drafter.
        let mg = root.join("Muse-Glimmer-1.5-30B-NVFP4");
        write_json(
            &mg.join("config.json"),
            r#"{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","hidden_size":6656,"num_hidden_layers":40}"#,
        );
        write_bytes(&mg.join("model.safetensors"), 1024);

        let unrelated_draft = root.join("OtherModel-6656-DFlash2");
        write_json(
            &unrelated_draft.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":6656,"num_hidden_layers":5}"#,
        );
        write_bytes(&unrelated_draft.join("model.safetensors"), 512);

        let snap = scan_catalog_in_roots(&[root.to_path_buf()], &[]);
        let q35_entry = snap
            .models
            .iter()
            .find(|m| m.name == "Qwen3.5-35B-A3B-NVFP4")
            .expect("qwen3_5_moe entry");
        assert_eq!(q35_entry.drafter_path, None);
        assert_eq!(q35_entry.drafter_label, None);

        let mg_entry = snap
            .models
            .iter()
            .find(|m| m.name == "Muse-Glimmer-1.5-30B-NVFP4")
            .expect("muse_glimmer entry");
        assert_eq!(mg_entry.drafter_path, None);
        assert_eq!(mg_entry.drafter_label, None);
    }

    #[test]
    fn dir_has_weights_checks_every_shard_in_safetensors_index() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // Incomplete MTP-only donor directory (1 of 2 shards present -> no-wts).
        let donor = tmp.path().join("Qwen3.8-Flash-Next-Inferact-MTP");
        write_json(
            &donor.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00002.safetensors","mtp.fc.weight":"model-00002-of-00002.safetensors"}}"#,
        );
        write_bytes(&donor.join("model-00002-of-00002.safetensors"), 512);
        assert!(
            !dir_has_weights(&donor),
            "missing referenced shard must mark dir as no-wts"
        );

        // Once all referenced shards exist, dir_has_weights succeeds.
        write_bytes(&donor.join("model-00001-of-00002.safetensors"), 512);
        assert!(dir_has_weights(&donor));

        // Empty weight_map fails closed.
        let empty_idx = tmp.path().join("Empty-Index");
        write_json(
            &empty_idx.join("model.safetensors.index.json"),
            r#"{"weight_map":{}}"#,
        );
        write_bytes(&empty_idx.join("model.safetensors"), 128);
        assert!(!dir_has_weights(&empty_idx));

        // QTIP-APEX manifest still counts as having weights even if a donor index is incomplete.
        let qtip = tmp.path().join("DeepSeek-QTIP-APEX");
        write_json(
            &qtip.join("fq15-k384/manifest.json"),
            r#"{"format":"dsv41-qtip-apex-k384","mean_effective_bpw":1.30}"#,
        );
        write_json(
            &qtip.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"missing.safetensors"}}"#,
        );
        assert!(dir_has_weights(&qtip));
    }

    #[test]
    fn readme_base_model_and_text_config_preserve_uncensored_detection_on_renamed_dirs() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();

        // 1. Renamed dir with README.md scalar base_model frontmatter.
        let renamed_readme = root.join("Renamed-Checkpoint-A");
        write_json(
            &renamed_readme.join("config.json"),
            r#"{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","hidden_size":6656,"num_hidden_layers":40}"#,
        );
        fs::write(
            renamed_readme.join("README.md"),
            "---\nlicense: apache-2.0\nbase_model: org/Muse-Glimmer-1.5-30B-Uncensored\n---\n# Model Card\n",
        )
        .expect("write README.md");
        write_bytes(&renamed_readme.join("model.safetensors"), 512);

        // 2. Renamed dir with README.md YAML list base_model frontmatter.
        let renamed_list = root.join("Renamed-Checkpoint-B");
        write_json(
            &renamed_list.join("config.json"),
            r#"{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","hidden_size":6656,"num_hidden_layers":40}"#,
        );
        fs::write(
            renamed_list.join("README.md"),
            "---\nbase_model:\n  - org/normal-base\n  - org/model-heretic-v1\n---\n# Card\n",
        )
        .expect("write README.md");
        write_bytes(&renamed_list.join("model.safetensors"), 512);

        // 3. Renamed dir with text_config._name_or_path (even when top-level _name_or_path is plain).
        let renamed_text_cfg = root.join("Renamed-Checkpoint-C");
        write_json(
            &renamed_text_cfg.join("config.json"),
            r#"{"_name_or_path":"/tmp/local-export","architectures":["Qwen4ExpForConditionalGeneration"],"text_config":{"_name_or_path":"org/Qwen-Abliterated-NVFP4","model_type":"qwen4_exp","hidden_size":2560,"num_hidden_layers":48}}"#,
        );
        write_bytes(&renamed_text_cfg.join("model.safetensors"), 512);

        // 4. Plain dir where `base_model: org/uncensored` only appears AFTER frontmatter closing `---`.
        let plain_body = root.join("Plain-Checkpoint-D");
        write_json(
            &plain_body.join("config.json"),
            r#"{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","hidden_size":6656,"num_hidden_layers":40}"#,
        );
        fs::write(
            plain_body.join("README.md"),
            "---\nbase_model: org/Muse-Glimmer-1.5-30B\n---\nNot related to base_model: org/uncensored\n",
        )
        .expect("write README.md");
        write_bytes(&plain_body.join("model.safetensors"), 512);

        let snap = scan_catalog_in_roots(&[root.to_path_buf()], &[]);
        let by_name = |name: &str| {
            snap.models
                .iter()
                .find(|m| m.name == name)
                .unwrap_or_else(|| panic!("missing {name}"))
        };
        assert!(by_name("Renamed-Checkpoint-A").uncensored);
        assert!(by_name("Renamed-Checkpoint-B").uncensored);
        assert!(by_name("Renamed-Checkpoint-C").uncensored);
        assert!(!by_name("Plain-Checkpoint-D").uncensored);
    }

    #[test]
    fn build_model_serve_argv_unifies_qwen4_qsa_with_max_seq_len() {
        let default_argv = build_model_serve_argv(
            "/models/Qwen4-35B-A3B",
            "qwen4_moe",
            None,
            &LaunchOverrides::default(),
        );
        assert!(default_argv.iter().any(|a| a == "--qwen4-qsa"));

        let short_ctx_argv = build_model_serve_argv(
            "/models/Qwen4-35B-A3B",
            "qwen4_moe",
            None,
            &LaunchOverrides {
                max_seq_len: Some(2048),
                ..LaunchOverrides::default()
            },
        );
        assert!(
            !short_ctx_argv.iter().any(|a| a == "--qwen4-qsa"),
            "max_seq_len <= 2048 must not pass --qwen4-qsa: {short_ctx_argv:?}"
        );

        let long_ctx_argv = build_model_serve_argv(
            "/models/Qwen4-35B-A3B",
            "qwen4_moe",
            None,
            &LaunchOverrides {
                max_seq_len: Some(4096),
                ..LaunchOverrides::default()
            },
        );
        assert!(long_ctx_argv.iter().any(|a| a == "--qwen4-qsa"));
    }

    #[test]
    fn build_model_serve_argv_sets_full_o200k_mtp_vocab_for_muse_glimmer_drafter() {
        let with_drafter = build_model_serve_argv(
            "/models/Muse-Glimmer-1.5-30B-NVFP4",
            "muse_glimmer",
            Some(Path::new("/models/Muse-Glimmer-1.5-30B-NVFP4-assistant")),
            &LaunchOverrides::default(),
        );
        let pos = with_drafter
            .iter()
            .position(|a| a == "--mtp-vocab")
            .expect("muse_glimmer with drafter must pass --mtp-vocab");
        assert_eq!(
            with_drafter.get(pos + 1).map(String::as_str),
            Some("202048")
        );

        let without_drafter = build_model_serve_argv(
            "/models/Muse-Glimmer-1.5-30B-NVFP4",
            "muse_glimmer",
            None,
            &LaunchOverrides::default(),
        );
        assert!(!without_drafter.iter().any(|a| a == "--mtp-vocab"));
    }

    #[test]
    fn build_model_serve_argv_sets_uncapped_mtp_vocab_for_qwen4_with_drafter() {
        for mt in ["qwen4_exp", "qwen4_moe"] {
            let with_drafter = build_model_serve_argv(
                "/models/Qwen4-35B-A3B-NVFP4-Hybrid",
                mt,
                Some(Path::new("/models/Qwen4-35B-A3B-DFlash2")),
                &LaunchOverrides::default(),
            );
            let pos = with_drafter
                .iter()
                .position(|a| a == "--mtp-vocab")
                .unwrap_or_else(|| panic!("{mt} with drafter must pass --mtp-vocab"));
            assert_eq!(with_drafter.get(pos + 1).map(String::as_str), Some("0"));

            let without_drafter = build_model_serve_argv(
                "/models/Qwen4-35B-A3B-NVFP4-Hybrid",
                mt,
                None,
                &LaunchOverrides::default(),
            );
            assert!(
                !without_drafter.iter().any(|a| a == "--mtp-vocab"),
                "{mt} without drafter must not pass --mtp-vocab"
            );
        }
    }

    #[test]
    fn lossless_flxl_flxp_packs_and_single_spark_recipes_are_detected_cleanly() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();

        // 1. Standalone .flxl tANS-BF16 pack dir
        let q4_tans = root.join("Qwen4-35B-A3B-BF16");
        write_json(
            &q4_tans.join("config.json"),
            r#"{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40}"#,
        );
        write_bytes(&q4_tans.join("weights.flxl"), 2048);

        // 2. Standalone .flxp Progressive-BF16 pack dir
        let mg_prog = root.join("Muse-Glimmer-1.5-30B-BF16");
        write_json(
            &mg_prog.join("config.json"),
            r#"{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","hidden_size":6656,"num_hidden_layers":40}"#,
        );
        write_bytes(&mg_prog.join("lossless/model.flxp"), 4096);

        // 3. Standalone .flxl FP8 pack dir
        let fn_fp8 = root.join("Qwen3.8-Flash-Next-FP8");
        write_json(
            &fn_fp8.join("config.json"),
            r#"{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp","hidden_size":2560,"num_hidden_layers":48}"#,
        );
        write_bytes(&fn_fp8.join("weights.flxl"), 1024);

        // 4. DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3 with lossless spine .flxl pack
        let ds_apex = root.join("DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3");
        write_json(
            &ds_apex.join("config.json"),
            r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41","hidden_size":5120,"num_hidden_layers":40}"#,
        );
        write_json(
            &ds_apex.join("fq15-k384/manifest.json"),
            r#"{"format":"dsv41-qtip-apex-k384","mean_effective_bpw":1.30}"#,
        );
        write_bytes(&ds_apex.join("tans/spine.flxl"), 3072);

        let snap = scan_catalog_in_roots(&[root.to_path_buf()], &[]);
        let find = |name: &str| {
            snap.models
                .iter()
                .find(|m| m.name == name)
                .unwrap_or_else(|| panic!("missing {name}"))
        };

        let q4_entry = find("Qwen4-35B-A3B-BF16");
        assert!(q4_entry.has_weights);
        assert_eq!(q4_entry.size_bytes, 2048);
        assert_eq!(q4_entry.quant, "tans-bf16");
        assert_eq!(
            recommended_single_spark_recipe_id(q4_entry),
            Some("qwen4/qwen4-35b-a3b-tans-bf16-single-spark")
        );

        let mg_entry = find("Muse-Glimmer-1.5-30B-BF16");
        assert!(mg_entry.has_weights);
        assert_eq!(mg_entry.size_bytes, 4096);
        assert_eq!(mg_entry.quant, "progressive-bf16");
        assert_eq!(
            recommended_single_spark_recipe_id(mg_entry),
            Some("muse/muse-glimmer-1.5-30b-tans-bf16-single-spark")
        );

        let fn_entry = find("Qwen3.8-Flash-Next-FP8");
        assert!(fn_entry.has_weights);
        assert_eq!(fn_entry.quant, "tans-fp8");
        assert_eq!(
            recommended_single_spark_recipe_id(fn_entry),
            Some("qwen3.8/qwen3.8-flash-next-tans-fp8-single-spark")
        );

        let ds_entry = find("DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3");
        assert!(ds_entry.has_weights);
        assert_eq!(ds_entry.size_bytes, 3072);
        assert_eq!(ds_entry.quant, "qtip-apex 1.30bpw +tans");
        assert_eq!(
            recommended_single_spark_recipe_id(ds_entry),
            Some("deepseek/deepseek-v4.1-qtip-apex-tans-spine-single-spark")
        );
        let pack_info = detect_lossless_pack(&ds_apex).expect("detects tans/spine.flxl");
        assert_eq!(pack_info.flxl_files, 1);
        assert_eq!(pack_info.flxp_files, 0);
        assert_eq!(pack_info.total_bytes, 3072);
    }
}
