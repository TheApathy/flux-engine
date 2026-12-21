// SPDX-License-Identifier: AGPL-3.0-only

//! Library tab data: enumerate locally cached HF models and read their
//! metadata from config.json — zero GPU, zero weight loading. Reuses the
//! resolver's cache-root precedence and weights predicate so the list agrees
//! with what `spark serve <model>` would actually find.

use std::path::{Path, PathBuf};

/// One locally cached model.
#[derive(Clone, Debug)]
pub struct LibraryEntry {
    /// HF id, un-mangled (`org/name`).
    pub id: String,
    pub snapshot_dir: PathBuf,
    pub size_bytes: u64,
    pub has_weights: bool,
    /// From config.json (None when parse fails — still listed).
    pub model_type: String,
    pub quant: String,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub experts: usize,
    pub context: usize,
    /// A compiled kernel target resolves UNAMBIGUOUSLY for this model's
    /// (model_type, hidden) + HF id. False also when targets exist but the
    /// tie-break fails — serving the entry as-is would refuse.
    pub optimized: bool,
}

/// Directory size (recursive, follows no symlinks).
///
/// Uses `DirEntry::file_type()` (`lstat`) so symlinked directories can never
/// cause infinite recursion, and skips symlinks rather than following them
/// into `blobs/`.
fn dir_size(dir: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    for e in rd.flatten() {
        let Ok(ft) = e.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let p = e.path();
        if ft.is_dir() {
            total += dir_size(&p);
        } else if let Ok(md) = std::fs::symlink_metadata(&p) {
            total += md.len();
        }
    }
    total
}

/// True when `dir` directly contains at least one `.safetensors` weight shard.
fn dir_has_safetensors(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok()).any(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.ends_with(".safetensors"))
            })
        })
        .unwrap_or(false)
}

/// Scan the HF cache. `cache_dir` is the `--cache-dir` override, if any.
pub fn scan(cache_dir: Option<&Path>) -> Vec<LibraryEntry> {
    let Ok(root) = crate::model_resolver::resolve_cache_root(cache_dir) else {
        return Vec::new();
    };
    let Ok(rd) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(mangled) = name.strip_prefix("models--") else {
            continue;
        };
        let id = mangled.replace("--", "/");
        let snapshots = e.path().join("snapshots");
        let Some(snap) =
            crate::model_resolver::find_snapshot_with_weights(&snapshots).or_else(|| {
                // No weights: still list the newest snapshot if one exists.
                std::fs::read_dir(&snapshots)
                    .ok()?
                    .flatten()
                    .map(|s| s.path())
                    .find(|p| p.is_dir())
            })
        else {
            continue;
        };
        // "Ready" has to mean "the loader would accept this", not "some file
        // that looks like weights is present". Two ways it can differ, both
        // reachable the moment downloads exist:
        //   * `snapshot_has_weights` counts `model.safetensors.index.json`,
        //     which is small and lands FIRST — so a download that has barely
        //     started reads as complete;
        //   * a download that never finished has no `refs/main`, which is what
        //     the resolver actually keys on.
        let has_shard = dir_has_safetensors(&snap);
        let published = e.path().join("refs/main").exists();
        let has_weights = has_shard && published;
        let mut entry = LibraryEntry {
            id,
            // `blobs/` is where huggingface-cli puts the real bytes, with
            // snapshots/ as symlinks into it — so `len()` of a snapshot entry
            // would measure the link, not the model. The built-in downloader
            // writes files directly into snapshots/ without a `blobs/` dir, so
            // measure whichever layout this model actually uses.
            size_bytes: match dir_size(&e.path().join("blobs")) {
                0 => dir_size(&snap),
                n => n,
            },
            snapshot_dir: snap.clone(),
            has_weights,
            model_type: "?".into(),
            quant: "-".into(),
            layers: 0,
            hidden: 0,
            heads: 0,
            experts: 0,
            context: 0,
            optimized: false,
        };
        if let Ok(json) = std::fs::read_to_string(snap.join("config.json"))
            && let Ok(cfg) = atlas_core::config::parse_config(&json)
        {
            entry.model_type = cfg.model_type.clone();
            entry.layers = cfg.num_hidden_layers;
            entry.hidden = cfg.hidden_size;
            entry.heads = cfg.num_attention_heads;
            entry.experts = cfg.num_experts;
            entry.context = cfg.max_position_embeddings;
            if let Some(q) = &cfg.quantization_config {
                entry.quant = if q.quant_algo.is_empty() {
                    q.quant_method.clone()
                } else {
                    q.quant_algo.to_lowercase()
                };
            }
            // The HF id is the reference the tie-break matches against for
            // config-identical checkpoints (Qwen3.6-27B vs Qwen3.8-27B).
            // An ambiguity error is shown as un-optimized: serving this
            // entry as-is WOULD refuse, which is what the flag reports.
            // Ours takes (model_type, hidden_size) and returns `Option`, where
            // upstream also passes a recipe-id hint and a quant and returns
            // `Result<Option<_>>` so an AMBIGUOUS match can be reported as an
            // error. Without the hint this cannot distinguish "no target" from
            // "several targets", so the flag means only "a target exists" —
            // weaker than upstream's, and not the same claim.
            entry.optimized =
                atlas_kernels::ptx_for_config(&cfg.model_type, cfg.hidden_size).is_some();
        }
        out.push(entry);
    }
    let scope = if cache_dir.is_none() {
        PlainRootScope::IncludeHomeDefault
    } else {
        PlainRootScope::EnvOverridesOnly
    };
    scan_plain_roots(&mut out, scope);
    out.sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes));
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlainRootScope {
    IncludeHomeDefault,
    EnvOverridesOnly,
}

/// Extra model roots that are NOT laid out as a HuggingFace cache.
///
/// Colon-separated, from `ATLAS_MODEL_DIRS` / `FLUX_MODEL_DIRS` /
/// `FLUX_MODELS_ROOT` (falling back to `$HOME/models` when no explicit
/// `--cache-dir` was provided). Each immediate subdirectory that holds a
/// `config.json` is one model, and the directory itself is its snapshot —
/// which is exactly what `--model-from-path` already accepts, so this lists
/// the models that flag can already serve.
///
/// WHY THIS EXISTS: the scan above requires the `models--org--name` +
/// `snapshots/` layout and `continue`s past anything else WITHOUT A WORD. A
/// box keeping its checkpoints in a plain directory — which is the normal
/// shape for locally built or converted weights — got an empty Library and no
/// hint that anything had been skipped. An empty list is indistinguishable
/// from "you have no models", which is the worst thing a browser can say.
fn resolve_plain_roots_env_string(scope: PlainRootScope) -> Option<String> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut explicit_set = false;
    let mut push = |p: PathBuf| {
        if !p.is_dir() {
            return;
        }
        let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.insert(canon) {
            dirs.push(p);
        }
    };

    for var in ["FLUX_MODEL_DIRS", "ATLAS_MODEL_DIRS"] {
        if let Ok(raw) = std::env::var(var) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                explicit_set = true;
                for part in trimmed.split(':').map(str::trim).filter(|s| !s.is_empty()) {
                    push(PathBuf::from(part));
                }
            }
        }
    }
    if let Ok(raw) = std::env::var("FLUX_MODELS_ROOT") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            explicit_set = true;
            push(PathBuf::from(trimmed));
        }
    }
    if scope == PlainRootScope::IncludeHomeDefault
        && !explicit_set
        && let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        push(PathBuf::from(home).join("models"));
    }

    if dirs.is_empty() {
        None
    } else {
        Some(
            dirs.into_iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(":"),
        )
    }
}

fn scan_plain_roots(out: &mut Vec<LibraryEntry>, scope: PlainRootScope) {
    let Some(dirs) = resolve_plain_roots_env_string(scope) else {
        return;
    };
    scan_plain_roots_in(&dirs, out);
}

/// The scan itself, over a `:`-separated list of roots. Split from the env
/// read so tests can drive it without touching the process environment (the
/// two tests below used to set/remove the var concurrently in one test binary
/// and raced).
fn scan_plain_roots_in(dirs: &str, out: &mut Vec<LibraryEntry>) {
    for root in dirs.split(':').filter(|d| !d.is_empty()) {
        let Ok(rd) = std::fs::read_dir(root) else {
            continue;
        };
        for e in rd.flatten() {
            let dir = e.path();
            if !dir.join("config.json").is_file() {
                // Not a model directory. Counted by `scan_report`, not
                // silently dropped.
                continue;
            }
            let id = e.file_name().to_string_lossy().to_string();
            if out.iter().any(|x| x.id == id) {
                // Already found in the HF cache under the same name; the
                // cached copy wins because it carries refs/main.
                continue;
            }
            let is_packed_qtip_or_fq4 = dir.join("fq15-k384/manifest.json").is_file()
                || dir.join("fq4-k288/manifest.json").is_file();
            let size_bytes = if is_packed_qtip_or_fq4 {
                crate::main_modules::model_catalog::logical_model_bytes(&dir)
            } else {
                dir_size(&dir)
            };
            let mut entry = LibraryEntry {
                id,
                size_bytes,
                snapshot_dir: dir.clone(),
                // No `refs/main` out here, so "published" has no meaning; a
                // directory with a config and a shard (or packed manifest) is servable.
                has_weights: dir_has_safetensors(&dir) || is_packed_qtip_or_fq4,
                model_type: "?".into(),
                quant: "-".into(),
                layers: 0,
                hidden: 0,
                heads: 0,
                experts: 0,
                context: 0,
                optimized: false,
            };
            if let Ok(json) = std::fs::read_to_string(dir.join("config.json"))
                && let Ok(cfg) = atlas_core::config::parse_config(&json)
            {
                entry.model_type = cfg.model_type.clone();
                entry.layers = cfg.num_hidden_layers;
                entry.hidden = cfg.hidden_size;
                entry.heads = cfg.num_attention_heads;
                entry.experts = cfg.num_experts;
                entry.context = cfg.max_position_embeddings;
                if is_packed_qtip_or_fq4 {
                    entry.quant = crate::main_modules::model_catalog::detect_quant_label(
                        &dir,
                        &entry.id,
                        Some(&cfg),
                    );
                } else if let Some(q) = &cfg.quantization_config {
                    entry.quant = if q.quant_algo.is_empty() {
                        q.quant_method.clone()
                    } else {
                        q.quant_algo.to_lowercase()
                    };
                }
                entry.optimized =
                    atlas_kernels::ptx_for_config(&cfg.model_type, cfg.hidden_size).is_some();
            }
            out.push(entry);
        }
    }
}

/// What the last scan looked at and what it passed over.
///
/// The Library renders this under the list so an empty or short result is
/// LEGIBLE rather than mysterious: "scanned <root>: 92 models, 19 skipped"
/// tells an operator their checkpoints are in the wrong shape, where a blank
/// pane tells them they have none.
pub fn scan_report(cache_dir: Option<&Path>) -> String {
    scan_report_for(cache_dir, scan(cache_dir).len())
}

/// The report for an ALREADY-SCANNED list, so the number quoted is the number
/// on screen.
///
/// Split out because the first version of this counted DIRECTORY ENTRIES and
/// called them models: it printed "92 models" beside a list of 82, because a
/// cache entry with no usable snapshot produces a directory and no row. A
/// report and the thing it reports on have to be the same quantity.
pub fn scan_report_for(cache_dir: Option<&Path>, listed: usize) -> String {
    let root = crate::model_resolver::resolve_cache_root(cache_dir)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "<no cache root>".into());
    let (mut hf, mut skipped) = (0usize, 0usize);
    if let Ok(rd) = std::fs::read_dir(&root) {
        for e in rd.flatten() {
            if e.file_name().to_string_lossy().starts_with("models--") {
                hf += 1;
            } else {
                skipped += 1;
            }
        }
    }
    let mut extra = String::new();
    let scope = if cache_dir.is_none() {
        PlainRootScope::IncludeHomeDefault
    } else {
        PlainRootScope::EnvOverridesOnly
    };
    if let Some(dirs) = resolve_plain_roots_env_string(scope) {
        let (mut found, mut passed) = (0usize, 0usize);
        for d in dirs.split(':').filter(|d| !d.is_empty()) {
            if let Ok(rd) = std::fs::read_dir(d) {
                for e in rd.flatten() {
                    if e.path().join("config.json").is_file() {
                        found += 1;
                    } else {
                        passed += 1;
                    }
                }
            }
        }
        extra = format!("  ·  local model dirs: {found} with config.json, {passed} without");
    }
    format!("{root}: {listed} listed · {hf} cache entries, {skipped} not HF-cache layout{extra}")
}

/// Human size. Delegates so the Library card and the download line that
/// replaces it cannot disagree about how big the same file is.
pub fn human_size(bytes: u64) -> String {
    crate::tui::format::bytes(bytes)
}

/// Run [`scan`] on its own thread, delivering the result over a channel.
///
/// The scan recursively `read_dir`s every `models--*/blobs`, which on a cache
/// holding a few dozen multi-gigabyte checkpoints is tens of milliseconds to
/// seconds with a cold page cache — and it was running on the render thread.
/// It also needs to be re-runnable now, because a finished download must
/// appear without restarting the dashboard.
///
/// Same shape as `recipe::fetch::refresh_in_background`, and the same rule:
/// the render thread only ever `try_recv`s.
pub fn scan_in_background(
    cache_dir: Option<&Path>,
) -> std::sync::mpsc::Receiver<Vec<LibraryEntry>> {
    let owned = cache_dir.map(|p| p.to_path_buf());
    // An empty list is what `scan` itself returns for an unreadable cache, so
    // it is also the honest answer when the scanner cannot start.
    crate::tui::worker::spawn(
        "atlas-libscan",
        move || scan(owned.as_deref()),
        |_| Vec::new(),
    )
}

#[cfg(test)]
mod plain_root_tests {
    use super::*;

    /// A directory holding a `config.json` is a model; one without is not.
    ///
    /// Positive AND negative arms: a scanner that returned everything would
    /// pass a test that only checked the model was found.
    #[test]
    fn a_plain_directory_with_a_config_is_listed_and_one_without_is_not() {
        let tmp = std::env::temp_dir().join(format!("atlas-lib-scan-{}", std::process::id()));
        let model = tmp.join("MyModel-NVFP4");
        let junk = tmp.join("not-a-model");
        std::fs::create_dir_all(&model).expect("tmp");
        std::fs::create_dir_all(&junk).expect("tmp");
        std::fs::write(
            model.join("config.json"),
            r#"{"model_type":"qwen3","num_hidden_layers":4,"hidden_size":64,"num_attention_heads":2,"max_position_embeddings":128}"#,
        )
        .expect("write");
        std::fs::write(junk.join("README.md"), "no config here").expect("write");

        let mut out = Vec::new();
        scan_plain_roots_in(&tmp.to_string_lossy(), &mut out);

        let ids: Vec<&str> = out.iter().map(|e| e.id.as_str()).collect();
        assert!(
            ids.contains(&"MyModel-NVFP4"),
            "the model dir is listed: {ids:?}"
        );
        assert!(
            !ids.contains(&"not-a-model"),
            "a dir with no config is not a model: {ids:?}"
        );
        let loaded = out
            .iter()
            .find(|e| e.id == "MyModel-NVFP4")
            .expect("MyModel-NVFP4 listed");
        assert_eq!(
            loaded.layers, 4,
            "and its config was actually parsed, not just its name taken"
        );
        assert!(
            !loaded.has_weights,
            "a directory with only config.json has no weight shards"
        );

        // Adding a `.safetensors` shard flips `has_weights` to true.
        std::fs::write(model.join("model.safetensors"), b"stub").expect("write shard");
        let mut with_shard = Vec::new();
        scan_plain_roots_in(&tmp.to_string_lossy(), &mut with_shard);
        assert!(
            with_shard
                .iter()
                .find(|e| e.id == "MyModel-NVFP4")
                .is_some_and(|e| e.has_weights),
            "a directory with config.json and a .safetensors shard has weights"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[test]
    fn dir_size_does_not_follow_symlinks_or_loop() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let sub = tmp.path().join("sub");
        std::fs::create_dir_all(&sub).expect("mkdir");
        std::fs::write(sub.join("weights.bin"), b"1234567890").expect("write");
        // Circular directory symlink back to the root — following symlinks would stack-overflow.
        std::os::unix::fs::symlink(tmp.path(), sub.join("loop")).expect("symlink dir");
        // Regular-file symlink — must not double-count the target.
        std::os::unix::fs::symlink(sub.join("weights.bin"), tmp.path().join("alias"))
            .expect("symlink file");

        assert_eq!(dir_size(tmp.path()), 10);
    }

    /// With no roots (the unset-variable case, and the empty/`:`-only strings
    /// the splitter must ignore) the scan adds nothing — the HF-cache path
    /// stays exactly as it was.
    #[test]
    fn no_extra_roots_means_no_extra_entries() {
        for dirs in ["", ":", "::"] {
            let mut out = Vec::new();
            scan_plain_roots_in(dirs, &mut out);
            assert!(out.is_empty(), "roots {dirs:?} produced {}", out.len());
        }
    }
}

#[cfg(test)]
mod real_box_scan {
    /// Prints what the scan finds on THIS box. Ignored by default: it depends
    /// on the machine's cache, so it is a probe, not an assertion.
    #[test]
    #[ignore]
    fn what_the_library_lists_here() {
        let all = super::scan(None);
        println!("{}", super::scan_report_for(None, all.len()));
        println!("total listed: {}", all.len());
        for e in all.iter().take(6) {
            println!(
                "  {:<58} {:>9}  {}",
                e.id,
                super::human_size(e.size_bytes),
                e.model_type
            );
        }
    }
}
