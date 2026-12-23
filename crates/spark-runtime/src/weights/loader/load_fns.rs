// SPDX-License-Identifier: AGPL-3.0-only
//
// Sharded + single safetensors loaders. Split out of `loader.rs` to keep
// the parent under the 500-line cap.

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

use super::super::{WeightDtype, WeightTensor, evict_page_cache};
use super::{SafetensorsIndex, check_oom_guard, resolve_shard_path};
use crate::gpu::GpuBackend;

pub(super) fn read_index_shards(index_path: &Path) -> Result<HashMap<String, Vec<String>>> {
    let index_json = std::fs::read_to_string(index_path)
        .with_context(|| format!("Failed to read {}", index_path.display()))?;
    let index: SafetensorsIndex = serde_json::from_str(&index_json)?;

    // Group tensors by shard to minimize mmap overhead
    let mut shard_to_tensors: HashMap<String, Vec<String>> = HashMap::new();
    for (tensor_name, shard_name) in &index.weight_map {
        shard_to_tensors
            .entry(shard_name.clone())
            .or_default()
            .push(tensor_name.clone());
    }

    Ok(shard_to_tensors)
}

// Admission is performed once by the caller over this resolved plan, including
// retained construction buffers and the unchanged safety reserve.
pub(super) fn load_sharded(
    model_dir: &Path,
    shard_to_tensors: &HashMap<String, Vec<String>>,
    gpu: &dyn GpuBackend,
    oom_reserve_bytes: usize,
    skip_fn: &dyn Fn(&str) -> bool,
) -> Result<HashMap<String, WeightTensor>> {
    let mut offload_logged = false; // Track if we've logged the managed memory fallback

    let mut weights = HashMap::new();
    let mut skipped = 0usize;
    let total_shards = shard_to_tensors.len();
    let initial_free = gpu.free_memory()?;

    for (i, (shard_name, tensor_names)) in shard_to_tensors.iter().enumerate() {
        let shard_path = resolve_shard_path(model_dir, shard_name)?;
        tracing::info!(
            "Loading shard {}/{}: {} ({} tensors)",
            i + 1,
            total_shards,
            shard_name,
            tensor_names.len()
        );

        let file = std::fs::File::open(&shard_path)
            .with_context(|| format!("Failed to open {}", shard_path.display()))?;
        anyhow::ensure!(
            file.metadata()?.is_file(),
            "Refusing to mmap non-regular shard file {}",
            shard_path.display()
        );
        // SAFETY: `file.metadata()?.is_file()` confirmed the open descriptor is a regular
        // file, opened `O_RDONLY` and never mutated by the serving process. A shard may be a
        // link to a blob shared with other checkpoints, so this also assumes that whoever
        // manages that blob replaces it instead of rewriting or truncating it in place.
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let tensors = safetensors::SafeTensors::deserialize(&mmap)?;

        for name in tensor_names {
            if skip_fn(name) {
                skipped += 1;
                continue;
            }
            let view = tensors.tensor(name)?;
            let dtype = WeightDtype::from_safetensors(view.dtype())?;
            let shape: Vec<usize> = view.shape().to_vec();
            let data = view.data();

            // Try GPU alloc first; if OOM, fall back to managed (UVM) memory.
            // On GB10 unified memory, managed alloc uses Linux swap for overflow.
            let ptr = match gpu.alloc(data.len()) {
                Ok(p) => {
                    gpu.copy_h2d(data, p)?;
                    p
                }
                Err(_) => {
                    if !offload_logged {
                        tracing::warn!(
                            "GPU alloc failed for {} ({} bytes) — switching to managed (UVM) memory. \
                             Weights will be paged via Linux swap (slower but avoids OOM).",
                            name,
                            data.len()
                        );
                        offload_logged = true;
                    }
                    let p = gpu.alloc_managed(data.len())?;
                    // Delegate to backend-dispatched managed copy (direct CPU memcpy on CUDA
                    // verified managed memory; `copy_h2d` fallback on Metal/Mock backends).
                    gpu.copy_h2d_managed(data, p)?;
                    p
                }
            };

            weights.insert(name.clone(), WeightTensor { ptr, shape, dtype });
        }

        // Drop mmap before evicting page cache — releases the mapping first.
        drop(tensors);
        drop(mmap);
        evict_page_cache(&file);

        // OOM guard: check free memory after each shard
        let free_now = gpu.free_memory()?;
        let used = initial_free.saturating_sub(free_now);
        tracing::info!(
            "  Shard {}/{} done — GPU memory: {:.2} GB used, {:.2} GB free",
            i + 1,
            total_shards,
            used as f64 / (1024.0 * 1024.0 * 1024.0),
            free_now as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        if !offload_logged {
            check_oom_guard(
                gpu,
                oom_reserve_bytes,
                &format!("weight loading (shard {}/{})", i + 1, total_shards),
            )?;
        }
    }

    if skipped > 0 {
        tracing::info!("EP: skipped {} remote expert tensors", skipped);
    }
    tracing::info!("Loaded {} weight tensors", weights.len());
    Ok(weights)
}

pub(super) fn load_single(
    path: &Path,
    gpu: &dyn GpuBackend,
    oom_reserve_bytes: usize,
    skip_fn: &dyn Fn(&str) -> bool,
) -> Result<HashMap<String, WeightTensor>> {
    let file = std::fs::File::open(path)?;
    anyhow::ensure!(
        file.metadata()?.is_file(),
        "Refusing to mmap non-regular safetensors file {}",
        path.display()
    );
    // SAFETY: `file.metadata()?.is_file()` confirmed a regular file opened `O_RDONLY` and
    // never written by this process. Assumes whoever manages the file, or the blob it links
    // to, replaces it instead of rewriting or truncating it in place.
    let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
    let tensors = safetensors::SafeTensors::deserialize(&mmap)?;

    let mut weights = HashMap::new();
    for (name, view) in tensors.tensors() {
        if skip_fn(&name) {
            continue;
        }
        let dtype = WeightDtype::from_safetensors(view.dtype())?;
        let shape: Vec<usize> = view.shape().to_vec();
        let data = view.data();

        let ptr = gpu.alloc(data.len())?;
        gpu.copy_h2d(data, ptr)?;

        weights.insert(name, WeightTensor { ptr, shape, dtype });
    }

    // Drop mmap before evicting page cache.
    drop(tensors);
    drop(mmap);
    evict_page_cache(&file);

    // OOM guard after single-file load
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    check_oom_guard(
        gpu,
        oom_reserve_bytes,
        &format!("weight loading ({file_name})"),
    )?;

    Ok(weights)
}
