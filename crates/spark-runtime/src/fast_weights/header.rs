// SPDX-License-Identifier: AGPL-3.0-only

//! Safetensors header parsing and shard discovery for
//! [`super::FastSafetensorsLoader`].

use crate::weights::WeightDtype;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Index file format: `{ "weight_map": { "tensor_name": "shard_filename" } }`.
#[derive(serde::Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Parsed entry from a safetensor header.
pub(super) struct TensorMeta {
    pub(super) name: String,
    pub(super) dtype: WeightDtype,
    pub(super) shape: Vec<usize>,
    /// Absolute byte offset in the file where the tensor bytes start.
    pub(super) abs_offset: u64,
    /// Tensor byte length.
    pub(super) len: usize,
}

/// Discover which safetensor files to load. Mirrors the resolution order in
/// `crate::weights::SafetensorsLoader::load`.
///
/// Returns `(shard_files, Some(tensor→shard))` when an index is present and
/// `(shard_files, None)` when we're loading everything in the listed files.
#[allow(clippy::type_complexity)]
pub(super) fn resolve_shards(
    model_dir: &Path,
) -> Result<(Vec<PathBuf>, Option<HashMap<String, String>>)> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let consolidated_index = model_dir.join("consolidated.safetensors.index.json");

    let actual_index = if index_path.exists() {
        Some(index_path)
    } else if consolidated_index.exists() {
        Some(consolidated_index)
    } else {
        None
    };

    if let Some(ip) = actual_index {
        let json = std::fs::read_to_string(&ip)
            .with_context(|| format!("Failed to read {}", ip.display()))?;
        let index: SafetensorsIndex = serde_json::from_str(&json)?;
        let mut shards: Vec<String> = index
            .weight_map
            .values()
            .cloned()
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .collect();
        shards.sort();
        let mut files = Vec::with_capacity(shards.len());
        for shard_name in &shards {
            files.push(crate::weights::loader::validate_shard_filename(
                model_dir, shard_name,
            )?);
        }
        return Ok((files, Some(index.weight_map)));
    }

    let single = model_dir.join("model.safetensors");
    if single.exists() {
        return Ok((
            vec![crate::weights::loader::resolve_shard_path(
                model_dir,
                "model.safetensors",
            )?],
            None,
        ));
    }

    let mut shards: Vec<_> = std::fs::read_dir(model_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                (n.starts_with("model.safetensors-") || n.starts_with("consolidated-"))
                    && n.ends_with(".safetensors")
            })
        })
        .collect();
    shards.sort();
    if shards.is_empty() {
        bail!(
            "No safetensor files found in {}. Expected model.safetensors*, \
             consolidated.safetensors*, or consolidated-*-of-*.safetensors",
            model_dir.display()
        );
    }
    Ok((shards, None))
}

/// Parse the safetensors header of an open file. Tensor offsets in the header
/// are relative to the start of the data section; we convert to absolute file
/// offsets up-front so downstream callers only need the fd.
pub(super) fn parse_header(file: &mut File) -> Result<Vec<TensorMeta>> {
    let meta = file.metadata()?;
    anyhow::ensure!(
        meta.is_file(),
        "refusing to parse safetensor header from non-regular file"
    );
    let file_len = meta.len();
    let mut size_buf = [0u8; 8];
    file.read_exact(&mut size_buf)?;
    let header_size_u64 = u64::from_le_bytes(size_buf);
    let header_size = usize::try_from(header_size_u64)
        .with_context(|| format!("safetensor header size {header_size_u64} overflows usize"))?;
    if header_size > 64 * 1024 * 1024 {
        bail!("safetensor header too large ({} bytes)", header_size);
    }
    let data_start = 8u64
        .checked_add(header_size_u64)
        .ok_or_else(|| anyhow::anyhow!("safetensor header offset overflows u64"))?;
    anyhow::ensure!(
        data_start <= file_len,
        "safetensor header extent {data_start} exceeds file length {file_len}"
    );
    let mut header_buf = vec![0u8; header_size];
    file.read_exact(&mut header_buf)?;

    let json: Value = serde_json::from_slice(&header_buf)?;
    let obj = json
        .as_object()
        .context("invalid safetensor header (not an object)")?;

    let mut out = Vec::with_capacity(obj.len());
    for (name, info) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = info
            .get("dtype")
            .and_then(Value::as_str)
            .with_context(|| format!("tensor '{name}' missing string dtype"))?;
        let dtype = match dtype_str {
            "F32" => WeightDtype::FP32,
            "BF16" => WeightDtype::BF16,
            "U8" => WeightDtype::UInt8,
            "I64" => WeightDtype::Int64,
            "F8_E4M3" => WeightDtype::FP8E4M3,
            // UE8M0 block scales (DeepSeek-V4.1's FP8 weights, as the plain loader).
            "F8_E8M0" => WeightDtype::FP8E8M0,
            // A 1-byte raw container: DeepSeek-V4.1's DSpark (mtp.*) experts ship 4-bit-packed
            // weights as I8. Signedness is irrelevant to packed FP4 (nibbles are extracted by bit
            // ops), so it stages as UInt8, as in the D lineage's fast loader.
            "I8" => WeightDtype::UInt8,
            // Raw 4-byte container (`Q4-DSpark-16` `sub_ids` I32 sub-vocab map).
            "I32" => WeightDtype::FP32,
            other => bail!("Unsupported safetensors dtype '{other}' for tensor {name}"),
        };
        let shape_arr = info
            .get("shape")
            .and_then(Value::as_array)
            .with_context(|| format!("tensor '{name}' missing shape array"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            let d = dim
                .as_u64()
                .with_context(|| format!("tensor '{name}' has non-integer shape element {dim}"))?;
            let d = usize::try_from(d)
                .with_context(|| format!("tensor '{name}' shape dimension {d} overflows usize"))?;
            shape.push(d);
        }
        let offsets = info["data_offsets"]
            .as_array()
            .context("tensor missing data_offsets")?;
        if offsets.len() != 2 {
            bail!(
                "tensor '{name}' has malformed data_offsets length {} (expected 2)",
                offsets.len()
            );
        }
        let rel_start = offsets[0].as_u64().context("bad data_offsets[0]")?;
        let rel_end = offsets[1].as_u64().context("bad data_offsets[1]")?;
        let raw_len = rel_end.checked_sub(rel_start).ok_or_else(|| {
            anyhow::anyhow!("tensor '{name}' has inverted data_offsets [{rel_start}, {rel_end}]")
        })?;
        let len = usize::try_from(raw_len)
            .with_context(|| format!("tensor '{name}' byte length {raw_len} overflows usize"))?;
        let num_elements = shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .with_context(|| format!("tensor '{name}' shape product overflows usize"))
        })?;
        let expected_len = num_elements
            .checked_mul(dtype.byte_size())
            .with_context(|| format!("tensor '{name}' logical byte size overflows usize"))?;
        anyhow::ensure!(
            expected_len == len,
            "tensor '{name}' byte length mismatch: data_offsets spans {len} bytes but shape {shape:?} ({dtype:?}) requires {expected_len} bytes"
        );
        let abs_offset = data_start
            .checked_add(rel_start)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' start offset overflows u64"))?;
        let abs_end = data_start
            .checked_add(rel_end)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' end offset overflows u64"))?;
        anyhow::ensure!(
            abs_end <= file_len,
            "tensor '{name}' data range [{abs_offset}, {abs_end}) exceeds file length {file_len}"
        );
        out.push(TensorMeta {
            name: name.clone(),
            dtype,
            shape,
            abs_offset,
            len,
        });
    }
    // Sort by offset so the reader does sequential disk access and validate
    // pairwise disjointness across all tensor payload spans.
    out.sort_by_key(|t| (t.abs_offset, t.len));
    let mut prev_end = data_start;
    for meta in &out {
        let end = meta
            .abs_offset
            .checked_add(meta.len as u64)
            .ok_or_else(|| anyhow::anyhow!("tensor '{}' end offset overflows u64", meta.name))?;
        anyhow::ensure!(
            meta.abs_offset >= prev_end,
            "tensor '{}' data range [{}, {end}) overlaps previous tensor ending at {prev_end}",
            meta.name,
            meta.abs_offset,
        );
        prev_end = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    fn write_raw_safetensors(header: serde_json::Value, payload: &[u8]) -> File {
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let path = std::env::temp_dir().join(format!(
            "atlas-fast-header-test-{}-{}.safetensors",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(payload).unwrap();
        file.flush().unwrap();
        std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(0)).unwrap();
        file
    }

    #[test]
    fn parse_header_rejects_missing_dtype_bad_shape_length_mismatch_oob_and_overlap() {
        // 1. Missing dtype must be rejected (never silently defaulted to BF16).
        let mut f = write_raw_safetensors(
            serde_json::json!({ "w": { "shape": [2], "data_offsets": [0, 4] } }),
            &[0u8; 4],
        );
        assert!(parse_header(&mut f).is_err());

        // 2. Non-u64 shape element must be rejected (never silently dropped).
        let mut f = write_raw_safetensors(
            serde_json::json!({ "w": { "dtype": "BF16", "shape": [2, "bad"], "data_offsets": [0, 4] } }),
            &[0u8; 4],
        );
        assert!(parse_header(&mut f).is_err());

        // 3. Shape * dtype != data_offsets span (P0-04 GPU OOB witness).
        let mut f = write_raw_safetensors(
            serde_json::json!({
                "model.embed_tokens.weight": {
                    "dtype": "BF16",
                    "shape": [151936, 4096],
                    "data_offsets": [0, 4]
                }
            }),
            &[0u8; 4],
        );
        assert!(parse_header(&mut f).is_err());

        // 4. Shape product overflow ([usize::MAX, 2]).
        let mut f = write_raw_safetensors(
            serde_json::json!({
                "w": { "dtype": "BF16", "shape": [usize::MAX, 2], "data_offsets": [0, 4] }
            }),
            &[0u8; 4],
        );
        assert!(parse_header(&mut f).is_err());

        // 5. Payload end exceeds actual file length.
        let mut f = write_raw_safetensors(
            serde_json::json!({ "w": { "dtype": "U8", "shape": [16], "data_offsets": [0, 16] } }),
            &[0u8; 4],
        );
        assert!(parse_header(&mut f).is_err());

        // 6. Overlapping tensor spans.
        let mut f = write_raw_safetensors(
            serde_json::json!({
                "a": { "dtype": "U8", "shape": [8], "data_offsets": [0, 8] },
                "b": { "dtype": "U8", "shape": [8], "data_offsets": [4, 12] }
            }),
            &[0u8; 12],
        );
        assert!(parse_header(&mut f).is_err());

        // 7. Valid disjoint tensors succeed.
        let mut f = write_raw_safetensors(
            serde_json::json!({
                "a": { "dtype": "U8", "shape": [4], "data_offsets": [0, 4] },
                "b": { "dtype": "BF16", "shape": [2, 2], "data_offsets": [4, 12] }
            }),
            &[0u8; 12],
        );
        let parsed = parse_header(&mut f).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].name, "a");
        assert_eq!(parsed[1].name, "b");
    }
}
