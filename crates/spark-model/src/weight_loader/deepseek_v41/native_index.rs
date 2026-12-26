// SPDX-License-Identifier: AGPL-3.0-only

//! Where every routed expert of the PUBLISHED DeepSeek-V4.1-Flash checkpoint sits on disk.
//!
//! The released shards carry `layers.L.ffn.experts.E.{w1,w2,w3}.{weight,scale}`: packed e2m1
//! weights with one power-of-two scale per 32 weights of a row (the drafter's
//! [`super::mtp::Fp4Linear`]). In every released shard an expert's three weights are one contiguous
//! run and its three scales another, so an expert is two reads. This module only reads safetensors
//! headers; the payload is read on demand by [`super::native_arena`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value};

/// Routed experts per layer.
pub const EXPERTS: usize = 384;
const HIDDEN: usize = 5120;
const INTER: usize = 2304;
/// Bytes of an expert's three weights: `2 * 2304 * 2560 + 5120 * 1152`.
pub const WEIGHT_BYTES: usize = 3 * HIDDEN * INTER / 2;
/// Bytes of an expert's three scales.
pub const SCALE_BYTES: usize = 3 * HIDDEN * INTER / 32;

const INDEX_FILE: &str = "model.safetensors.index.json";
const PROBE: &str = "layers.0.ffn.experts.0.w1.weight";
/// The safetensors format's own cap on a header.
const MAX_HEADER_BYTES: u64 = 100_000_000;
/// The order the kernels take an expert's addresses in: `{w1, s1, w3, s3, w2, s2}`.
const PARTS: [(&str, usize, usize); 3] = [
    ("w1", INTER, HIDDEN),
    ("w3", INTER, HIDDEN),
    ("w2", HIDDEN, INTER),
];

/// One expert's two byte runs, and where each tensor starts inside its run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertExtent {
    /// Index into [`NativeExpertIndex::files`].
    pub file: u32,
    /// Absolute file offset of the [`WEIGHT_BYTES`] run.
    pub weights: u64,
    /// Absolute file offset of the [`SCALE_BYTES`] run.
    pub scales: u64,
    /// Offsets of `{w1, w3, w2}` inside the weight run.
    pub weight_at: [u32; 3],
    /// Offsets of `{w1, w3, w2}` inside the scale run.
    pub scale_at: [u32; 3],
}

/// Extents of all `layers * 384` routed experts.
pub struct NativeExpertIndex {
    pub files: Vec<PathBuf>,
    extents: Vec<ExpertExtent>,
}

fn is_routed_expert(name: &str) -> bool {
    name.starts_with("layers.") && name.contains(".ffn.experts.")
}

fn read_weight_map(model_dir: &Path) -> Result<Map<String, Value>> {
    let path = model_dir.join(INDEX_FILE);
    let raw = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let mut index: Value =
        serde_json::from_slice(&raw).with_context(|| format!("parsing {}", path.display()))?;
    match index.get_mut("weight_map").map(Value::take) {
        Some(Value::Object(map)) => Ok(map),
        _ => bail!("{}: no `weight_map` object", path.display()),
    }
}

/// Whether `model_dir` is a checkpoint whose routed experts must be served from its own shards:
/// it carries them, and no converted expert pack is present to take precedence.
#[must_use]
pub fn serves_native_experts(model_dir: &Path) -> bool {
    let has_pack = [
        super::fq15_moe::FQ15_PACK_SUBDIR,
        super::fq4_arena::FQ4_PACK_SUBDIR,
        "k154-cb3",
    ]
    .iter()
    .any(|sub| model_dir.join(sub).join("manifest.json").is_file());
    !has_pack && read_weight_map(model_dir).is_ok_and(|map| map.contains_key(PROBE))
}

/// Parse one shard's header: absolute payload base and the tensor table.
fn read_header(path: &Path) -> Result<(u64, Map<String, Value>)> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)
        .with_context(|| format!("reading the header length of {}", path.display()))?;
    let len = u64::from_le_bytes(len);
    ensure!(
        (2..=MAX_HEADER_BYTES).contains(&len),
        "{}: safetensors header of {len} bytes",
        path.display()
    );
    let mut raw = vec![0u8; len as usize];
    file.read_exact(&mut raw)
        .with_context(|| format!("reading the header of {}", path.display()))?;
    let table = serde_json::from_slice(&raw)
        .with_context(|| format!("parsing the header of {}", path.display()))?;
    Ok((8 + len, table))
}

/// `[start, end)` of `name` in the payload, after checking its dtype and shape.
fn span(
    table: &Map<String, Value>,
    name: &str,
    dtype: &str,
    shape: [usize; 2],
) -> Result<(u64, u64)> {
    let t = table
        .get(name)
        .with_context(|| format!("{name}: not in the shard the index names"))?;
    ensure!(
        t["dtype"].as_str() == Some(dtype),
        "{name}: expected {dtype}, got {}",
        t["dtype"]
    );
    let got: Vec<u64> = t["shape"]
        .as_array()
        .map(|s| s.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    ensure!(
        got == [shape[0] as u64, shape[1] as u64],
        "{name}: expected shape {shape:?}, got {got:?}"
    );
    let (Some(a), Some(b)) = (t["data_offsets"][0].as_u64(), t["data_offsets"][1].as_u64()) else {
        bail!("{name}: malformed data_offsets");
    };
    ensure!(
        b.checked_sub(a) == Some((shape[0] * shape[1]) as u64),
        "{name}: {a}..{b} does not hold {shape:?} bytes"
    );
    Ok((a, b))
}

/// The start of the run three spans form, and each span's offset in it.
fn contiguous(spans: [(u64, u64); 3], total: usize, what: &str) -> Result<(u64, [u32; 3])> {
    let start = spans[0].0.min(spans[1].0).min(spans[2].0);
    let end = spans[0].1.max(spans[1].1).max(spans[2].1);
    ensure!(
        end - start == total as u64,
        "{what} are not contiguous in the shard ({start}..{end}, expected {total} bytes): this is \
         not the published shard layout. Re-download the checkpoint instead of re-sharding it."
    );
    Ok((start, spans.map(|(a, _)| (a - start) as u32)))
}

fn extent(
    table: &Map<String, Value>,
    base: u64,
    file: u32,
    layer: usize,
    e: usize,
) -> Result<ExpertExtent> {
    let p = format!("layers.{layer}.ffn.experts.{e}");
    let mut weights = [(0, 0); 3];
    let mut scales = [(0, 0); 3];
    for (i, (part, n, k)) in PARTS.into_iter().enumerate() {
        weights[i] = span(table, &format!("{p}.{part}.weight"), "I8", [n, k / 2])?;
        scales[i] = span(table, &format!("{p}.{part}.scale"), "F8_E8M0", [n, k / 32])?;
    }
    let (w0, weight_at) = contiguous(weights, WEIGHT_BYTES, &format!("{p}: weights"))?;
    let (s0, scale_at) = contiguous(scales, SCALE_BYTES, &format!("{p}: scales"))?;
    let ext = ExpertExtent {
        file,
        weights: base + w0,
        scales: base + s0,
        weight_at,
        scale_at,
    };
    // The kernels load weights eight bytes at a time from wherever the page offset puts them.
    ensure!(
        ext.weights.is_multiple_of(8) && ext.weight_at.iter().all(|o| o.is_multiple_of(8)),
        "{p}: weights at file offset {} are not 8-byte aligned",
        ext.weights
    );
    Ok(ext)
}

impl NativeExpertIndex {
    /// Index `layers` layers of routed experts, checking every tensor's dtype, shape and place.
    pub fn open(model_dir: &Path, layers: usize) -> Result<Self> {
        Self::open_first(model_dir, layers, EXPERTS)
    }

    /// The first `experts` experts of layer 0, for tests on a small checkpoint.
    #[cfg(test)]
    pub fn open_partial(model_dir: &Path, experts: usize) -> Result<Self> {
        Self::open_first(model_dir, 1, experts)
    }

    fn open_first(model_dir: &Path, layers: usize, experts: usize) -> Result<Self> {
        let map = read_weight_map(model_dir)?;
        let mut shards = BTreeSet::new();
        for (name, shard) in &map {
            if is_routed_expert(name) {
                let shard = shard
                    .as_str()
                    .with_context(|| format!("{INDEX_FILE}: {name} names no shard"))?;
                ensure!(
                    Path::new(shard).components().count() == 1,
                    "{INDEX_FILE}: {name} is in {shard:?}, outside the checkpoint directory"
                );
                shards.insert(shard);
            }
        }
        let mut files = Vec::with_capacity(shards.len());
        let mut headers = BTreeMap::new();
        for shard in shards {
            let path = model_dir.join(shard);
            headers.insert(shard, (files.len() as u32, read_header(&path)?));
            files.push(path);
        }
        let mut extents = Vec::with_capacity(layers * experts);
        for layer in 0..layers {
            for e in 0..experts {
                let name = format!("layers.{layer}.ffn.experts.{e}.w1.weight");
                let (file, (base, table)) = map
                    .get(&name)
                    .and_then(Value::as_str)
                    .and_then(|shard| headers.get(shard))
                    .with_context(|| format!("{INDEX_FILE}: no {name}"))?;
                extents.push(extent(table, *base, *file, layer, e)?);
            }
        }
        Ok(Self { files, extents })
    }

    pub fn len(&self) -> usize {
        self.extents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.extents.is_empty()
    }

    /// Extent of a flat expert id (`layer * 384 + expert`).
    pub fn extent(&self, id: usize) -> Result<&ExpertExtent> {
        self.extents
            .get(id)
            .with_context(|| format!("routed expert {id} of {}", self.extents.len()))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::io::Write;

    /// A one-layer checkpoint in the published layout. `pad` shifts the payload so its offset
    /// modulo 16 can be 0 or 8, as in the released shards. Payload bytes are a function of
    /// position, so a read of the wrong place is visible.
    pub fn write_checkpoint(dir: &Path, experts: usize, pad: usize, swap_scales: bool) {
        let (mut table, mut weight_map, mut at) = (Map::new(), Map::new(), 0u64);
        let mut push = |name: String, dtype: &str, n: usize, k: usize, at: &mut u64| {
            let len = (n * k) as u64;
            table.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": [n, k], "data_offsets": [*at, *at + len]}),
            );
            weight_map.insert(name, Value::from("m-1.safetensors"));
            *at += len;
        };
        for e in 0..experts {
            let p = format!("layers.0.ffn.experts.{e}");
            for (w, n, k) in [("w1", 2304, 2560), ("w2", 5120, 1152), ("w3", 2304, 2560)] {
                push(format!("{p}.{w}.weight"), "I8", n, k, &mut at);
            }
        }
        for e in 0..experts {
            let p = format!("layers.0.ffn.experts.{e}");
            let mut s = [("w1", 2304, 160), ("w2", 5120, 72), ("w3", 2304, 160)];
            if swap_scales {
                s.swap(0, 1);
            }
            for (w, n, k) in s {
                push(format!("{p}.{w}.scale"), "F8_E8M0", n, k, &mut at);
            }
        }
        let mut header = serde_json::to_vec(&table).unwrap();
        while !(8 + header.len()).is_multiple_of(16) {
            header.push(b' ');
        }
        header.extend(std::iter::repeat_n(b' ', pad));
        let mut f = File::create(dir.join("m-1.safetensors")).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        let payload: Vec<u8> = (0..at).map(payload_byte).collect();
        f.write_all(&payload).unwrap();
        let index = serde_json::json!({ "weight_map": weight_map });
        std::fs::write(dir.join(INDEX_FILE), index.to_string()).unwrap();
    }

    pub fn payload_byte(at: u64) -> u8 {
        (at.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
    }

    pub fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("flux-native-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn extents_follow_the_shard_and_a_pack_takes_precedence() {
        let dir = scratch_dir("index");
        write_checkpoint(&dir, 3, 8, false);
        assert!(serves_native_experts(&dir));
        let index = NativeExpertIndex::open_partial(&dir, 3).unwrap();
        assert_eq!(index.len(), 3);
        let (a, b) = (index.extent(0).unwrap(), index.extent(1).unwrap());
        assert_eq!(
            a.weights % 16,
            8,
            "the fixture reproduces the 8 (mod 16) shards"
        );
        assert_eq!(b.weights - a.weights, WEIGHT_BYTES as u64);
        assert_eq!(b.scales - a.scales, SCALE_BYTES as u64);
        // {w1, w3, w2} inside the on-disk order w1, w2, w3.
        assert_eq!(a.weight_at, [0, 2 * 5_898_240, 5_898_240]);
        assert_eq!(a.scale_at, [0, 2 * 368_640, 368_640]);
        assert!(index.extent(3).is_err());
        assert!(
            NativeExpertIndex::open(&dir, 1).is_err(),
            "381 experts are absent"
        );

        std::fs::create_dir_all(dir.join("k154-cb3")).unwrap();
        std::fs::write(dir.join("k154-cb3/manifest.json"), "{}").unwrap();
        assert!(!serves_native_experts(&dir));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_checkpoint_without_routed_experts_is_not_native() {
        let dir = scratch_dir("absent");
        assert!(!serves_native_experts(&dir), "no index at all");
        std::fs::write(
            dir.join(INDEX_FILE),
            r#"{"weight_map":{"embed.weight":"m-1.safetensors"}}"#,
        )
        .unwrap();
        assert!(!serves_native_experts(&dir));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn tensor_order_inside_a_run_is_read_not_assumed() {
        let dir = scratch_dir("order");
        write_checkpoint(&dir, 2, 0, true);
        let index = NativeExpertIndex::open_partial(&dir, 2).unwrap();
        assert_eq!(index.extent(1).unwrap().scale_at, [368_640, 2 * 368_640, 0]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn spans_that_do_not_form_one_run_are_refused() {
        assert!(contiguous([(0, 4), (4, 8), (8, 12)], 12, "x").is_ok());
        assert!(contiguous([(0, 4), (4, 8), (12, 16)], 12, "x").is_err());
    }
}
