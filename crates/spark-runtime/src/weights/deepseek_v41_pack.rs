// SPDX-License-Identifier: AGPL-3.0-only

//! Reader for the DeepSeek-V4.1 **K154-CB3 expert pack** shards.
//!
//! Pairs with [`atlas_core::config::ExpertPack`], which owns the 384 -> 154 -> 124 expert
//! mapping. This module owns only the bytes: given a layer and a 384-space routed expert
//! id, produce that expert's CB3 payload out of `k154-cb3/layers/layer-NN.safetensors`.
//!
//! ## The layout, which is not the obvious one
//! A shard is **twelve separate expert-major tensors**, not 154 contiguous expert blocks.
//! Each is `[154, rows, bytes_per_row]`, so one expert is twelve row-slices at twelve
//! distinct offsets. `bytes_per_expert` (14,454,784) is their SUM. Indexing an expert as
//! `slot * bytes_per_expert` lands mid-`s1`; see [`atlas_core::config::Cb3Tensor`].
//!
//! ## Host-reader scope
//! This module reads and validates packed CB3 shard bytes on the host; it does
//! not upload to the GPU or decode CB3 tiles. Device residency is owned by
//! `crates/spark-model/src/weight_loader/deepseek_v41/cb3_arena.rs`, and the
//! CUDA decode / MoE GEMM kernels live in `kernels/gb10/deepseek-v4.1/cb3/`.

use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use atlas_core::config::{CB3_TENSORS, Cb3Tensor, ExpertPack};
use memmap2::Mmap;

/// One expert's twelve packed CB3 byte ranges, borrowed from the mapped shard.
pub struct ExpertBytes<'a> {
    /// Indexed in [`CB3_TENSORS`] order.
    planes: [&'a [u8]; 12],
    expert_id: u32,
    slot: usize,
}

impl<'a> ExpertBytes<'a> {
    /// Packed bytes for one CB3 tensor of this expert.
    pub fn plane(&self, tensor: Cb3Tensor) -> &'a [u8] {
        let index = CB3_TENSORS
            .iter()
            .position(|candidate| *candidate == tensor)
            .expect("CB3_TENSORS is exhaustive over Cb3Tensor");
        self.planes[index]
    }

    /// The 384-space routed id this expert answers to.
    pub fn expert_id(&self) -> u32 {
        self.expert_id
    }

    /// Its slot within the layer's pack.
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Total packed bytes across all twelve planes. Equals the manifest's
    /// `bytes_per_expert`, which is asserted on construction.
    pub fn total_bytes(&self) -> usize {
        self.planes.iter().map(|plane| plane.len()).sum()
    }
}

/// Maximum safetensors JSON header length admitted for a CB3 layer shard (64 MiB).
const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// A memory-mapped CB3 layer shard.
///
/// Mapped rather than read: a shard is ~2.2 GB and a full pack is 83 GB, so reading an
/// expert must not pull in the layer. `Mmap` also leaves residency to the page cache
/// instead of this process.
pub struct LayerShard {
    map: Mmap,
    /// Byte offset of each tensor's data, in [`CB3_TENSORS`] order, relative to file start.
    plane_offsets: [usize; 12],
    /// Exclusive byte end of each tensor's data, in [`CB3_TENSORS`] order, relative to file start.
    plane_ends: [usize; 12],
    layer: usize,
}

impl LayerShard {
    /// Shard path for `layer` under a `k154-cb3` directory.
    pub fn path_for(pack_dir: &Path, layer: usize) -> PathBuf {
        pack_dir
            .join("layers")
            .join(format!("layer-{layer:02}.safetensors"))
    }

    /// Map and validate one layer shard against the parsed pack.
    pub fn open(pack_dir: &Path, layer: usize, pack: &ExpertPack) -> Result<Self> {
        let path = Self::path_for(pack_dir, layer);
        let file = File::open(&path)
            .with_context(|| format!("Failed to open CB3 shard {}", path.display()))?;
        ensure!(
            file.metadata()?.is_file(),
            "Refusing to mmap non-regular CB3 shard {}",
            path.display()
        );
        // SAFETY: `file.metadata()?.is_file()` confirmed a regular file; the shard is a
        // read-only artifact never written by this process and content-addressed by sha256.
        let map = unsafe { Mmap::map(&file) }
            .with_context(|| format!("Failed to mmap CB3 shard {}", path.display()))?;

        ensure!(
            map.len() >= 8,
            "CB3 shard {} is too short to hold a safetensors header",
            path.display()
        );
        let header_len_u64 = u64::from_le_bytes(map[..8].try_into().expect("8 bytes"));
        let header_len = usize::try_from(header_len_u64).with_context(|| {
            format!("CB3 shard {} header length overflows usize", path.display())
        })?;
        ensure!(
            header_len <= MAX_HEADER_BYTES,
            "CB3 shard {} header length {header_len} exceeds {MAX_HEADER_BYTES}-byte limit",
            path.display()
        );
        let data_start = 8usize
            .checked_add(header_len)
            .context("CB3 shard header length overflows")?;
        ensure!(
            data_start <= map.len(),
            "CB3 shard {} header runs past end of file",
            path.display()
        );
        let header: serde_json::Value = serde_json::from_slice(&map[8..data_start])
            .with_context(|| format!("CB3 shard {} header is not JSON", path.display()))?;

        let experts = pack.pack_experts();
        let mut plane_offsets = [0usize; 12];
        let mut plane_ends = [0usize; 12];
        let mut intervals: Vec<(usize, usize, &'static str)> = Vec::with_capacity(12);
        for (index, tensor) in CB3_TENSORS.iter().enumerate() {
            let entry = &header[tensor.name()];
            ensure!(
                !entry.is_null(),
                "CB3 shard for layer {layer} is missing tensor {}",
                tensor.name()
            );
            let dtype = entry
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .with_context(|| {
                    format!("CB3 layer {layer} tensor {} missing dtype", tensor.name())
                })?;
            ensure!(
                matches!(dtype, "U8" | "I8"),
                "CB3 layer {layer} tensor {} has unexpected dtype '{dtype}' (expected 1-byte U8/I8)",
                tensor.name()
            );

            // Shape must be [experts, rows, bytes_per_row] exactly. A mismatch means the
            // stride table and the file disagree, and every offset below would be wrong.
            let shape: Vec<u64> = entry["shape"]
                .as_array()
                .with_context(|| format!("tensor {} has no shape", tensor.name()))?
                .iter()
                .map(|value| value.as_u64().context("shape entry is not an integer"))
                .collect::<Result<_>>()?;
            let (rows, bytes_per_row) = tensor.shape();
            ensure!(
                shape == vec![experts as u64, rows as u64, bytes_per_row as u64],
                "CB3 layer {layer} tensor {} has shape {:?}, expected [{experts}, {rows}, {bytes_per_row}]",
                tensor.name(),
                shape
            );

            let offsets = entry["data_offsets"]
                .as_array()
                .with_context(|| format!("tensor {} has no data_offsets", tensor.name()))?;
            ensure!(offsets.len() == 2, "data_offsets must be a pair");
            let begin = usize::try_from(offsets[0].as_u64().context("data_offset start")?)
                .context("CB3 data_offset start overflows usize")?;
            let end = usize::try_from(offsets[1].as_u64().context("data_offset end")?)
                .context("CB3 data_offset end overflows usize")?;
            let span = end
                .checked_sub(begin)
                .context("CB3 data_offsets are not ascending")?;
            let expected_span = experts
                .checked_mul(usize::try_from(tensor.bytes_per_expert()).context("stride overflow")?)
                .context("CB3 expected span overflows usize")?;
            ensure!(
                span == expected_span,
                "CB3 layer {layer} tensor {} spans {span} bytes, expected {} x {}",
                tensor.name(),
                experts,
                tensor.bytes_per_expert()
            );
            let abs_begin = data_start
                .checked_add(begin)
                .context("CB3 tensor start overflows")?;
            let abs_end = data_start
                .checked_add(end)
                .context("CB3 tensor extent overflows")?;
            ensure!(
                abs_end <= map.len(),
                "CB3 layer {layer} tensor {} runs past end of shard",
                tensor.name()
            );
            plane_offsets[index] = abs_begin;
            plane_ends[index] = abs_end;
            intervals.push((abs_begin, abs_end, tensor.name()));
        }
        intervals.sort_unstable_by_key(|&(start, end, _)| (start, end));
        for pair in intervals.windows(2) {
            let (prev_start, prev_end, prev_name) = pair[0];
            let (next_start, next_end, next_name) = pair[1];
            ensure!(
                next_start >= prev_end,
                "CB3 layer {layer} tensor {next_name} [{next_start}, {next_end}) overlaps {prev_name} [{prev_start}, {prev_end})"
            );
        }

        Ok(Self {
            map,
            plane_offsets,
            plane_ends,
            layer,
        })
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    /// Borrow one expert's twelve packed planes, addressed by its **384-space routed id**.
    ///
    /// Resolution goes through [`ExpertPack::slot_of`], so an id that is not resident is a
    /// hard error here too — never a modulo, never a clamp. Callers on a routing path
    /// should consult `ExpertPack::routing_mask` before top-k so this cannot be reached.
    pub fn expert(&self, pack: &ExpertPack, expert_id: u32) -> Result<ExpertBytes<'_>> {
        let slot = pack.slot_of(self.layer, expert_id)?;
        self.expert_by_slot(pack, slot, expert_id)
    }

    fn expert_by_slot(
        &self,
        pack: &ExpertPack,
        slot: usize,
        expert_id: u32,
    ) -> Result<ExpertBytes<'_>> {
        let mut planes: [&[u8]; 12] = [&[]; 12];
        for (index, tensor) in CB3_TENSORS.iter().enumerate() {
            let stride = tensor.bytes_per_expert() as usize;
            // The row slice for THIS expert inside THIS tensor. There is no single offset
            // for "expert i" in the shard; there are twelve, and this is one of them.
            let begin = self.plane_offsets[index]
                .checked_add(
                    slot.checked_mul(stride)
                        .context("CB3 expert slot offset overflow")?,
                )
                .context("CB3 expert slot offset overflow")?;
            let end = begin
                .checked_add(stride)
                .context("CB3 expert slot end overflow")?;
            if end > self.plane_ends[index] {
                bail!(
                    "CB3 layer {} tensor {} slot {slot} runs past end of plane",
                    self.layer,
                    tensor.name()
                );
            }
            planes[index] = &self.map[begin..end];
        }

        let bytes = ExpertBytes {
            planes,
            expert_id,
            slot,
        };
        // The twelve planes must account for exactly one expert, as the manifest declares.
        ensure!(
            bytes.total_bytes() as u64 == pack.bytes_per_expert(),
            "CB3 expert {expert_id} assembled {} bytes, manifest says {}",
            bytes.total_bytes(),
            pack.bytes_per_expert()
        );
        Ok(bytes)
    }

    /// One CONTIGUOUS byte span covering slots `0..count` of a single plane.
    ///
    /// ## Why this exists
    /// Uploading the arena expert-by-expert issues `packed_keep * 12` copies per layer —
    /// 1488 at the served keep of 124, 59,520 across the model. Measured, that path ran at
    /// 0.24-0.43 GB/s end-to-end, which extrapolates to ~28 minutes of load at full scale.
    /// The per-copy overhead dominates; the bytes are not the problem.
    ///
    /// Each plane is expert-major (`[experts, rows, bytes_per_row]`), so the RESIDENT
    /// PREFIX — slots `0..packed_keep` — is one contiguous run inside it. That makes the
    /// whole plane uploadable in ONE copy, turning 1488 copies per layer into 12.
    ///
    /// ## What this does NOT change
    /// The twelve-planes fact still holds: one expert still lives at twelve distinct
    /// offsets, and there is still no single "offset of expert i". This spans ONE plane
    /// across many experts, which is the opposite axis and the reason it is contiguous at
    /// all. `slot * bytes_per_expert` remains wrong and remains unavailable.
    pub fn plane_span(&self, tensor: Cb3Tensor, count: usize) -> Result<&[u8]> {
        let index = CB3_TENSORS
            .iter()
            .position(|candidate| *candidate == tensor)
            .expect("CB3_TENSORS is exhaustive over Cb3Tensor");
        let stride = tensor.bytes_per_expert() as usize;
        let begin = self.plane_offsets[index];
        let end = begin
            .checked_add(
                stride
                    .checked_mul(count)
                    .context("CB3 plane span overflow")?,
            )
            .context("CB3 plane span overflow")?;
        ensure!(
            end <= self.plane_ends[index],
            "CB3 layer {} tensor {} span of {count} slots runs past end of plane",
            self.layer,
            tensor.name()
        );
        Ok(&self.map[begin..end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_core::config::SERVED_PACKED_KEEP;

    const MODEL_DIR_ENV: &str = "FLUX_TEST_DSV41_MODEL_DIR";

    fn pack_dir() -> Option<std::path::PathBuf> {
        let model_dir = std::env::var(MODEL_DIR_ENV).ok()?;
        let dir = Path::new(&model_dir).join("k154-cb3");
        dir.join("manifest.json").is_file().then_some(dir)
    }

    /// Load the shipped pack, or skip when `FLUX_TEST_DSV41_MODEL_DIR` is absent.
    fn load_pack(keep: usize) -> Option<(std::path::PathBuf, ExpertPack)> {
        let dir = pack_dir()?;
        let manifest = std::fs::read_to_string(dir.join("manifest.json")).ok()?;
        Some((
            dir,
            ExpertPack::parse(&manifest, keep).expect("shipped manifest must parse"),
        ))
    }

    /// Reads REAL CB3 bytes out of a REAL shard. This is the first point in the Rust port
    /// where checkpoint expert payload is actually touched.
    #[test]
    fn reads_real_cb3_expert_bytes_from_the_shipped_shard() {
        let Some((pack_dir, pack)) = load_pack(SERVED_PACKED_KEEP) else {
            eprintln!("skipping: {MODEL_DIR_ENV}/k154-cb3 not present");
            return;
        };
        let shard = LayerShard::open(&pack_dir, 0, &pack).expect("layer 0 must map");

        let resident = pack.resident_ids(0).unwrap().to_vec();
        let first = resident[0];
        let bytes = shard
            .expert(&pack, first)
            .expect("resident expert must resolve");

        assert_eq!(bytes.slot(), 0, "first resident id occupies slot 0");
        assert_eq!(bytes.expert_id(), first);
        assert_eq!(bytes.total_bytes() as u64, pack.bytes_per_expert());

        // Every plane has exactly its declared per-expert stride.
        for tensor in CB3_TENSORS {
            assert_eq!(
                bytes.plane(tensor).len() as u64,
                tensor.bytes_per_expert(),
                "plane {} wrong length",
                tensor.name()
            );
        }

        // The payload must not be trivially empty -- a wrong offset into a sparse region
        // could yield all zeros and still have the right LENGTH, so check content too.
        let w1_lo = bytes.plane(Cb3Tensor::W1Lo);
        assert!(
            w1_lo.iter().any(|byte| *byte != 0),
            "w1_lo payload is entirely zero, which suggests a bad offset"
        );
    }

    /// Distinct experts must yield DISTINCT bytes.
    ///
    /// This is the test that would catch a stride error that preserved lengths: if the
    /// per-expert stride were wrong, neighbouring slots would overlap and could compare
    /// equal. Length checks alone cannot see that.
    #[test]
    fn distinct_slots_yield_distinct_payloads() {
        let Some((pack_dir, pack)) = load_pack(SERVED_PACKED_KEEP) else {
            eprintln!("skipping: {MODEL_DIR_ENV}/k154-cb3 not present");
            return;
        };
        let shard = LayerShard::open(&pack_dir, 0, &pack).expect("layer 0 must map");
        let resident = pack.resident_ids(0).unwrap().to_vec();

        let a = shard.expert(&pack, resident[0]).unwrap();
        let b = shard.expert(&pack, resident[1]).unwrap();
        assert_ne!(
            a.plane(Cb3Tensor::W1Lo),
            b.plane(Cb3Tensor::W1Lo),
            "adjacent experts share bytes; the per-expert stride is wrong"
        );

        // And the last resident slot is reachable -- an off-by-one in the stride would run
        // past the tensor and fail here rather than silently aliasing.
        let last = *resident.last().unwrap();
        let tail = shard
            .expert(&pack, last)
            .expect("last resident expert must resolve");
        assert_eq!(tail.slot(), SERVED_PACKED_KEEP - 1);
    }

    /// A non-resident id is a hard error at the READER too, not only in the mapping.
    #[test]
    fn non_resident_expert_is_refused_by_the_reader() {
        let Some((pack_dir, pack)) = load_pack(SERVED_PACKED_KEEP) else {
            eprintln!("skipping: {MODEL_DIR_ENV}/k154-cb3 not present");
            return;
        };
        let shard = LayerShard::open(&pack_dir, 0, &pack).expect("layer 0 must map");

        let resident = pack.resident_ids(0).unwrap().to_vec();
        let absent = (0..384u32)
            .find(|id| !resident.contains(id))
            .expect("some id is outside a 124-of-384 selection");
        assert!(shard.expert(&pack, absent).is_err());

        // An id in the PACK but outside packed_keep is also refused -- the bytes exist on
        // disk, which is exactly why this must not silently succeed.
        let (_, full) = load_pack(atlas_core::config::PACK_EXPERTS).unwrap();
        let in_pack_not_served = full.resident_ids(0).unwrap()[SERVED_PACKED_KEEP];
        assert!(shard.expert(&pack, in_pack_not_served).is_err());
    }

    /// The per-layer mapping is real: the SAME routed id lands on different slots in
    /// different layers, and a layer that does not hold it refuses.
    #[test]
    fn the_same_expert_id_maps_differently_per_layer() {
        let Some((_, pack)) = load_pack(atlas_core::config::PACK_EXPERTS) else {
            eprintln!("skipping: {MODEL_DIR_ENV}/k154-cb3 not present");
            return;
        };
        let mut differing = 0;
        for layer in 1..pack.num_layers() {
            let id = pack.resident_ids(0).unwrap()[0];
            match (pack.slot_of(0, id), pack.slot_of(layer, id)) {
                (Ok(a), Ok(b)) if a != b => differing += 1,
                (Ok(_), Err(_)) => differing += 1,
                _ => {}
            }
        }
        assert!(
            differing > 0,
            "a routed id must not occupy the same slot in every layer"
        );
    }

    fn synthetic_pack() -> ExpertPack {
        let keep = atlas_core::config::PACK_EXPERTS;
        let routed = atlas_core::config::ROUTED_EXPERTS;
        let bytes_per_expert: u64 = CB3_TENSORS.iter().map(|t| t.bytes_per_expert()).sum();
        let ids: Vec<u32> = (0..keep).map(|slot| ((slot * 7) % routed) as u32).collect();
        let ids_json = serde_json::to_string(&ids).unwrap();
        let manifest = format!(
            r#"{{"format":"dsv41-cb3-expert-pack","layers":1,
                "experts_per_layer":{routed},"experts_kept_per_layer":{keep},
                "bytes_per_expert":{bytes_per_expert},"shards":[
                    {{"layer":0,"expert_ids":{ids_json},"slot_order":{ids_json},
                      "tensor_bytes":{}}}
                ]}}"#,
            bytes_per_expert * keep as u64
        );
        ExpertPack::parse(&manifest, keep).expect("synthetic CB3 manifest parses")
    }

    #[test]
    fn layer_shard_rejects_oversized_header_bad_dtype_overlap_and_cross_plane_span() {
        use std::io::Write;
        let pack = synthetic_pack();
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "atlas-cb3-shard-test-{}-{unique}",
            std::process::id()
        ));
        let layers_dir = dir.join("layers");
        std::fs::create_dir_all(&layers_dir).unwrap();
        let shard_path = LayerShard::path_for(&dir, 0);

        // 1. Oversized header (> 64 MiB) is rejected immediately without allocating JSON DOM.
        {
            let mut file = File::create(&shard_path).unwrap();
            let oversized = (MAX_HEADER_BYTES as u64) + 1;
            file.write_all(&oversized.to_le_bytes()).unwrap();
        }
        let err = LayerShard::open(&dir, 0, &pack)
            .err()
            .expect("oversized header must fail");
        assert!(format!("{err:#}").contains("exceeds"), "{err:#}");

        // 2. Non-1-byte dtype is rejected.
        let experts = pack.pack_experts();
        let build_header = |dtype: &str, overlap_second: bool| -> (Vec<u8>, u64) {
            let mut map = serde_json::Map::new();
            let mut offset = 0u64;
            for (i, tensor) in CB3_TENSORS.iter().enumerate() {
                let (rows, bpr) = tensor.shape();
                let span = (experts as u64) * tensor.bytes_per_expert();
                let begin = if overlap_second && i == 1 {
                    offset.saturating_sub(16)
                } else {
                    offset
                };
                let end = begin + span;
                map.insert(
                    tensor.name().to_string(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": [experts as u64, rows as u64, bpr as u64],
                        "data_offsets": [begin, end]
                    }),
                );
                offset = offset.max(end);
            }
            (serde_json::to_vec(&map).unwrap(), offset)
        };

        {
            let (hdr, _) = build_header("F32", false);
            let mut file = File::create(&shard_path).unwrap();
            file.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
            file.write_all(&hdr).unwrap();
        }
        let err = LayerShard::open(&dir, 0, &pack)
            .err()
            .expect("F32 dtype must fail");
        assert!(format!("{err:#}").contains("unexpected dtype"), "{err:#}");

        // 3. Overlapping planes are rejected (sparse file uses zero disk blocks on Linux).
        {
            let (hdr, total_payload) = build_header("U8", true);
            let mut file = File::create(&shard_path).unwrap();
            file.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
            file.write_all(&hdr).unwrap();
            file.set_len(8 + hdr.len() as u64 + total_payload).unwrap();
        }
        let err = LayerShard::open(&dir, 0, &pack)
            .err()
            .expect("overlapping planes must fail");
        assert!(format!("{err:#}").contains("overlaps"), "{err:#}");

        // 4. Valid disjoint sparse shard opens, accepts count == experts, and rejects
        // count == experts + 1 even though end <= map.len() (would cross into plane 1).
        {
            let (hdr, total_payload) = build_header("U8", false);
            let mut file = File::create(&shard_path).unwrap();
            file.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
            file.write_all(&hdr).unwrap();
            file.set_len(8 + hdr.len() as u64 + total_payload).unwrap();
        }
        let shard = LayerShard::open(&dir, 0, &pack).expect("valid sparse shard opens");
        assert_eq!(
            shard.plane_span(CB3_TENSORS[0], experts).unwrap().len(),
            experts * CB3_TENSORS[0].bytes_per_expert() as usize
        );
        let err = shard
            .plane_span(CB3_TENSORS[0], experts + 1)
            .expect_err("cross-plane over-read must be rejected");
        assert!(format!("{err:#}").contains("past end of plane"), "{err:#}");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
