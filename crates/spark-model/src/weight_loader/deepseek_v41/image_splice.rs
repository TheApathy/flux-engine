// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 image input on the model side: the vision tower plus the
//! prompt-embedding splice (matching `merge_prompt_embeddings` in the external
//! Python reference engine).
//!
//! Python embeds the prompt with `ids.masked_fill(ids == IMAGE_PAD_ID,
//! IMAGE_SENTINEL_ID)`, then overwrites each image span with the tower output:
//! START, then per aligner row `w` IMAGE rows and a NEWLINE, then END. Here
//! that happens per prefill chunk, right after the token embedding:
//!   * a PAD position (129265) gets the SENTINEL (129264) embedding row;
//!   * a position inside a span gets that span's row.
//!
//! Spans are located from the token ids themselves: each run of sentinels is
//! consumed image by image, using the span lengths known from `encode`, so
//! two adjacent images with no pad between them still split correctly. The
//! mapping is by ABSOLUTE position, so a span that crosses a chunk boundary
//! is completed in the next chunk, and re-running a range (e.g. a replay
//! pass) reproduces the same rows.

use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightLoader;

use crate::layers::deepseek_vision::DeepSeekVisionEncoder;

pub const IMAGE_SENTINEL_ID: u32 = 129_264;
pub const IMAGE_PAD_ID: u32 = 129_265;

/// Slot roles within a span (matching `image_token_types` in the external Python reference).
const START: u8 = 0;
const IMAGE: u8 = 1;
const NEW_LINE: u8 = 2;
const END: u8 = 3;

/// `image_token_types(llm_h, llm_w)`.
pub fn span_types(llm_h: usize, llm_w: usize) -> Vec<u8> {
    let mut t = vec![START];
    for _ in 0..llm_h {
        t.extend(std::iter::repeat_n(IMAGE, llm_w));
        t.push(NEW_LINE);
    }
    t.push(END);
    t
}

/// One contiguous copy into the chunk's embedding rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpliceOp {
    /// Chunk row `row` <- the SENTINEL embedding.
    Pad { row: usize },
    /// Chunk rows `row..row+count` <- span `image`'s rows `slot..slot+count`.
    Span {
        row: usize,
        image: usize,
        slot: usize,
        count: usize,
    },
}

/// Plan the copies for chunk `[start, start + t)` of a prompt whose ids at
/// absolute positions `0..seen.len()` are `seen` (the chunk must be covered).
/// `span_lens[i]` is image i's span length. Errors if there are more image spans
/// than `span_lens.len()` or if a span is cut short by a subsequent non-sentinel
/// token; trailing truncation or unconsumed trailing images require an
/// end-of-prompt check.
pub fn plan_splice(
    seen: &[u32],
    span_lens: &[usize],
    start: usize,
    t: usize,
) -> Result<Vec<SpliceOp>> {
    ensure!(
        start + t <= seen.len(),
        "splice: chunk [{start}, {}) past the ids seen ({})",
        start + t,
        seen.len()
    );
    let mut ops = Vec::new();
    // walk from 0 so the image index and in-span offset are absolute
    let (mut image, mut slot) = (0usize, 0usize);
    let mut in_span = false;
    for (p, &id) in seen.iter().enumerate().take(start + t) {
        let in_chunk = p >= start;
        if id == IMAGE_SENTINEL_ID {
            if !in_span {
                ensure!(
                    image < span_lens.len(),
                    "more image spans in the prompt than images ({})",
                    span_lens.len()
                );
                in_span = true;
                slot = 0;
            }
            if in_chunk {
                let row = p - start;
                match ops.last_mut() {
                    Some(SpliceOp::Span {
                        row: r,
                        image: i,
                        slot: s,
                        count,
                    }) if *i == image && *r + *count == row && *s + *count == slot => *count += 1,
                    _ => ops.push(SpliceOp::Span {
                        row,
                        image,
                        slot,
                        count: 1,
                    }),
                }
            }
            slot += 1;
            if slot == span_lens[image] {
                in_span = false;
                image += 1;
            }
        } else {
            ensure!(!in_span, "image span {image} cut short at position {p}");
            if id == IMAGE_PAD_ID && in_chunk {
                ops.push(SpliceOp::Pad { row: p - start });
            }
        }
    }
    Ok(ops)
}

/// The per-chunk decision `splice` acts on. `None` = nothing to do: no image
/// was encoded for this request (the text-only path, which must stay
/// byte-identical, so it issues no GPU work at all). Image tokens without
/// encoded images are an error, never a silent no-op.
pub fn chunk_plan(
    span_lens: &[usize],
    seen: &mut Vec<u32>,
    ids: &[u32],
    start: usize,
) -> Result<Option<Vec<SpliceOp>>> {
    if span_lens.is_empty() {
        ensure!(
            !ids.iter()
                .any(|&i| i == IMAGE_SENTINEL_ID || i == IMAGE_PAD_ID),
            "image tokens in the prompt but no images were encoded"
        );
        return Ok(None);
    }
    // Record the ids by absolute position (a re-run range must agree).
    if start == seen.len() {
        seen.extend_from_slice(ids);
    } else {
        ensure!(
            start + ids.len() <= seen.len() && seen[start..start + ids.len()] == *ids,
            "splice: ids at [{start}, {}) disagree with the prompt seen so far",
            start + ids.len()
        );
    }
    plan_splice(seen, span_lens, start, ids.len()).map(Some)
}

struct Span {
    rows: DevicePtr,
    len: usize,
}

struct Request {
    spans: Vec<Span>,
    /// Prompt ids by absolute position, as far as prefill has seen them.
    seen: Vec<u32>,
}

/// Checkpoint specification for lazily loading the DeepSeek-V4.1 vision tower and aligner
/// weights (`~925.6 MiB`) on the first multimodal image request instead of at startup.
pub struct LazyVisionSpec {
    pub model_dir: PathBuf,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub patch_size: usize,
    pub downsample_ratio: usize,
    pub rope_theta: f64,
    pub max_image_tokens: usize,
    pub text_hidden: usize,
    pub shared_gpu: super::device_allocs::SharedGpu,
}

struct LoadedVision {
    encoder: DeepSeekVisionEncoder,
    /// START, NEWLINE, END rows (bf16, device).
    start_row: DevicePtr,
    newline_row: DevicePtr,
    end_row: DevicePtr,
    /// Device allocations loaded lazily from the checkpoint for `vision.*`/`aligner.*`/`image_*`.
    /// Empty in eager mode (where the caller's serving `WeightStore` owns them).
    _weight_allocs: super::device_allocs::DeviceAllocs,
}

enum VisionBacking {
    Eager(LoadedVision),
    Lazy {
        spec: LazyVisionSpec,
        loaded: Mutex<Option<LoadedVision>>,
    },
}

fn load_lazy_vision(spec: &LazyVisionSpec, gpu: &dyn GpuBackend) -> Result<LoadedVision> {
    let t0 = std::time::Instant::now();
    let store = {
        #[cfg(unix)]
        {
            let mut loader = spark_runtime::fast_weights::FastSafetensorsLoader::new()
                .with_name_prefixes([
                    "vision.".to_string(),
                    "aligner.".to_string(),
                    "image_start".to_string(),
                    "image_newline".to_string(),
                    "image_end".to_string(),
                ]);
            loader.extra_skip = Some(std::sync::Arc::new(|name: &str| {
                !super::is_vision_tensor(name)
            }));
            loader.load(&spec.model_dir, gpu, 0)?
        }
        #[cfg(not(unix))]
        {
            let mut loader = spark_runtime::weights::SafetensorsLoader::new();
            loader.extra_skip = Some(std::sync::Arc::new(|name: &str| {
                !super::is_vision_tensor(name)
            }));
            loader.load(&spec.model_dir, gpu, 0)?
        }
    };
    let mut weight_allocs = super::device_allocs::DeviceAllocs::owned(spec.shared_gpu.clone());
    let mut seen_ptrs = std::collections::HashSet::new();
    for name in store.names() {
        let tensor = store.get(name)?;
        if !tensor.ptr.is_null() && seen_ptrs.insert(tensor.ptr.0) {
            weight_allocs.adopt(tensor.ptr);
        }
    }
    let loaded_bytes = store.total_bytes();
    let encoder = DeepSeekVisionEncoder::load_v41(
        &store,
        spec.hidden_size,
        spec.intermediate_size,
        spec.num_attention_heads,
        spec.num_hidden_layers,
        spec.patch_size,
        spec.downsample_ratio,
        spec.rope_theta,
        spec.max_image_tokens,
        spec.text_hidden,
        gpu,
        Some(spec.shared_gpu.clone()),
    )?;
    let sp = encoder.image_special_embeddings();
    tracing::info!(
        "DeepSeek-V4.1 vision tower lazily loaded on first image request: {} tensors ({:.1} MiB) in {:.1} ms",
        store.len(),
        loaded_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(LoadedVision {
        encoder,
        start_row: sp[0],
        newline_row: sp[3],
        end_row: sp[4],
        _weight_allocs: weight_allocs,
    })
}

/// The V4.1 tower and the current request's encoded spans.
pub struct V41ImageSplice {
    /// Frees the current request's span buffers on drop (the encoder frees
    /// its own arena). None = never frees (non-owning callers).
    owner: Option<super::device_allocs::SharedGpu>,
    backing: VisionBacking,
    hidden: usize,
    req: Mutex<Request>,
}

impl V41ImageSplice {
    pub fn new(
        encoder: DeepSeekVisionEncoder,
        hidden: usize,
        owner: Option<super::device_allocs::SharedGpu>,
    ) -> Self {
        let sp = encoder.image_special_embeddings();
        Self {
            owner,
            backing: VisionBacking::Eager(LoadedVision {
                encoder,
                start_row: sp[0],
                newline_row: sp[3],
                end_row: sp[4],
                _weight_allocs: super::device_allocs::DeviceAllocs::unowned(),
            }),
            hidden,
            req: Mutex::new(Request {
                spans: Vec::new(),
                seen: Vec::new(),
            }),
        }
    }

    /// Construct a lazily backed image splice that allocates 0 GPU bytes until the first
    /// multimodal request arrives in [`Self::encode`].
    #[must_use]
    pub fn new_lazy(spec: LazyVisionSpec) -> Self {
        let hidden = spec.text_hidden;
        let owner = Some(spec.shared_gpu.clone());
        Self {
            owner,
            backing: VisionBacking::Lazy {
                spec,
                loaded: Mutex::new(None),
            },
            hidden,
            req: Mutex::new(Request {
                spans: Vec::new(),
                seen: Vec::new(),
            }),
        }
    }

    fn with_loaded<F, R>(&self, gpu: &dyn GpuBackend, f: F) -> Result<R>
    where
        F: FnOnce(&LoadedVision) -> Result<R>,
    {
        match &self.backing {
            VisionBacking::Eager(loaded) => f(loaded),
            VisionBacking::Lazy { spec, loaded } => {
                let mut guard = loaded.lock().expect("lazy vision lock");
                if guard.is_none() {
                    *guard = Some(load_lazy_vision(spec, gpu)?);
                }
                f(guard.as_ref().expect("lazy vision initialized"))
            }
        }
    }

    /// Free the previous request's spans and encode this request's images
    /// (`(bf16-valued patches, vit_h, vit_w)` in prompt order). Empty = text.
    pub fn encode(&self, gpu: &dyn GpuBackend, images: &[(Vec<f32>, usize, usize)]) -> Result<()> {
        let mut req = self.req.lock().expect("image splice lock");
        if images.is_empty() && req.spans.is_empty() {
            req.seen.clear();
            return Ok(()); // text after text: nothing to free, no GPU call at all
        }
        for s in req.spans.drain(..) {
            gpu.free(s.rows)?;
        }
        req.seen.clear();
        if images.is_empty() {
            return Ok(());
        }
        self.with_loaded(gpu, |loaded| {
            struct ScratchReleaseGuard<'a> {
                encoder: &'a DeepSeekVisionEncoder,
                gpu: &'a dyn GpuBackend,
            }
            impl Drop for ScratchReleaseGuard<'_> {
                fn drop(&mut self) {
                    if let Err(e) = self.encoder.release_scratch(self.gpu) {
                        tracing::warn!(
                            "V41ImageSplice::encode: releasing vision scratch failed: {e}"
                        );
                    }
                }
            }
            let _scratch_guard = ScratchReleaseGuard {
                encoder: &loaded.encoder,
                gpu,
            };
            struct RowsGuard<'a> {
                gpu: &'a dyn GpuBackend,
                ptr: Option<DevicePtr>,
            }
            impl Drop for RowsGuard<'_> {
                fn drop(&mut self) {
                    let Some(p) = self.ptr.take() else {
                        return;
                    };
                    if let Err(e) = self.gpu.free(p) {
                        tracing::warn!(
                            "V41ImageSplice::encode cleanup: freeing {:#x} failed: {e}",
                            p.0
                        );
                    }
                }
            }
            let row_bytes = self.hidden * 2;
            for (patches, gh, gw) in images {
                let (lh, lw) = (gh.div_ceil(3), gw.div_ceil(3));
                let types = span_types(lh, lw);
                let aligned = loaded.encoder.forward(gpu, patches, *gh, *gw)?; // [lh*lw, hidden], synchronized
                let rows = gpu.alloc(types.len() * row_bytes)?;
                let mut rows_guard = RowsGuard {
                    gpu,
                    ptr: Some(rows),
                };
                let mut k = 0usize;
                for (j, ty) in types.iter().enumerate() {
                    let src = match *ty {
                        START => loaded.start_row,
                        NEW_LINE => loaded.newline_row,
                        END => loaded.end_row,
                        _ => {
                            k += 1;
                            aligned.offset((k - 1) * row_bytes)
                        }
                    };
                    gpu.copy_d2d(src, rows.offset(j * row_bytes), row_bytes)?;
                }
                ensure!(
                    k == lh * lw,
                    "span has {k} IMAGE slots for a {lh}x{lw} aligner grid"
                );
                req.spans.push(Span {
                    rows: rows_guard.ptr.take().expect("rows guard armed"),
                    len: types.len(),
                });
            }
            gpu.synchronize(gpu.default_stream())?;
            Ok(())
        })
    }

    #[cfg(test)]
    fn scratch_allocated(&self) -> bool {
        match &self.backing {
            VisionBacking::Eager(loaded) => loaded.encoder.scratch_allocated(),
            VisionBacking::Lazy { loaded, .. } => loaded
                .lock()
                .expect("lazy vision lock")
                .as_ref()
                .is_some_and(|l| l.encoder.scratch_allocated()),
        }
    }

    pub fn has_images(&self) -> bool {
        !self.req.lock().expect("image splice lock").spans.is_empty()
    }

    /// Overwrite this chunk's embedding rows `x` ([t, hidden] bf16) for
    /// positions `[start, start+t)` whose ids are `ids`. `embed` is the token
    /// embedding table (for the SENTINEL row). A no-op for text requests.
    pub fn splice(
        &self,
        gpu: &dyn GpuBackend,
        stream: u64,
        embed: DevicePtr,
        ids: &[u32],
        start: usize,
        x: DevicePtr,
    ) -> Result<()> {
        self.splice_with_sentinel(gpu, stream, embed, None, ids, start, x)
    }

    /// Like [`Self::splice`], using `sentinel_row` (a cached BF16 copy of row
    /// [`IMAGE_SENTINEL_ID`]) when `embed` has been quantized to FP8 and freed.
    #[expect(
        clippy::too_many_arguments,
        reason = "extends splice with optional cached sentinel row pointer"
    )]
    pub fn splice_with_sentinel(
        &self,
        gpu: &dyn GpuBackend,
        stream: u64,
        embed: DevicePtr,
        sentinel_row: Option<DevicePtr>,
        ids: &[u32],
        start: usize,
        x: DevicePtr,
    ) -> Result<()> {
        let mut guard = self.req.lock().expect("image splice lock");
        let req = &mut *guard;
        let lens: Vec<usize> = req.spans.iter().map(|s| s.len).collect();
        let Some(ops) = chunk_plan(&lens, &mut req.seen, ids, start)? else {
            return Ok(()); // text request: not one GPU operation
        };
        let row = self.hidden * 2;
        let sentinel = match sentinel_row {
            Some(ptr) => ptr,
            None => {
                ensure!(
                    embed.0 != 0,
                    "V41ImageSplice: BF16 embed released without cached IMAGE_SENTINEL_ID row"
                );
                embed.offset(IMAGE_SENTINEL_ID as usize * row)
            }
        };
        for op in ops {
            match op {
                SpliceOp::Pad { row: r } => {
                    gpu.copy_d2d_async(sentinel, x.offset(r * row), row, stream)?
                }
                SpliceOp::Span {
                    row: r,
                    image,
                    slot,
                    count,
                } => gpu.copy_d2d_async(
                    req.spans[image].rows.offset(slot * row),
                    x.offset(r * row),
                    count * row,
                    stream,
                )?,
            }
        }
        Ok(())
    }
}

/// Free span buffers through `owner`; with no owner, leave them (non-owning).
fn free_spans(owner: Option<&super::device_allocs::SharedGpu>, spans: &mut Vec<Span>) {
    let Some(gpu) = owner else { return };
    if let Err(e) = gpu.bind_to_thread() {
        tracing::warn!("V41ImageSplice: bind_to_thread failed before freeing spans: {e}");
    }
    for s in spans.drain(..) {
        if let Err(e) = gpu.free(s.rows) {
            tracing::warn!("V41ImageSplice: freeing span rows failed: {e}");
        }
    }
}

/// Dropping the splice frees the last request's span buffers; the encoder
/// (dropped with it) frees any live scratch arena on drop.
impl Drop for V41ImageSplice {
    fn drop(&mut self) {
        if let Ok(mut req) = self.req.lock() {
            free_spans(self.owner.as_ref(), &mut req.spans);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u32 = IMAGE_SENTINEL_ID;
    const P: u32 = IMAGE_PAD_ID;

    fn layout() -> (Vec<u32>, Vec<usize>) {
        // Matching the external Python reference's expand_image_placeholders([5, SENT, 7, SENT],
        // types 2x3 then 1x1): span lengths 10 and 4; the second needs one pad to start at an odd
        // position.
        let mut ids = vec![5];
        ids.extend(std::iter::repeat_n(S, 10));
        ids.extend([7, P]);
        ids.extend(std::iter::repeat_n(S, 4));
        (ids, vec![span_types(2, 3).len(), span_types(1, 1).len()])
    }

    #[test]
    fn whole_prompt_plan() {
        let (ids, lens) = layout();
        assert_eq!(lens, vec![10, 4]);
        let ops = plan_splice(&ids, &lens, 0, ids.len()).unwrap();
        assert_eq!(
            ops,
            vec![
                SpliceOp::Span {
                    row: 1,
                    image: 0,
                    slot: 0,
                    count: 10
                },
                SpliceOp::Pad { row: 12 },
                SpliceOp::Span {
                    row: 13,
                    image: 1,
                    slot: 0,
                    count: 4
                },
            ]
        );
    }

    #[test]
    fn chunked_plans_cover_exactly_what_the_whole_plan_does() {
        let (ids, lens) = layout();
        // expand every op of the whole-prompt plan into (abs position -> source)
        let flat = |ops: &[SpliceOp], base: usize| -> Vec<(usize, Option<(usize, usize)>)> {
            ops.iter()
                .flat_map(|op| match *op {
                    SpliceOp::Pad { row } => vec![(base + row, None)],
                    SpliceOp::Span {
                        row,
                        image,
                        slot,
                        count,
                    } => (0..count)
                        .map(|k| (base + row + k, Some((image, slot + k))))
                        .collect(),
                })
                .collect()
        };
        let whole = flat(&plan_splice(&ids, &lens, 0, ids.len()).unwrap(), 0);
        for chunk in 1..=ids.len() {
            let mut got = Vec::new();
            let mut start = 0;
            while start < ids.len() {
                let t = chunk.min(ids.len() - start);
                got.extend(flat(&plan_splice(&ids, &lens, start, t).unwrap(), start));
                start += t;
            }
            assert_eq!(got, whole, "chunk size {chunk}");
        }
    }

    #[test]
    fn adjacent_images_split_by_length() {
        // two 1x1 images back to back (span 4 each), no pad between them
        let ids: Vec<u32> = std::iter::once(9)
            .chain(std::iter::repeat_n(S, 8))
            .collect();
        let ops = plan_splice(&ids, &[4, 4], 0, ids.len()).unwrap();
        assert_eq!(
            ops,
            vec![
                SpliceOp::Span {
                    row: 1,
                    image: 0,
                    slot: 0,
                    count: 4
                },
                SpliceOp::Span {
                    row: 5,
                    image: 1,
                    slot: 0,
                    count: 4
                },
            ]
        );
    }

    #[test]
    fn text_only_chunks_plan_nothing() {
        let mut seen = Vec::new();
        for (start, chunk) in [
            (0usize, vec![0u32, 128803, 42, 128804, 128822]),
            (5, vec![7, 8]),
        ] {
            assert_eq!(chunk_plan(&[], &mut seen, &chunk, start).unwrap(), None);
        }
        assert!(seen.is_empty(), "the text path must not even record ids");
        // control: the same call WITH an encoded image does plan work
        let (ids, lens) = layout();
        assert!(
            chunk_plan(&lens, &mut Vec::new(), &ids, 0)
                .unwrap()
                .is_some_and(|ops| !ops.is_empty())
        );
        // and image tokens with no encoded image are refused
        assert!(chunk_plan(&[], &mut Vec::new(), &[5, S], 0).is_err());
    }

    /// The drop path frees every span buffer through an owned backend.
    /// NEGATIVE CONTROL: with no owner nothing is freed (the old leak).
    #[test]
    fn span_buffers_are_freed_with_an_owner_and_leak_without() {
        use spark_runtime::gpu::mock::MockGpuBackend;
        let mock = std::sync::Arc::new(MockGpuBackend::new());
        let shared: super::super::device_allocs::SharedGpu = mock.clone();
        let mk = |n: usize| -> Vec<Span> {
            (0..n)
                .map(|_| Span {
                    rows: shared.alloc(4096).unwrap(),
                    len: 4,
                })
                .collect()
        };
        let mut spans = mk(3);
        assert_eq!(mock.alloc_count(), 3);
        free_spans(Some(&shared), &mut spans);
        assert_eq!(mock.alloc_count(), 0, "owned drop must free all span rows");
        let mut leaky = mk(2);
        free_spans(None, &mut leaky);
        assert_eq!(
            mock.alloc_count(),
            2,
            "without an owner the spans are left (and leak)"
        );
    }

    /// NEGATIVE CONTROLS: a sentinel count that does not match the images must
    /// be refused, never silently spliced.
    #[test]
    fn mismatched_spans_are_refused() {
        let (ids, _) = layout();
        assert!(
            plan_splice(&ids, &[10], 0, ids.len()).is_err(),
            "extra span"
        );
        assert!(
            plan_splice(&ids, &[11, 4], 0, ids.len()).is_err(),
            "span cut short"
        );
    }

    fn fake_v41_vision_encoder(
        gpu: &dyn GpuBackend,
        owner: Option<super::super::device_allocs::SharedGpu>,
    ) -> DeepSeekVisionEncoder {
        use spark_runtime::weights::{WeightDtype, WeightStore, WeightTensor};
        use std::collections::HashMap;
        let mut map = HashMap::new();
        let mut add = |name: String, shape: Vec<usize>| {
            map.insert(
                name,
                WeightTensor {
                    ptr: DevicePtr(256),
                    dtype: WeightDtype::BF16,
                    shape,
                },
            );
        };
        let hidden = 1024usize;
        let intermediate = 2816usize;
        let text_hidden = 5120usize;
        add("vision.patch_embed.proj.weight".into(), vec![hidden, 588]);
        add("vision.patch_embed.proj.bias".into(), vec![hidden]);
        for layer in 0..32 {
            let p = format!("vision.blocks.{layer}");
            add(format!("{p}.norm1.weight"), vec![hidden]);
            add(format!("{p}.attn.wqkv.weight"), vec![3 * hidden, hidden]);
            add(format!("{p}.attn.wqkv.bias"), vec![3 * hidden]);
            add(format!("{p}.attn.wo.weight"), vec![hidden, hidden]);
            add(format!("{p}.attn.wo.bias"), vec![hidden]);
            add(format!("{p}.norm2.weight"), vec![hidden]);
            add(format!("{p}.mlp.w1.weight"), vec![2 * intermediate, hidden]);
            add(format!("{p}.mlp.w2.weight"), vec![hidden, intermediate]);
        }
        add("vision.norm.weight".into(), vec![hidden]);
        add("aligner.w1.weight".into(), vec![text_hidden, hidden * 9]);
        add("aligner.w1.bias".into(), vec![text_hidden]);
        add("aligner.w2.weight".into(), vec![text_hidden, text_hidden]);
        add("aligner.w2.bias".into(), vec![text_hidden]);
        add("image_start".into(), vec![text_hidden]);
        add("image_newline".into(), vec![text_hidden]);
        add("image_end".into(), vec![text_hidden]);
        let store = WeightStore::from_map(map);
        DeepSeekVisionEncoder::load_v41(
            &store, 1024, 2816, 16, 32, 14, 3, 10_000.0, 1, 5120, gpu, owner,
        )
        .expect("fake V4.1 vision encoder must load")
    }

    #[test]
    fn splice_with_sentinel_uses_cached_row_and_fails_closed_without_embed() {
        use spark_runtime::gpu::mock::MockGpuBackend;
        let gpu = MockGpuBackend::new();
        let hidden = 5120usize;
        let row_bytes = hidden * 2;
        let encoder = fake_v41_vision_encoder(&gpu, None);
        let splice = V41ImageSplice::new(encoder, hidden, None);

        let sentinel_buf = gpu.alloc(row_bytes).expect("alloc sentinel");
        gpu.copy_h2d(&vec![0x5Au8; row_bytes], sentinel_buf)
            .expect("upload sentinel");
        let span_buf = gpu.alloc(4 * row_bytes).expect("alloc span");
        gpu.copy_h2d(&vec![0xA5u8; 4 * row_bytes], span_buf)
            .expect("upload span");
        let x_buf = gpu.alloc(6 * row_bytes).expect("alloc x");

        splice
            .req
            .lock()
            .expect("image splice lock")
            .spans
            .push(Span {
                rows: span_buf,
                len: 4,
            });
        let ids = [7u32, P, S, S, S, S];

        // Released BF16 embed (`DevicePtr(0)`) with no cached sentinel must fail closed.
        let err = splice
            .splice_with_sentinel(&gpu, 0, DevicePtr(0), None, &ids, 0, x_buf)
            .expect_err("null embed without sentinel_row must fail closed");
        assert!(
            err.to_string()
                .contains("without cached IMAGE_SENTINEL_ID row"),
            "unexpected error: {err}"
        );
        let after_err = gpu.read_alloc(x_buf).expect("read x after error");
        assert!(
            after_err.iter().all(|&b| b == 0),
            "failing closed must not mutate destination rows"
        );

        // Released BF16 embed (`DevicePtr(0)`) WITH `Some(sentinel_buf)` succeeds.
        splice
            .splice_with_sentinel(&gpu, 0, DevicePtr(0), Some(sentinel_buf), &ids, 0, x_buf)
            .expect("cached sentinel row must satisfy splice");
        let out = gpu.read_alloc(x_buf).expect("read x after splice");
        assert!(out[0..row_bytes].iter().all(|&b| b == 0));
        assert!(out[row_bytes..2 * row_bytes].iter().all(|&b| b == 0x5A));
        assert!(out[2 * row_bytes..6 * row_bytes].iter().all(|&b| b == 0xA5));
    }

    #[test]
    fn encode_releases_vision_scratch_on_success_and_on_error() {
        use spark_runtime::gpu::mock::MockGpuBackend;
        let mock = std::sync::Arc::new(MockGpuBackend::new());
        let shared: super::super::device_allocs::SharedGpu = mock.clone();
        let encoder = fake_v41_vision_encoder(shared.as_ref(), Some(shared.clone()));
        let splice = V41ImageSplice::new(encoder, 5120, Some(shared.clone()));
        assert!(!splice.scratch_allocated());
        assert_eq!(mock.alloc_count(), 0);

        let patches = vec![0.0_f32; 9 * 588];
        splice
            .encode(shared.as_ref(), &[(patches.clone(), 3, 3)])
            .expect("single-image encode");
        assert!(
            !splice.scratch_allocated(),
            "vision scratch must be released immediately after encode"
        );
        assert_eq!(
            mock.alloc_count(),
            1,
            "only the copied span buffer should remain allocated"
        );

        // Error on second image in batch must still release encoder scratch.
        assert!(
            splice
                .encode(shared.as_ref(), &[(patches, 3, 3), (Vec::new(), 0, 3)])
                .is_err()
        );
        assert!(
            !splice.scratch_allocated(),
            "vision scratch must be released on mid-batch encode error"
        );
        assert_eq!(mock.invalid_free_count(), 0);
    }
}
