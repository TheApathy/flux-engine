// SPDX-License-Identifier: AGPL-3.0-only

//! Native DeepSeek-V4-Flash-Vision encoder, separate from Qwen's ViT.
//!
//! Formula reference: deepseek-ai/DeepSeek-V4-Flash-Vision-Exp (MIT),
//! revision 6821d6ad3681a4b137b066b76094fa82ebd0a380, inference/vision.py.
//! GPU numerical parity is a separate qualification gate.

#[cfg(test)]
mod angle_tests;
mod detail_selection;
mod forward;
mod geometry;
mod observer;
#[cfg(test)]
mod pv_tests;
#[cfg(test)]
mod tests;
mod weights;

use anyhow::Result;
use atlas_core::config::DeepSeekVisionConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::weights::WeightStore;

use geometry::Geometry;
pub use observer::{VisionObserver, VisionStageDtype};
use weights::Weights;

struct ScratchArena {
    arena: DevicePtr,
    scratch: Scratch,
}

/// The returned forward buffer belongs to this encoder. Consume or copy it
/// before another image is encoded. Calls use the backend's default stream.
pub struct DeepSeekVisionEncoder {
    geometry: Geometry,
    weights: Weights,
    kernels: Kernels,
    /// Validated arena layout `(offsets, bytes)` computed once at `load_with()`.
    scratch_offsets: [usize; 13],
    scratch_bytes: usize,
    /// Present for V4.1 (`load_v41(..., Some(shared))`) so `Drop` frees a live
    /// arena on TUI model swap; `None` for V4-Flash-Vision (`release(self, gpu)`).
    owner: Option<crate::weight_loader::deepseek_v41::device_allocs::SharedGpu>,
    /// Serializes `forward*` calls and owns the lazily allocated scratch arena.
    arena_slot: parking_lot::Mutex<Option<ScratchArena>>,
}

struct Kernels {
    angles: KernelHandle,
    linear: KernelHandle,
    scores: KernelHandle,
    attention_value: KernelHandle,
    norm: KernelHandle,
    add: KernelHandle,
    swiglu: KernelHandle,
    gelu: KernelHandle,
    rope: KernelHandle,
    softmax: KernelHandle,
    unfold: KernelHandle,
}

struct Scratch {
    pixels: DevicePtr,
    hidden: DevicePtr,
    norm: DevicePtr,
    qkv: DevicePtr,
    query: DevicePtr,
    key: DevicePtr,
    value: DevicePtr,
    attention: DevicePtr,
    wide: DevicePtr,
    scores: DevicePtr,
    probs: DevicePtr,
    angles: DevicePtr,
    output: DevicePtr,
}

impl DeepSeekVisionEncoder {
    /// All 267 native BF16 visual weights are checked before allocating scratch.
    pub fn load(
        store: &WeightStore,
        config: &DeepSeekVisionConfig,
        text_hidden_size: usize,
        gpu: &dyn GpuBackend,
    ) -> Result<Self> {
        config.validate()?;
        let geometry = Geometry::new(
            config.hidden_size,
            config.intermediate_size,
            config.num_attention_heads,
            config.patch_size,
            config.downsample_ratio,
            config.max_tokens,
            text_hidden_size,
        )?;
        anyhow::ensure!(
            config.num_hidden_layers == 32,
            "DeepSeek vision requires 32 ViT blocks"
        );
        anyhow::ensure!(
            config.rope_theta.to_bits() == 10_000.0f64.to_bits() && geometry.head_dim == 64,
            "DeepSeek vision device angles require exact theta 10000 and head dimension 64"
        );
        Self::load_with(store, geometry, config.num_hidden_layers, true, gpu, None)
    }

    /// DeepSeek-V4.1's tower: the same 32-block 1024-wide ViT and 3x3 aligner
    /// as V4-Flash-Vision (the same tensor names and shapes), feeding a
    /// 5120-wide text model, with up to 1024 image tokens and no `image_pad`
    /// tensor. The arguments come from the checkpoint's `vision_config`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_v41(
        store: &WeightStore,
        hidden: usize,
        intermediate: usize,
        heads: usize,
        layers: usize,
        patch: usize,
        downsample: usize,
        rope_theta: f64,
        max_image_tokens: usize,
        text_hidden_size: usize,
        gpu: &dyn GpuBackend,
        owner: Option<crate::weight_loader::deepseek_v41::device_allocs::SharedGpu>,
    ) -> Result<Self> {
        anyhow::ensure!(
            text_hidden_size == 5120,
            "DeepSeek-V4.1 vision expects a 5120-wide text model"
        );
        anyhow::ensure!(
            layers == 32 && rope_theta.to_bits() == 10_000.0f64.to_bits(),
            "DeepSeek-V4.1 vision requires 32 blocks and rope_theta 10000"
        );
        let geometry = Geometry::new(
            hidden,
            intermediate,
            heads,
            patch,
            downsample,
            max_image_tokens,
            text_hidden_size,
        )?;
        anyhow::ensure!(
            geometry.head_dim == 64,
            "DeepSeek vision device angles require head dimension 64"
        );
        Self::load_with(store, geometry, layers, false, gpu, owner)
    }

    fn load_with(
        store: &WeightStore,
        geometry: Geometry,
        depth: usize,
        has_pad: bool,
        gpu: &dyn GpuBackend,
        owner: Option<crate::weight_loader::deepseek_v41::device_allocs::SharedGpu>,
    ) -> Result<Self> {
        let weights = Weights::load(store, &geometry, depth, has_pad)?;
        let kernels = Kernels {
            angles: gpu.kernel("deepseek_vision_angles", "deepseek_vision_angles")?,
            linear: gpu.kernel("deepseek_vision_gemm", "deepseek_vision_linear")?,
            scores: gpu.kernel("deepseek_vision_gemm", "deepseek_vision_scores")?,
            attention_value: gpu.kernel("deepseek_vision_pv", "deepseek_vision_attention_value")?,
            norm: gpu.kernel("deepseek_vision", "deepseek_vision_rms_norm")?,
            add: gpu.kernel("deepseek_vision", "deepseek_vision_add")?,
            swiglu: gpu.kernel("deepseek_vision", "deepseek_vision_swiglu")?,
            gelu: gpu.kernel("deepseek_vision", "deepseek_vision_gelu")?,
            rope: gpu.kernel("deepseek_vision", "deepseek_vision_rope")?,
            softmax: gpu.kernel("deepseek_vision", "deepseek_vision_softmax")?,
            unfold: gpu.kernel("deepseek_vision", "deepseek_vision_unfold")?,
        };
        let (offsets_vec, bytes) = geometry.scratch_layout()?;
        let scratch_offsets: [usize; 13] = offsets_vec.try_into().map_err(|v: Vec<usize>| {
            anyhow::anyhow!(
                "expected 13 DeepSeek vision scratch regions, got {}",
                v.len()
            )
        })?;
        Ok(Self {
            geometry,
            weights,
            kernels,
            scratch_offsets,
            scratch_bytes: bytes,
            owner,
            arena_slot: parking_lot::Mutex::new(None),
        })
    }

    fn ensure_scratch<'a>(
        slot: &'a mut Option<ScratchArena>,
        gpu: &dyn GpuBackend,
        offsets: &[usize; 13],
        bytes: usize,
    ) -> Result<&'a Scratch> {
        if slot.is_none() {
            let arena = gpu.alloc(bytes)?;
            let p = offsets.map(|offset| arena.offset(offset));
            let scratch = Scratch {
                pixels: p[0],
                hidden: p[1],
                norm: p[2],
                qkv: p[3],
                query: p[4],
                key: p[5],
                value: p[6],
                attention: p[7],
                wide: p[8],
                scores: p[9],
                probs: p[10],
                angles: p[11],
                output: p[12],
            };
            return Ok(&slot.insert(ScratchArena { arena, scratch }).scratch);
        }
        match slot.as_ref() {
            Some(live) => Ok(&live.scratch),
            None => unreachable!("scratch arena populated above"),
        }
    }

    pub fn output_rows(&self, grid_h: usize, grid_w: usize) -> Result<usize> {
        self.geometry.output_rows(grid_h, grid_w)
    }

    /// START, PAD, IMAGE (placeholder PAD), NEWLINE, END learned BF16 rows.
    /// For V4.1 (`load_v41`) the two PAD entries are NULL: that checkpoint
    /// has no learned pad row.
    pub fn image_special_embeddings(&self) -> [DevicePtr; 5] {
        self.weights.special
    }

    pub fn scratch_bytes(&self) -> Result<usize> {
        Ok(self.scratch_bytes)
    }

    /// Returns `true` when the lazy scratch arena is currently resident on the device.
    pub fn scratch_allocated(&self) -> bool {
        self.arena_slot.lock().is_some()
    }

    /// Synchronizes the default stream and frees the lazily allocated scratch arena
    /// if resident. Subsequent `forward*` calls transparently reallocate it.
    pub fn release_scratch(&self, gpu: &dyn GpuBackend) -> Result<()> {
        let mut slot = self.arena_slot.lock();
        let Some(live) = slot.take() else {
            return Ok(());
        };
        let sync_res = gpu.synchronize(gpu.default_stream());
        let free_res = gpu.free(live.arena);
        sync_res?;
        free_res
    }

    /// Explicit teardown for owners retaining the backend. The checkpoint's
    /// allocation owner retains all weights; only our scratch arena is freed.
    /// Safe for both owned (`load_v41(..., Some(owner))`) and unowned callers:
    /// freeing removes the arena from `arena_slot`, so `Drop` will not double-free.
    pub fn release(self, gpu: &dyn GpuBackend) -> Result<()> {
        self.release_scratch(gpu)
    }
}

impl Drop for DeepSeekVisionEncoder {
    fn drop(&mut self) {
        let Some(owner) = &self.owner else {
            return;
        };
        let Some(live) = self.arena_slot.get_mut().take() else {
            return;
        };
        if let Err(e) = owner.bind_to_thread() {
            tracing::warn!("DeepSeekVisionEncoder drop bind_to_thread failed: {e}");
        }
        if let Err(e) = owner.synchronize(owner.default_stream()) {
            tracing::warn!("DeepSeekVisionEncoder drop sync failed: {e}");
        }
        if let Err(e) = owner.free(live.arena) {
            tracing::warn!(
                "DeepSeekVisionEncoder drop free {:#x} failed: {e}",
                live.arena.0
            );
        }
    }
}
