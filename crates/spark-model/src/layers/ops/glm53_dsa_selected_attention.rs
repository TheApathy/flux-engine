// SPDX-License-Identifier: AGPL-3.0-only

//! BF16 selected-latent attention for GLM-5.3 DSA.
//!
//! The CUDA primitive canonicalizes the selector's score-ordered raw indices
//! into unique ascending absolute-token order before attention. This matches
//! the chronological key traversal induced by upstream's dense boolean mask.
//! `absorbed_query_bf16` is the unscaled per-head `q_h @ k_b`; the kernel
//! applies `256^-0.5`, casts FP32 softmax probabilities to BF16, and emits the
//! BF16 weighted rank-512 latent consumed by the per-head `v_b` bank.

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::{GLM53_EXL3_MAX_WIDE_ROWS, GgmlIqBuffer};

const HEADS: u32 = 64;
const LATENT: u32 = 512;
const SELECTED: u32 = 2_051;
const MAX_QUERIES: u32 = GLM53_EXL3_MAX_WIDE_ROWS as u32;
const MAX_POSITIONS: u32 = 1_048_576;
const THREADS: u32 = 256;
const MAX_GRID_YZ: u64 = 65_535;
const ROWS_THREADS: u32 = 512;
const ROWS_GROUP: u32 = 8;
const ROWS_TILE: u32 = 8;
const SORT_WIDTH: u32 = 4_096;
// [item][group] f32 scores | canonical item list | sort network or two KV tiles.
const ROWS_ORDER_BYTES: u32 = 8_224;
const ROWS_SCRATCH_BYTES: u32 = if 2 * ROWS_TILE * LATENT * 2 > SORT_WIDTH * 4 {
    2 * ROWS_TILE * LATENT * 2
} else {
    SORT_WIDTH * 4
};
const ROWS_SHARED_BYTES: u32 = SELECTED * ROWS_GROUP * 4 + ROWS_ORDER_BYTES + ROWS_SCRATCH_BYTES;
// Tensor-core kernels (glm53_dsa_selected_mma.cu): one CTA per (row, 32 heads).
const MMA_THREADS: u32 = 256;
const MMA_TILE_BYTES: u32 = 32 * LATENT * 2;
const MMA_INDEX_BYTES: u32 = 2 * 32 * 4;
// v1: Q | 2 KV tiles | P | max/sum exchange | tile indices.
const MMA1_SHARED_BYTES: u32 =
    32 * LATENT * 2 + 2 * MMA_TILE_BYTES + 32 * 32 * 2 + 4 * 32 * 4 + MMA_INDEX_BYTES;
// v2: 2 KV tiles | partial scores | tile indices.
const MMA2_SHARED_BYTES: u32 = 2 * MMA_TILE_BYTES + 2 * 4 * 16 * 32 * 4 + MMA_INDEX_BYTES;
// v3: 3-slot KV ring (partials reuse the consumed slot) | tile indices.
const MMA3_SHARED_BYTES: u32 = 3 * MMA_TILE_BYTES + 3 * 32 * 4;
/// Prompt chunks by default; decode and verify (<= 8 rows) keep the exact path
/// unless `ATLAS_GLM53_DSA_DECODE_MMA=1` is set.
const MMA_MIN_QUERIES: u32 = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glm53DsaSelectedStorage {
    Bf16,
    Fp8E4M3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm53DsaSelectedAttentionPlan {
    pub batch: u32,
    pub queries: u32,
    pub kv_capacity: u32,
    pub heads: u32,
    pub latent: u32,
    pub selected: u32,
    pub storage: Glm53DsaSelectedStorage,
    pub grid_y: u32,
    pub grid_z: u32,
    pub query_bytes: usize,
    pub latent_cache_bytes: usize,
    pub selected_index_bytes: usize,
    pub sequence_length_bytes: usize,
    pub query_position_bytes: usize,
    pub query_validity_bytes: usize,
    pub output_bytes: usize,
}

impl Glm53DsaSelectedAttentionPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        batch: u32,
        queries: u32,
        kv_capacity: u32,
        heads: u32,
        latent: u32,
        selected: u32,
        storage: Glm53DsaSelectedStorage,
    ) -> Result<Self> {
        if batch == 0 || !(1..=MAX_QUERIES).contains(&queries) {
            bail!("GLM DSA selected attention requires batch>0 and Q in 1..={MAX_QUERIES}");
        }
        if !(1..=MAX_POSITIONS).contains(&kv_capacity)
            || heads != HEADS
            || latent != LATENT
            || selected != SELECTED
        {
            bail!("GLM DSA selected attention has invalid exact geometry");
        }
        if storage != Glm53DsaSelectedStorage::Bf16 {
            bail!("GLM DSA selected attention rejects FP8 until a scale ABI exists");
        }
        let rows = u64::from(batch)
            .checked_mul(u64::from(queries))
            .context("GLM DSA selected-attention row overflow")?;
        let grid_y = rows.min(MAX_GRID_YZ);
        let grid_z = rows
            .checked_add(grid_y - 1)
            .context("GLM DSA selected-attention grid rounding overflow")?
            / grid_y;
        if grid_z > MAX_GRID_YZ {
            bail!("GLM DSA selected-attention row grid exceeds CUDA y/z capacity");
        }
        let head_latent = u64::from(HEADS)
            .checked_mul(u64::from(LATENT))
            .context("GLM DSA selected-attention head geometry overflow")?;
        let cache_row = u64::from(kv_capacity)
            .checked_mul(u64::from(LATENT))
            .context("GLM DSA selected-attention cache-row overflow")?;
        let query_bytes = extent(rows, head_latent, 2)?;
        Ok(Self {
            batch,
            queries,
            kv_capacity,
            heads,
            latent,
            selected,
            storage,
            grid_y: u32::try_from(grid_y)?,
            grid_z: u32::try_from(grid_z)?,
            query_bytes,
            latent_cache_bytes: extent(u64::from(batch), cache_row, 2)?,
            selected_index_bytes: extent(rows, u64::from(SELECTED), 4)?,
            sequence_length_bytes: extent(u64::from(batch), 1, 4)?,
            query_position_bytes: extent(rows, 1, 4)?,
            query_validity_bytes: usize::try_from(rows)?,
            output_bytes: query_bytes,
        })
    }

    pub fn validate(self) -> Result<()> {
        if Self::new(
            self.batch,
            self.queries,
            self.kv_capacity,
            self.heads,
            self.latent,
            self.selected,
            self.storage,
        )? != self
        {
            bail!("forged GLM DSA selected-attention plan");
        }
        Ok(())
    }
}

fn extent(rows: u64, columns: u64, element_bytes: u64) -> Result<usize> {
    usize::try_from(
        rows.checked_mul(columns)
            .and_then(|elements| elements.checked_mul(element_bytes))
            .context("GLM DSA selected-attention byte-extent overflow")?,
    )
    .context("GLM DSA selected-attention extent does not fit usize")
}

#[derive(Debug, Clone, Copy)]
pub struct Glm53DsaSelectedAttentionBuffers {
    pub absorbed_query_bf16: GgmlIqBuffer,
    pub latent_cache_bf16: GgmlIqBuffer,
    pub selected_indices_i32: GgmlIqBuffer,
    pub sequence_lengths_u32: GgmlIqBuffer,
    pub query_positions_u32: GgmlIqBuffer,
    pub query_validity_u8: GgmlIqBuffer,
    pub output_weighted_latent_bf16: GgmlIqBuffer,
}

#[derive(Debug, Clone, Copy)]
pub struct Glm53DsaHeadTransposeBuffers {
    pub input_bf16: GgmlIqBuffer,
    pub output_bf16: GgmlIqBuffer,
}

pub struct Glm53DsaSelectedAttentionKernel {
    attention: KernelHandle,
    rows_attention: KernelHandle,
    dense_causal: KernelHandle,
    dense_causal_fast: Option<KernelHandle>,
    dense_causal_fast_fp8: Option<KernelHandle>,
    mma3_bf16: Option<KernelHandle>,
    mma3_fp8: Option<KernelHandle>,
    latent_quant_fp8: Option<KernelHandle>,
    latent_dequant_fp8: Option<KernelHandle>,
    transpose_heads: KernelHandle,
}

impl Glm53DsaSelectedAttentionKernel {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        Ok(Self {
            attention: gpu.kernel(
                "glm53_dsa_selected_attention",
                "atlas_glm53_dsa_selected_attention_bf16",
            )?,
            rows_attention: gpu.kernel(
                "glm53_dsa_selected_attention",
                "atlas_glm53_dsa_selected_attention_rows_bf16",
            )?,
            dense_causal: gpu.kernel(
                "glm53_dsa_selected_attention",
                "atlas_glm53_dsa_dense_causal_bf16",
            )?,
            dense_causal_fast: gpu
                .kernel(
                    "glm53_dsa_dense_causal_fast",
                    "atlas_glm53_dsa_dense_causal_fast_bf16",
                )
                .ok(),
            dense_causal_fast_fp8: gpu
                .kernel(
                    "glm53_dsa_dense_causal_fast",
                    "atlas_glm53_dsa_dense_causal_fast_fp8",
                )
                .ok(),
            mma3_bf16: gpu
                .kernel(
                    "glm53_dsa_selected_mma",
                    "atlas_glm53_dsa_selected_attention_mma3_bf16",
                )
                .ok(),
            mma3_fp8: gpu
                .kernel(
                    "glm53_dsa_selected_mma",
                    "atlas_glm53_dsa_selected_attention_mma3_fp8",
                )
                .ok(),
            latent_quant_fp8: gpu
                .kernel(
                    "glm53_dsa_selected_attention",
                    "atlas_glm53_dsa_latent_quant_fp8",
                )
                .ok(),
            latent_dequant_fp8: gpu
                .kernel(
                    "glm53_dsa_selected_attention",
                    "atlas_glm53_dsa_latent_dequant_fp8",
                )
                .ok(),
            transpose_heads: gpu.kernel(
                "glm53_dsa_selected_attention",
                "atlas_glm53_dsa_transpose_heads_bf16",
            )?,
        })
    }

    /// Quantize `[rows, 512]` BF16 latent rows into `[rows, 512]` FP8 E4M3 + `[rows]` FP32 scales.
    pub fn quant_latent_fp8(
        &self,
        gpu: &dyn GpuBackend,
        src_bf16: DevicePtr,
        dst_fp8: DevicePtr,
        dst_scale_f32: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            rows > 0
                && src_bf16 != DevicePtr::NULL
                && dst_fp8 != DevicePtr::NULL
                && dst_scale_f32 != DevicePtr::NULL,
            "GLM DSA FP8 latent quant requires nonzero rows and non-null pointers"
        );
        let kernel = self
            .latent_quant_fp8
            .context("atlas_glm53_dsa_latent_quant_fp8 kernel unavailable")?;
        KernelLaunch::new(gpu, kernel)
            .grid([rows, 1, 1])
            .block([THREADS, 1, 1])
            .arg_ptr(src_bf16)
            .arg_ptr(dst_fp8)
            .arg_ptr(dst_scale_f32)
            .arg_u32(rows)
            .launch(stream)
    }

    /// Dequantize `[rows, 512]` FP8 E4M3 latent rows + `[rows]` FP32 scales into BF16.
    pub fn dequant_latent_fp8(
        &self,
        gpu: &dyn GpuBackend,
        src_fp8: DevicePtr,
        src_scale_f32: DevicePtr,
        dst_bf16: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            rows > 0
                && src_fp8 != DevicePtr::NULL
                && src_scale_f32 != DevicePtr::NULL
                && dst_bf16 != DevicePtr::NULL,
            "GLM DSA FP8 latent dequant requires nonzero rows and non-null pointers"
        );
        let kernel = self
            .latent_dequant_fp8
            .context("atlas_glm53_dsa_latent_dequant_fp8 kernel unavailable")?;
        KernelLaunch::new(gpu, kernel)
            .grid([rows, 1, 1])
            .block([THREADS, 1, 1])
            .arg_ptr(src_fp8)
            .arg_ptr(src_scale_f32)
            .arg_ptr(dst_bf16)
            .arg_u32(rows)
            .launch(stream)
    }

    /// Execute fast 8-warp Tensor-Core dense causal attention directly over FP8 latent cache + FP32 scales.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dense_causal_fp8(
        &self,
        gpu: &dyn GpuBackend,
        queries: u32,
        query_offset: u32,
        sequence_length: u32,
        absorbed_query_bf16: DevicePtr,
        latent_cache_fp8: DevicePtr,
        latent_scales_f32: DevicePtr,
        output_weighted_latent_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            queries > 1
                && sequence_length <= SELECTED
                && query_offset
                    .checked_add(queries)
                    .is_some_and(|end| end == sequence_length),
            "GLM DSA FP8 dense causal attention requires Q>1 and an exact <=2051 prefix"
        );
        let kernel = self
            .dense_causal_fast_fp8
            .context("atlas_glm53_dsa_dense_causal_fast_fp8 kernel unavailable")?;
        KernelLaunch::new(gpu, kernel)
            .grid([HEADS, queries.div_ceil(32), 1])
            .block([THREADS, 1, 1])
            .shared_mem(69_376)
            .arg_ptr(absorbed_query_bf16)
            .arg_ptr(latent_cache_fp8)
            .arg_ptr(latent_scales_f32)
            .arg_ptr(output_weighted_latent_bf16)
            .arg_u32(queries)
            .arg_u32(sequence_length)
            .arg_u32(query_offset)
            .arg_u32(HEADS)
            .arg_u32(LATENT)
            .arg_f32(0.0625)
            .launch(stream)
    }

    /// Execute Tensor-Core selected attention directly over FP8 E4M3 latent cache + FP32 scales.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fp8(
        &self,
        gpu: &dyn GpuBackend,
        batch: u32,
        queries: u32,
        kv_capacity: u32,
        absorbed_query_bf16: DevicePtr,
        latent_cache_fp8: DevicePtr,
        latent_scales_f32: DevicePtr,
        selected_indices_i32: DevicePtr,
        sequence_lengths_u32: DevicePtr,
        query_positions_u32: DevicePtr,
        query_validity_u8: DevicePtr,
        output_weighted_latent_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let rows = batch
            .checked_mul(queries)
            .and_then(|r| r.checked_mul(2))
            .context("GLM DSA FP8 selected-attention MMA grid overflow")?;
        let kernel = self
            .mma3_fp8
            .context("atlas_glm53_dsa_selected_attention_mma3_fp8 kernel unavailable")?;
        KernelLaunch::new(gpu, kernel)
            .grid([rows, 1, 1])
            .block([MMA_THREADS, 1, 1])
            .shared_mem(MMA3_SHARED_BYTES)
            .arg_ptr(absorbed_query_bf16)
            .arg_ptr(latent_cache_fp8)
            .arg_ptr(latent_scales_f32)
            .arg_ptr(selected_indices_i32)
            .arg_ptr(sequence_lengths_u32)
            .arg_ptr(query_positions_u32)
            .arg_ptr(query_validity_u8)
            .arg_ptr(output_weighted_latent_bf16)
            .arg_u32(batch)
            .arg_u32(queries)
            .arg_u32(kv_capacity)
            .launch(stream)
    }

    /// Dense causal rank-512 attention for the selector's proven full-coverage
    /// prefix. The caller retains responsibility for admitting only the
    /// layer-major `sequence_length <= SELECTED` region.
    pub fn launch_dense_causal(
        &self,
        gpu: &dyn GpuBackend,
        plan: Glm53DsaSelectedAttentionPlan,
        buffers: Glm53DsaSelectedAttentionBuffers,
        query_offset: u32,
        sequence_length: u32,
        stream: u64,
    ) -> Result<()> {
        plan.validate()?;
        validate_buffers(plan, buffers)?;
        ensure!(
            plan.batch == 1
                && plan.queries > 1
                && sequence_length <= SELECTED
                && query_offset
                    .checked_add(plan.queries)
                    .is_some_and(|end| end == sequence_length),
            "GLM DSA dense causal attention requires B1, Q>1 and an exact <=2051 prefix"
        );
        // `ATLAS_GLM53_DSA_DENSE_FAST=1`: the GLM-private dense-causal kernel.
        // V and K are the same latent pointer (see the two `.arg_ptr` lines
        // below), so it keeps ONE KV tile instead of two and spends the freed
        // shared memory on a padded row stride that breaks the donor's 8-way
        // bank conflict. Bit-identical; see glm53_dsa_dense_causal_fast.cu.
        let (kernel, shared) = if dense_fast()? {
            let fast = match self.dense_causal_fast {
                Some(k) => k,
                None => gpu.kernel(
                    "glm53_dsa_dense_causal_fast",
                    "atlas_glm53_dsa_dense_causal_fast_bf16",
                )?,
            };
            (fast, 69_376)
        } else {
            (self.dense_causal, 101_120)
        };
        KernelLaunch::new(gpu, kernel)
            .grid([HEADS, plan.queries.div_ceil(32), 1])
            .block([THREADS, 1, 1])
            .shared_mem(shared)
            .arg_ptr(buffers.absorbed_query_bf16.ptr)
            .arg_ptr(buffers.latent_cache_bf16.ptr)
            .arg_ptr(buffers.latent_cache_bf16.ptr)
            .arg_ptr(buffers.output_weighted_latent_bf16.ptr)
            .arg_ptr(DevicePtr::NULL)
            .arg_u32(plan.queries)
            .arg_u32(sequence_length)
            .arg_u32(query_offset)
            .arg_u32(HEADS)
            .arg_u32(1)
            .arg_u32(LATENT)
            .arg_u32(1)
            .arg_u32(0)
            .arg_u32(1)
            .arg_f32(0.0625)
            .launch(stream)
    }

    pub fn launch(
        &self,
        gpu: &dyn GpuBackend,
        plan: Glm53DsaSelectedAttentionPlan,
        buffers: Glm53DsaSelectedAttentionBuffers,
        stream: u64,
    ) -> Result<()> {
        plan.validate()?;
        validate_buffers(plan, buffers)?;
        if plan.queries >= MMA_MIN_QUERIES {
            super::glm53_dsa_selected_dump::maybe_dump(gpu, plan, buffers, stream)?;
        }
        let mma = selected_mma()?;
        let decode_rows = plan.queries < MMA_MIN_QUERIES;
        if mma != 0 && (!decode_rows || glm53_dsa_decode_mma()?) {
            // Tensor-core flash attention over the selected latent rows: NOT
            // bit-identical (MMA accumulation order, online softmax).
            // Precondition: valid indices of a row are distinct, which
            // atlas_glm53_dsa_topk_k4 guarantees (distinct pools + raw tail).
            let rows = plan
                .batch
                .checked_mul(plan.queries)
                .and_then(|rows| rows.checked_mul(2))
                .context("GLM DSA selected-attention MMA grid overflow")?;
            let (name, shared) = match mma {
                1 => (
                    "atlas_glm53_dsa_selected_attention_mma_bf16",
                    MMA1_SHARED_BYTES,
                ),
                2 => (
                    "atlas_glm53_dsa_selected_attention_mma2_bf16",
                    MMA2_SHARED_BYTES,
                ),
                _ => (
                    "atlas_glm53_dsa_selected_attention_mma3_bf16",
                    MMA3_SHARED_BYTES,
                ),
            };
            let kernel = if mma >= 3 {
                match self.mma3_bf16 {
                    Some(k) => k,
                    None => gpu.kernel("glm53_dsa_selected_mma", name)?,
                }
            } else {
                gpu.kernel("glm53_dsa_selected_mma", name)?
            };
            return KernelLaunch::new(gpu, kernel)
                .grid([rows, 1, 1])
                .block([MMA_THREADS, 1, 1])
                .shared_mem(shared)
                .arg_ptr(buffers.absorbed_query_bf16.ptr)
                .arg_ptr(buffers.latent_cache_bf16.ptr)
                .arg_ptr(buffers.selected_indices_i32.ptr)
                .arg_ptr(buffers.sequence_lengths_u32.ptr)
                .arg_ptr(buffers.query_positions_u32.ptr)
                .arg_ptr(buffers.query_validity_u8.ptr)
                .arg_ptr(buffers.output_weighted_latent_bf16.ptr)
                .arg_u32(plan.batch)
                .arg_u32(plan.queries)
                .arg_u32(plan.kv_capacity)
                .launch(stream);
        }
        if selected_rows()? {
            // One CTA per row serves all 64 heads; bit-identical to the
            // per-(row, head) reference below (see the .cu header).
            let rows = plan
                .batch
                .checked_mul(plan.queries)
                .context("GLM DSA selected-attention row overflow")?;
            return KernelLaunch::new(gpu, self.rows_attention)
                .grid([rows, 1, 1])
                .block([ROWS_THREADS, 1, 1])
                .shared_mem(ROWS_SHARED_BYTES)
                .arg_ptr(buffers.absorbed_query_bf16.ptr)
                .arg_ptr(buffers.latent_cache_bf16.ptr)
                .arg_ptr(buffers.selected_indices_i32.ptr)
                .arg_ptr(buffers.sequence_lengths_u32.ptr)
                .arg_ptr(buffers.query_positions_u32.ptr)
                .arg_ptr(buffers.query_validity_u8.ptr)
                .arg_ptr(buffers.output_weighted_latent_bf16.ptr)
                .arg_u32(plan.batch)
                .arg_u32(plan.queries)
                .arg_u32(plan.kv_capacity)
                .launch(stream);
        }
        KernelLaunch::new(gpu, self.attention)
            .grid([HEADS, plan.grid_y, plan.grid_z])
            .block([THREADS, 1, 1])
            .arg_ptr(buffers.absorbed_query_bf16.ptr)
            .arg_ptr(buffers.latent_cache_bf16.ptr)
            .arg_ptr(buffers.selected_indices_i32.ptr)
            .arg_ptr(buffers.sequence_lengths_u32.ptr)
            .arg_ptr(buffers.query_positions_u32.ptr)
            .arg_ptr(buffers.query_validity_u8.ptr)
            .arg_ptr(buffers.output_weighted_latent_bf16.ptr)
            .arg_u32(plan.batch)
            .arg_u32(plan.queries)
            .arg_u32(plan.kv_capacity)
            .launch(stream)
    }

    pub fn transpose_heads(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        width: u32,
        to_head_major: bool,
        buffers: Glm53DsaHeadTransposeBuffers,
        stream: u64,
    ) -> Result<()> {
        if !(1..=u32::try_from(GLM53_EXL3_MAX_WIDE_ROWS)?).contains(&rows)
            || !matches!(width, 256 | 512)
        {
            bail!(
                "GLM DSA head transpose requires rows 1..={GLM53_EXL3_MAX_WIDE_ROWS} and width 256 or 512"
            );
        }
        let bytes = usize::try_from(rows)?
            .checked_mul(HEADS as usize * width as usize * 2)
            .context("GLM DSA head transpose extent overflow")?;
        for (name, buffer) in [
            ("head transpose input", buffers.input_bf16),
            ("head transpose output", buffers.output_bf16),
        ] {
            if buffer.ptr == DevicePtr::NULL || buffer.bytes != bytes {
                bail!("GLM DSA {name} buffer is null or has the wrong extent");
            }
        }
        if buffers.input_bf16.ptr == buffers.output_bf16.ptr {
            bail!("GLM DSA head transpose cannot run in place");
        }
        let elements = u32::try_from(bytes / 2)?;
        KernelLaunch::new(gpu, self.transpose_heads)
            .grid([elements.div_ceil(THREADS), 1, 1])
            .block([THREADS, 1, 1])
            .arg_ptr(buffers.input_bf16.ptr)
            .arg_ptr(buffers.output_bf16.ptr)
            .arg_u32(rows)
            .arg_u32(width)
            .arg_u32(u32::from(to_head_major))
            .launch(stream)
    }
}

/// `ATLAS_GLM53_DSA_SELECTED_ROWS=1`: row-shared selected attention, one CTA
/// per query row for all heads. Bit-identical to the per-(row, head) kernel.
fn selected_rows() -> Result<bool> {
    use std::sync::OnceLock;
    static ON: OnceLock<std::result::Result<bool, String>> = OnceLock::new();
    ON.get_or_init(|| match std::env::var("ATLAS_GLM53_DSA_SELECTED_ROWS") {
        Ok(v) if v == "1" => Ok(true),
        Ok(v) if v == "0" => Ok(false),
        Ok(other) => Err(format!(
            "ATLAS_GLM53_DSA_SELECTED_ROWS must be 0 or 1, got {other:?}"
        )),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(e) => Err(format!("ATLAS_GLM53_DSA_SELECTED_ROWS: {e}")),
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

/// `ATLAS_GLM53_DSA_SELECTED_MMA=1|2|3`: tensor-core selected attention for
/// prompt chunks (v1: key-split scores, v2: dim-split scores with Q and P in
/// registers, v3: v2 with a 3-slot gather ring). Quality-gated, not
/// bit-identical. Wins over SELECTED_ROWS.
fn selected_mma() -> Result<u8> {
    use std::sync::OnceLock;
    static MODE: OnceLock<std::result::Result<u8, String>> = OnceLock::new();
    MODE.get_or_init(|| match std::env::var("ATLAS_GLM53_DSA_SELECTED_MMA") {
        Ok(v) => parse_selected_mma(Some(v.as_str())),
        Err(std::env::VarError::NotPresent) => parse_selected_mma(None),
        Err(e) => Err(format!("ATLAS_GLM53_DSA_SELECTED_MMA: {e}")),
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

/// `ATLAS_GLM53_DSA_DECODE_MMA=1`: also run the tensor-core DSA kernels (the
/// `SELECTED_MMA` variant, the pool-split `SCORE_MMA` scorer) for decode and
/// verify rows (<= 8), where the exact kernels run one CTA per row on one SM.
/// Separate from the prompt-chunk gates because it changes decode numerics.
pub(crate) fn glm53_dsa_decode_mma() -> Result<bool> {
    use std::sync::OnceLock;
    static ON: OnceLock<std::result::Result<bool, String>> = OnceLock::new();
    ON.get_or_init(|| parse_decode_mma(std::env::var("ATLAS_GLM53_DSA_DECODE_MMA").ok().as_deref()))
        .clone()
        .map_err(anyhow::Error::msg)
}

fn parse_decode_mma(value: Option<&str>) -> std::result::Result<bool, String> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "ATLAS_GLM53_DSA_DECODE_MMA must be 0 or 1, got {other:?}"
        )),
    }
}

fn parse_selected_mma(value: Option<&str>) -> std::result::Result<u8, String> {
    match value {
        None | Some("0") => Ok(0),
        Some("1") => Ok(1),
        Some("2") => Ok(2),
        Some("3") => Ok(3),
        Some(other) => Err(format!(
            "ATLAS_GLM53_DSA_SELECTED_MMA must be 0, 1, 2 or 3, got {other:?}"
        )),
    }
}

/// `ATLAS_GLM53_DSA_DENSE_FAST=1`: single-KV-tile, bank-conflict-free
/// dense-causal DSA attention. Bit-identical to the donor kernel.
fn dense_fast() -> Result<bool> {
    use std::sync::OnceLock;
    static ON: OnceLock<std::result::Result<bool, String>> = OnceLock::new();
    ON.get_or_init(|| match std::env::var("ATLAS_GLM53_DSA_DENSE_FAST") {
        Ok(v) if v == "1" => Ok(true),
        Ok(v) if v == "0" => Ok(false),
        Ok(other) => Err(format!(
            "ATLAS_GLM53_DSA_DENSE_FAST must be 0 or 1, got {other:?}"
        )),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(e) => Err(format!("ATLAS_GLM53_DSA_DENSE_FAST: {e}")),
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

fn validate_buffers(
    plan: Glm53DsaSelectedAttentionPlan,
    buffers: Glm53DsaSelectedAttentionBuffers,
) -> Result<()> {
    let named = [
        (
            "absorbed query",
            buffers.absorbed_query_bf16,
            plan.query_bytes,
            2,
        ),
        (
            "latent cache",
            buffers.latent_cache_bf16,
            plan.latent_cache_bytes,
            2,
        ),
        (
            "selected indices",
            buffers.selected_indices_i32,
            plan.selected_index_bytes,
            4,
        ),
        (
            "sequence lengths",
            buffers.sequence_lengths_u32,
            plan.sequence_length_bytes,
            4,
        ),
        (
            "query positions",
            buffers.query_positions_u32,
            plan.query_position_bytes,
            4,
        ),
        (
            "query validity",
            buffers.query_validity_u8,
            plan.query_validity_bytes,
            1,
        ),
        (
            "output",
            buffers.output_weighted_latent_bf16,
            plan.output_bytes,
            2,
        ),
    ];
    // Sized from the table it mirrors, never a literal: a hand-written
    // length silently goes out of bounds the moment the table grows.
    let mut ranges = Vec::with_capacity(named.len());
    for (name, buffer, expected, alignment) in named.iter().copied() {
        if buffer.bytes != expected
            || buffer.ptr == DevicePtr::NULL
            || buffer.ptr.0 % alignment != 0
        {
            bail!(
                "GLM DSA selected-attention {name} buffer has invalid pointer, alignment, or extent"
            );
        }
        ranges.push((
            buffer.ptr.0,
            buffer
                .ptr
                .0
                .checked_add(u64::try_from(expected)?)
                .with_context(|| format!("GLM DSA selected-attention {name} address overflow"))?,
        ));
    }
    for left in 0..ranges.len() {
        for right in left + 1..ranges.len() {
            if ranges[left].0 < ranges[right].1 && ranges[right].0 < ranges[left].1 {
                bail!("GLM DSA selected-attention device buffers overlap");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "glm53_dsa_selected_attention_tests.rs"]
mod tests;
