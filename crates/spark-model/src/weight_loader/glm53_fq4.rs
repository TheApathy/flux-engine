// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-Pruning (`288/288` experts = `0%` pruning) Matrix-Gauge `DFloat4` (`fq4_dfloat4_moe_sm121`)
//! Spine Loader & Routed MoE Backend for **`GLM-5.3-Flash` (`320B`)** on 1x NVIDIA DGX Spark.
//!
//! Pairs the exact lossless BF16/F32 non-routed-expert spine (`spine/spine-global.safetensors` +
//! `spine/spine-layer-{00..44}.safetensors`, `~17.8 GB` in GPU UMA) with the tiered **UMA +
//! 4096B-Aligned Zero-Page-Cache NVMe `Fq4ExpertArena`** (`fq4-k288/`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::deepseek_v41::device_allocs::DeviceAllocs;
use super::deepseek_v41::fq4_arena::{Fq4ExpertArena, Fq4ProjMetaDevice, is_e8f16_format};
use super::{
    GLM53_EXL3_TARGET_LAYERS, Glm53CustomRoutedMoe, Glm53Exl3AttentionWeights,
    Glm53Exl3DenseFfnWeights, Glm53Exl3DsaWeights, Glm53Exl3ExpertWeights, Glm53Exl3FfnWeights,
    Glm53Exl3HyperBranchWeights, Glm53Exl3HyperWeights, Glm53Exl3KdaWeights, Glm53Exl3Linear,
    Glm53Exl3MoeWeights, Glm53Exl3NativeDtype, Glm53Exl3NativeStore, Glm53Exl3NativeTensor,
    Glm53Exl3NormWeights, Glm53Exl3TargetLayerWeights, Glm53Exl3TargetWeights,
    Glm53NativeMxfp8Linear, Glm53NativeNvfp4Linear,
};
use crate::layers::ops::Glm53Exl3Buffer;
use crate::model::glm53::Glm53Exl3Model;
use crate::traits::Model;

/// Legacy `DFloat4` pack format identifier in `fq4-k288/manifest.json`.
pub const GLM53_FQ4_FORMAT_ID: &str = "glm53-fq4-df4-k288";
/// Fixed-rate Gosset `E8-16` (+ adaptive `w2-E8-24`) pack format identifier.
pub const GLM53_FQ4_E8F16_FORMAT_ID: &str = "glm53-fq4-e8f16-k288";
/// Subdirectory holding the 42 MoE layers (`layers 3..44`) of `288/288` `DFloat4` experts.
pub const GLM53_FQ4_PACK_SUBDIR: &str = "fq4-k288";
/// Subdirectory holding the 45-layer lossless BF16/F32 non-routed-expert spine.
pub const GLM53_FQ4_SPINE_SUBDIR: &str = "spine";

const FQ4_GAUGE_MODULE: &str = "fq4_gauge_moe";
const HIDDEN: usize = 4096;
const INTER: usize = 2048;
const EXPERTS: usize = 288;
const TOP_K: usize = 8;
const FIRST_MOE_LAYER: usize = 3;
const MOE_LAYERS: usize = GLM53_EXL3_TARGET_LAYERS - FIRST_MOE_LAYER;
const MAX_DECODE_T: usize = 8;
const MAX_DECODE_PICKS: usize = MAX_DECODE_T * TOP_K;
const PREFILL_CHUNK_T: usize = 2048;
const LEGACY_PREFILL_CHUNK_T: usize = 256;
const NVFP4_SCRATCH_MAX_ROWS: u32 = 2048;
const NVFP4_ROT_SCRATCH_MAX_ROWS: u32 = 512;
/// Default post-init free-UMA headroom (`4.0 GB` decimal / `3.73 GiB`) when `Fq4ExpertArena` is
/// loaded AFTER the spine, target KV/KDA/DSA arena, walk scratch, MoE scratch, and DFlash-2 drafter
/// are already resident (`1.73 GiB` above the `2.0 GiB` OOM watchdog threshold).
const GLM53_POST_INIT_HEADROOM_BYTES: u64 = 4_000_000_000;
const M_TILE: usize = 16;
const CTA_BN: u32 = 128;
const DF4_BLOCK_THREADS: u32 = 256;
const BLOCK: u32 = 256;
const ALIGNMENT: usize = 256;

#[inline]
fn bytemuck_u32(s: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding, alignment >= `u8`, and slice lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[inline]
fn bytemuck_i32(s: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding, alignment >= `u8`, and slice lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[inline]
fn bytemuck_u64(s: &[u64]) -> &[u8] {
    // SAFETY: `u64` has no padding, alignment >= `u8`, and slice lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[cfg(target_os = "linux")]
fn drop_page_cache(file: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    // SAFETY: `file` is an open file descriptor; `POSIX_FADV_DONTNEED = 4` drops clean cache pages.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, 4);
    }
}

#[cfg(not(target_os = "linux"))]
fn drop_page_cache(_file: &File) {}

/// Returns `true` when `model_dir` contains a converted `GLM-5.3-Flash-FQ4` checkpoint.
pub fn is_glm53_fq4_checkpoint(model_dir: &Path) -> bool {
    model_dir
        .join(GLM53_FQ4_PACK_SUBDIR)
        .join("manifest.json")
        .is_file()
        && model_dir
            .join(GLM53_FQ4_SPINE_SUBDIR)
            .join("spine-global.safetensors")
            .is_file()
}

/// Returns the on-disk `format` string declared in `fq4-k288/manifest.json`, if present.
pub fn glm53_fq4_manifest_format(model_dir: &Path) -> Option<String> {
    super::deepseek_v41::fq4_arena::read_fq4_pack_summary(&model_dir.join(GLM53_FQ4_PACK_SUBDIR))
        .ok()
        .map(|s| s.format)
}

#[derive(Clone)]
struct StInfo {
    dtype: String,
    shape: Vec<u64>,
    offsets: (u64, u64),
}

struct SpineShard {
    file: File,
    data_base: u64,
    tensors: HashMap<String, StInfo>,
}

impl SpineShard {
    fn open(path: &Path) -> Result<Self> {
        let mut file =
            File::open(path).with_context(|| format!("opening spine shard {}", path.display()))?;
        let mut lb = [0u8; 8];
        file.read_exact(&mut lb)?;
        let hlen = usize::try_from(u64::from_le_bytes(lb)).context("header len overflow")?;
        let mut hb = vec![0u8; hlen];
        file.read_exact(&mut hb)?;
        let root: Value = serde_json::from_slice(&hb)?;
        let obj = root.as_object().context("safetensors header not object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().context("dtype")?.to_string();
            let shape = v["shape"]
                .as_array()
                .context("shape")?
                .iter()
                .map(|x| x.as_u64().context("dim"))
                .collect::<Result<Vec<_>>>()?;
            let offs = v["data_offsets"].as_array().context("offsets")?;
            tensors.insert(
                k.clone(),
                StInfo {
                    dtype,
                    shape,
                    offsets: (
                        offs[0].as_u64().context("s")?,
                        offs[1].as_u64().context("e")?,
                    ),
                },
            );
        }
        Ok(Self {
            file,
            data_base: 8 + hlen as u64,
            tensors,
        })
    }

    fn tensor_info(&self, key: &str) -> Result<StInfo> {
        self.tensors
            .get(key)
            .cloned()
            .with_context(|| format!("missing spine tensor `{key}`"))
    }

    fn read_slice(
        &mut self,
        info: &StInfo,
        rel_off: usize,
        len: usize,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        let total =
            usize::try_from(info.offsets.1 - info.offsets.0).context("byte len overflow")?;
        anyhow::ensure!(rel_off + len <= total, "spine slice out of bounds");
        buf.resize(len, 0);
        self.file.seek(SeekFrom::Start(
            self.data_base + info.offsets.0 + rel_off as u64,
        ))?;
        self.file.read_exact(buf)?;
        Ok(())
    }

    fn read_bytes(&mut self, key: &str, buf: &mut Vec<u8>) -> Result<StInfo> {
        let info = self.tensor_info(key)?;
        let len = usize::try_from(info.offsets.1 - info.offsets.0).context("byte len overflow")?;
        self.read_slice(&info, 0, len, buf)?;
        Ok(info)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpineQuantMode {
    AllBf16,
    AllMxfp8,
    HybridMxfp8,
    AllNvfp4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpineLinearFmt {
    Bf16,
    Mxfp8,
    Nvfp4,
}

/// Select the storage format for a rank-2 BF16 spine projection consumed via `take_l`.
///
/// Always keeps `embed_tokens`, `lm_head` (unless opted out), DSA indexers (`q_a_proj`,
/// `indexer.wq_b`, `kv_a_proj_with_mqa`), and dense `L0..=2` `down_proj` in lossless BF16.
fn spine_linear_format(
    name: &str,
    info: &StInfo,
    mode: SpineQuantMode,
    bf16_lm_head: bool,
) -> SpineLinearFmt {
    if mode == SpineQuantMode::AllBf16 || info.dtype != "BF16" || info.shape.len() != 2 {
        return SpineLinearFmt::Bf16;
    }
    let size_n = info.shape[0];
    let size_k = info.shape[1];
    if size_n == 0 || !size_n.is_multiple_of(8) || size_k == 0 || !size_k.is_multiple_of(128) {
        return SpineLinearFmt::Bf16;
    }
    if name == "lm_head.weight" {
        return if bf16_lm_head {
            SpineLinearFmt::Bf16
        } else {
            SpineLinearFmt::Mxfp8
        };
    }
    let is_residual_or_dsa = name.ends_with(".self_attn.o_proj.weight")
        || name.ends_with(".self_attn.q_b_proj.weight")
        || name.ends_with(".mlp.shared_experts.down_proj.weight");
    let is_other_quantizable = name.ends_with(".self_attn.qkv_proj.weight")
        || name.ends_with(".mlp.gate_proj.weight")
        || name.ends_with(".mlp.up_proj.weight")
        || name.ends_with(".mlp.shared_experts.gate_proj.weight")
        || name.ends_with(".mlp.shared_experts.up_proj.weight");
    match mode {
        SpineQuantMode::AllBf16 => SpineLinearFmt::Bf16,
        SpineQuantMode::AllMxfp8 => {
            if is_residual_or_dsa || is_other_quantizable {
                SpineLinearFmt::Mxfp8
            } else {
                SpineLinearFmt::Bf16
            }
        }
        SpineQuantMode::HybridMxfp8 => {
            if is_residual_or_dsa {
                SpineLinearFmt::Mxfp8
            } else if is_other_quantizable {
                SpineLinearFmt::Nvfp4
            } else {
                SpineLinearFmt::Bf16
            }
        }
        SpineQuantMode::AllNvfp4 => {
            if is_residual_or_dsa || is_other_quantizable {
                SpineLinearFmt::Nvfp4
            } else {
                SpineLinearFmt::Bf16
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Nvfp4QuantKernels {
    rot_amax: KernelHandle,
    quant_128x4: KernelHandle,
    rot_f16: Option<KernelHandle>,
    gemv_m1: Option<KernelHandle>,
    gemv_m5: Option<KernelHandle>,
    gemv_m8: Option<KernelHandle>,
}

/// Pre-uploaded GPU-UMA native `MXFP8` + lossless BF16/F32 spine for `GLM-5.3-Flash`.
pub struct Glm53Fq4LoadedSpine {
    native_store: Glm53Exl3NativeStore,
    linears: BTreeMap<String, Glm53Exl3Linear>,
    router_biases: Vec<(usize, Vec<f32>)>,
}

impl Glm53Fq4LoadedSpine {
    /// Stream all `spine-*.safetensors` shards into a single 256B-aligned GPU-UMA slab,
    /// quantizing eligible spine projections on GPU into native Blackwell `MXFP8`
    /// (`ATLAS_GLM53_FQ4_BF16_SPINE=1|hybrid|nvfp4` selects alternate modes).
    pub fn load(model_dir: &Path, gpu: &dyn GpuBackend) -> Result<Self> {
        let spine_mode = match std::env::var("ATLAS_GLM53_FQ4_BF16_SPINE").ok().as_deref() {
            Some("1") => SpineQuantMode::AllBf16,
            Some("hybrid") => SpineQuantMode::HybridMxfp8,
            Some("nvfp4") => SpineQuantMode::AllNvfp4,
            _ => SpineQuantMode::AllMxfp8,
        };
        let bf16_lm_head = std::env::var("ATLAS_GLM53_FQ4_BF16_LM_HEAD").as_deref() == Ok("1");
        let spine_dir = model_dir.join(GLM53_FQ4_SPINE_SUBDIR);
        let mut shard_paths = Vec::with_capacity(1 + GLM53_EXL3_TARGET_LAYERS);
        shard_paths.push(spine_dir.join("spine-global.safetensors"));
        for l in 0..GLM53_EXL3_TARGET_LAYERS {
            shard_paths.push(spine_dir.join(format!("spine-layer-{l:02}.safetensors")));
        }

        // Pass 1: Compute exact 256B-aligned permanent slab size from headers only.
        let mut total_bytes: usize = 0;
        let mut max_quant_k: u32 = 0;
        let mut max_quant_bf16_bytes: usize = 0;
        let mut any_nvfp4 = false;
        let mut any_mxfp8 = false;
        for sp in &shard_paths {
            let sh = SpineShard::open(sp)?;
            let mut names: Vec<&String> = sh.tensors.keys().collect();
            names.sort();
            for name in names {
                let info = &sh.tensors[name];
                let bf16_len = usize::try_from(info.offsets.1 - info.offsets.0)?;
                match spine_linear_format(name, info, spine_mode, bf16_lm_head) {
                    SpineLinearFmt::Nvfp4 => {
                        let size_n = u32::try_from(info.shape[0])?;
                        let size_k = u32::try_from(info.shape[1])?;
                        let e2m1_bytes = usize::try_from(size_n)?
                            .checked_mul(usize::try_from(size_k / 2)?)
                            .context("GLM-5.3 FQ4 NVFP4 spine E2M1 overflow")?;
                        let scale_bytes = spark_runtime::cublaslt::block_scale_padded_bytes(
                            size_n,
                            size_k,
                            spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
                        );
                        total_bytes = total_bytes
                            .next_multiple_of(ALIGNMENT)
                            .checked_add(e2m1_bytes)
                            .context("GLM-5.3 FQ4 spine slab overflow")?;
                        total_bytes = total_bytes
                            .next_multiple_of(ALIGNMENT)
                            .checked_add(scale_bytes)
                            .context("GLM-5.3 FQ4 spine slab overflow")?;
                        max_quant_k = max_quant_k.max(size_k);
                        max_quant_bf16_bytes = max_quant_bf16_bytes.max(bf16_len);
                        any_nvfp4 = true;
                    }
                    SpineLinearFmt::Mxfp8 => {
                        let size_n = u32::try_from(info.shape[0])?;
                        let size_k = u32::try_from(info.shape[1])?;
                        let e4m3_bytes = usize::try_from(size_n)?
                            .checked_mul(usize::try_from(size_k)?)
                            .context("GLM-5.3 FQ4 MXFP8 spine E4M3 overflow")?;
                        let scale_bytes = spark_runtime::cublaslt::block_scale_padded_bytes(
                            size_n,
                            size_k,
                            spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
                        );
                        total_bytes = total_bytes
                            .next_multiple_of(ALIGNMENT)
                            .checked_add(e4m3_bytes)
                            .context("GLM-5.3 FQ4 spine slab overflow")?;
                        total_bytes = total_bytes
                            .next_multiple_of(ALIGNMENT)
                            .checked_add(scale_bytes)
                            .context("GLM-5.3 FQ4 spine slab overflow")?;
                        max_quant_k = max_quant_k.max(size_k);
                        // Quantize large MXFP8 matrices (`lm_head`, 154,880 rows) in 128-row-aligned
                        // chunks so `tmp_in` and host `stage` never allocate a 1.21 GiB temp buffer.
                        const MXFP8_CHUNK_ROWS: u32 = 16_384;
                        let chunk_rows = size_n.min(MXFP8_CHUNK_ROWS);
                        let chunk_bf16_bytes =
                            usize::try_from(chunk_rows)? * usize::try_from(size_k)? * 2;
                        max_quant_bf16_bytes = max_quant_bf16_bytes.max(chunk_bf16_bytes);
                        any_mxfp8 = true;
                    }
                    SpineLinearFmt::Bf16 => {
                        total_bytes = total_bytes
                            .next_multiple_of(ALIGNMENT)
                            .checked_add(bf16_len)
                            .context("GLM-5.3 FQ4 spine slab overflow")?;
                    }
                }
            }
            drop_page_cache(&sh.file);
        }

        let nvfp4_scratch_rows = NVFP4_SCRATCH_MAX_ROWS.min(NVFP4_ROT_SCRATCH_MAX_ROWS);
        let (rot_off, pack_off, scale_off, scalars_off, rot_bytes, pack_bytes, scale_bytes) =
            if max_quant_k > 0 {
                // MXFP8 uses `scratch_e4m3` (1 B/elem, up to `NVFP4_SCRATCH_MAX_ROWS = 2048` rows,
                // ~32 MiB) and never reads BF16 `scratch_rot`. NVFP4 keeps `scratch_rot` bounded to
                // `512` rows (16 MiB) for cuBLASLt sub-chunks.
                let mxfp8_e4m3_bytes = if any_mxfp8 {
                    usize::try_from(NVFP4_SCRATCH_MAX_ROWS)? * usize::try_from(max_quant_k)?
                } else {
                    0
                };
                let nvfp4_rot_bytes = if any_nvfp4 {
                    usize::try_from(nvfp4_scratch_rows)? * usize::try_from(max_quant_k)? * 2
                } else {
                    0
                };
                let r_bytes = mxfp8_e4m3_bytes.max(nvfp4_rot_bytes);
                let p_bytes = if any_nvfp4 {
                    usize::try_from(nvfp4_scratch_rows)? * usize::try_from(max_quant_k / 2)?
                } else {
                    0
                };
                let mxfp8_s_bytes = if any_mxfp8 {
                    spark_runtime::cublaslt::block_scale_padded_bytes(
                        NVFP4_SCRATCH_MAX_ROWS,
                        max_quant_k,
                        spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
                    )
                } else {
                    0
                };
                let nvfp4_s_bytes = if any_nvfp4 {
                    spark_runtime::cublaslt::block_scale_padded_bytes(
                        nvfp4_scratch_rows,
                        max_quant_k,
                        spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
                    )
                } else {
                    0
                };
                let s_bytes = mxfp8_s_bytes.max(nvfp4_s_bytes);
                let r_off = total_bytes.next_multiple_of(ALIGNMENT);
                let p_off = (r_off + r_bytes).next_multiple_of(ALIGNMENT);
                let s_off = (p_off + p_bytes).next_multiple_of(ALIGNMENT);
                let sc_off = (s_off + s_bytes).next_multiple_of(ALIGNMENT);
                total_bytes = sc_off + ALIGNMENT;
                (r_off, p_off, s_off, sc_off, r_bytes, p_bytes, s_bytes)
            } else {
                (0, 0, 0, 0, 0, 0, 0)
            };

        let alloc_bytes = total_bytes.max(ALIGNMENT);
        let slab = gpu
            .alloc(alloc_bytes)
            .context("allocating GLM-5.3 FQ4 spine slab")?;
        gpu.memset(slab, 0, alloc_bytes)?;

        let quant_ctx = if max_quant_k > 0 {
            let quant_nvfp4_kernels = if any_nvfp4 {
                let rot_amax = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_rot_amax_sm121")
                    .context("resolving glm53_fq4_spine_rot_amax_sm121")?;
                let quant_128x4 = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_quant_128x4_sm121")
                    .context("resolving glm53_fq4_spine_quant_128x4_sm121")?;
                let rot_f16 = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_rot_f16_sm121")
                    .ok();
                let gemv_m1 = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_nvfp4_gemv_m1_sm121")
                    .ok();
                let gemv_m5 = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_nvfp4_gemv_m5_sm121")
                    .ok();
                let gemv_m8 = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_nvfp4_gemv_m8_sm121")
                    .ok();
                Some(Nvfp4QuantKernels {
                    rot_amax,
                    quant_128x4,
                    rot_f16,
                    gemv_m1,
                    gemv_m5,
                    gemv_m8,
                })
            } else {
                None
            };
            let quant_mxfp8_kernels = if any_mxfp8 {
                let qk = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_quant_mxfp8_128x4_sm121")
                    .context("resolving glm53_fq4_spine_quant_mxfp8_128x4_sm121")?;
                let g1 = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_mxfp8_gemv_m1_sm121")
                    .ok();
                let g5 = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_mxfp8_gemv_m5_sm121")
                    .ok();
                let g8 = gpu
                    .kernel(FQ4_GAUGE_MODULE, "glm53_fq4_spine_mxfp8_gemv_m8_sm121")
                    .ok();
                Some((qk, g1, g5, g8))
            } else {
                None
            };
            let tmp_in_bytes = max_quant_bf16_bytes.next_multiple_of(ALIGNMENT);
            let tmp_total = if any_nvfp4 {
                tmp_in_bytes
                    .checked_mul(2)
                    .context("GLM-5.3 FQ4 temporary spine staging overflow")?
            } else {
                tmp_in_bytes
            };
            let tmp_ptr = match gpu.alloc(tmp_total) {
                Ok(p) => p,
                Err(err) => {
                    let _ = gpu.free(slab);
                    return Err(err.context("allocating temporary spine staging buffer"));
                }
            };
            Some((
                quant_nvfp4_kernels,
                quant_mxfp8_kernels,
                tmp_ptr,
                DevicePtr(tmp_ptr.0 + tmp_in_bytes as u64),
            ))
        } else {
            None
        };

        let mut cursor: usize = 0;
        let mut native_tensors = BTreeMap::new();
        let mut linears = BTreeMap::new();
        let mut nvfp4_linear_count: usize = 0;
        let mut mxfp8_linear_count: usize = 0;
        let mut router_biases = Vec::with_capacity(MOE_LAYERS);
        let mut stage = Vec::with_capacity(64 * 1024 * 1024);

        let upload_res: Result<()> = (|| {
            let default_stream = gpu.default_stream();
            for sp in &shard_paths {
                let mut sh = SpineShard::open(sp)?;
                let mut names: Vec<String> = sh.tensors.keys().cloned().collect();
                names.sort();
                for name in names {
                    let info = sh.tensor_info(&name)?;
                    let fmt = spine_linear_format(&name, &info, spine_mode, bf16_lm_head);
                    if fmt == SpineLinearFmt::Mxfp8
                        && let Some((_, Some((mxfp8_k, gemv_m1, gemv_m5, gemv_m8)), tmp_in, _)) =
                            quant_ctx
                    {
                        const MXFP8_CHUNK_ROWS: u32 = 16_384;
                        let stem = name
                            .strip_suffix(".weight")
                            .context("MXFP8 spine tensor missing .weight suffix")?;
                        let size_n = u32::try_from(info.shape[0])?;
                        let size_k = u32::try_from(info.shape[1])?;
                        let e4m3_len = usize::try_from(size_n)? * usize::try_from(size_k)?;
                        let sc_len = spark_runtime::cublaslt::block_scale_padded_bytes(
                            size_n,
                            size_k,
                            spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
                        );
                        let tile128_sc_bytes = spark_runtime::cublaslt::block_scale_padded_bytes(
                            128,
                            size_k,
                            spark_runtime::cublaslt::MXFP8_BLOCK_SIZE,
                        );

                        cursor = cursor.next_multiple_of(ALIGNMENT);
                        let e4m3_ptr = DevicePtr(slab.0 + cursor as u64);
                        cursor += e4m3_len;

                        cursor = cursor.next_multiple_of(ALIGNMENT);
                        let sc_ptr = DevicePtr(slab.0 + cursor as u64);
                        cursor += sc_len;

                        let mut row0: u32 = 0;
                        while row0 < size_n {
                            let rows_this = (size_n - row0).min(MXFP8_CHUNK_ROWS);
                            let rel_off = usize::try_from(row0)? * usize::try_from(size_k)? * 2;
                            let chunk_bytes =
                                usize::try_from(rows_this)? * usize::try_from(size_k)? * 2;
                            sh.read_slice(&info, rel_off, chunk_bytes, &mut stage)?;
                            gpu.copy_h2d(&stage, tmp_in)?;

                            let dst_e4m3 = DevicePtr(
                                e4m3_ptr.0
                                    + (usize::try_from(row0)? * usize::try_from(size_k)?) as u64,
                            );
                            let dst_sc = DevicePtr(
                                sc_ptr.0
                                    + ((usize::try_from(row0)? / 128) * tile128_sc_bytes) as u64,
                            );
                            let grid = [size_k / 128, rows_this.div_ceil(4), 1];
                            KernelLaunch::new(gpu, mxfp8_k)
                                .grid(grid)
                                .block([128, 1, 1])
                                .arg_ptr(tmp_in)
                                .arg_ptr(dst_e4m3)
                                .arg_ptr(dst_sc)
                                .arg_u32(rows_this)
                                .arg_u32(size_k)
                                .launch(default_stream)?;
                            if size_n > MXFP8_CHUNK_ROWS {
                                gpu.synchronize(default_stream)?;
                            }
                            row0 += rows_this;
                        }

                        let lin = Glm53Exl3Linear::from_native_mxfp8(
                            stem.to_string(),
                            size_k,
                            size_n,
                            Glm53NativeMxfp8Linear {
                                weight_e4m3: Glm53Exl3Buffer {
                                    ptr: e4m3_ptr,
                                    bytes: e4m3_len,
                                },
                                weight_scale_128x4: Glm53Exl3Buffer {
                                    ptr: sc_ptr,
                                    bytes: sc_len,
                                },
                                scratch_e4m3: Glm53Exl3Buffer {
                                    ptr: DevicePtr(slab.0 + rot_off as u64),
                                    bytes: rot_bytes,
                                },
                                scratch_scale_128x4: Glm53Exl3Buffer {
                                    ptr: DevicePtr(slab.0 + scale_off as u64),
                                    bytes: scale_bytes,
                                },
                                scratch_max_rows: NVFP4_SCRATCH_MAX_ROWS,
                                quant_128x4_kernel: mxfp8_k,
                                gemv_m1_kernel: gemv_m1,
                                gemv_m5_kernel: gemv_m5,
                                gemv_m8_kernel: gemv_m8,
                            },
                        )?;
                        linears.insert(stem.to_string(), lin);
                        mxfp8_linear_count += 1;
                        continue;
                    }
                    if fmt == SpineLinearFmt::Nvfp4
                        && let Some((Some(nvfp4_k), _, tmp_in, tmp_rot)) = quant_ctx
                    {
                        let rot_k = nvfp4_k.rot_amax;
                        let quant_k = nvfp4_k.quant_128x4;
                        let stem = name
                            .strip_suffix(".weight")
                            .context("NVFP4 spine tensor missing .weight suffix")?;
                        let size_n = u32::try_from(info.shape[0])?;
                        let size_k = u32::try_from(info.shape[1])?;
                        let e2m1_len = usize::try_from(size_n)? * usize::try_from(size_k / 2)?;
                        let sc_len = spark_runtime::cublaslt::block_scale_padded_bytes(
                            size_n,
                            size_k,
                            spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
                        );

                        cursor = cursor.next_multiple_of(ALIGNMENT);
                        let e2m1_ptr = DevicePtr(slab.0 + cursor as u64);
                        cursor += e2m1_len;

                        cursor = cursor.next_multiple_of(ALIGNMENT);
                        let sc_ptr = DevicePtr(slab.0 + cursor as u64);
                        cursor += sc_len;

                        sh.read_bytes(&name, &mut stage)?;
                        gpu.copy_h2d(&stage, tmp_in)?;

                        let d_amax = DevicePtr(slab.0 + scalars_off as u64);
                        let d_alpha = DevicePtr(d_amax.0 + 4);
                        gpu.memset_u32_async(d_amax, 0, 1, default_stream)?;

                        let grid = [size_k / 128, size_n.div_ceil(4), 1];
                        KernelLaunch::new(gpu, rot_k)
                            .grid(grid)
                            .block([128, 1, 1])
                            .arg_ptr(tmp_in)
                            .arg_ptr(tmp_rot)
                            .arg_ptr(d_amax)
                            .arg_u32(size_n)
                            .arg_u32(size_k)
                            .launch(default_stream)?;

                        KernelLaunch::new(gpu, quant_k)
                            .grid(grid)
                            .block([128, 1, 1])
                            .arg_ptr(tmp_rot)
                            .arg_ptr(d_amax)
                            .arg_ptr(e2m1_ptr)
                            .arg_ptr(sc_ptr)
                            .arg_ptr(d_alpha)
                            .arg_f32(1.0f32)
                            .arg_u32(size_n)
                            .arg_u32(size_k)
                            .launch(default_stream)?;

                        let mut s2_bytes = [0u8; 4];
                        gpu.copy_d2h_on_stream(d_alpha, &mut s2_bytes, default_stream)?;
                        let weight_s2_bits = u32::from_le_bytes(s2_bytes);

                        let lin = Glm53Exl3Linear::from_native_nvfp4(
                            stem.to_string(),
                            size_k,
                            size_n,
                            Glm53NativeNvfp4Linear {
                                weight_e2m1: Glm53Exl3Buffer {
                                    ptr: e2m1_ptr,
                                    bytes: e2m1_len,
                                },
                                weight_scale_128x4: Glm53Exl3Buffer {
                                    ptr: sc_ptr,
                                    bytes: sc_len,
                                },
                                weight_s2_bits,
                                scratch_rot_bf16: Glm53Exl3Buffer {
                                    ptr: DevicePtr(slab.0 + rot_off as u64),
                                    bytes: rot_bytes,
                                },
                                scratch_packed_e2m1: Glm53Exl3Buffer {
                                    ptr: DevicePtr(slab.0 + pack_off as u64),
                                    bytes: pack_bytes,
                                },
                                scratch_scale_128x4: Glm53Exl3Buffer {
                                    ptr: DevicePtr(slab.0 + scale_off as u64),
                                    bytes: scale_bytes,
                                },
                                scratch_scalars: Glm53Exl3Buffer {
                                    ptr: d_amax,
                                    bytes: ALIGNMENT,
                                },
                                scratch_max_rows: nvfp4_scratch_rows,
                                rot_amax_kernel: rot_k,
                                quant_128x4_kernel: quant_k,
                            },
                        )?
                        .with_nvfp4_gemv_kernels(
                            nvfp4_k.rot_f16,
                            nvfp4_k.gemv_m1,
                            nvfp4_k.gemv_m5,
                            nvfp4_k.gemv_m8,
                        );
                        linears.insert(stem.to_string(), lin);
                        nvfp4_linear_count += 1;
                        continue;
                    }

                    cursor = cursor.next_multiple_of(ALIGNMENT);
                    let ptr = DevicePtr(slab.0 + cursor as u64);
                    let len = usize::try_from(info.offsets.1 - info.offsets.0)
                        .context("spine tensor byte_len overflow")?;
                    const STREAM_CHUNK_BYTES: usize = 128 * 1024 * 1024;
                    let mut off = 0usize;
                    while off < len {
                        let chunk = (len - off).min(STREAM_CHUNK_BYTES);
                        sh.read_slice(&info, off, chunk, &mut stage)?;
                        gpu.copy_h2d(&stage, DevicePtr(ptr.0 + off as u64))?;
                        off += chunk;
                    }
                    cursor += len;

                    if let Some(rest) = name.strip_prefix("model.language_model.layers.")
                        && let Some((l_str, tail)) = rest.split_once('.')
                        && tail == "mlp.gate.e_score_correction_bias"
                        && let Ok(l) = l_str.parse::<usize>()
                    {
                        let bias: Vec<f32> = stage
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        router_biases.push((l, bias));
                    }

                    let ndtype = match info.dtype.as_str() {
                        "BF16" => Glm53Exl3NativeDtype::Bf16,
                        "F32" => Glm53Exl3NativeDtype::F32,
                        other => bail!("unsupported spine tensor dtype `{other}` at `{name}`"),
                    };

                    let canonical_name = if let Some(stem) = name.strip_suffix(".A_log_folded") {
                        format!("{stem}.A_log")
                    } else {
                        name.clone()
                    };
                    let view = Glm53Exl3NativeTensor::from_raw_parts(
                        canonical_name.clone(),
                        ptr,
                        ndtype,
                        info.shape.clone(),
                        len,
                        false,
                    )?;
                    native_tensors.insert(canonical_name, view);

                    if ndtype == Glm53Exl3NativeDtype::Bf16
                        && info.shape.len() == 2
                        && let Some(stem) = name.strip_suffix(".weight")
                    {
                        let lin = Glm53Exl3Linear::from_native_bf16(
                            stem.to_string(),
                            u32::try_from(info.shape[1])?,
                            u32::try_from(info.shape[0])?,
                            Glm53Exl3Buffer { ptr, bytes: len },
                        )?;
                        linears.insert(stem.to_string(), lin);
                    }
                }
                drop_page_cache(&sh.file);
            }
            Ok(())
        })();

        if let Some((_, _, tmp_ptr, _)) = quant_ctx {
            let _ = gpu.synchronize(gpu.default_stream());
            let _ = gpu.free(tmp_ptr);
        }

        if let Err(err) = upload_res {
            let _ = gpu.free(slab);
            return Err(err);
        }

        tracing::info!(
            "GLM-5.3-Flash spine uploaded: {:.2} GB ({:.2} GiB) | {} BF16/F32 + {} MXFP8 + {} Hadamard-128 NVFP4",
            alloc_bytes as f64 / 1e9,
            alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            native_tensors.len(),
            mxfp8_linear_count,
            nvfp4_linear_count,
        );

        Ok(Self {
            native_store: Glm53Exl3NativeStore::from_owned_slab(native_tensors, slab, alloc_bytes),
            linears,
            router_biases,
        })
    }

    pub fn router_biases(&self) -> &[(usize, Vec<f32>)] {
        &self.router_biases
    }

    /// Assemble typed `Glm53Exl3TargetWeights` and construct `Glm53Exl3Model::new_fq4_batched`.
    pub fn into_model(
        self,
        gpu: Arc<dyn GpuBackend>,
        custom_routed: Arc<dyn Glm53CustomRoutedMoe>,
        positions: u32,
    ) -> Result<Glm53Exl3Model> {
        self.into_model_with_max_batch(gpu, custom_routed, positions, 1)
    }

    /// Assemble typed `Glm53Exl3TargetWeights` and construct `Glm53Exl3Model::new_fq4_batched`
    /// with CLI `max_batch_size` (overridden by `ATLAS_GLM53_FQ4_MAX_BATCH` when explicitly set).
    pub fn into_model_with_max_batch(
        self,
        gpu: Arc<dyn GpuBackend>,
        custom_routed: Arc<dyn Glm53CustomRoutedMoe>,
        positions: u32,
        max_batch_size: usize,
    ) -> Result<Glm53Exl3Model> {
        let take_n = |name: &str| -> Result<Glm53Exl3NativeTensor> {
            self.native_store
                .get(name)
                .cloned()
                .with_context(|| format!("GLM-5.3 FQ4 spine missing native tensor `{name}`"))
        };
        let take_l = |name: &str| -> Result<Glm53Exl3Linear> {
            self.linears
                .get(name)
                .cloned()
                .with_context(|| format!("GLM-5.3 FQ4 spine missing linear `{name}`"))
        };

        let embedding = take_n("model.language_model.embed_tokens.weight")?;
        let output_norm = take_n("model.language_model.norm.weight")?;
        let lm_head = take_l("lm_head")?;

        let mut layers = Vec::with_capacity(GLM53_EXL3_TARGET_LAYERS);
        for layer in 0..GLM53_EXL3_TARGET_LAYERS as u32 {
            let root = format!("model.language_model.layers.{layer}");
            let norms = Glm53Exl3NormWeights {
                attention: take_n(&format!("{root}.input_layernorm.weight"))?,
                ffn: take_n(&format!("{root}.post_attention_layernorm.weight"))?,
            };
            let hyper_branch = |branch: &str| -> Result<Glm53Exl3HyperBranchWeights> {
                Ok(Glm53Exl3HyperBranchWeights {
                    base: take_n(&format!("{root}.hc_{branch}_base"))?,
                    function: take_n(&format!("{root}.hc_{branch}_fn"))?,
                    scale: take_n(&format!("{root}.hc_{branch}_scale"))?,
                })
            };
            let hyper = Glm53Exl3HyperWeights {
                attention: hyper_branch("attn")?,
                ffn: hyper_branch("ffn")?,
            };

            let attn = format!("{root}.self_attn");
            let attention = if layer % 4 == 3 {
                let kv_b = take_n(&format!("{attn}.kv_b_proj.weight"))?;
                ensure!(
                    kv_b.shape() == [32_768, 512],
                    "GLM-5.3 FQ4 DSA kv_b shape drift"
                );
                let mut k_b = Vec::with_capacity(64);
                let mut v_b = Vec::with_capacity(64);
                for head in 0..64u64 {
                    let base = head * 512;
                    k_b.push(kv_b.bf16_matrix_rows(base, 256)?);
                    v_b.push(kv_b.bf16_matrix_rows(base + 256, 256)?);
                }
                Glm53Exl3AttentionWeights::Dsa(Glm53Exl3DsaWeights {
                    q_a: take_l(&format!("{attn}.q_a_proj"))?,
                    q_b: take_l(&format!("{attn}.q_b_proj"))?,
                    kv_a: take_l(&format!("{attn}.kv_a_proj_with_mqa"))?,
                    output: take_l(&format!("{attn}.o_proj"))?,
                    indexer_q_b: take_l(&format!("{attn}.indexer.wq_b"))?,
                    q_a_norm: take_n(&format!("{attn}.q_a_layernorm.weight"))?,
                    kv_a_norm: take_n(&format!("{attn}.kv_a_layernorm.weight"))?,
                    k_b,
                    v_b,
                    indexer_proj: take_n(&format!("{attn}.indexer.weights_proj.weight"))?,
                    indexer_k: take_n(&format!("{attn}.indexer.wk.weight"))?,
                    indexer_k_norm: take_n(&format!("{attn}.indexer.k_norm.weight"))?,
                    indexer_k_norm_bias: take_n(&format!("{attn}.indexer.k_norm.bias"))?,
                    compressor_ape: take_n(&format!("{attn}.indexer.index_kpool_compress_ape"))?,
                    compressor_gate: take_n(&format!("{attn}.indexer.index_kpool_compress_gate"))?,
                })
            } else {
                Glm53Exl3AttentionWeights::Kda(Glm53Exl3KdaWeights {
                    qkv: take_l(&format!("{attn}.qkv_proj"))?,
                    output: take_l(&format!("{attn}.o_proj"))?,
                    a_log: take_n(&format!("{attn}.A_log"))?,
                    beta: take_n(&format!("{attn}.b_proj.weight"))?,
                    conv: take_n(&format!("{attn}.conv1d.weight"))?,
                    dt_bias: take_n(&format!("{attn}.dt_bias"))?,
                    f_a: take_n(&format!("{attn}.f_a_proj.weight"))?,
                    f_b: take_n(&format!("{attn}.f_b_proj.weight"))?,
                    g_a: take_n(&format!("{attn}.g_a_proj.weight"))?,
                    g_b: take_n(&format!("{attn}.g_b_proj.weight"))?,
                    norm: take_n(&format!("{attn}.o_norm.weight"))?,
                })
            };

            let mlp = format!("{root}.mlp");
            let ffn = if (layer as usize) < FIRST_MOE_LAYER {
                Glm53Exl3FfnWeights::Dense(Glm53Exl3DenseFfnWeights {
                    gate: take_l(&format!("{mlp}.gate_proj"))?,
                    up: take_l(&format!("{mlp}.up_proj"))?,
                    down: take_l(&format!("{mlp}.down_proj"))?,
                })
            } else {
                let shared = Glm53Exl3ExpertWeights {
                    gate: take_l(&format!("{mlp}.shared_experts.gate_proj"))?,
                    up: take_l(&format!("{mlp}.shared_experts.up_proj"))?,
                    down: take_l(&format!("{mlp}.shared_experts.down_proj"))?,
                };
                Glm53Exl3FfnWeights::Moe(Glm53Exl3MoeWeights {
                    router: take_n(&format!("{mlp}.gate.weight"))?,
                    expert_bias: take_n(&format!("{mlp}.gate.e_score_correction_bias"))?,
                    experts: Vec::new(),
                    shared,
                    custom_routed: Some(custom_routed.clone()),
                })
            };

            layers.push(Glm53Exl3TargetLayerWeights {
                index: layer,
                norms,
                hyper,
                attention,
                ffn,
            });
        }

        let weights = Glm53Exl3TargetWeights {
            embedding,
            output_norm,
            lm_head,
            layers,
        };
        let env_max_batch = std::env::var("ATLAS_GLM53_FQ4_MAX_BATCH").ok();
        let max_batch = resolve_fq4_max_batch(max_batch_size, env_max_batch.as_deref());
        Glm53Exl3Model::new_fq4_batched(gpu, self.native_store, weights, positions, max_batch)
    }
}

/// Resolve the GLM-5.3 FQ4 batch capacity in `1..=8`: explicit operator
/// `ATLAS_GLM53_FQ4_MAX_BATCH` overrides CLI `--max-batch-size`; otherwise
/// the CLI `max_batch_size` is used directly (clamped to `1..=8`).
#[must_use]
fn resolve_fq4_max_batch(cli_max_batch: usize, env_override: Option<&str>) -> u32 {
    env_override
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or_else(|| u32::try_from(cli_max_batch).unwrap_or(u32::MAX))
        .clamp(1, 8)
}

#[derive(Clone, Copy)]
struct Glm53Fq4Kernels {
    dfloat4_moe: KernelHandle,
    e8f16_moe: KernelHandle,
    e8f16_persistent_moe: KernelHandle,
    e8f16_w13_persistent_moe: KernelHandle,
    e8f16_persistent_moe_csr: KernelHandle,
    e8f16_w13_persistent_moe_csr: KernelHandle,
    prep_decode: KernelHandle,
    prep_tokens: KernelHandle,
    gather_verify_inputs: KernelHandle,
    prep_grouped: KernelHandle,
    swiglu_quant_w2: KernelHandle,
    swiglu_quant_w2_csr: KernelHandle,
    reduce_picks: KernelHandle,
    gather_ptrs_decode: KernelHandle,
    compact_verify_slots: KernelHandle,
    compact_prefill_slots: KernelHandle,
    csr_bucket_prefill: KernelHandle,
}

#[derive(Clone, Copy)]
struct E8CodebookDevice {
    cb_base: DevicePtr,
    cb_meta: DevicePtr,
    cb_direct: DevicePtr,
}

struct DecodeScratch {
    slot_w1_ptrs: DevicePtr,
    slot_w3_ptrs: DevicePtr,
    slot_w2_ptrs: DevicePtr,
    x_rot: DevicePtr,
    a_packed: DevicePtr,
    a_scale: DevicePtr,
    a_scale2: DevicePtr,
    gate: DevicePtr,
    up: DevicePtr,
    h_rot: DevicePtr,
    h_packed: DevicePtr,
    h_scale: DevicePtr,
    h_scale2: DevicePtr,
    down: DevicePtr,
}

struct PrefillScratch {
    max_t: usize,
    legacy_max_t: usize,
    max_slots: usize,
    csr_offsets: DevicePtr,
    csr_row2tok: DevicePtr,
    csr_work_eid: DevicePtr,
    csr_work_row_start: DevicePtr,
    csr_work_cnt: DevicePtr,
    csr_num_chunks: DevicePtr,
    slot_expert_ids: DevicePtr,
    slot_src_tok: DevicePtr,
    tok2row: DevicePtr,
    slot_w1_ptrs: DevicePtr,
    slot_w3_ptrs: DevicePtr,
    slot_w2_ptrs: DevicePtr,
    tok_x_rot: DevicePtr,
    tok_a_packed: DevicePtr,
    tok_a_scale: DevicePtr,
    tok_a_scale2: DevicePtr,
    x_rot: DevicePtr,
    a_packed: DevicePtr,
    a_scale: DevicePtr,
    a_scale2: DevicePtr,
    gate: DevicePtr,
    up: DevicePtr,
    h_rot: DevicePtr,
    h_packed: DevicePtr,
    h_scale: DevicePtr,
    h_scale2: DevicePtr,
    down: DevicePtr,
}

/// Pre-allocated device scratch & kernel handles for [`Glm53Fq4RoutedMoe`], separated from
/// [`Fq4ExpertArena`] binding so all MoE activation scratch is allocated BEFORE the expert arena
/// computes its exact post-init UMA residency budget.
pub struct Glm53Fq4RoutedMoeScratch {
    k: Glm53Fq4Kernels,
    e8_cb: E8CodebookDevice,
    decode: DecodeScratch,
    prefill: PrefillScratch,
    allocs: DeviceAllocs,
}

/// Whether `Glm53Fq4RoutedMoeScratch` should allocate BF16 EoRA rotation buffers (`x_rot`, `h_rot`).
/// `fq4-e8f16` stores have `eora_rank == 0` on every projection, so omitting these buffers saves
/// up to `~82 MiB` of UMA scratch during layer-major prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fq4EoraScratchMode {
    Allocate,
    Omit,
}

impl Glm53Fq4RoutedMoeScratch {
    pub fn new(shared: Arc<dyn GpuBackend>) -> Result<Self> {
        Self::new_with_eora_mode(shared, Fq4EoraScratchMode::Allocate)
    }

    pub fn new_with_eora_mode(
        shared: Arc<dyn GpuBackend>,
        eora_mode: Fq4EoraScratchMode,
    ) -> Result<Self> {
        let gpu: &dyn GpuBackend = shared.as_ref();
        let req = |name: &str| -> Result<KernelHandle> {
            gpu.kernel(FQ4_GAUGE_MODULE, name)
                .with_context(|| format!("resolving kernel {FQ4_GAUGE_MODULE}::{name}"))
        };
        let k = Glm53Fq4Kernels {
            dfloat4_moe: req("fq4_dfloat4_moe_sm121")?,
            e8f16_moe: req("fq4_e8f16_moe_sm121")?,
            e8f16_persistent_moe: req("fq4_e8f16_persistent_moe_sm121")?,
            e8f16_w13_persistent_moe: req("fq4_e8f16_w13_persistent_moe_sm121")?,
            e8f16_persistent_moe_csr: req("fq4_e8f16_persistent_moe_csr_sm121")?,
            e8f16_w13_persistent_moe_csr: req("fq4_e8f16_w13_persistent_moe_csr_sm121")?,
            prep_decode: req("glm53_fq4_prepare_input_decode_sm121")?,
            prep_tokens: req("glm53_fq4_prepare_tokens_sm121")?,
            gather_verify_inputs: req("glm53_fq4_gather_verify_inputs_sm121")?,
            prep_grouped: req("glm53_fq4_prepare_input_grouped_sm121")?,
            swiglu_quant_w2: req("glm53_fq4_swiglu_quant_w2_sm121")?,
            swiglu_quant_w2_csr: req("glm53_fq4_swiglu_quant_w2_csr_sm121")?,
            reduce_picks: req("glm53_fq4_reduce_picks_add_shared_bf16")?,
            gather_ptrs_decode: req("glm53_fq4_gather_ptrs_decode_sm121")?,
            compact_verify_slots: req("glm53_fq4_compact_verify_slots_sm121")?,
            compact_prefill_slots: req("glm53_fq4_compact_prefill_slots_sm121")?,
            csr_bucket_prefill: req("glm53_fq4_csr_bucket_prefill_sm121")?,
        };

        let mut allocs = DeviceAllocs::owned(shared.clone());
        let cb = atlas_quant::e8_nvfp4::global_e8_codebook();
        let up_u32 = |s: &[u32], allocs: &mut DeviceAllocs| -> Result<DevicePtr> {
            let bytes = bytemuck_u32(s);
            let p = allocs.alloc(gpu, bytes.len().max(256))?;
            gpu.copy_h2d(bytes, p)?;
            Ok(p)
        };
        let meta_bytes: Vec<u8> = cb
            .bucket_meta_table()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let cb_meta = allocs.alloc(gpu, meta_bytes.len().max(256))?;
        gpu.copy_h2d(&meta_bytes, cb_meta)?;
        let e8_cb = E8CodebookDevice {
            cb_base: up_u32(cb.bucket_base_table(), &mut allocs)?,
            cb_meta,
            cb_direct: up_u32(cb.direct_words_table(), &mut allocs)?,
        };

        let mut zalloc = |bytes: usize| -> Result<DevicePtr> {
            let sz = bytes.max(256);
            let p = allocs.alloc(gpu, sz)?;
            gpu.memset(p, 0, sz)?;
            Ok(p)
        };

        let alloc_eora = eora_mode == Fq4EoraScratchMode::Allocate;
        let decode = DecodeScratch {
            slot_w1_ptrs: zalloc(MAX_DECODE_PICKS * 8)?,
            slot_w3_ptrs: zalloc(MAX_DECODE_PICKS * 8)?,
            slot_w2_ptrs: zalloc(MAX_DECODE_PICKS * 8)?,
            x_rot: if alloc_eora {
                zalloc(MAX_DECODE_PICKS * HIDDEN * 2)?
            } else {
                DevicePtr::NULL
            },
            a_packed: zalloc(MAX_DECODE_PICKS * (HIDDEN / 2))?,
            a_scale: zalloc(MAX_DECODE_PICKS * (HIDDEN / 16))?,
            a_scale2: zalloc(MAX_DECODE_PICKS * 4)?,
            gate: zalloc(MAX_DECODE_PICKS * INTER * 2)?,
            up: zalloc(MAX_DECODE_PICKS * INTER * 2)?,
            h_rot: if alloc_eora {
                zalloc(MAX_DECODE_PICKS * INTER * 2)?
            } else {
                DevicePtr::NULL
            },
            h_packed: zalloc(MAX_DECODE_PICKS * (INTER / 2))?,
            h_scale: zalloc(MAX_DECODE_PICKS * (INTER / 16))?,
            h_scale2: zalloc(MAX_DECODE_PICKS * 4)?,
            down: zalloc(MAX_DECODE_PICKS * HIDDEN * 2)?,
        };

        let layer_major = std::env::var("ATLAS_GLM53_LAYER_MAJOR_PREFILL").as_deref() == Ok("1");
        let requested_lm_rows = std::env::var("ATLAS_GLM53_LAYER_MAJOR_PREFILL_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(PREFILL_CHUNK_T);
        let max_t = if layer_major {
            requested_lm_rows.clamp(16, PREFILL_CHUNK_T)
        } else {
            16
        };
        let verify_rows = MAX_DECODE_PICKS * MAX_DECODE_T;
        let max_picks = max_t * TOP_K;
        let (legacy_max_t, max_slots, slot_rows) = if alloc_eora {
            let lt = max_t.min(LEGACY_PREFILL_CHUNK_T);
            let ls = if layer_major {
                (lt * TOP_K) / M_TILE + EXPERTS
            } else {
                (lt * TOP_K).min(EXPERTS)
            }
            .max(MAX_DECODE_PICKS);
            let lr = (ls * M_TILE).max(verify_rows);
            (lt, ls, lr)
        } else {
            // On `e8f16` checkpoints (`eora_rank == 0`), resident prefill uses the flat CSR path
            // (`max_picks` rows, reading `tok_a_*` directly via `csr_row2tok`), so `slot_*` and
            // `a_packed/a_scale/a_scale2` stay bounded to `DFlash2` verify (`64` slots x `8` rows
            // = `512` rows, ~1.13 MiB). Tiered fallback clamps its loop step to `legacy_max_t` so
            // `num_slots * M_TILE <= slot_rows` always holds.
            let lt = (verify_rows / M_TILE / TOP_K).clamp(1, max_t.min(LEGACY_PREFILL_CHUNK_T));
            (lt, MAX_DECODE_PICKS, verify_rows)
        };
        let buf_rows = max_picks.max(slot_rows);
        let max_csr_chunks = EXPERTS + max_picks.div_ceil(64) + 1;
        let prefill = PrefillScratch {
            max_t,
            legacy_max_t,
            max_slots,
            csr_offsets: zalloc((EXPERTS + 1) * 4)?,
            csr_row2tok: zalloc(max_picks * 4)?,
            csr_work_eid: zalloc(max_csr_chunks * 4)?,
            csr_work_row_start: zalloc(max_csr_chunks * 4)?,
            csr_work_cnt: zalloc(max_csr_chunks * 4)?,
            csr_num_chunks: zalloc(4)?,
            slot_expert_ids: zalloc(max_slots * 4)?,
            slot_src_tok: zalloc(slot_rows * 4)?,
            tok2row: zalloc(max_picks.max(MAX_DECODE_PICKS) * 4)?,
            slot_w1_ptrs: zalloc(max_slots * 8)?,
            slot_w3_ptrs: zalloc(max_slots * 8)?,
            slot_w2_ptrs: zalloc(max_slots * 8)?,
            tok_x_rot: if alloc_eora {
                zalloc(max_t * HIDDEN * 2)?
            } else {
                DevicePtr::NULL
            },
            tok_a_packed: zalloc(max_t * (HIDDEN / 2))?,
            tok_a_scale: zalloc(max_t * (HIDDEN / 16))?,
            tok_a_scale2: zalloc(max_t * 4)?,
            x_rot: if alloc_eora {
                zalloc(slot_rows * HIDDEN * 2)?
            } else {
                DevicePtr::NULL
            },
            a_packed: zalloc(slot_rows * (HIDDEN / 2))?,
            a_scale: zalloc(slot_rows * (HIDDEN / 16))?,
            a_scale2: zalloc(slot_rows * 4)?,
            gate: zalloc(buf_rows * INTER * 2)?,
            up: zalloc(buf_rows * INTER * 2)?,
            h_rot: if alloc_eora {
                zalloc(buf_rows * INTER * 2)?
            } else {
                DevicePtr::NULL
            },
            h_packed: zalloc(buf_rows * (INTER / 2))?,
            h_scale: zalloc(buf_rows * (INTER / 16))?,
            h_scale2: zalloc(buf_rows * 4)?,
            down: zalloc(buf_rows * HIDDEN * 2)?,
        };

        Ok(Self {
            k,
            e8_cb,
            decode,
            prefill,
            allocs,
        })
    }
}

/// Zero-Pruning (`288/288` experts) Matrix-Gauge `DFloat4` / Gosset `E8-16` Routed MoE for `GLM-5.3-Flash`.
pub struct Glm53Fq4RoutedMoe {
    k: Glm53Fq4Kernels,
    e8_cb: E8CodebookDevice,
    arena: Arc<Fq4ExpertArena>,
    decode: DecodeScratch,
    prefill: PrefillScratch,
    swiglu_limit: f32,
    _allocs: DeviceAllocs,
}

impl Glm53Fq4RoutedMoe {
    pub fn from_scratch(scratch: Glm53Fq4RoutedMoeScratch, arena: Arc<Fq4ExpertArena>) -> Self {
        Self {
            k: scratch.k,
            e8_cb: scratch.e8_cb,
            arena,
            decode: scratch.decode,
            prefill: scratch.prefill,
            swiglu_limit: 10.0,
            _allocs: scratch.allocs,
        }
    }

    pub fn new(shared: Arc<dyn GpuBackend>, arena: Arc<Fq4ExpertArena>) -> Result<Self> {
        Ok(Self::from_scratch(
            Glm53Fq4RoutedMoeScratch::new(shared)?,
            arena,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfloat4_proj(
        &self,
        gpu: &dyn GpuBackend,
        proj: &Fq4ProjMetaDevice,
        a_packed: DevicePtr,
        a_scale: DevicePtr,
        a_scale2: DevicePtr,
        x_rot_bf16: DevicePtr,
        slot_stream_ptrs: DevicePtr,
        active_expert_ids: DevicePtr,
        c_bf16: DevicePtr,
        m_per_slot: u32,
        num_slots: u32,
        stream: u64,
    ) -> Result<()> {
        let eora_x = if proj.eora_rank > 0 {
            x_rot_bf16
        } else {
            DevicePtr::NULL
        };
        if self.arena.is_e8f16() {
            let _ = self.k.e8f16_moe;
            let total_tiles = proj
                .n
                .div_ceil(CTA_BN)
                .saturating_mul(m_per_slot.div_ceil(16))
                .saturating_mul(num_slots);
            // GB10 (`sm_121a`) has 48 SMs x 2 CTAs/SM (`43 KB` static smem/CTA) = 96 persistent CTAs.
            let persistent_ctas = total_tiles.clamp(1, 96);
            return KernelLaunch::new(gpu, self.k.e8f16_persistent_moe)
                .grid([persistent_ctas, 1, 1])
                .block([DF4_BLOCK_THREADS, 1, 1])
                .arg_ptr(a_packed)
                .arg_ptr(a_scale)
                .arg_ptr(a_scale2)
                .arg_ptr(eora_x)
                .arg_ptr(self.e8_cb.cb_base)
                .arg_ptr(self.e8_cb.cb_meta)
                .arg_ptr(self.e8_cb.cb_direct)
                .arg_ptr(proj.expert_delta_scale2)
                .arg_ptr(proj.expert_res_beta)
                .arg_ptr(proj.expert_row_bases)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(slot_stream_ptrs)
                .arg_ptr(proj.eora_l_fp8)
                .arg_ptr(proj.eora_l_scales)
                .arg_ptr(proj.eora_r_fp8)
                .arg_ptr(proj.eora_r_scales)
                .arg_ptr(proj.q_out_signs_u32)
                .arg_ptr(active_expert_ids)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(c_bf16)
                .arg_u32(m_per_slot)
                .arg_u32(proj.n)
                .arg_u32(proj.k)
                .arg_u32(proj.eora_rank)
                .arg_u32(proj.scale_group)
                .arg_u32(1)
                .arg_u32(num_slots)
                .launch(stream);
        }
        KernelLaunch::new(gpu, self.k.dfloat4_moe)
            .grid([proj.n.div_ceil(CTA_BN), m_per_slot.div_ceil(16), num_slots])
            .block([DF4_BLOCK_THREADS, 1, 1])
            .arg_ptr(a_packed)
            .arg_ptr(a_scale)
            .arg_ptr(a_scale2)
            .arg_ptr(eora_x)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(proj.e2m1_lut)
            .arg_ptr(proj.scale_lut)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(proj.expert_delta_scale2)
            .arg_ptr(proj.expert_row_bases)
            .arg_ptr(proj.expert_tile_headers)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(slot_stream_ptrs)
            .arg_ptr(proj.eora_l_fp8)
            .arg_ptr(proj.eora_l_scales)
            .arg_ptr(proj.eora_r_fp8)
            .arg_ptr(proj.eora_r_scales)
            .arg_ptr(proj.q_out_signs_u32)
            .arg_ptr(active_expert_ids)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(c_bf16)
            .arg_u32(m_per_slot)
            .arg_u32(proj.n)
            .arg_u32(proj.k)
            .arg_u32(proj.tile_k)
            .arg_u32(proj.eora_rank)
            .arg_u32(1)
            .launch(stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfloat4_w13_pair(
        &self,
        gpu: &dyn GpuBackend,
        w1: &Fq4ProjMetaDevice,
        w3: &Fq4ProjMetaDevice,
        a_packed: DevicePtr,
        a_scale: DevicePtr,
        a_scale2: DevicePtr,
        x_rot_bf16: DevicePtr,
        slot_w1_ptrs: DevicePtr,
        slot_w3_ptrs: DevicePtr,
        active_expert_ids: DevicePtr,
        c_gate_bf16: DevicePtr,
        c_up_bf16: DevicePtr,
        m_per_slot: u32,
        num_slots: u32,
        stream: u64,
    ) -> Result<()> {
        if self.arena.is_e8f16() {
            let eora_x = if w1.eora_rank > 0 || w3.eora_rank > 0 {
                x_rot_bf16
            } else {
                DevicePtr::NULL
            };
            let total_tiles =
                w1.n.div_ceil(CTA_BN)
                    .saturating_mul(2)
                    .saturating_mul(m_per_slot.div_ceil(16))
                    .saturating_mul(num_slots);
            let persistent_ctas = total_tiles.clamp(1, 96);
            return KernelLaunch::new(gpu, self.k.e8f16_w13_persistent_moe)
                .grid([persistent_ctas, 1, 1])
                .block([DF4_BLOCK_THREADS, 1, 1])
                .arg_ptr(a_packed)
                .arg_ptr(a_scale)
                .arg_ptr(a_scale2)
                .arg_ptr(eora_x)
                .arg_ptr(self.e8_cb.cb_base)
                .arg_ptr(self.e8_cb.cb_meta)
                .arg_ptr(self.e8_cb.cb_direct)
                .arg_ptr(w1.expert_delta_scale2)
                .arg_ptr(w1.expert_res_beta)
                .arg_ptr(w1.expert_row_bases)
                .arg_ptr(slot_w1_ptrs)
                .arg_ptr(w1.eora_l_fp8)
                .arg_ptr(w1.eora_l_scales)
                .arg_ptr(w1.eora_r_fp8)
                .arg_ptr(w1.eora_r_scales)
                .arg_ptr(w1.q_out_signs_u32)
                .arg_ptr(c_gate_bf16)
                .arg_ptr(w3.expert_delta_scale2)
                .arg_ptr(w3.expert_res_beta)
                .arg_ptr(w3.expert_row_bases)
                .arg_ptr(slot_w3_ptrs)
                .arg_ptr(w3.eora_l_fp8)
                .arg_ptr(w3.eora_l_scales)
                .arg_ptr(w3.eora_r_fp8)
                .arg_ptr(w3.eora_r_scales)
                .arg_ptr(w3.q_out_signs_u32)
                .arg_ptr(c_up_bf16)
                .arg_ptr(active_expert_ids)
                .arg_u32(m_per_slot)
                .arg_u32(w1.n)
                .arg_u32(w1.k)
                .arg_u32(w1.eora_rank)
                .arg_u32(w3.eora_rank)
                .arg_u32(w1.scale_group)
                .arg_u32(w3.scale_group)
                .arg_u32(1)
                .arg_u32(num_slots)
                .launch(stream);
        }
        self.launch_dfloat4_proj(
            gpu,
            w1,
            a_packed,
            a_scale,
            a_scale2,
            x_rot_bf16,
            slot_w1_ptrs,
            active_expert_ids,
            c_gate_bf16,
            m_per_slot,
            num_slots,
            stream,
        )?;
        self.launch_dfloat4_proj(
            gpu,
            w3,
            a_packed,
            a_scale,
            a_scale2,
            x_rot_bf16,
            slot_w3_ptrs,
            active_expert_ids,
            c_up_bf16,
            m_per_slot,
            num_slots,
            stream,
        )
    }

    /// Zero-sync `T = 1` decode path when 100% of experts (`288/288`) reside permanently in UMA:
    /// gathers `[8]` stream pointers straight from `resident_device_ptrs` on GPU with zero host sync.
    #[allow(clippy::too_many_arguments)]
    fn forward_decode_resident_zero_sync(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        all_ptrs: (DevicePtr, DevicePtr, DevicePtr),
        input_bf16: DevicePtr,
        route_ids_u32: DevicePtr,
        route_weights_f32: DevicePtr,
        shared_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let res = self.arena.layer(layer)?;
        let np_u32 = TOP_K as u32;
        let (all_w1, all_w3, all_w2) = all_ptrs;
        let x_rot = if res.w1.eora_rank > 0 || res.w3.eora_rank > 0 {
            self.decode.x_rot
        } else {
            DevicePtr::NULL
        };
        let h_rot = if res.w2.eora_rank > 0 {
            self.decode.h_rot
        } else {
            DevicePtr::NULL
        };

        KernelLaunch::new(gpu, self.k.prep_decode)
            .grid([1, 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(input_bf16)
            .arg_ptr(res.w1.q_in_signs_u32)
            .arg_ptr(x_rot)
            .arg_ptr(self.decode.a_packed)
            .arg_ptr(self.decode.a_scale)
            .arg_ptr(self.decode.a_scale2)
            .arg_u32(HIDDEN as u32)
            .launch(stream)?;

        KernelLaunch::new(gpu, self.k.gather_ptrs_decode)
            .grid([1, 1, 1])
            .block([64, 1, 1])
            .arg_ptr(route_ids_u32)
            .arg_ptr(all_w1)
            .arg_ptr(all_w3)
            .arg_ptr(all_w2)
            .arg_ptr(self.decode.slot_w1_ptrs)
            .arg_ptr(self.decode.slot_w3_ptrs)
            .arg_ptr(self.decode.slot_w2_ptrs)
            .arg_u32(np_u32)
            .launch(stream)?;

        self.launch_dfloat4_w13_pair(
            gpu,
            &res.w1,
            &res.w3,
            self.decode.a_packed,
            self.decode.a_scale,
            self.decode.a_scale2,
            x_rot,
            self.decode.slot_w1_ptrs,
            self.decode.slot_w3_ptrs,
            route_ids_u32,
            self.decode.gate,
            self.decode.up,
            1,
            np_u32,
            stream,
        )?;

        KernelLaunch::new(gpu, self.k.swiglu_quant_w2)
            .grid([np_u32, 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(self.decode.gate)
            .arg_ptr(self.decode.up)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(res.w2.q_in_signs_u32)
            .arg_ptr(h_rot)
            .arg_ptr(self.decode.h_packed)
            .arg_ptr(self.decode.h_scale)
            .arg_ptr(self.decode.h_scale2)
            .arg_u32(1)
            .arg_u32(INTER as u32)
            .arg_f32(self.swiglu_limit)
            .launch(stream)?;

        self.launch_dfloat4_proj(
            gpu,
            &res.w2,
            self.decode.h_packed,
            self.decode.h_scale,
            self.decode.h_scale2,
            h_rot,
            self.decode.slot_w2_ptrs,
            route_ids_u32,
            self.decode.down,
            1,
            np_u32,
            stream,
        )?;

        KernelLaunch::new(gpu, self.k.reduce_picks)
            .grid([(HIDDEN as u32).div_ceil(BLOCK), 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(self.decode.down)
            .arg_ptr(route_ids_u32)
            .arg_ptr(route_weights_f32)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(shared_bf16)
            .arg_ptr(output_bf16)
            .arg_u32(HIDDEN as u32)
            .arg_u32(1)
            .launch(stream)
    }

    /// Zero-sync `T = 2..=8` (`DFlash-2` speculative verification) grouped Tensor-Core path:
    /// deduplicates all `T * 8 <= 64` expert picks on GPU into compact `m_per_slot = T` slots,
    /// rotates and NVFP4-quantizes each of the `T` tokens once, and gathers only active rows.
    #[allow(clippy::too_many_arguments)]
    fn forward_verify_resident_zero_sync(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        t: usize,
        all_ptrs: (DevicePtr, DevicePtr, DevicePtr),
        input_bf16: DevicePtr,
        route_ids_u32: DevicePtr,
        route_weights_f32: DevicePtr,
        shared_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let res = self.arena.layer(layer)?;
        let picks = (t * TOP_K) as u32;
        let m_per_slot = t as u32;
        let (all_w1, all_w3, all_w2) = all_ptrs;

        // Unified zero-slack V2 flat-CSR path for `e8f16` (`eora_rank == 0`): eliminates
        // `gather_verify_inputs` and all `T`-row padding slack for both DFlash2 verify and C=2..=8
        // batched decode (normal L2-cached output stores via `enable_q_out = 1`).
        if self.arena.is_e8f16()
            && res.w1.eora_rank == 0
            && res.w3.eora_rank == 0
            && res.w2.eora_rank == 0
        {
            KernelLaunch::new(gpu, self.k.csr_bucket_prefill)
                .grid([1, 1, 1])
                .block([EXPERTS as u32, 1, 1])
                .arg_ptr(route_ids_u32)
                .arg_ptr(self.prefill.csr_offsets)
                .arg_ptr(self.prefill.csr_row2tok)
                .arg_ptr(self.prefill.tok2row)
                .arg_ptr(self.prefill.csr_work_eid)
                .arg_ptr(self.prefill.csr_work_row_start)
                .arg_ptr(self.prefill.csr_work_cnt)
                .arg_ptr(self.prefill.csr_num_chunks)
                .arg_u32(picks)
                .launch(stream)?;

            KernelLaunch::new(gpu, self.k.prep_tokens)
                .grid([t as u32, 1, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(input_bf16)
                .arg_ptr(res.w1.q_in_signs_u32)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(self.prefill.tok_a_packed)
                .arg_ptr(self.prefill.tok_a_scale)
                .arg_ptr(self.prefill.tok_a_scale2)
                .arg_u32(HIDDEN as u32)
                .launch(stream)?;

            KernelLaunch::new(gpu, self.k.e8f16_w13_persistent_moe_csr)
                .grid([96, 1, 1])
                .block([DF4_BLOCK_THREADS, 1, 1])
                .arg_ptr(self.prefill.tok_a_packed)
                .arg_ptr(self.prefill.tok_a_scale)
                .arg_ptr(self.prefill.tok_a_scale2)
                .arg_ptr(self.prefill.csr_row2tok)
                .arg_ptr(self.prefill.csr_offsets)
                .arg_ptr(self.prefill.csr_work_eid)
                .arg_ptr(self.prefill.csr_work_row_start)
                .arg_ptr(self.prefill.csr_work_cnt)
                .arg_ptr(self.prefill.csr_num_chunks)
                .arg_ptr(self.e8_cb.cb_base)
                .arg_ptr(self.e8_cb.cb_meta)
                .arg_ptr(self.e8_cb.cb_direct)
                .arg_ptr(res.w1.expert_delta_scale2)
                .arg_ptr(res.w1.expert_res_beta)
                .arg_ptr(res.w1.expert_row_bases)
                .arg_ptr(all_w1)
                .arg_ptr(res.w1.q_out_signs_u32)
                .arg_ptr(self.prefill.gate)
                .arg_ptr(res.w3.expert_delta_scale2)
                .arg_ptr(res.w3.expert_res_beta)
                .arg_ptr(res.w3.expert_row_bases)
                .arg_ptr(all_w3)
                .arg_ptr(res.w3.q_out_signs_u32)
                .arg_ptr(self.prefill.up)
                .arg_u32(EXPERTS as u32)
                .arg_u32(INTER as u32)
                .arg_u32(HIDDEN as u32)
                .arg_u32(res.w1.scale_group)
                .arg_u32(res.w3.scale_group)
                .arg_u32(1)
                .launch(stream)?;

            KernelLaunch::new(gpu, self.k.swiglu_quant_w2_csr)
                .grid([picks, 1, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(self.prefill.gate)
                .arg_ptr(self.prefill.up)
                .arg_ptr(res.w2.q_in_signs_u32)
                .arg_ptr(self.prefill.h_packed)
                .arg_ptr(self.prefill.h_scale)
                .arg_ptr(self.prefill.h_scale2)
                .arg_u32(INTER as u32)
                .arg_f32(self.swiglu_limit)
                .launch(stream)?;

            KernelLaunch::new(gpu, self.k.e8f16_persistent_moe_csr)
                .grid([96, 1, 1])
                .block([DF4_BLOCK_THREADS, 1, 1])
                .arg_ptr(self.prefill.h_packed)
                .arg_ptr(self.prefill.h_scale)
                .arg_ptr(self.prefill.h_scale2)
                .arg_ptr(self.prefill.csr_offsets)
                .arg_ptr(self.prefill.csr_work_eid)
                .arg_ptr(self.prefill.csr_work_row_start)
                .arg_ptr(self.prefill.csr_work_cnt)
                .arg_ptr(self.prefill.csr_num_chunks)
                .arg_ptr(self.e8_cb.cb_base)
                .arg_ptr(self.e8_cb.cb_meta)
                .arg_ptr(self.e8_cb.cb_direct)
                .arg_ptr(res.w2.expert_delta_scale2)
                .arg_ptr(res.w2.expert_res_beta)
                .arg_ptr(res.w2.expert_row_bases)
                .arg_ptr(all_w2)
                .arg_ptr(res.w2.q_out_signs_u32)
                .arg_ptr(self.prefill.down)
                .arg_u32(EXPERTS as u32)
                .arg_u32(HIDDEN as u32)
                .arg_u32(INTER as u32)
                .arg_u32(res.w2.scale_group)
                .arg_u32(1)
                .launch(stream)?;

            return KernelLaunch::new(gpu, self.k.reduce_picks)
                .grid([(HIDDEN as u32 / 8).div_ceil(BLOCK), t as u32, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(self.prefill.down)
                .arg_ptr(route_ids_u32)
                .arg_ptr(route_weights_f32)
                .arg_ptr(self.prefill.tok2row)
                .arg_ptr(shared_bf16)
                .arg_ptr(output_bf16)
                .arg_u32(HIDDEN as u32)
                .arg_u32(t as u32)
                .launch(stream);
        }
        let need_x_rot = res.w1.eora_rank > 0 || res.w3.eora_rank > 0;
        let tok_x_rot = if need_x_rot {
            self.decode.x_rot
        } else {
            DevicePtr::NULL
        };
        let slot_x_rot = if need_x_rot {
            self.prefill.x_rot
        } else {
            DevicePtr::NULL
        };
        let slot_h_rot = if res.w2.eora_rank > 0 {
            self.prefill.h_rot
        } else {
            DevicePtr::NULL
        };

        KernelLaunch::new(gpu, self.k.compact_verify_slots)
            .grid([1, 1, 1])
            .block([EXPERTS as u32, 1, 1])
            .arg_ptr(route_ids_u32)
            .arg_ptr(all_w1)
            .arg_ptr(all_w3)
            .arg_ptr(all_w2)
            .arg_ptr(self.prefill.slot_expert_ids)
            .arg_ptr(self.prefill.slot_w1_ptrs)
            .arg_ptr(self.prefill.slot_w3_ptrs)
            .arg_ptr(self.prefill.slot_w2_ptrs)
            .arg_ptr(self.prefill.slot_src_tok)
            .arg_ptr(self.prefill.tok2row)
            .arg_u32(picks)
            .arg_u32(m_per_slot)
            .launch(stream)?;

        KernelLaunch::new(gpu, self.k.prep_tokens)
            .grid([t as u32, 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(input_bf16)
            .arg_ptr(res.w1.q_in_signs_u32)
            .arg_ptr(tok_x_rot)
            .arg_ptr(self.decode.a_packed)
            .arg_ptr(self.decode.a_scale)
            .arg_ptr(self.decode.a_scale2)
            .arg_u32(HIDDEN as u32)
            .launch(stream)?;

        KernelLaunch::new(gpu, self.k.gather_verify_inputs)
            .grid([picks, 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(self.prefill.slot_expert_ids)
            .arg_ptr(self.prefill.slot_src_tok)
            .arg_ptr(tok_x_rot)
            .arg_ptr(self.decode.a_packed)
            .arg_ptr(self.decode.a_scale)
            .arg_ptr(self.decode.a_scale2)
            .arg_ptr(slot_x_rot)
            .arg_ptr(self.prefill.a_packed)
            .arg_ptr(self.prefill.a_scale)
            .arg_ptr(self.prefill.a_scale2)
            .arg_u32(m_per_slot)
            .arg_u32(HIDDEN as u32)
            .launch(stream)?;

        self.launch_dfloat4_w13_pair(
            gpu,
            &res.w1,
            &res.w3,
            self.prefill.a_packed,
            self.prefill.a_scale,
            self.prefill.a_scale2,
            slot_x_rot,
            self.prefill.slot_w1_ptrs,
            self.prefill.slot_w3_ptrs,
            self.prefill.slot_expert_ids,
            self.prefill.gate,
            self.prefill.up,
            m_per_slot,
            picks,
            stream,
        )?;

        KernelLaunch::new(gpu, self.k.swiglu_quant_w2)
            .grid([picks, 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(self.prefill.gate)
            .arg_ptr(self.prefill.up)
            .arg_ptr(self.prefill.slot_src_tok)
            .arg_ptr(res.w2.q_in_signs_u32)
            .arg_ptr(slot_h_rot)
            .arg_ptr(self.prefill.h_packed)
            .arg_ptr(self.prefill.h_scale)
            .arg_ptr(self.prefill.h_scale2)
            .arg_u32(m_per_slot)
            .arg_u32(INTER as u32)
            .arg_f32(self.swiglu_limit)
            .launch(stream)?;

        self.launch_dfloat4_proj(
            gpu,
            &res.w2,
            self.prefill.h_packed,
            self.prefill.h_scale,
            self.prefill.h_scale2,
            slot_h_rot,
            self.prefill.slot_w2_ptrs,
            self.prefill.slot_expert_ids,
            self.prefill.down,
            m_per_slot,
            picks,
            stream,
        )?;

        KernelLaunch::new(gpu, self.k.reduce_picks)
            .grid([(HIDDEN as u32).div_ceil(BLOCK), t as u32, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(self.prefill.down)
            .arg_ptr(route_ids_u32)
            .arg_ptr(route_weights_f32)
            .arg_ptr(self.prefill.tok2row)
            .arg_ptr(shared_bf16)
            .arg_ptr(output_bf16)
            .arg_u32(HIDDEN as u32)
            .arg_u32(t as u32)
            .launch(stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_decode(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        t: usize,
        input_bf16: DevicePtr,
        route_ids_u32: DevicePtr,
        route_weights_f32: DevicePtr,
        shared_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let res = self.arena.layer(layer)?;
        let num_picks = t * TOP_K;
        let np_u32 = num_picks as u32;

        let x_rot = if res.w1.eora_rank > 0 || res.w3.eora_rank > 0 {
            self.decode.x_rot
        } else {
            DevicePtr::NULL
        };
        let h_rot = if res.w2.eora_rank > 0 {
            self.decode.h_rot
        } else {
            DevicePtr::NULL
        };

        KernelLaunch::new(gpu, self.k.prep_decode)
            .grid([t as u32, 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(input_bf16)
            .arg_ptr(res.w1.q_in_signs_u32)
            .arg_ptr(x_rot)
            .arg_ptr(self.decode.a_packed)
            .arg_ptr(self.decode.a_scale)
            .arg_ptr(self.decode.a_scale2)
            .arg_u32(HIDDEN as u32)
            .launch(stream)?;

        gpu.synchronize(stream)?;
        let mut idx_bytes = vec![0u8; num_picks * 4];
        gpu.copy_d2h(route_ids_u32, &mut idx_bytes)?;
        let mut picked_u32 = Vec::with_capacity(num_picks);
        for c in idx_bytes.chunks_exact(4) {
            let eid = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            ensure!(
                (eid as usize) < EXPERTS,
                "GLM-5.3 router returned out-of-range expert id {eid}"
            );
            picked_u32.push(eid);
        }

        let mut w1_ptrs = Vec::with_capacity(num_picks);
        let mut w3_ptrs = Vec::with_capacity(num_picks);
        let mut w2_ptrs = Vec::with_capacity(num_picks);
        res.resolve_experts(&picked_u32, gpu, &mut w1_ptrs, &mut w3_ptrs, &mut w2_ptrs)?;

        gpu.copy_h2d(bytemuck_u64(&w1_ptrs), self.decode.slot_w1_ptrs)?;
        gpu.copy_h2d(bytemuck_u64(&w3_ptrs), self.decode.slot_w3_ptrs)?;
        gpu.copy_h2d(bytemuck_u64(&w2_ptrs), self.decode.slot_w2_ptrs)?;

        self.launch_dfloat4_w13_pair(
            gpu,
            &res.w1,
            &res.w3,
            self.decode.a_packed,
            self.decode.a_scale,
            self.decode.a_scale2,
            x_rot,
            self.decode.slot_w1_ptrs,
            self.decode.slot_w3_ptrs,
            route_ids_u32,
            self.decode.gate,
            self.decode.up,
            1,
            np_u32,
            stream,
        )?;

        KernelLaunch::new(gpu, self.k.swiglu_quant_w2)
            .grid([np_u32, 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(self.decode.gate)
            .arg_ptr(self.decode.up)
            .arg_ptr(DevicePtr::NULL) // all rows active in decode
            .arg_ptr(res.w2.q_in_signs_u32)
            .arg_ptr(h_rot)
            .arg_ptr(self.decode.h_packed)
            .arg_ptr(self.decode.h_scale)
            .arg_ptr(self.decode.h_scale2)
            .arg_u32(1)
            .arg_u32(INTER as u32)
            .arg_f32(self.swiglu_limit)
            .launch(stream)?;

        self.launch_dfloat4_proj(
            gpu,
            &res.w2,
            self.decode.h_packed,
            self.decode.h_scale,
            self.decode.h_scale2,
            h_rot,
            self.decode.slot_w2_ptrs,
            route_ids_u32,
            self.decode.down,
            1,
            np_u32,
            stream,
        )?;

        KernelLaunch::new(gpu, self.k.reduce_picks)
            .grid([(HIDDEN as u32).div_ceil(BLOCK), t as u32, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(self.decode.down)
            .arg_ptr(route_ids_u32)
            .arg_ptr(route_weights_f32)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(shared_bf16)
            .arg_ptr(output_bf16)
            .arg_u32(HIDDEN as u32)
            .arg_u32(t as u32)
            .launch(stream)
    }

    /// Zero-sync grouped prefill path (`T > 8`, `100%` UMA-resident experts):
    /// on `e8f16` packs without EoRA (`eora_rank == 0`), dispatches the flat CSR zero-sync
    /// pipeline in chunks up to `2048` rows (`16,384` exact picks, zero padding slack, zero
    /// `gather_verify_inputs` scatter, zero host sync). Falls back to slot-padded `M_TILE = 16`
    /// zero-sync execution for legacy `DFloat4` / EoRA packs.
    #[allow(clippy::too_many_arguments)]
    fn forward_grouped_prefill_resident_zero_sync(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        t_total: usize,
        all_ptrs: (DevicePtr, DevicePtr, DevicePtr),
        input_bf16: DevicePtr,
        route_ids_u32: DevicePtr,
        route_weights_f32: DevicePtr,
        shared_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let res = self.arena.layer(layer)?;
        let (all_w1, all_w3, all_w2) = all_ptrs;

        if self.arena.is_e8f16()
            && res.w1.eora_rank == 0
            && res.w3.eora_rank == 0
            && res.w2.eora_rank == 0
        {
            for t0 in (0..t_total).step_by(self.prefill.max_t) {
                let t = (t_total - t0).min(self.prefill.max_t);
                let picks = t * TOP_K;

                let in_sub = DevicePtr(input_bf16.0 + (t0 * HIDDEN * 2) as u64);
                let ids_sub = DevicePtr(route_ids_u32.0 + (t0 * TOP_K * 4) as u64);
                let rw_sub = DevicePtr(route_weights_f32.0 + (t0 * TOP_K * 4) as u64);
                let sh_sub = DevicePtr(shared_bf16.0 + (t0 * HIDDEN * 2) as u64);
                let out_sub = DevicePtr(output_bf16.0 + (t0 * HIDDEN * 2) as u64);

                let csr_q_out_flags: u32 = if picks > 256 { 3 } else { 1 };

                KernelLaunch::new(gpu, self.k.csr_bucket_prefill)
                    .grid([1, 1, 1])
                    .block([EXPERTS as u32, 1, 1])
                    .arg_ptr(ids_sub)
                    .arg_ptr(self.prefill.csr_offsets)
                    .arg_ptr(self.prefill.csr_row2tok)
                    .arg_ptr(self.prefill.tok2row)
                    .arg_ptr(self.prefill.csr_work_eid)
                    .arg_ptr(self.prefill.csr_work_row_start)
                    .arg_ptr(self.prefill.csr_work_cnt)
                    .arg_ptr(self.prefill.csr_num_chunks)
                    .arg_u32(picks as u32)
                    .launch(stream)?;

                KernelLaunch::new(gpu, self.k.prep_tokens)
                    .grid([t as u32, 1, 1])
                    .block([BLOCK, 1, 1])
                    .arg_ptr(in_sub)
                    .arg_ptr(res.w1.q_in_signs_u32)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(self.prefill.tok_a_packed)
                    .arg_ptr(self.prefill.tok_a_scale)
                    .arg_ptr(self.prefill.tok_a_scale2)
                    .arg_u32(HIDDEN as u32)
                    .launch(stream)?;

                KernelLaunch::new(gpu, self.k.e8f16_w13_persistent_moe_csr)
                    .grid([96, 1, 1])
                    .block([DF4_BLOCK_THREADS, 1, 1])
                    .arg_ptr(self.prefill.tok_a_packed)
                    .arg_ptr(self.prefill.tok_a_scale)
                    .arg_ptr(self.prefill.tok_a_scale2)
                    .arg_ptr(self.prefill.csr_row2tok)
                    .arg_ptr(self.prefill.csr_offsets)
                    .arg_ptr(self.prefill.csr_work_eid)
                    .arg_ptr(self.prefill.csr_work_row_start)
                    .arg_ptr(self.prefill.csr_work_cnt)
                    .arg_ptr(self.prefill.csr_num_chunks)
                    .arg_ptr(self.e8_cb.cb_base)
                    .arg_ptr(self.e8_cb.cb_meta)
                    .arg_ptr(self.e8_cb.cb_direct)
                    .arg_ptr(res.w1.expert_delta_scale2)
                    .arg_ptr(res.w1.expert_res_beta)
                    .arg_ptr(res.w1.expert_row_bases)
                    .arg_ptr(all_w1)
                    .arg_ptr(res.w1.q_out_signs_u32)
                    .arg_ptr(self.prefill.gate)
                    .arg_ptr(res.w3.expert_delta_scale2)
                    .arg_ptr(res.w3.expert_res_beta)
                    .arg_ptr(res.w3.expert_row_bases)
                    .arg_ptr(all_w3)
                    .arg_ptr(res.w3.q_out_signs_u32)
                    .arg_ptr(self.prefill.up)
                    .arg_u32(EXPERTS as u32)
                    .arg_u32(INTER as u32)
                    .arg_u32(HIDDEN as u32)
                    .arg_u32(res.w1.scale_group)
                    .arg_u32(res.w3.scale_group)
                    .arg_u32(csr_q_out_flags)
                    .launch(stream)?;

                KernelLaunch::new(gpu, self.k.swiglu_quant_w2_csr)
                    .grid([picks as u32, 1, 1])
                    .block([BLOCK, 1, 1])
                    .arg_ptr(self.prefill.gate)
                    .arg_ptr(self.prefill.up)
                    .arg_ptr(res.w2.q_in_signs_u32)
                    .arg_ptr(self.prefill.h_packed)
                    .arg_ptr(self.prefill.h_scale)
                    .arg_ptr(self.prefill.h_scale2)
                    .arg_u32(INTER as u32)
                    .arg_f32(self.swiglu_limit)
                    .launch(stream)?;

                KernelLaunch::new(gpu, self.k.e8f16_persistent_moe_csr)
                    .grid([96, 1, 1])
                    .block([DF4_BLOCK_THREADS, 1, 1])
                    .arg_ptr(self.prefill.h_packed)
                    .arg_ptr(self.prefill.h_scale)
                    .arg_ptr(self.prefill.h_scale2)
                    .arg_ptr(self.prefill.csr_offsets)
                    .arg_ptr(self.prefill.csr_work_eid)
                    .arg_ptr(self.prefill.csr_work_row_start)
                    .arg_ptr(self.prefill.csr_work_cnt)
                    .arg_ptr(self.prefill.csr_num_chunks)
                    .arg_ptr(self.e8_cb.cb_base)
                    .arg_ptr(self.e8_cb.cb_meta)
                    .arg_ptr(self.e8_cb.cb_direct)
                    .arg_ptr(res.w2.expert_delta_scale2)
                    .arg_ptr(res.w2.expert_res_beta)
                    .arg_ptr(res.w2.expert_row_bases)
                    .arg_ptr(all_w2)
                    .arg_ptr(res.w2.q_out_signs_u32)
                    .arg_ptr(self.prefill.down)
                    .arg_u32(EXPERTS as u32)
                    .arg_u32(HIDDEN as u32)
                    .arg_u32(INTER as u32)
                    .arg_u32(res.w2.scale_group)
                    .arg_u32(csr_q_out_flags)
                    .launch(stream)?;

                KernelLaunch::new(gpu, self.k.reduce_picks)
                    .grid([(HIDDEN as u32 / 8).div_ceil(BLOCK), t as u32, 1])
                    .block([BLOCK, 1, 1])
                    .arg_ptr(self.prefill.down)
                    .arg_ptr(ids_sub)
                    .arg_ptr(rw_sub)
                    .arg_ptr(self.prefill.tok2row)
                    .arg_ptr(sh_sub)
                    .arg_ptr(out_sub)
                    .arg_u32(HIDDEN as u32)
                    .arg_u32(t as u32)
                    .launch(stream)?;
            }
            return Ok(());
        }

        let need_x_rot = res.w1.eora_rank > 0 || res.w3.eora_rank > 0;
        let tok_x_rot = if need_x_rot {
            self.prefill.tok_x_rot
        } else {
            DevicePtr::NULL
        };
        let slot_x_rot = if need_x_rot {
            self.prefill.x_rot
        } else {
            DevicePtr::NULL
        };
        let slot_h_rot = if res.w2.eora_rank > 0 {
            self.prefill.h_rot
        } else {
            DevicePtr::NULL
        };
        let m_per_slot = M_TILE as u32;
        let legacy_step = self.prefill.legacy_max_t.min(LEGACY_PREFILL_CHUNK_T);

        for t0 in (0..t_total).step_by(legacy_step) {
            let t = (t_total - t0).min(legacy_step);
            let picks = t * TOP_K;
            let active_cap = ((picks / M_TILE) + picks.min(EXPERTS)).min(self.prefill.max_slots);
            let active_cap_u32 = active_cap as u32;

            let in_sub = DevicePtr(input_bf16.0 + (t0 * HIDDEN * 2) as u64);
            let ids_sub = DevicePtr(route_ids_u32.0 + (t0 * TOP_K * 4) as u64);
            let rw_sub = DevicePtr(route_weights_f32.0 + (t0 * TOP_K * 4) as u64);
            let sh_sub = DevicePtr(shared_bf16.0 + (t0 * HIDDEN * 2) as u64);
            let out_sub = DevicePtr(output_bf16.0 + (t0 * HIDDEN * 2) as u64);

            KernelLaunch::new(gpu, self.k.compact_prefill_slots)
                .grid([1, 1, 1])
                .block([EXPERTS as u32, 1, 1])
                .arg_ptr(ids_sub)
                .arg_ptr(all_w1)
                .arg_ptr(all_w3)
                .arg_ptr(all_w2)
                .arg_ptr(self.prefill.slot_expert_ids)
                .arg_ptr(self.prefill.slot_w1_ptrs)
                .arg_ptr(self.prefill.slot_w3_ptrs)
                .arg_ptr(self.prefill.slot_w2_ptrs)
                .arg_ptr(self.prefill.slot_src_tok)
                .arg_ptr(self.prefill.tok2row)
                .arg_u32(picks as u32)
                .arg_u32(active_cap_u32)
                .launch(stream)?;

            KernelLaunch::new(gpu, self.k.prep_tokens)
                .grid([t as u32, 1, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(in_sub)
                .arg_ptr(res.w1.q_in_signs_u32)
                .arg_ptr(tok_x_rot)
                .arg_ptr(self.prefill.tok_a_packed)
                .arg_ptr(self.prefill.tok_a_scale)
                .arg_ptr(self.prefill.tok_a_scale2)
                .arg_u32(HIDDEN as u32)
                .launch(stream)?;

            KernelLaunch::new(gpu, self.k.gather_verify_inputs)
                .grid([active_cap_u32, 1, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(self.prefill.slot_expert_ids)
                .arg_ptr(self.prefill.slot_src_tok)
                .arg_ptr(tok_x_rot)
                .arg_ptr(self.prefill.tok_a_packed)
                .arg_ptr(self.prefill.tok_a_scale)
                .arg_ptr(self.prefill.tok_a_scale2)
                .arg_ptr(slot_x_rot)
                .arg_ptr(self.prefill.a_packed)
                .arg_ptr(self.prefill.a_scale)
                .arg_ptr(self.prefill.a_scale2)
                .arg_u32(m_per_slot)
                .arg_u32(HIDDEN as u32)
                .launch(stream)?;

            self.launch_dfloat4_w13_pair(
                gpu,
                &res.w1,
                &res.w3,
                self.prefill.a_packed,
                self.prefill.a_scale,
                self.prefill.a_scale2,
                slot_x_rot,
                self.prefill.slot_w1_ptrs,
                self.prefill.slot_w3_ptrs,
                self.prefill.slot_expert_ids,
                self.prefill.gate,
                self.prefill.up,
                m_per_slot,
                active_cap_u32,
                stream,
            )?;

            KernelLaunch::new(gpu, self.k.swiglu_quant_w2)
                .grid([active_cap_u32, 1, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(self.prefill.gate)
                .arg_ptr(self.prefill.up)
                .arg_ptr(self.prefill.slot_src_tok)
                .arg_ptr(res.w2.q_in_signs_u32)
                .arg_ptr(slot_h_rot)
                .arg_ptr(self.prefill.h_packed)
                .arg_ptr(self.prefill.h_scale)
                .arg_ptr(self.prefill.h_scale2)
                .arg_u32(m_per_slot)
                .arg_u32(INTER as u32)
                .arg_f32(self.swiglu_limit)
                .launch(stream)?;

            self.launch_dfloat4_proj(
                gpu,
                &res.w2,
                self.prefill.h_packed,
                self.prefill.h_scale,
                self.prefill.h_scale2,
                slot_h_rot,
                self.prefill.slot_w2_ptrs,
                self.prefill.slot_expert_ids,
                self.prefill.down,
                m_per_slot,
                active_cap_u32,
                stream,
            )?;

            KernelLaunch::new(gpu, self.k.reduce_picks)
                .grid([(HIDDEN as u32).div_ceil(BLOCK), t as u32, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(self.prefill.down)
                .arg_ptr(ids_sub)
                .arg_ptr(rw_sub)
                .arg_ptr(self.prefill.tok2row)
                .arg_ptr(sh_sub)
                .arg_ptr(out_sub)
                .arg_u32(HIDDEN as u32)
                .arg_u32(t as u32)
                .launch(stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_grouped_prefill(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        t_total: usize,
        input_bf16: DevicePtr,
        route_ids_u32: DevicePtr,
        route_weights_f32: DevicePtr,
        shared_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let res = self.arena.layer(layer)?;
        let mut expert_buckets: Vec<Vec<usize>> = vec![Vec::new(); EXPERTS];
        let mut w1_ptrs = Vec::new();
        let mut w3_ptrs = Vec::new();
        let mut w2_ptrs = Vec::new();

        let legacy_step = self.prefill.legacy_max_t.min(LEGACY_PREFILL_CHUNK_T);
        for t0 in (0..t_total).step_by(legacy_step) {
            let t = (t_total - t0).min(legacy_step);
            let picks = t * TOP_K;
            let in_sub = DevicePtr(input_bf16.0 + (t0 * HIDDEN * 2) as u64);
            let ids_sub = DevicePtr(route_ids_u32.0 + (t0 * TOP_K * 4) as u64);
            let rw_sub = DevicePtr(route_weights_f32.0 + (t0 * TOP_K * 4) as u64);
            let sh_sub = DevicePtr(shared_bf16.0 + (t0 * HIDDEN * 2) as u64);
            let out_sub = DevicePtr(output_bf16.0 + (t0 * HIDDEN * 2) as u64);

            gpu.synchronize(stream)?;
            let mut idx_bytes = vec![0u8; picks * 4];
            gpu.copy_d2h(ids_sub, &mut idx_bytes)?;

            for b in &mut expert_buckets {
                b.clear();
            }
            for (p, chunk) in idx_bytes.chunks_exact(4).enumerate() {
                let eid = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                ensure!(
                    eid < EXPERTS,
                    "GLM-5.3 router returned out-of-range expert id {eid}"
                );
                expert_buckets[eid].push(p);
            }

            let mut slot_expert_ids: Vec<u32> = Vec::with_capacity(self.prefill.max_slots);
            let mut slot_src_tok: Vec<i32> = Vec::with_capacity(self.prefill.max_slots * M_TILE);
            let mut tok2row = vec![0i32; picks];

            for (eid, bucket) in expert_buckets.iter().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                for tile_picks in bucket.chunks(M_TILE) {
                    let slot_idx = slot_expert_ids.len();
                    slot_expert_ids.push(eid as u32);
                    for m in 0..M_TILE {
                        if let Some(&p) = tile_picks.get(m) {
                            let tok = p / TOP_K;
                            let row_idx = slot_idx * M_TILE + m;
                            slot_src_tok.push(tok as i32);
                            tok2row[p] = row_idx as i32;
                        } else {
                            slot_src_tok.push(-1);
                        }
                    }
                }
            }

            let num_slots = slot_expert_ids.len();
            ensure!(
                num_slots > 0 && num_slots <= self.prefill.max_slots,
                "invalid num_slots={num_slots} (max={})",
                self.prefill.max_slots
            );

            gpu.copy_h2d(bytemuck_u32(&slot_expert_ids), self.prefill.slot_expert_ids)?;
            gpu.copy_h2d(bytemuck_i32(&slot_src_tok), self.prefill.slot_src_tok)?;
            gpu.copy_h2d(bytemuck_i32(&tok2row), self.prefill.tok2row)?;

            let prefill_x_rot = if res.w1.eora_rank > 0 || res.w3.eora_rank > 0 {
                self.prefill.x_rot
            } else {
                DevicePtr::NULL
            };
            KernelLaunch::new(gpu, self.k.prep_grouped)
                .grid([num_slots as u32, 1, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(in_sub)
                .arg_ptr(self.prefill.slot_src_tok)
                .arg_ptr(res.w1.q_in_signs_u32)
                .arg_ptr(prefill_x_rot)
                .arg_ptr(self.prefill.a_packed)
                .arg_ptr(self.prefill.a_scale)
                .arg_ptr(self.prefill.a_scale2)
                .arg_u32(HIDDEN as u32)
                .launch(stream)?;

            let lru_cap = res.lru_capacity();
            let mut s0 = 0usize;
            while s0 < num_slots {
                let mut s1 = s0;
                if lru_cap == 0 {
                    s1 = num_slots;
                } else {
                    let mut unpinned: HashSet<u32> = HashSet::with_capacity(lru_cap);
                    while s1 < num_slots {
                        let eid = slot_expert_ids[s1];
                        let is_pin = res.is_pinned(eid as usize);
                        if !is_pin && !unpinned.contains(&eid) && unpinned.len() >= lru_cap {
                            break;
                        }
                        if !is_pin {
                            unpinned.insert(eid);
                        }
                        s1 += 1;
                    }
                }
                let sub_ns = (s1 - s0) as u32;
                if s0 > 0 || lru_cap > 0 {
                    gpu.synchronize(stream)?;
                }
                res.resolve_experts(
                    &slot_expert_ids[s0..s1],
                    gpu,
                    &mut w1_ptrs,
                    &mut w3_ptrs,
                    &mut w2_ptrs,
                )?;

                let d_w1 = DevicePtr(self.prefill.slot_w1_ptrs.0 + (s0 * 8) as u64);
                let d_w3 = DevicePtr(self.prefill.slot_w3_ptrs.0 + (s0 * 8) as u64);
                let d_w2 = DevicePtr(self.prefill.slot_w2_ptrs.0 + (s0 * 8) as u64);
                gpu.copy_h2d(bytemuck_u64(&w1_ptrs), d_w1)?;
                gpu.copy_h2d(bytemuck_u64(&w3_ptrs), d_w3)?;
                gpu.copy_h2d(bytemuck_u64(&w2_ptrs), d_w2)?;

                let row_off = s0 * M_TILE;
                let d_eids = DevicePtr(self.prefill.slot_expert_ids.0 + (s0 * 4) as u64);
                let d_xrot = if res.w1.eora_rank > 0 || res.w3.eora_rank > 0 {
                    DevicePtr(self.prefill.x_rot.0 + (row_off * HIDDEN * 2) as u64)
                } else {
                    DevicePtr::NULL
                };
                let d_ap = DevicePtr(self.prefill.a_packed.0 + (row_off * (HIDDEN / 2)) as u64);
                let d_as = DevicePtr(self.prefill.a_scale.0 + (row_off * (HIDDEN / 16)) as u64);
                let d_as2 = DevicePtr(self.prefill.a_scale2.0 + (row_off * 4) as u64);
                let d_gate = DevicePtr(self.prefill.gate.0 + (row_off * INTER * 2) as u64);
                let d_up = DevicePtr(self.prefill.up.0 + (row_off * INTER * 2) as u64);
                let d_src = DevicePtr(self.prefill.slot_src_tok.0 + (row_off * 4) as u64);
                let d_hrot = if res.w2.eora_rank > 0 {
                    DevicePtr(self.prefill.h_rot.0 + (row_off * INTER * 2) as u64)
                } else {
                    DevicePtr::NULL
                };
                let d_hp = DevicePtr(self.prefill.h_packed.0 + (row_off * (INTER / 2)) as u64);
                let d_hs = DevicePtr(self.prefill.h_scale.0 + (row_off * (INTER / 16)) as u64);
                let d_hs2 = DevicePtr(self.prefill.h_scale2.0 + (row_off * 4) as u64);
                let d_down = DevicePtr(self.prefill.down.0 + (row_off * HIDDEN * 2) as u64);

                self.launch_dfloat4_w13_pair(
                    gpu,
                    &res.w1,
                    &res.w3,
                    d_ap,
                    d_as,
                    d_as2,
                    d_xrot,
                    d_w1,
                    d_w3,
                    d_eids,
                    d_gate,
                    d_up,
                    M_TILE as u32,
                    sub_ns,
                    stream,
                )?;

                KernelLaunch::new(gpu, self.k.swiglu_quant_w2)
                    .grid([sub_ns, 1, 1])
                    .block([BLOCK, 1, 1])
                    .arg_ptr(d_gate)
                    .arg_ptr(d_up)
                    .arg_ptr(d_src)
                    .arg_ptr(res.w2.q_in_signs_u32)
                    .arg_ptr(d_hrot)
                    .arg_ptr(d_hp)
                    .arg_ptr(d_hs)
                    .arg_ptr(d_hs2)
                    .arg_u32(M_TILE as u32)
                    .arg_u32(INTER as u32)
                    .arg_f32(self.swiglu_limit)
                    .launch(stream)?;

                self.launch_dfloat4_proj(
                    gpu,
                    &res.w2,
                    d_hp,
                    d_hs,
                    d_hs2,
                    d_hrot,
                    d_w2,
                    d_eids,
                    d_down,
                    M_TILE as u32,
                    sub_ns,
                    stream,
                )?;
                s0 = s1;
            }

            KernelLaunch::new(gpu, self.k.reduce_picks)
                .grid([(HIDDEN as u32).div_ceil(BLOCK), t as u32, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(self.prefill.down)
                .arg_ptr(ids_sub)
                .arg_ptr(rw_sub)
                .arg_ptr(self.prefill.tok2row)
                .arg_ptr(sh_sub)
                .arg_ptr(out_sub)
                .arg_u32(HIDDEN as u32)
                .arg_u32(t as u32)
                .launch(stream)?;
        }
        Ok(())
    }
}

impl Glm53CustomRoutedMoe for Glm53Fq4RoutedMoe {
    fn supports_ffn_graphs(&self) -> bool {
        !self.arena.is_tiered()
    }

    fn forward_routed_and_combine(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        rows: u32,
        input_bf16: DevicePtr,
        route_ids_u32: DevicePtr,
        route_weights_f32: DevicePtr,
        shared_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let t = rows as usize;
        ensure!(t > 0, "GLM-5.3 FQ4 MoE requires rows > 0");
        static DUMP_DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
        if let Some(dir) = DUMP_DIR.get_or_init(|| {
            std::env::var_os("ATLAS_GLM53_DUMP_MOE_ACTS").map(std::path::PathBuf::from)
        }) && t >= 32
        {
            let _ = std::fs::create_dir_all(dir);
            let out_p = dir.join(format!("layer-{layer:02}.bf16"));
            gpu.synchronize(stream)?;
            let mut host = vec![0u8; t * HIDDEN * 2];
            gpu.copy_d2h(input_bf16, &mut host)?;
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(out_p)?;
            f.write_all(&host)?;
        }
        let res = self.arena.layer(layer)?;
        if let Some(all_ptrs) = res.resident_device_ptrs() {
            if t == 1 {
                return self.forward_decode_resident_zero_sync(
                    gpu,
                    layer,
                    all_ptrs,
                    input_bf16,
                    route_ids_u32,
                    route_weights_f32,
                    shared_bf16,
                    output_bf16,
                    stream,
                );
            }
            if t <= MAX_DECODE_T {
                return self.forward_verify_resident_zero_sync(
                    gpu,
                    layer,
                    t,
                    all_ptrs,
                    input_bf16,
                    route_ids_u32,
                    route_weights_f32,
                    shared_bf16,
                    output_bf16,
                    stream,
                );
            }
            return self.forward_grouped_prefill_resident_zero_sync(
                gpu,
                layer,
                t,
                all_ptrs,
                input_bf16,
                route_ids_u32,
                route_weights_f32,
                shared_bf16,
                output_bf16,
                stream,
            );
        }
        if t <= MAX_DECODE_T {
            self.forward_decode(
                gpu,
                layer,
                t,
                input_bf16,
                route_ids_u32,
                route_weights_f32,
                shared_bf16,
                output_bf16,
                stream,
            )
        } else {
            self.forward_grouped_prefill(
                gpu,
                layer,
                t,
                input_bf16,
                route_ids_u32,
                route_weights_f32,
                shared_bf16,
                output_bf16,
                stream,
            )
        }
    }
}

struct DelayedGlm53Fq4RoutedMoe {
    inner: OnceLock<Glm53Fq4RoutedMoe>,
}

impl DelayedGlm53Fq4RoutedMoe {
    fn new() -> Self {
        Self {
            inner: OnceLock::new(),
        }
    }

    fn init(&self, moe: Glm53Fq4RoutedMoe) -> Result<()> {
        self.inner
            .set(moe)
            .map_err(|_| anyhow::anyhow!("GLM-5.3 FQ4 routed MoE already initialized"))
    }
}

impl Glm53CustomRoutedMoe for DelayedGlm53Fq4RoutedMoe {
    fn supports_ffn_graphs(&self) -> bool {
        self.inner
            .get()
            .is_none_or(Glm53CustomRoutedMoe::supports_ffn_graphs)
    }

    fn forward_routed_and_combine(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        rows: u32,
        input_bf16: DevicePtr,
        route_ids_u32: DevicePtr,
        route_weights_f32: DevicePtr,
        shared_bf16: DevicePtr,
        output_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let moe = self
            .inner
            .get()
            .context("GLM-5.3 FQ4 routed MoE invoked before arena initialization")?;
        moe.forward_routed_and_combine(
            gpu,
            layer,
            rows,
            input_bf16,
            route_ids_u32,
            route_weights_f32,
            shared_bf16,
            output_bf16,
            stream,
        )
    }
}

/// Build a full 45-layer `GLM-5.3-Flash` (`320B`, `288/288` experts = `0%` pruning) model
/// backed by the Hadamard-Gauge `NVFP4` + lossless BF16/F32 spine, optional `DFlash-2` drafter,
/// and Matrix-Gauge `DFloat4` `Fq4ExpertArena` (loaded last so `Fq4ExpertArena` sees exact
/// post-init UMA availability).
pub fn build_glm53_fq4_concrete_with_dflash2_and_batch(
    model_dir: &Path,
    gpu: Arc<dyn GpuBackend>,
    max_seq_len: usize,
    max_batch_size: usize,
    dflash2_root: Option<&Path>,
) -> Result<Glm53Exl3Model> {
    let positions = u32::try_from(max_seq_len).context("GLM-5.3 max_seq_len exceeds u32")?;
    let spine = Glm53Fq4LoadedSpine::load(model_dir, gpu.as_ref())?;
    let router_biases = spine.router_biases().to_vec();
    let eora_mode = if glm53_fq4_manifest_format(model_dir)
        .as_deref()
        .is_some_and(is_e8f16_format)
    {
        Fq4EoraScratchMode::Omit
    } else {
        Fq4EoraScratchMode::Allocate
    };
    let routed_scratch = Glm53Fq4RoutedMoeScratch::new_with_eora_mode(gpu.clone(), eora_mode)?;
    let delayed_routed = Arc::new(DelayedGlm53Fq4RoutedMoe::new());
    let model = spine.into_model_with_max_batch(
        gpu.clone(),
        delayed_routed.clone(),
        positions,
        max_batch_size,
    )?;
    if let Some(root) = dflash2_root {
        model
            .install_dflash2(root)
            .context("installing GLM-5.3 DFlash2 drafter on FQ4 target")?;
    }
    let arena = Fq4ExpertArena::load_with_geometry_and_headroom(
        &model_dir.join(GLM53_FQ4_PACK_SUBDIR),
        GLM53_FQ4_FORMAT_ID,
        MOE_LAYERS,
        EXPERTS,
        HIDDEN,
        INTER,
        Some(&router_biases),
        GLM53_POST_INIT_HEADROOM_BYTES,
        &gpu,
    )?;
    delayed_routed.init(Glm53Fq4RoutedMoe::from_scratch(
        routed_scratch,
        Arc::new(arena),
    ))?;
    Ok(model)
}

/// Build a full 45-layer `GLM-5.3-Flash` (`320B`, `288/288` experts = `0%` pruning) model
/// with default `max_batch_size = 1` (overridable via `ATLAS_GLM53_FQ4_MAX_BATCH`).
pub fn build_glm53_fq4_concrete_with_dflash2(
    model_dir: &Path,
    gpu: Arc<dyn GpuBackend>,
    max_seq_len: usize,
    dflash2_root: Option<&Path>,
) -> Result<Glm53Exl3Model> {
    build_glm53_fq4_concrete_with_dflash2_and_batch(model_dir, gpu, max_seq_len, 1, dflash2_root)
}

/// Build a full 45-layer `GLM-5.3-Flash` (`320B`, `288/288` experts = `0%` pruning) target-only model.
pub fn build_glm53_fq4_concrete(
    model_dir: &Path,
    gpu: Arc<dyn GpuBackend>,
    max_seq_len: usize,
) -> Result<Glm53Exl3Model> {
    build_glm53_fq4_concrete_with_dflash2(model_dir, gpu, max_seq_len, None)
}

/// Servable `Box<dyn Model>` factory entrypoint for `spark serve` (with optional `DFlash-2`).
pub fn build_glm53_fq4_model_with_dflash2(
    model_dir: &Path,
    gpu: Arc<dyn GpuBackend>,
    max_seq_len: usize,
    max_batch_size: usize,
    dflash2_root: Option<&Path>,
) -> Result<Box<dyn Model>> {
    Ok(Box::new(build_glm53_fq4_concrete_with_dflash2_and_batch(
        model_dir,
        gpu,
        max_seq_len,
        max_batch_size,
        dflash2_root,
    )?))
}

/// Servable `Box<dyn Model>` target-only factory entrypoint for `spark serve`.
pub fn build_glm53_fq4_model(
    model_dir: &Path,
    gpu: Arc<dyn GpuBackend>,
    max_seq_len: usize,
) -> Result<Box<dyn Model>> {
    build_glm53_fq4_model_with_dflash2(model_dir, gpu, max_seq_len, 1, None)
}

#[cfg(test)]
mod tests {
    use super::resolve_fq4_max_batch;

    #[test]
    fn fq4_max_batch_uses_cli_default_and_honors_explicit_env_override() {
        assert_eq!(resolve_fq4_max_batch(1, None), 1);
        assert_eq!(resolve_fq4_max_batch(4, None), 4);
        assert_eq!(resolve_fq4_max_batch(8, None), 8);
        assert_eq!(resolve_fq4_max_batch(0, None), 1);
        assert_eq!(resolve_fq4_max_batch(32, None), 8);
        assert_eq!(resolve_fq4_max_batch(1, Some("6")), 6);
        assert_eq!(resolve_fq4_max_batch(8, Some("2")), 2);
        assert_eq!(resolve_fq4_max_batch(4, Some("invalid")), 4);
        assert_eq!(resolve_fq4_max_batch(4, Some("99")), 8);
    }
}
