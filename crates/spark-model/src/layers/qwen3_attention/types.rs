// SPDX-License-Identifier: AGPL-3.0-only

//! Qwen3 attention struct definitions: `MlaWeights` (latent attention
//! 2-step decode) and `Qwen3AttentionLayer` (full attention layer).

use spark_runtime::gpu::{DevicePtr, KernelHandle};
use spark_runtime::kv_cache::KvCacheDtype;

use crate::layers::fp8_calibration::Fp8KvCalibration;
use crate::layers::{FfnComponent, Qwen4HyperConnection, Qwen4QsaIndexer};
use crate::weight_map::{AttentionWeights, DenseWeight, QuantWeight, QuantizedWeight};

use super::yarn::YarnRopeParams;

/// MLA (Multi-head Latent Attention) weight components for 2-step decode.
///
/// Instead of a single Q GEMV: `input × Q_expanded → Q[n_heads*hd]`,
/// MLA does: `input × wq_a → latent[q_lora]` → `norm` → `latent × wq_b → Q`.
/// This preserves the latent normalization that's critical for output quality.
pub struct MlaWeights {
    pub wq_a: DenseWeight, // [q_lora, h] — Q down-projection (BF16)
    pub wq_a_nvfp4: Option<QuantizedWeight>, // NVFP4 for fast decode
    pub wq_b: DenseWeight, // [n_heads*hd, q_lora] — Q up-projection (BF16)
    pub wq_b_nvfp4: Option<QuantizedWeight>, // NVFP4 for fast decode
    pub q_a_norm: DenseWeight, // [q_lora] — RMS norm weight
    pub wkv_a: DenseWeight, // [kv_lora, h] — KV down-projection (BF16)
    pub wkv_a_nvfp4: Option<QuantizedWeight>, // NVFP4 for fast decode
    pub wkv_b: DenseWeight, // [n_kv*(nope+v), kv_lora] — KV up-projection (BF16)
    pub kv_a_norm: DenseWeight, // [kv_lora] — RMS norm weight
    pub wkv_a_rope: DenseWeight, // [rope, h] — K RoPE projection (BF16)
    /// Merged wkv_a + wkv_a_rope for prefill: [kv_lora+rope, h] — single GEMM replaces 2
    pub wkv_a_merged: DenseWeight,
    pub wo: DenseWeight, // [h, n_heads*v_dim] — O projection BF16 (for prefill accuracy)
    pub wo_nvfp4: Option<QuantizedWeight>, // O projection NVFP4 (for fast decode GEMV)
    /// Absorbed MLA weights for decode (avoid full K/V expansion, preserve precision).
    /// W_UK_T: [n_heads, nope, kv_lora] — Q_nope absorption: Q_absorbed = Q_nope @ W_UK_T
    pub w_uk_t: DenseWeight,
    /// W_UV: [n_heads, kv_lora, v_dim] — V extraction: v_out = attn_latent @ W_UV
    pub w_uv: DenseWeight,
    /// Q rope projection: wq_b_rope[nq*rope, q_lora] — Q_rope = wq_b_rope @ Q_latent
    /// Extracted from wq_b rows [n*hd+nope .. n*hd+nope+rope] for each head.
    pub wq_b_rope: DenseWeight,
    /// Fused Q absorption: `W_QK_absorbed[nq*kv_lora, q_lora]` — Q_absorbed = W_QK @ Q_latent
    /// Precomputed as: `W_QK[n, lkv, l] = sum_p wq_b_nope[n, p, l] * W_UK[n, p, lkv]`
    /// Enables single GEMV: `Q_absorbed[nq*kv_lora] = W_QK[nq*kv_lora, q_lora] @ Q_latent[q_lora]`
    pub w_qk_absorbed: DenseWeight,
    /// Block-diagonal W_UK for prefill batched GEMM: [nq*kv_lora, nq*nope]
    /// Single GEMM replaces 32*N per-head GEMV calls for Q absorption in prefill.
    pub w_uk_block_diag: DenseWeight,
    /// Block-diagonal W_UV for prefill batched GEMM: [nq*v_dim, nq*kv_lora]
    /// Single GEMM replaces 32*N per-head GEMV calls for V extraction in prefill.
    pub w_uv_block_diag: DenseWeight,
    /// Precomputed YaRN inv_freq table [rotary_dim/2] FP32 on GPU.
    /// NULL = use standard theta computation in the RoPE kernel.
    pub yarn_inv_freq: spark_runtime::gpu::DevicePtr,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub nope: usize,
    pub rope: usize,
    pub v_dim: usize,
}

/// Qwen3-Next full attention layer (12 of 48 layers).
pub struct Qwen3AttentionLayer {
    pub(super) input_norm: DenseWeight,
    pub(crate) attn: AttentionWeights,
    pub(super) post_attn_norm: DenseWeight,
    pub(super) ffn: FfnComponent,
    /// Qwen4-Exp replaces the ordinary residual additions with gated
    /// four-stream mixers around attention and the FFN.
    pub(super) qwen4_attn_hyper: Option<Qwen4HyperConnection>,
    pub(super) qwen4_mlp_hyper: Option<Qwen4HyperConnection>,
    /// Qwen sparse-attention index branch. Present only when explicitly
    /// enabled for long-context Qwen4 serving.
    pub(super) qwen4_qsa: Option<Qwen4QsaIndexer>,
    pub(super) attn_layer_idx: usize,
    /// Whether Q projection includes an output gate (Q+Gate interleaved).
    /// When true, q_proj output is 2× q_dim; attn output is gated by sigmoid.
    /// When false (e.g. Qwen3-VL), q_proj output is q_dim; no gating applied.
    pub(super) gated: bool,
    /// Whether this layer should apply MRoPE-interleaved instead of scalar
    /// RoPE. Set when `config.mrope_interleaved = true` (Qwen3.6).
    pub(crate) mrope_interleaved: bool,
    /// Static YaRN parameters resolved once from the model contract.
    /// Qwen3.8 uses these with the interleaved-MRoPE kernel; `None` keeps
    /// the native 262K RoPE path byte-for-byte unchanged.
    pub(crate) yarn: Option<YarnRopeParams>,
    /// Per-layer dimension overrides for heterogeneous models (Gemma-4).
    pub(crate) head_dim_override: Option<usize>,
    pub(crate) num_q_heads_override: Option<usize>,
    pub(crate) num_kv_heads_override: Option<usize>,
    /// Per-layer sliding-window size for Gemma-4 hybrid attention.
    pub(crate) sliding_window: Option<u32>,
    /// Per-layer RoPE overrides for heterogeneous models (Gemma-4).
    pub(crate) rope_theta_override: Option<f32>,
    pub(crate) rotary_dim_override: Option<u32>,
    /// Proportional RoPE (Gemma-4 full-attention).
    pub(crate) rope_proportional: bool,
    /// Per-layer attention scale override (Gemma-4: 1.0 because QK-norm
    /// handles scaling). When None, uses the standard 1/sqrt(head_dim).
    pub(crate) attn_scale_override: Option<f32>,
    /// K=V mode: V comes from raw K projection output (no separate v_proj).
    pub(crate) k_eq_v: bool,
    /// Ones-filled BF16 weight buffer for the pure-RMSNorm v_norm path.
    pub(crate) v_norm_weight: Option<DenseWeight>,
    /// Post-attention output norm (Gemma-4 / Muse Glimmer).
    pub(crate) post_attn_out_norm: Option<DenseWeight>,
    /// Post-FFN output norm (Gemma-4 / Muse Glimmer).
    pub(crate) post_ffn_out_norm: Option<DenseWeight>,
    /// Optional epsilon override for `post_attn_out_norm` / `post_ffn_out_norm`
    /// (Muse Glimmer uses `1e-8` on post norms and `1e-5` on pre norms).
    pub(crate) post_norm_eps: Option<f32>,
    /// Separate attention output gate projection (`self_attn.gate_proj`, Muse Glimmer):
    /// `attn_out *= sigmoid(gate_proj(normed_input))` before `o_proj`.
    pub(crate) attn_gate_proj: Option<QuantWeight>,
    /// Transposed NVFP4 copy of `attn_gate_proj` for prefill GEMM.
    pub(crate) attn_gate_proj_nvfp4_t: Option<QuantizedWeight>,
    /// Per-layer scalar (Gemma-4): hidden_states *= layer_scalar at end of forward.
    pub(crate) layer_scalar: Option<f32>,
    /// Secondary FFN (Gemma-4 26B MoE): runs in parallel with primary FFN (dense).
    pub(crate) moe_ffn: Option<FfnComponent>,
    /// Pre-norm for MoE input (pre_feedforward_layernorm_2).
    pub(crate) pre_moe_norm: Option<DenseWeight>,
    /// Post-norm for MoE output (post_feedforward_layernorm_2).
    pub(crate) post_moe_out_norm: Option<DenseWeight>,
    /// Post-norm for dense FFN output only (post_feedforward_layernorm_1).
    pub(crate) post_dense_ffn_norm: Option<DenseWeight>,
    pub(super) kv_dtype: KvCacheDtype,
    // ── Decode weights (QuantWeight enum: Nvfp4 | Fp8 | Dense) ──
    pub(super) q_weight: Option<QuantWeight>,
    pub(super) k_weight: Option<QuantWeight>,
    pub(super) v_weight: Option<QuantWeight>,
    pub(super) o_weight: Option<QuantWeight>,
    /// BF16 dense fallback for the output projection. When `Some`, the
    /// decode/prefill o_proj GEMV uses this BF16 weight instead of the
    /// NVFP4 path (`attn.o_proj`). Used by Gemma-4 dense which honors
    /// Nvidia ModelOpt's official ignore list.
    pub(super) o_dense_bf16: Option<DenseWeight>,
    /// `ATLAS_QWEN4_ATTN_BF16=1` (decode-only, default off): BF16 Q/K/V/O
    /// read ONLY by the single-token decode GEMVs in
    /// `decode/attention_forward*.rs`, checked with higher priority than
    /// `q_weight`/`k_weight`/`v_weight`/`o_weight`/`o_dense_bf16` there.
    /// Those fields (and the FlashInfer prefill-projection admission gate
    /// that reads `o_dense_bf16`) are untouched by this control, so
    /// prefill is unchanged. `None` unless the control admitted the
    /// launch, so the default decode dispatch order is byte-for-byte
    /// unchanged.
    pub(super) q_dense_bf16_decode: Option<DenseWeight>,
    pub(super) k_dense_bf16_decode: Option<DenseWeight>,
    pub(super) v_dense_bf16_decode: Option<DenseWeight>,
    pub(super) o_dense_bf16_decode: Option<DenseWeight>,
    /// `ATLAS_QWEN4_DENSE_FP8=1`: native MXFP8 decode operands (decode scope only).
    pub(super) qwen4_dense_fp8: Option<crate::layers::qwen4_dense_fp8::proj::AttnFp8>,
    // ── MLA (Multi-head Latent Attention) — 2-step decode ──
    pub(crate) mla: Option<MlaWeights>,
    // ── Transposed weights for prefill GEMM ──
    pub(super) q_nvfp4_t: Option<QuantizedWeight>,
    pub(super) k_nvfp4_t: Option<QuantizedWeight>,
    pub(super) v_nvfp4_t: Option<QuantizedWeight>,
    pub(super) o_nvfp4_t: Option<QuantizedWeight>,
    pub(super) q_fp8w_t: Option<crate::weight_map::Fp8WeightTransposed>,
    pub(super) k_fp8w_t: Option<crate::weight_map::Fp8WeightTransposed>,
    pub(super) v_fp8w_t: Option<crate::weight_map::Fp8WeightTransposed>,
    pub(super) o_fp8w_t: Option<crate::weight_map::Fp8WeightTransposed>,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(super) flashinfer_projection_prefill:
        Option<super::prefill::flashinfer_projection::FlashinferAttentionProjectionPrefill>,
    pub(super) w8a16_gemm_t_k: KernelHandle,
    // Kernels — decode (GEMV M=1)
    pub(super) rms_norm_k: KernelHandle,
    pub(super) rms_norm_residual_k: KernelHandle,
    pub(super) dense_gemv_k: KernelHandle,
    pub(super) dense_gemv_batchn_k: KernelHandle,
    pub(super) w4a16_gemv_k: KernelHandle,
    /// Exact K1-order gated-Q + dual-KV M17 kernels. The pair is atomic:
    /// either missing handle sends the whole QKV phase to ordinary K1 rows.
    pub(super) w4a16_exact_qkv_kernels: crate::layers::ops::W4a16ExactAttentionKernels,
    /// Default-off, ABI-separate M17 activation-staging QG + dual-KV pair.
    /// Both handles must exist before the experimental route can engage.
    pub(super) w4a16_exact_qkv_m17_astage_kernels:
        crate::layers::ops::W4a16ExactAttentionM17AStageKernels,
    /// Exact row-major multi-row W4 GEMV used by NVFP4 attention O-proj.
    /// Missing selected tiers fail closed to independent ordinary K1 rows.
    pub(super) w4a16_exact_o_proj_kernels: crate::layers::ops::W4a16ExactLmHeadKernels,
    /// Single-warp `w4a16_gemv_sw` — lossless, 8 outputs per 256-thread block
    /// instead of 4, no cross-warp smem round-trip. `KernelHandle(0)` on a
    /// miss falls back to the bit-identical 64-thread base GEMV.
    pub(super) w4a16_gemv_sw_k: KernelHandle,
    /// `ATLAS_NO_GEMV_SW != "1"`, cached at construction.
    pub(super) gemv_sw: bool,
    pub(super) w8a16_gemv_k: KernelHandle,
    pub(super) w8a16_gemm_k: KernelHandle,
    pub(super) w4a16_gemv_dual_k: KernelHandle,
    pub(super) rope_k: KernelHandle,
    /// MRoPE-interleaved kernel.
    pub(super) rope_mrope_interleaved_k: KernelHandle,
    /// MRoPE-interleaved kernel with HF-compatible static YaRN frequencies.
    pub(super) rope_mrope_interleaved_yarn_k: KernelHandle,
    /// Batched per-token-strided RoPE for multi-seq K=3 path
    /// (`ATLAS_ATTN_QKV_MEGA=1`). Optional — `try_kernel` so older builds
    /// without the kernel still load.
    pub(super) rope_strided_b3_k: KernelHandle,
    /// YaRN RoPE kernel using pre-computed inv_freq table (Mistral, etc.)
    pub(super) rope_yarn_k: KernelHandle,
    pub(super) rope_yarn_scaled_k: KernelHandle,
    pub(super) rope_strided_yarn_scaled_k: KernelHandle,
    pub(super) qwen4_yarn_inv_freq: DevicePtr,
    pub(super) qwen4_yarn_attention_factor: f32,
    /// Proportional RoPE kernel (Gemma-4 full-attention layers).
    pub(super) rope_proportional_k: KernelHandle,
    pub(super) reshape_cache_k: KernelHandle,
    /// WHT kernel for turbo KV cache.
    pub(super) wht_bf16_k: KernelHandle,
    /// Inverse WHT. With TQ_PLUS_SIGNS off this aliases the forward kernel
    /// (plain WHT is self-inverse); with TQ+ signs the inverse reverses the
    /// signs1/signs2 order, which is required because (S2·H·S1)·(S2·H·S1) ≠ I.
    pub(super) wht_bf16_k_inv: KernelHandle,
    /// InnerQ application kernels (Q post-WHT `scale_inv`, K post-WHT `scale`).
    /// Returns 0 handle when InnerQ kernel module isn't loaded — caller should
    /// guard launches with `.0 != 0`.
    pub(super) innerq_apply_q_k: KernelHandle,
    pub(super) innerq_apply_k_k: KernelHandle,
    pub(super) innerq_gl_apply_q_k: KernelHandle,
    pub(super) innerq_gl_apply_k_k: KernelHandle,
    pub(super) paged_decode_k: KernelHandle,
    pub(super) paged_decode_bf16_gated_k: KernelHandle,
    /// Qwen3.8-only BF16 paged decode ABI with graph-stable DDTree ancestor
    /// indirection. Handle 0 deliberately fails per-layer certification.
    pub(super) paged_decode_bf16_qwen_tree_k: KernelHandle,
    /// HDIM=512 paged decode kernel for Gemma-4 full-attention layers
    pub(super) paged_decode_512_k: KernelHandle,
    /// MLA absorbed paged decode kernel (HDIM=320).
    pub(super) paged_decode_mla_k: KernelHandle,
    /// MLA batched GEMV for Q absorption and V extraction.
    pub(super) mla_batched_gemv_k: KernelHandle,
    /// MLA fused kernels — decode.
    pub(super) mla_q_rope_scatter_k: KernelHandle,
    pub(super) mla_q_rope_writeback_k: KernelHandle,
    pub(super) mla_cache_assemble_k: KernelHandle,
    /// MLA fused kernels — prefill.
    pub(super) mla_q_rope_extract_batched_k: KernelHandle,
    pub(super) mla_q_rope_writeback_batched_k: KernelHandle,
    pub(super) mla_kv_assemble_batched_k: KernelHandle,
    pub(super) mla_cache_assemble_batched_k: KernelHandle,
    /// Q_final assembly: [absorbed|rope] per head.
    pub(super) mla_q_final_assemble_k: KernelHandle,
    /// Fused MLA prefill: Q_absorb + attention + V_extract in one kernel.
    pub(super) mla_fused_prefill_k: KernelHandle,
    /// Paged MLA prefill attention (HDIM=320) for multi-chunk prefill (seq_len_start > 0).
    pub(super) mla_prefill_paged_k: KernelHandle,
    /// Batched V extraction for N-token MLA prefill: [N, nq, mla_cache_dim] → [N, nq, v_dim].
    pub(super) mla_v_extract_batched_k: KernelHandle,
    /// Tensor-core BF16 GEMM (m16n8k16 MMA).
    pub(super) dense_gemm_tc_k: KernelHandle,
    pub(super) paged_decode_splitk_k: Option<KernelHandle>,
    pub(super) paged_decode_reduce_k: Option<KernelHandle>,
    /// FlashAttention-v2 inspired Q-tile fused paged-decode kernel for the
    /// K=γ verify path (gated by `ATLAS_FLASH_ATTN_KGAMMA=1`). NVFP4 KV
    /// cache + HDIM=256 only; `None` for other KV dtypes / head_dims and
    /// when the PTX failed to resolve (older caches).
    pub(super) paged_decode_kgamma_k: Option<KernelHandle>,
    /// FP8 BC=4-preserving fused-query verify kernel (Qwen3.8 M=15).
    pub(super) paged_decode_kgamma_fp8_bc4_k: Option<KernelHandle>,
    /// Flat K-gamma fused paged attention for BF16 KV, HDIM=256.
    /// Quarantined after deterministic parity failure; the public flag alone
    /// cannot dispatch this prototype.
    pub(super) paged_decode_kgamma_bf16_k: Option<KernelHandle>,
    /// VEC variant of `paged_decode_kgamma_k`: 16 warps/CTA + 2-position
    /// dequant batching. Gated by `ATLAS_KGAMMA_VECDEQUANT=1`; falls back to
    /// the baseline kgamma kernel when unavailable or gate is off.
    pub(super) paged_decode_kgamma_vec_k: Option<KernelHandle>,
    /// Split-K variant of `paged_decode_kgamma_k` for long sequences.
    /// Partitions KV history across `num_splits` CTAs per q_head. Gated
    /// by `ATLAS_FLASH_ATTN_KGAMMA_SPLITK=1`; falls back to the single-
    /// CTA kgamma kernel when unavailable or for short sequences.
    pub(super) paged_decode_kgamma_splitk_k: Option<KernelHandle>,
    /// Reduce kernel paired with `paged_decode_kgamma_splitk_k`: merges
    /// `num_splits` partial (m, l, o) tuples into the final BF16 output.
    pub(super) paged_decode_kgamma_reduce_k: Option<KernelHandle>,
    /// FlashAttention-v2 grafted variant of `paged_decode_kgamma_k`: stages
    /// FA2_TILE_N=32 KV positions into shared memory via cp.async, with a
    /// 2-stage double-buffered pipeline overlapping load with compute.
    /// Gated by `ATLAS_FA2_KGAMMA=1`; falls back to the VEC / baseline kgamma
    /// kernels when unavailable or gate is off.
    pub(super) paged_decode_kgamma_fa2_k: Option<KernelHandle>,
    /// Tensor-Core FlashDecoding-TC (`m16n8k16`) + Split-K `(main_kernel, reduce_kernel)`
    /// pair for HDIM=128 NVFP4 and BF16 KV caches (with sliding-window support).
    pub(super) paged_decode_kgamma_tc_splitk_k: Option<(KernelHandle, KernelHandle)>,
    /// GQA-grouped (up to 12 Q / 1 KV head, SK=32) + Warp-0 ragged partitioner
    /// `(main_kernel, reduce_kernel)` pair for HDIM=256 BF16 and FP8 KV caches.
    pub(super) paged_decode_gqa12_ragged_k: Option<(KernelHandle, KernelHandle)>,
    /// Native Blackwell SM120/SM121 BitDecoding-FP4 + SWAR RaZeR-KV kernel set
    /// (`NVFP4` KV cache + `HDIM=256` only; gated by `ATLAS_BITFP4_KV=1`).
    pub(super) bitfp4_kv_kernels: Option<crate::layers::ops::BitFp4KvKernels>,
    /// Clean-room `SphereIndex` zero-copy sparse decode + `128`-token mean-query
    /// block-sparse prefill sidecar (`ATLAS_SPHERE_SPARSE_ATTN` / `ATLAS_SPHERE_SPARSE_PREFILL`).
    pub(super) sphere_sparse: Option<super::sphere_sparse::SphereSparseRuntime>,
    /// Randomized-SVD KV subspace projection + attention kernels (Theorem #17).
    pub(super) subspace_kv_kernels: Option<super::subspace_kv::SubspaceKvKernels>,
    pub(super) residual_add_k: KernelHandle,
    pub(super) sigmoid_gate_mul_k: KernelHandle,
    pub(super) deinterleave_qg_k: KernelHandle,
    pub(super) w4a16_gemv_qg_k: KernelHandle,
    pub(super) residual_add_rms_norm_k: KernelHandle,
    // Kernels — batch2 (K=2 verify)
    pub(super) w4a16_gemv_qg_batch2_k: KernelHandle,
    pub(super) w4a16_gemv_dual_batch2_k: KernelHandle,
    pub(super) w4a16_gemv_batch2_k: KernelHandle,
    // Kernels — batch3 (K=3 verify)
    pub(super) w4a16_gemv_qg_batch3_k: KernelHandle,
    pub(super) w4a16_gemv_dual_batch3_k: KernelHandle,
    pub(super) w4a16_gemv_batch3_k: KernelHandle,
    // Kernels — batch3 strided (ATLAS_ATTN_QKV_FUSED=1)
    pub(super) w4a16_gemv_qg_batch3_strided_k: KernelHandle,
    pub(super) w4a16_gemv_dual_batch3_strided_k: KernelHandle,
    pub(super) rms_norm_qk_batch3_k: KernelHandle,
    // Kernels — prefill (GEMM M=N + Flash Attention)
    pub(super) w4a16_gemm_k: KernelHandle,
    /// Byte-exact cp.async pipelined shadow of `w4a16_gemm` (same dequant
    /// arithmetic + m16n8k16 MMA order, only the weight-load pipeline differs;
    /// see `w4a16_gemm_pipe` in the w4a16 kernel set). Used by the prefill
    /// QKV/O projections when `ATLAS_PREFILL_PROJ_PIPE=1` — the baseline
    /// kernel is latency-bound at small M (~21 GB/s), the pipe lands near the
    /// decode kernels' ~190 GB/s. Handle 0 falls back to the baseline.
    pub(super) w4a16_gemm_pipe_k: KernelHandle,
    /// Byte-exact 128x128-tile shadow of `w4a16_gemm` for large-M prefill
    /// (`ATLAS_PREFILL_PROJ_PIPE_M128=1`). Handle 0 = not in this bundle.
    pub(super) w4a16_gemm_pipe_m128n128_k: KernelHandle,
    /// NVFP4 -> BF16 weight materialisation for the cuBLASLt attention route.
    pub(super) dequant_nvfp4_to_bf16_k: KernelHandle,
    /// Lazily materialised BF16 copies of this layer's NVFP4 projection
    /// weights, keyed by the packed-weight device pointer (QKV and O are
    /// distinct weights within a layer). ~189 MiB per layer at production size.
    pub(super) bf16_weight_cache: std::sync::Mutex<std::collections::HashMap<u64, DevicePtr>>,
    /// 8-warp 128x128 bit-identical shadows of the FP8-MMA transposed GEMMs.
    pub(super) w4a16_gemm_t_w8_k: KernelHandle,
    pub(super) fp8_gemm_t_w8_k: KernelHandle,
    /// Exact dual original-layout pipe kernel. The opt-in large-M prefill path
    /// uses it to project K and V from one A load while preserving two BF16
    /// outputs. Missing symbols fail the explicit route closed.
    pub(super) w4a16_gemm_pipe_dual_k: KernelHandle,
    pub(super) w4a16_gemm_t_k: KernelHandle,
    pub(super) w4a16_gemm_t_m128_k: KernelHandle,
    /// `w4a16_gemm_t_m32_n64` — K=γ verify small-M GEMM (single B read ×
    /// 272 CTAs). Used by the batched qkv/o paths at 3 < n ≤ 32.
    pub(super) w4a16_gemm_t_m32_n64_k: KernelHandle,
    /// `w4a16_gemm_t_m32_n64_splitk` — split-K variant for the K/V
    /// projections on the K=γ verify path. At nkv*hd=1024 the single-slice
    /// m32_n64 fields only ceil(1024/64)=16 CTAs (vs Q's 192 at 12288) and
    /// is occupancy-starved on GB10's 48 SMs. Split-K multiplies CTAs by
    /// `ATLAS_ATTN_QKV_SPLITK` into an FP32 workspace, then
    /// `reduce_splitk_f32_to_bf16` sums+downcasts. NULL handle → the QKV
    /// split-K path stays disabled and the single-slice m32_n64 runs.
    pub(super) w4a16_gemm_t_m32_n64_splitk_k: KernelHandle,
    /// Companion reduce for `w4a16_gemm_t_m32_n64_splitk_k`.
    pub(super) reduce_splitk_k: KernelHandle,
    /// Lazily-allocated FP32 split-K workspace [k_splits, M, N] for the QKV
    /// split-K path. `Mutex` because `ms_phase_qkv` takes `&self`.
    pub(super) qkv_splitk_workspace: std::sync::Mutex<Option<DevicePtr>>,
    /// MiniMax-only shadow kernel.
    pub(super) w4a16_gemm_t_m128_v2_k: KernelHandle,
    /// v3 variant: K_STEP=64.
    pub(super) w4a16_gemm_t_m128_v3_k: KernelHandle,
    /// M16 variant: K=γ multi-seq verify path (M ≤ 32). Requires both
    /// `ATLAS_TC_NVFP4_M16=1` and `ATLAS_TC_NVFP4_M16_MS_ATTN=1`.
    pub(super) w4a16_gemm_t_m16_k: KernelHandle,
    pub(super) dense_gemm_k: KernelHandle,
    pub(super) prefill_attn_k: KernelHandle,
    /// HDIM=512 contiguous prefill for Gemma-4 full-attention layers
    pub(super) prefill_attn_512_k: KernelHandle,
    /// Tensor-core HDIM=512 contiguous prefill (`inferspark_prefill_512tc`).
    /// Resolved only when `ATLAS_GEMMA_PREFILL_512_TC=1`; 0 otherwise.
    pub(super) prefill_attn_512_tc_k: KernelHandle,
    /// `ATLAS_GEMMA_PREFILL_512_TC=1` was set, so a missing TC kernel fails
    /// closed instead of silently running the scalar reference.
    pub(super) prefill_attn_512_tc_requested: bool,
    /// HDIM=512 paged prefill (BF16 KV) for Gemma-4 chunked long-context prefill
    pub(super) prefill_attn_paged_512_k: KernelHandle,
    pub(super) prefill_attn_64_k: KernelHandle,
    /// Default-off exact chunk-0 BR64 attention + sigmoid-gate epilogue.
    pub(super) prefill_attn_64_gate_fused_k: KernelHandle,
    /// HDIM=128 contiguous prefill — BR=32 (MLA unabsorbed prefill, head_dim=128)
    pub(super) prefill_attn_128_k: KernelHandle,
    pub(super) prefill_attn_paged_k: KernelHandle,
    pub(super) prefill_attn_paged_fp8_k: KernelHandle,
    pub(super) prefill_attn_paged_nvfp4_k: KernelHandle,
    // BR=64 variants for long-context prefill (q_len >= 256)
    pub(super) prefill_attn_paged_64_k: KernelHandle,
    pub(super) prefill_attn_paged_fp8_64_k: KernelHandle,
    pub(super) prefill_attn_paged_nvfp4_64_k: KernelHandle,
    /// Default-off NVFP4 HDIM=256 BR=128 exact shadow (512 threads).
    pub(super) prefill_attn_paged_nvfp4_128_k: KernelHandle,
    pub(super) prefill_attn_paged_turbo2_64_k: KernelHandle,
    pub(super) prefill_attn_paged_turbo3_64_k: KernelHandle,
    // ── TurboQuant+ asymmetric BR=64 prefill kernels ──
    // Combined-dtype kernels that read K and V with different on-disk layouts.
    // Currently: Bf16K + Turbo3V (safer-asym variant — K kept at bf16 precision,
    // V aggressively compressed to 3-bit Lloyd-Max + FP8 group scale).
    pub(super) prefill_attn_paged_bf16k_turbo3v_64_k: KernelHandle,
    pub(super) prefill_attn_paged_bf16k_turbo4v_64_k: KernelHandle,
    pub(super) prefill_attn_paged_bf16k_turbo2v_64_k: KernelHandle,
    // Fp8K + TurboNV variants — same shape as bf16k_turbo*v_64 but threads
    // the FP8 K-side per-tensor `k_scale` through to the dequant in
    // LOAD_K_TILE. Targets FP8-attention models (Qwen3.6-35B-FP8 etc.).
    pub(super) prefill_attn_paged_fp8k_turbo3v_64_k: KernelHandle,
    pub(super) prefill_attn_paged_fp8k_turbo4v_64_k: KernelHandle,
    pub(super) prefill_attn_paged_fp8k_turbo2v_64_k: KernelHandle,
    // Both-sides-quantized TurboQuant+ asym (K and V both turbo, separate
    // pool strides). K-side WHT bookend + Q WHT both fire because K is turbo.
    pub(super) prefill_attn_paged_turbo4k_turbo3v_64_k: KernelHandle,
    pub(super) prefill_attn_paged_turbo4k_turbo8v_64_k: KernelHandle,
    pub(super) prefill_attn_paged_turbo3k_turbo8v_64_k: KernelHandle,
    // ── Same-chunk-len batched paged-prefill kernels ──
    // Each takes `const int* const* block_table_ptrs` + per-batch Q/O
    // offsets. Used by `Qwen3AttentionLayer::prefill_batched` when N≥2
    // streams share the same chunk_len. Null on targets that don't
    // carry the corresponding kernel (e.g. CPU backend).
    pub(super) prefill_attn_paged_batched_k: KernelHandle,
    pub(super) prefill_attn_paged_fp8_batched_k: KernelHandle,
    pub(super) prefill_attn_paged_nvfp4_batched_k: KernelHandle,
    pub(super) prefill_attn_paged_batched_64_k: KernelHandle,
    pub(super) prefill_attn_paged_fp8_batched_64_k: KernelHandle,
    // Batched prefill kernels
    pub(super) deinterleave_qg_split_k: KernelHandle,
    pub(super) deinterleave_qg_split_qnorm_k: KernelHandle,
    /// Exact Qwen3.8 C=1 prefill Q/G + Q/K norm + interleaved-MRoPE fusion.
    pub(super) qwen38_prefill_qknorm_rope_k: KernelHandle,
    pub(super) sigmoid_gate_mul_batched_k: KernelHandle,
    // Pre-dequanted FP8 weights for zero-overhead prefill GEMMs
    pub(super) q_fp8: Option<DevicePtr>,
    pub(super) k_fp8: Option<DevicePtr>,
    pub(super) v_fp8: Option<DevicePtr>,
    pub(super) o_fp8: Option<DevicePtr>,
    // Zero-copy native checkpoint scalar-FP8 (E4M3 weight, F32 scale) prefill pointers
    pub(super) q_fp8_scaled: Option<(DevicePtr, DevicePtr)>,
    pub(super) k_fp8_scaled: Option<(DevicePtr, DevicePtr)>,
    pub(super) v_fp8_scaled: Option<(DevicePtr, DevicePtr)>,
    pub(super) o_fp8_scaled: Option<(DevicePtr, DevicePtr)>,
    pub(super) fp8_gemm_k: KernelHandle,
    // FP8×FP8 GEMM
    pub(super) bf16_to_fp8_k: KernelHandle,
    pub(super) fp8_fp8_gemm_k: KernelHandle,
    // M128 variants
    pub(super) fp8_gemm_t_m128_k: KernelHandle,
    pub(super) fp8_fp8_gemm_t_m128_k: KernelHandle,
    /// Online FP8 KV scale calibration.
    pub(super) fp8_calibration: Option<Fp8KvCalibration>,
    /// Per-pass rank-r LoRAs for `Looped-Qwen3.8-Flash-Next` (`Issue #18`).
    pub(crate) loop_loras: Vec<Option<std::sync::Arc<crate::loop_adapter::AttnPassLora>>>,
    /// Optional EYM low-rank BF16 spike sidecar (`y += U (V^T x)`) for `o_proj`.
    pub(super) o_proj_eym: Option<crate::weight_map::eym_sidecar::EymSpikeWeights>,
    /// Model-wide shared CUDA-graph-safe FP32 scratch slab for EYM spike evaluation.
    pub(super) eym_scratch: Option<std::sync::Arc<crate::weight_map::eym_sidecar::EymSpikeScratch>>,
}
