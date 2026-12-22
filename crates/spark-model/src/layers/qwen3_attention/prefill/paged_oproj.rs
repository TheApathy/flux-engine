// SPDX-License-Identifier: AGPL-3.0-only

//! Section 10 of `prefill_attention_paged`: O-projection GEMM
//! `[N, nq*hd] → [N, h]`. Multi-way quantization dispatch (FlashInfer,
//! cuBLASLt NVFP4, transposed FP8, native FP8 W8A16, pre-dequanted NVFP4→FP8,
//! NVFP4 transposed, BF16 dense, NVFP4 default).

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::super::Qwen3AttentionLayer;
use crate::layer::ForwardContext;
use crate::layers::ops;

impl Qwen3AttentionLayer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_attention_paged_oproj(
        &self,
        attn_out: DevicePtr,
        n: u32,
        h: u32,
        nq: u32,
        hd: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<DevicePtr> {
        let o_out = self.prefill_attention_paged_oproj_base(attn_out, n, h, nq, hd, ctx, stream)?;
        self.apply_o_proj_eym(ctx.gpu, attn_out, o_out, n as usize, stream)?;
        Ok(o_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_attention_paged_oproj_base(
        &self,
        attn_out: DevicePtr,
        n: u32,
        h: u32,
        nq: u32,
        hd: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<DevicePtr> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if let Some(output) =
            self.try_flashinfer_projection_output(attn_out, n, h, nq, hd, ctx, stream)?
        {
            return Ok(output);
        }

        let o_out = ctx.buffers.norm_output();
        if !ops::prefer_native_fp8_for_current_prefill()
            && self.o_fp8w_t.is_none()
            && self.o_weight.as_ref().and_then(|w| w.as_fp8()).is_none()
            && self.o_fp8.is_none()
            && self.o_dense_bf16.is_none()
            && !self.attn.o_proj.is_null()
            && crate::layers::dense_ffn::try_cublaslt_nvfp4_proj_single(
                ctx.gpu,
                attn_out,
                &self.attn.o_proj,
                o_out,
                n,
                h,
                nq * hd,
                "attn_o_proj",
                stream,
            )?
        {
            return Ok(o_out);
        }
        if let Some(ref fp8t) = self.o_fp8w_t {
            ops::w8a16_gemm_t(
                ctx.gpu,
                self.w8a16_gemm_t_k,
                attn_out,
                fp8t.weight_t,
                fp8t.scale_t,
                o_out,
                n,
                h,
                nq * hd,
                stream,
            )?;
        } else if self.o_weight.as_ref().and_then(|w| w.as_fp8()).is_some()
            && self.w8a16_gemm_k.0 != 0
        {
            let fp8w = self.o_weight.as_ref().and_then(|w| w.as_fp8()).unwrap();
            ops::w8a16_gemm(
                ctx.gpu,
                self.w8a16_gemm_k,
                attn_out,
                fp8w.weight,
                fp8w.row_scale,
                o_out,
                n,
                h,
                nq * hd,
                stream,
            )?;
        } else if self.o_weight.as_ref().and_then(|w| w.as_fp8()).is_some() {
            anyhow::bail!("w8a16_gemm kernel not loaded — cannot prefill with FP8 weights");
        } else if let Some((o_w, o_s)) = self.o_fp8_scaled
            && ops::try_tensor_fp8_prefill_proj_single_scaled(
                ctx.gpu,
                attn_out,
                o_w,
                o_s,
                o_out,
                n,
                h,
                nq * hd,
                "attn_o_proj",
                stream,
            )?
        {
            return Ok(o_out);
        } else if let Some(fp8) = self.o_fp8 {
            use crate::layers::PrefillProjectionPipeRoute as Route;
            if ops::try_tensor_fp8_prefill_proj_single(
                ctx.gpu,
                attn_out,
                fp8,
                o_out,
                n,
                h,
                nq * hd,
                1.0,
                true,
                "attn_o_proj",
                stream,
            )? {
                return Ok(o_out);
            }
            match crate::layers::prefill_fp8_w8_route(
                crate::layers::prefill_fp8_w8_enabled(),
                n,
                h,
                nq * hd,
                self.fp8_gemm_t_w8_k.0 != 0,
            ) {
                Route::Complete => {
                    static SEEN: std::sync::Once = std::sync::Once::new();
                    SEEN.call_once(|| {
                        tracing::info!("ENGAGED ATLAS_PREFILL_FP8_W8: attention_o fp8 M={n}")
                    });
                    ops::fp8_gemm_t_w8(
                        ctx.gpu,
                        self.fp8_gemm_t_w8_k,
                        attn_out,
                        fp8,
                        o_out,
                        n,
                        h,
                        nq * hd,
                        stream,
                    )?;
                    return Ok(o_out);
                }
                Route::Missing => anyhow::bail!(
                    "ATLAS_PREFILL_FP8_W8=1 requires fp8_gemm_t_m128n128_w8 (attention_o)"
                ),
                Route::Disabled | Route::Ineligible => {}
            }
            if n > 128 {
                ops::fp8_gemm_n128_m128(
                    ctx.gpu,
                    self.fp8_gemm_t_m128_k,
                    attn_out,
                    fp8,
                    o_out,
                    n,
                    h,
                    nq * hd,
                    stream,
                )?;
            } else {
                ops::fp8_gemm_n128(
                    ctx.gpu,
                    self.fp8_gemm_k,
                    attn_out,
                    fp8,
                    o_out,
                    n,
                    h,
                    nq * hd,
                    stream,
                )?;
            }
        } else if let Some(nvfp4_t) = self
            .o_nvfp4_t
            .as_ref()
            .filter(|_| crate::layers::prefill_proj_fast_enabled())
        {
            // Correctness lever: when the transposed-TC prefill gate is off,
            // fall through to the non-transposed M64 `w4a16_gemm` below
            // (same class as ATLAS_PREFILL_FFN_FAST=0).
            if n > 128 {
                self.w4a16_gemm_m128_dispatch(
                    ctx.gpu,
                    attn_out,
                    nvfp4_t,
                    o_out,
                    n,
                    h,
                    nq * hd,
                    stream,
                )?;
            } else if n <= 32
                && self.w4a16_gemm_t_m16_k.0 != 0
                && crate::layers::tc_nvfp4_m16_enabled()
            {
                ops::w4a16_gemm_n128_m16(
                    ctx.gpu,
                    self.w4a16_gemm_t_m16_k,
                    attn_out,
                    nvfp4_t,
                    o_out,
                    n,
                    h,
                    nq * hd,
                    stream,
                )?;
            } else {
                ops::w4a16_gemm_n128(
                    ctx.gpu,
                    self.w4a16_gemm_t_k,
                    attn_out,
                    nvfp4_t,
                    o_out,
                    n,
                    h,
                    nq * hd,
                    stream,
                )?;
            }
        } else if let Some(o_bf16) = self.o_dense_bf16.as_ref() {
            // BF16 dense fallback (Gemma-4 dense per Nvidia ModelOpt's
            // ignore list — all self_attn projections must stay BF16).
            ops::dense_gemm_attn_prefill(
                ctx.gpu,
                self.dense_gemm_k,
                attn_out,
                o_bf16,
                o_out,
                n,
                h,
                nq * hd,
                stream,
            )?;
        } else {
            self.exact_prefill_projection(
                ctx.gpu,
                "attention_o",
                attn_out,
                &self.attn.o_proj,
                o_out,
                n,
                h,
                nq * hd,
                stream,
            )?;
        }
        if let Some(lora) = self.active_loop_lora() {
            lora.add_o(attn_out, o_out, n as usize, stream)?;
        }
        Ok(o_out)
    }

    /// Separate attention output gate projection (Muse Glimmer `self_attn.gate_proj`):
    /// computes `gate_scratch = normed @ gate_w^T`, then `attn_out *= sigmoid(gate_scratch)` in-place.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors prefill_attention_paged_oproj ABI with separate gate buffers"
    )]
    pub(super) fn apply_separate_attn_gate_prefill(
        &self,
        normed: DevicePtr,
        attn_out: DevicePtr,
        gate_scratch: DevicePtr,
        gate_w: &crate::weight_map::QuantWeight,
        n: u32,
        q_dim: u32,
        h: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        match gate_w {
            crate::weight_map::QuantWeight::Nvfp4(nw) => {
                if !crate::layers::dense_ffn::try_cublaslt_nvfp4_proj_single(
                    ctx.gpu,
                    normed,
                    nw,
                    gate_scratch,
                    n,
                    q_dim,
                    h,
                    "attn_gate_proj",
                    stream,
                )? {
                    let route = select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput {
                        prefill_proj_fast: crate::layers::prefill_proj_fast_enabled(),
                        has_transposed_weight: self.attn_gate_proj_nvfp4_t.is_some(),
                        has_m16_kernel: self.w4a16_gemm_t_m16_k.0 != 0,
                        tc_m16_enabled: crate::layers::tc_nvfp4_m16_enabled(),
                        n,
                        q_dim,
                        h,
                    });
                    match (self.attn_gate_proj_nvfp4_t.as_ref(), route) {
                        (Some(gt), AttnGateNvfp4PrefillRoute::TransposedM128) => {
                            self.w4a16_gemm_m128_dispatch(
                                ctx.gpu,
                                normed,
                                gt,
                                gate_scratch,
                                n,
                                q_dim,
                                h,
                                stream,
                            )?;
                        }
                        (Some(gt), AttnGateNvfp4PrefillRoute::TransposedM16) => {
                            ops::w4a16_gemm_n128_m16(
                                ctx.gpu,
                                self.w4a16_gemm_t_m16_k,
                                normed,
                                gt,
                                gate_scratch,
                                n,
                                q_dim,
                                h,
                                stream,
                            )?;
                        }
                        (Some(gt), AttnGateNvfp4PrefillRoute::TransposedM64) => {
                            ops::w4a16_gemm_n128(
                                ctx.gpu,
                                self.w4a16_gemm_t_k,
                                normed,
                                gt,
                                gate_scratch,
                                n,
                                q_dim,
                                h,
                                stream,
                            )?;
                        }
                        _ => {
                            self.exact_prefill_projection(
                                ctx.gpu,
                                "attn_gate_proj",
                                normed,
                                nw,
                                gate_scratch,
                                n,
                                q_dim,
                                h,
                                stream,
                            )?;
                        }
                    }
                }
            }
            crate::weight_map::QuantWeight::Fp8(fw) => {
                anyhow::ensure!(
                    self.w8a16_gemm_k.0 != 0,
                    "w8a16_gemm kernel not loaded — cannot run FP8 attn_gate_proj prefill"
                );
                ops::w8a16_gemm(
                    ctx.gpu,
                    self.w8a16_gemm_k,
                    normed,
                    fw.weight,
                    fw.row_scale,
                    gate_scratch,
                    n,
                    q_dim,
                    h,
                    stream,
                )?;
            }
            crate::weight_map::QuantWeight::Dense(dw) => {
                ops::dense_gemm_attn_prefill(
                    ctx.gpu,
                    self.dense_gemm_k,
                    normed,
                    dw,
                    gate_scratch,
                    n,
                    q_dim,
                    h,
                    stream,
                )?;
            }
        }
        ops::sigmoid_gate_mul_batched(
            ctx.gpu,
            self.sigmoid_gate_mul_batched_k,
            attn_out,
            gate_scratch,
            attn_out,
            q_dim,
            q_dim,
            n,
            stream,
        )
    }
}

/// Prefill GEMM dispatch route for NVFP4 `attn_gate_proj` once cuBLASLt NVFP4
/// declines the call, mirroring [`Qwen3AttentionLayer::prefill_attention_paged_oproj`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttnGateNvfp4PrefillRoute {
    /// Transposed M=128 tile (`n > 128`).
    TransposedM128,
    /// Transposed M=16 tile (`n <= 32`, m16 kernel loaded and enabled).
    TransposedM16,
    /// Transposed M=64 N=128 tile (`w4a16_gemm_t`).
    TransposedM64,
    /// Original-layout exact projection fallback.
    ExactFallback,
}

#[derive(Debug, Clone, Copy)]
struct AttnGatePrefillRouteInput {
    prefill_proj_fast: bool,
    has_transposed_weight: bool,
    has_m16_kernel: bool,
    tc_m16_enabled: bool,
    n: u32,
    q_dim: u32,
    h: u32,
}

#[must_use]
fn select_attn_gate_nvfp4_prefill_route(
    input: AttnGatePrefillRouteInput,
) -> AttnGateNvfp4PrefillRoute {
    if !input.prefill_proj_fast
        || !input.has_transposed_weight
        || input.q_dim == 0
        || !input.q_dim.is_multiple_of(128)
        || input.h == 0
        || !input.h.is_multiple_of(32)
    {
        return AttnGateNvfp4PrefillRoute::ExactFallback;
    }
    if input.n > 128 {
        AttnGateNvfp4PrefillRoute::TransposedM128
    } else if input.n <= 32 && input.has_m16_kernel && input.tc_m16_enabled {
        AttnGateNvfp4PrefillRoute::TransposedM16
    } else {
        AttnGateNvfp4PrefillRoute::TransposedM64
    }
}

#[cfg(test)]
mod attn_gate_prefill_route_tests {
    use super::{
        AttnGateNvfp4PrefillRoute, AttnGatePrefillRouteInput, select_attn_gate_nvfp4_prefill_route,
    };

    #[test]
    fn muse_glimmer_attn_gate_prefers_transposed_w4a16_and_falls_back_cleanly() {
        let base = AttnGatePrefillRouteInput {
            prefill_proj_fast: true,
            has_transposed_weight: true,
            has_m16_kernel: true,
            tc_m16_enabled: true,
            n: 512,
            q_dim: 4096,
            h: 6656,
        };

        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(base),
            AttnGateNvfp4PrefillRoute::TransposedM128
        );
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput { n: 129, ..base }),
            AttnGateNvfp4PrefillRoute::TransposedM128
        );
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput { n: 128, ..base }),
            AttnGateNvfp4PrefillRoute::TransposedM64
        );
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput { n: 64, ..base }),
            AttnGateNvfp4PrefillRoute::TransposedM64
        );
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput { n: 32, ..base }),
            AttnGateNvfp4PrefillRoute::TransposedM16
        );
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput {
                n: 16,
                tc_m16_enabled: false,
                ..base
            }),
            AttnGateNvfp4PrefillRoute::TransposedM64
        );
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput {
                n: 16,
                has_m16_kernel: false,
                ..base
            }),
            AttnGateNvfp4PrefillRoute::TransposedM64
        );

        // Disabled fast prefill, missing transposed weight, or unaligned geometry falls back.
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput {
                prefill_proj_fast: false,
                ..base
            }),
            AttnGateNvfp4PrefillRoute::ExactFallback
        );
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput {
                has_transposed_weight: false,
                ..base
            }),
            AttnGateNvfp4PrefillRoute::ExactFallback
        );
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput {
                q_dim: 4032,
                ..base
            }),
            AttnGateNvfp4PrefillRoute::ExactFallback
        );
        assert_eq!(
            select_attn_gate_nvfp4_prefill_route(AttnGatePrefillRouteInput { h: 6640, ..base }),
            AttnGateNvfp4PrefillRoute::ExactFallback
        );
    }

    #[test]
    fn o_proj_eym_dispatches_on_decode_and_prefill_only_when_attached() {
        use std::collections::HashMap;
        use std::ffi::c_void;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Mutex};

        use atlas_core::config::ModelConfig;
        use spark_runtime::gpu::mock::MockGpuBackend;
        use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelArg, KernelHandle};
        use spark_runtime::kv_cache::KvCacheDtype;

        use crate::layer::ForwardContext;
        use crate::layers::FfnComponent;
        use crate::layers::qwen3_attention::Qwen3AttentionLayer;
        use crate::weight_map::eym_sidecar::{
            EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_U_ADD_KERNEL, EYM_SPIKE_VT_PROJ_KERNEL,
            EymSpikeScratch, EymSpikeWeights,
        };
        use crate::weight_map::{AttentionWeights, DenseWeight, QuantizedWeight};
        use spark_runtime::buffers::BufferArena;

        struct TraceGpu {
            inner: MockGpuBackend,
            names: Mutex<HashMap<u64, (String, String)>>,
            handles: Mutex<HashMap<(String, String), u64>>,
            next_id: AtomicU64,
            launched: Mutex<Vec<(String, String, [u32; 3], Vec<DevicePtr>)>>,
        }

        impl TraceGpu {
            fn new() -> Self {
                Self {
                    inner: MockGpuBackend::new(),
                    names: Mutex::new(HashMap::new()),
                    handles: Mutex::new(HashMap::new()),
                    next_id: AtomicU64::new(1),
                    launched: Mutex::new(Vec::new()),
                }
            }
            fn take_launched(&self) -> Vec<(String, String, [u32; 3], Vec<DevicePtr>)> {
                std::mem::take(&mut *self.launched.lock().expect("launched lock"))
            }
        }

        impl GpuBackend for TraceGpu {
            fn alloc(&self, bytes: usize) -> anyhow::Result<DevicePtr> {
                self.inner.alloc(bytes)
            }
            fn alloc_managed(&self, bytes: usize) -> anyhow::Result<DevicePtr> {
                self.inner.alloc_managed(bytes)
            }
            fn free(&self, ptr: DevicePtr) -> anyhow::Result<()> {
                self.inner.free(ptr)
            }
            fn copy_h2d(&self, src: &[u8], dst: DevicePtr) -> anyhow::Result<()> {
                self.inner.copy_h2d(src, dst)
            }
            fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8]) -> anyhow::Result<()> {
                self.inner.copy_d2h(src, dst)
            }
            fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, bytes: usize) -> anyhow::Result<()> {
                self.inner.copy_d2d(src, dst, bytes)
            }
            fn launch(
                &self,
                func: KernelHandle,
                grid: [u32; 3],
                block: [u32; 3],
                shared_mem: u32,
                stream: u64,
                params: &mut [*mut c_void],
            ) -> anyhow::Result<()> {
                self.inner
                    .launch(func, grid, block, shared_mem, stream, params)
            }
            fn launch_typed(
                &self,
                func: KernelHandle,
                grid: [u32; 3],
                block: [u32; 3],
                shared_mem: u32,
                stream: u64,
                args: &[KernelArg<'_>],
            ) -> anyhow::Result<()> {
                let (m, f) = self
                    .names
                    .lock()
                    .expect("names lock")
                    .get(&func.0)
                    .cloned()
                    .unwrap_or_else(|| ("unknown".to_owned(), "unknown".to_owned()));
                let ptrs = args
                    .iter()
                    .filter_map(|a| match a {
                        KernelArg::Buffer(p) => Some(*p),
                        KernelArg::Bytes(_) => None,
                    })
                    .collect();
                self.launched
                    .lock()
                    .expect("launched lock")
                    .push((m, f, grid, ptrs));
                self.inner
                    .launch_typed(func, grid, block, shared_mem, stream, args)
            }
            fn synchronize(&self, stream: u64) -> anyhow::Result<()> {
                self.inner.synchronize(stream)
            }
            fn default_stream(&self) -> u64 {
                self.inner.default_stream()
            }
            fn kernel(&self, module: &str, func_name: &str) -> anyhow::Result<KernelHandle> {
                let key = (module.to_owned(), func_name.to_owned());
                let mut handles = self.handles.lock().expect("handles lock");
                let id = *handles.entry(key.clone()).or_insert_with(|| {
                    let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                    self.names.lock().expect("names lock").insert(id, key);
                    id
                });
                Ok(KernelHandle(id))
            }
            fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> anyhow::Result<()> {
                self.inner.memset(ptr, value, bytes)
            }
            fn memset_async(
                &self,
                ptr: DevicePtr,
                value: u8,
                bytes: usize,
                stream: u64,
            ) -> anyhow::Result<()> {
                self.inner.memset_async(ptr, value, bytes, stream)
            }
            fn total_memory(&self) -> anyhow::Result<usize> {
                self.inner.total_memory()
            }
            fn free_memory(&self) -> anyhow::Result<usize> {
                self.inner.free_memory()
            }
            fn set_kernel_max_dynamic_shared_memory(
                &self,
                _func: KernelHandle,
                _bytes: u32,
            ) -> anyhow::Result<()> {
                Ok(())
            }
        }

        let gpu = TraceGpu::new();
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 128;
        cfg.num_attention_heads = 2;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 32;
        cfg.num_experts = 0;
        let buffers = BufferArena::new(&cfg, 8, 64, 16, 1, &gpu).expect("arena");
        let ctx = ForwardContext {
            buffers: &buffers,
            gpu: &gpu,
            config: &cfg,
            attn_metadata: None,
            profile: false,
            comm: None,
            graph_capture: false,
            ddtree_parent_ids_dev: None,
            tree_aware_attn: None,
            ssm_multi_seq_ptr_table_override: None,
            self_spec_sparse_draft: None,
            ffn_defer: None,
        };

        let o_weight = QuantizedWeight {
            weight: gpu.alloc(1024).expect("w"),
            weight_scale: gpu.alloc(256).expect("ws"),
            weight_scale_2: 1.0,
            input_scale: DevicePtr::NULL,
        };
        let attn = AttentionWeights {
            q_proj: DenseWeight {
                weight: DevicePtr::NULL,
            },
            k_proj: DenseWeight {
                weight: DevicePtr::NULL,
            },
            v_proj: DenseWeight {
                weight: DevicePtr::NULL,
            },
            o_proj: o_weight,
            q_norm: DenseWeight {
                weight: DevicePtr::NULL,
            },
            k_norm: DenseWeight {
                weight: DevicePtr::NULL,
            },
            q_norm_full: None,
            k_norm_full: None,
            k_scale: 1.0,
            v_scale: 1.0,
        };
        let mut layer = Qwen3AttentionLayer::new_ungated(
            DenseWeight {
                weight: DevicePtr::NULL,
            },
            attn,
            DenseWeight {
                weight: DevicePtr::NULL,
            },
            FfnComponent::None,
            0,
            None,
            None,
            None,
            &gpu,
            KvCacheDtype::Bf16,
            0,
            &cfg,
        )
        .expect("attn layer");

        let attn_out = buffers.attn_output();

        // 1. Default OFF: 0 EYM launches on decode & prefill.
        let _ = layer
            .attention_forward_oproj(attn_out, 2, 32, 64, &ctx, 0)
            .expect("decode o_proj off");
        let _ = layer
            .prefill_attention_paged_oproj(attn_out, 5, 64, 2, 32, &ctx, 0)
            .expect("prefill o_proj off");
        assert!(
            !gpu.take_launched()
                .iter()
                .any(|(m, ..)| m == EYM_SPIKE_KERNEL_MODULE)
        );

        // 2. Attach o_proj EYM spike (rank=6, scratch max_m=3).
        let scratch = Arc::new(EymSpikeScratch::new(&gpu, 3, 6).expect("scratch"));
        let spike = EymSpikeWeights {
            u: gpu.alloc(64 * 6 * 2).expect("u"),
            vt: gpu.alloc(6 * 64 * 2).expect("vt"),
            n: 64,
            k: 64,
            rank: 6,
        };
        layer.set_o_proj_eym(spike, Arc::clone(&scratch));

        // Decode M=1: o_proj + vt_proj + u_add.
        let o_dec = layer
            .attention_forward_oproj(attn_out, 2, 32, 64, &ctx, 0)
            .expect("decode o_proj eym");
        let dec_launches = gpu.take_launched();
        assert_eq!(dec_launches.len(), 3);
        assert_eq!(dec_launches[1].0, EYM_SPIKE_KERNEL_MODULE);
        assert_eq!(dec_launches[1].1, EYM_SPIKE_VT_PROJ_KERNEL);
        assert_eq!(dec_launches[1].2, [6, 1, 1]);
        assert_eq!(dec_launches[1].3[0], attn_out);
        assert_eq!(dec_launches[2].0, EYM_SPIKE_KERNEL_MODULE);
        assert_eq!(dec_launches[2].1, EYM_SPIKE_U_ADD_KERNEL);
        assert_eq!(dec_launches[2].3[2], o_dec);

        // Prefill M=5 > max_m=3 -> 2 strips (3 + 2) right after o_proj.
        let o_pre = layer
            .prefill_attention_paged_oproj(attn_out, 5, 64, 2, 32, &ctx, 0)
            .expect("prefill o_proj eym");
        let pre_launches = gpu.take_launched();
        let eym_pre: Vec<_> = pre_launches
            .iter()
            .filter(|(m, ..)| m == EYM_SPIKE_KERNEL_MODULE)
            .collect();
        assert_eq!(eym_pre.len(), 4);
        assert_eq!(eym_pre[0].2, [6, 3, 1]);
        assert_eq!(eym_pre[0].3[0], attn_out);
        assert_eq!(eym_pre[1].2, [1, 3, 1]);
        assert_eq!(eym_pre[1].3[2], o_pre);
        assert_eq!(eym_pre[2].2, [6, 2, 1]);
        assert_eq!(eym_pre[2].3[0], attn_out.offset(3 * 64 * 2));
        assert_eq!(eym_pre[3].2, [1, 2, 1]);
        assert_eq!(eym_pre[3].3[2], o_pre.offset(3 * 64 * 2));
    }
}
