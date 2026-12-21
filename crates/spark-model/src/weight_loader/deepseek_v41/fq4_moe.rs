// SPDX-License-Identifier: AGPL-3.0-only

//! Matrix-Gauge `DFloat4` (`fq4_dfloat4_moe_sm121`) Routed MoE Backend for **DeepSeek-V4.1-Flash**.
//!
//! Serves **100% of all `384 / 384` routed experts (`0%` pruning)** across two execution paths
//! over the tiered **UMA + Page-Aligned NVMe `Fq4ExpertArena`**:
//! - **Decode & DSpark Verify (`T <= 8`, `decode_pass()`):**
//!   Device router + `Q_in` Hadamard-128 + `M = 1` `fq4_dfloat4_moe_sm121` with O(1) UMA cache
//!   lookup and parallel 4096B-aligned `pread` + GPU-UMA LRU promotion on cold misses.
//! - **Prefill & SWA Replay (`T > 8` or non-decode pass):**
//!   Chunk-invariant FP32 router + device top-6 + `M = 16` Tensor Core grouped slots,
//!   automatically sub-batched when active unpinned cold experts exceed `lru_capacity`.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::device_allocs::{DeviceAllocs, SharedGpu};
use super::fq4_arena::{Fq4ExpertArena, Fq4ProjMetaDevice};
use super::fwd::V41RoutedMoe;
use super::moe::{COMBINE_MODULE, ROUTE_TOPK_FN};
use super::moe_decode::{DECODE_MODULE, MAX_DECODE_T};
use super::moe_forward::{ROUTER_EXPERTS, RouterF32, TOP_K};
use super::ops::{Ops, bytemuck_f32, bytemuck_i32, bytemuck_u32};
use super::routing::image_rows;

/// Compiled kernel module stem (`kernels/gb10/deepseek-v4.1/cb3/fq4_gauge_moe.cu`).
pub const FQ4_GAUGE_MODULE: &str = "fq4_gauge_moe";

const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const M_TILE: usize = 16;
const CTA_BN: u32 = 128;
const DF4_BLOCK_THREADS: u32 = 256;
const BLOCK: u32 = 256;
const ROUTER_WARPS: u32 = 8;
const GROUP_INTS: usize = 2 + MAX_DECODE_T;
const MAX_DECODE_PICKS: usize = MAX_DECODE_T * TOP_K;
const PREFILL_MOE_CHUNK: usize = 512;

#[inline]
fn bytemuck_u64(s: &[u64]) -> &[u8] {
    // SAFETY: `u64` has no padding bytes, alignment >= `u8`, and slice lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[derive(Clone, Copy)]
struct Fq4Kernels {
    dfloat4_moe: KernelHandle,
    e8f16_persistent_moe: KernelHandle,
    e8f16_w13_persistent_moe: KernelHandle,
    prep_decode: KernelHandle,
    prep_grouped: KernelHandle,
    swiglu_quant_w2: KernelHandle,
    sum_picks: KernelHandle,
    router_dec_f32: KernelHandle,
    router_dec_bf16: KernelHandle,
    route_dec: KernelHandle,
    route_topk: KernelHandle,
}

#[derive(Clone, Copy)]
struct E8CodebookDevice {
    cb_base: DevicePtr,
    cb_meta: DevicePtr,
    cb_direct: DevicePtr,
}

struct LayerRouterDevice {
    layer: usize,
    bias: DevicePtr,
    bias_vl: DevicePtr,
}

struct DecodeScratch {
    ids: DevicePtr,
    logits: DevicePtr,
    groups: DevicePtr,
    row_w: DevicePtr,
    sel: DevicePtr,
    err: DevicePtr,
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
    max_slots: usize,
    logits: DevicePtr,
    image: DevicePtr,
    route_idx: DevicePtr,
    route_w: DevicePtr,
    slot_expert_ids: DevicePtr,
    slot_src_tok: DevicePtr,
    slot_row_w: DevicePtr,
    tok2row: DevicePtr,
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

/// Self-owned (`Send + Sync`) zero-pruning `DFloat4` / Gosset `E8-16` routed MoE (`384/384` experts).
pub struct Fq4RoutedMoe {
    gpu: SharedGpu,
    k: Fq4Kernels,
    e8_cb: E8CodebookDevice,
    arena: Arc<Fq4ExpertArena>,
    routers: Vec<(usize, RouterF32)>,
    layer_tables: Vec<LayerRouterDevice>,
    all_resident_mask: DevicePtr,
    identity_slot_of: DevicePtr,
    decode: DecodeScratch,
    prefill: PrefillScratch,
    swiglu_limit: f32,
    route_scale: f32,
    pass_tokens: Mutex<Option<Vec<i64>>>,
    _allocs: DeviceAllocs,
}

impl Fq4RoutedMoe {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        shared: SharedGpu,
        config: &ModelConfig,
        arena: Arc<Fq4ExpertArena>,
        routers: Vec<(usize, RouterF32)>,
        swiglu_limit: f32,
        route_scale: f32,
    ) -> Result<Self> {
        let mut allocs = DeviceAllocs::owned(shared.clone());
        for (_, router) in &routers {
            if router.gate_w.0 != 0 {
                allocs.adopt(router.gate_w);
            }
        }
        ensure!(
            config.hidden_size == HIDDEN && config.moe_intermediate_size == INTER,
            "Fq4RoutedMoe expects hidden={HIDDEN}, inter={INTER}, got ({}, {})",
            config.hidden_size,
            config.moe_intermediate_size
        );
        ensure!(swiglu_limit > 0.0, "swiglu_limit must be positive");
        for (layer, _) in &routers {
            arena.layer(*layer)?;
        }

        let gpu: &dyn GpuBackend = shared.as_ref();
        let req = |module: &str, name: &str| -> Result<KernelHandle> {
            gpu.kernel(module, name)
                .with_context(|| format!("resolving kernel {module}::{name}"))
        };
        let k = Fq4Kernels {
            dfloat4_moe: req(FQ4_GAUGE_MODULE, "fq4_dfloat4_moe_sm121")?,
            e8f16_persistent_moe: req(FQ4_GAUGE_MODULE, "fq4_e8f16_persistent_moe_sm121")?,
            e8f16_w13_persistent_moe: req(FQ4_GAUGE_MODULE, "fq4_e8f16_w13_persistent_moe_sm121")?,
            prep_decode: req(FQ4_GAUGE_MODULE, "dsv41_fq4_prepare_input_decode_sm121")?,
            prep_grouped: req(FQ4_GAUGE_MODULE, "dsv41_fq4_prepare_input_grouped_sm121")?,
            swiglu_quant_w2: req(FQ4_GAUGE_MODULE, "dsv41_fq4_swiglu_quant_w2_sm121")?,
            sum_picks: req(FQ4_GAUGE_MODULE, "dsv41_fq4_sum_picks_bf16")?,
            router_dec_f32: req(DECODE_MODULE, "dsv41_router_logits_decode")?,
            router_dec_bf16: req(DECODE_MODULE, "dsv41_router_logits_decode_bf16w")?,
            route_dec: req(DECODE_MODULE, "dsv41_route_decode")?,
            route_topk: req(COMBINE_MODULE, ROUTE_TOPK_FN)?,
        };

        let mut upload = |bytes: &[u8]| -> Result<DevicePtr> {
            let p = allocs.alloc(gpu, bytes.len().max(256))?;
            gpu.copy_h2d(bytes, p)?;
            Ok(p)
        };

        let cb = atlas_quant::e8_nvfp4::global_e8_codebook();
        let meta_bytes: Vec<u8> = cb
            .bucket_meta_table()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let e8_cb = E8CodebookDevice {
            cb_base: upload(bytemuck_u32(cb.bucket_base_table()))?,
            cb_meta: upload(&meta_bytes)?,
            cb_direct: upload(bytemuck_u32(cb.direct_words_table()))?,
        };

        // 0% pruning: all 384/384 routed experts are active (`mask = 1`, `slot_of[e] = e`).
        let full_mask = vec![1u8; ROUTER_EXPERTS];
        let id_slots: Vec<i32> = (0..ROUTER_EXPERTS as i32).collect();
        let all_resident_mask = upload(&full_mask)?;
        let identity_slot_of = upload(bytemuck_i32(&id_slots))?;

        let mut layer_tables = Vec::with_capacity(routers.len());
        for (layer, r) in &routers {
            layer_tables.push(LayerRouterDevice {
                layer: *layer,
                bias: upload(bytemuck_f32(&r.bias))?,
                bias_vl: upload(bytemuck_f32(&r.bias_vl))?,
            });
        }

        let mut zalloc = |bytes: usize| -> Result<DevicePtr> {
            let sz = bytes.max(256);
            let p = allocs.alloc(gpu, sz)?;
            gpu.memset(p, 0, sz)?;
            Ok(p)
        };

        let decode = DecodeScratch {
            ids: zalloc(MAX_DECODE_T * 4)?,
            logits: zalloc(MAX_DECODE_T * ROUTER_EXPERTS * 4)?,
            groups: zalloc((1 + MAX_DECODE_PICKS * GROUP_INTS) * 4)?,
            row_w: zalloc(MAX_DECODE_PICKS * 4)?,
            sel: zalloc(MAX_DECODE_PICKS * 4)?,
            err: zalloc(4)?,
            slot_w1_ptrs: zalloc(MAX_DECODE_PICKS * 8)?,
            slot_w3_ptrs: zalloc(MAX_DECODE_PICKS * 8)?,
            slot_w2_ptrs: zalloc(MAX_DECODE_PICKS * 8)?,
            x_rot: zalloc(MAX_DECODE_PICKS * HIDDEN * 2)?,
            a_packed: zalloc(MAX_DECODE_PICKS * (HIDDEN / 2))?,
            a_scale: zalloc(MAX_DECODE_PICKS * (HIDDEN / 16))?,
            a_scale2: zalloc(MAX_DECODE_PICKS * 4)?,
            gate: zalloc(MAX_DECODE_PICKS * INTER * 2)?,
            up: zalloc(MAX_DECODE_PICKS * INTER * 2)?,
            h_rot: zalloc(MAX_DECODE_PICKS * INTER * 2)?,
            h_packed: zalloc(MAX_DECODE_PICKS * (INTER / 2))?,
            h_scale: zalloc(MAX_DECODE_PICKS * (INTER / 16))?,
            h_scale2: zalloc(MAX_DECODE_PICKS * 4)?,
            down: zalloc(MAX_DECODE_PICKS * HIDDEN * 2)?,
        };

        let max_t = PREFILL_MOE_CHUNK;
        let max_picks = max_t * TOP_K;
        let max_slots = max_picks.div_ceil(M_TILE) + ROUTER_EXPERTS;
        let max_rows = max_slots * M_TILE;

        let prefill = PrefillScratch {
            max_t,
            max_slots,
            logits: zalloc(max_t * ROUTER_EXPERTS * 4)?,
            image: zalloc(max_t)?,
            route_idx: zalloc(max_picks * 4)?,
            route_w: zalloc(max_picks * 4)?,
            slot_expert_ids: zalloc(max_slots * 4)?,
            slot_src_tok: zalloc(max_rows * 4)?,
            slot_row_w: zalloc(max_rows * 4)?,
            tok2row: zalloc(max_picks * 4)?,
            slot_w1_ptrs: zalloc(max_slots * 8)?,
            slot_w3_ptrs: zalloc(max_slots * 8)?,
            slot_w2_ptrs: zalloc(max_slots * 8)?,
            x_rot: zalloc(max_rows * HIDDEN * 2)?,
            a_packed: zalloc(max_rows * (HIDDEN / 2))?,
            a_scale: zalloc(max_rows * (HIDDEN / 16))?,
            a_scale2: zalloc(max_rows * 4)?,
            gate: zalloc(max_rows * INTER * 2)?,
            up: zalloc(max_rows * INTER * 2)?,
            h_rot: zalloc(max_rows * INTER * 2)?,
            h_packed: zalloc(max_rows * (INTER / 2))?,
            h_scale: zalloc(max_rows * (INTER / 16))?,
            h_scale2: zalloc(max_rows * 4)?,
            down: zalloc(max_rows * HIDDEN * 2)?,
        };

        Ok(Self {
            gpu: shared,
            k,
            e8_cb,
            arena,
            routers,
            layer_tables,
            all_resident_mask,
            identity_slot_of,
            decode,
            prefill,
            swiglu_limit,
            route_scale,
            pass_tokens: Mutex::new(None),
            _allocs: allocs,
        })
    }

    fn router(&self, layer: usize) -> Result<&RouterF32> {
        self.routers
            .iter()
            .find(|(l, _)| *l == layer)
            .map(|(_, r)| r)
            .with_context(|| format!("Fq4RoutedMoe: missing router for layer {layer}"))
    }

    fn layer_table(&self, layer: usize) -> Result<&LayerRouterDevice> {
        self.layer_tables
            .iter()
            .find(|tb| tb.layer == layer)
            .with_context(|| format!("Fq4RoutedMoe: missing device bias table for layer {layer}"))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dfloat4_proj(
        &self,
        gpu: &dyn GpuBackend,
        proj: &Fq4ProjMetaDevice,
        a_packed: DevicePtr,
        a_scale: DevicePtr,
        a_scale2: DevicePtr,
        slot_stream_ptrs: DevicePtr,
        active_expert_ids: DevicePtr,
        c_bf16: DevicePtr,
        m_per_slot: u32,
        num_slots: u32,
        stream: u64,
    ) -> Result<()> {
        if self.arena.is_e8f16() {
            let total_tiles = proj
                .n
                .div_ceil(CTA_BN)
                .saturating_mul(m_per_slot.div_ceil(16))
                .saturating_mul(num_slots);
            let persistent_ctas = total_tiles.clamp(1, 96);
            return KernelLaunch::new(gpu, self.k.e8f16_persistent_moe)
                .grid([persistent_ctas, 1, 1])
                .block([DF4_BLOCK_THREADS, 1, 1])
                .arg_ptr(a_packed)
                .arg_ptr(a_scale)
                .arg_ptr(a_scale2)
                .arg_ptr(DevicePtr::NULL) // X_rot_bf16 unused (`eora_rank == 0`)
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
            .arg_ptr(DevicePtr::NULL) // X_rot_bf16 unused (`eora_rank == 0`)
            .arg_ptr(DevicePtr::NULL) // B_bases_packed unused (`C == 0`)
            .arg_ptr(DevicePtr::NULL) // B_bases_scale unused
            .arg_ptr(DevicePtr::NULL) // B_bases_scale2 unused
            .arg_ptr(proj.e2m1_lut)
            .arg_ptr(proj.scale_lut)
            .arg_ptr(DevicePtr::NULL) // expert_cluster_ids unused
            .arg_ptr(DevicePtr::NULL) // expert_base_gains unused
            .arg_ptr(proj.expert_delta_scale2)
            .arg_ptr(proj.expert_row_bases)
            .arg_ptr(proj.expert_tile_headers)
            .arg_ptr(DevicePtr::NULL) // delta_bitstream_u32 == NULL => per-slot 64-bit `DevicePtr` table!
            .arg_ptr(slot_stream_ptrs)
            .arg_ptr(DevicePtr::NULL) // EoRA_L_fp8 unused
            .arg_ptr(DevicePtr::NULL) // EoRA_L_scales unused
            .arg_ptr(DevicePtr::NULL) // EoRA_R_fp8 unused
            .arg_ptr(DevicePtr::NULL) // EoRA_R_scales unused
            .arg_ptr(proj.q_out_signs_u32)
            .arg_ptr(active_expert_ids)
            .arg_ptr(DevicePtr::NULL) // routing_weights folded into `h` at SwiGLU rounding point
            .arg_ptr(c_bf16)
            .arg_u32(m_per_slot)
            .arg_u32(proj.n)
            .arg_u32(proj.k)
            .arg_u32(proj.tile_k)
            .arg_u32(0) // eora_rank = 0
            .arg_u32(1) // enable_q_out = 1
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
                .arg_ptr(DevicePtr::NULL)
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
            slot_w3_ptrs,
            active_expert_ids,
            c_up_bf16,
            m_per_slot,
            num_slots,
            stream,
        )
    }

    /// Decode & DSpark verify path (`1 <= t <= 8`, `M = 1` per slot).
    fn forward_decode(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
        stream: u64,
    ) -> Result<()> {
        let router = self.router(layer)?;
        let tb = self.layer_table(layer)?;
        let res = self.arena.layer(layer)?;
        let num_picks = t * TOP_K;
        let np_u32 = num_picks as u32;

        // 1. Router logits + Top-6 unmasked 384-expert selection + Shared `Q_in` input prep on GPU!
        let (r_kernel, r_w) = match router.gate_w_bf16 {
            Some(b) if std::env::var("ATLAS_DSV41_ROUTER_BF16").as_deref() != Ok("0") => {
                (self.k.router_dec_bf16, b)
            }
            _ => (self.k.router_dec_f32, router.gate_w),
        };
        KernelLaunch::new(gpu, r_kernel)
            .grid([(ROUTER_EXPERTS as u32).div_ceil(ROUTER_WARPS), t as u32, 1])
            .block([32 * ROUTER_WARPS, 1, 1])
            .arg_ptr(y)
            .arg_ptr(r_w)
            .arg_ptr(self.decode.logits)
            .launch(stream)?;

        KernelLaunch::new(gpu, self.k.route_dec)
            .grid([1, 1, 1])
            .block([32 * t as u32, 1, 1])
            .arg_ptr(self.decode.logits)
            .arg_ptr(tb.bias)
            .arg_ptr(tb.bias_vl)
            .arg_ptr(self.decode.ids)
            .arg_ptr(self.all_resident_mask)
            .arg_ptr(self.identity_slot_of)
            .arg_ptr(self.decode.groups)
            .arg_ptr(self.decode.row_w)
            .arg_ptr(self.decode.sel)
            .arg_ptr(self.decode.err)
            .arg_i32(t as i32)
            .arg_f32(self.route_scale)
            .launch(stream)?;

        KernelLaunch::new(gpu, self.k.prep_decode)
            .grid([t as u32, 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(y)
            .arg_ptr(res.w1.q_in_signs_u32)
            .arg_ptr(self.decode.x_rot)
            .arg_ptr(self.decode.a_packed)
            .arg_ptr(self.decode.a_scale)
            .arg_ptr(self.decode.a_scale2)
            .arg_u32(HIDDEN as u32)
            .launch(stream)?;

        // 2. Read back the `t * 6` (`<= 48`) routed expert IDs (`<= 192 B`) and resolve UMA / NVMe pointers
        gpu.synchronize(stream)?;
        let mut sel_bytes = vec![0u8; num_picks * 4];
        gpu.copy_d2h(self.decode.sel, &mut sel_bytes)?;
        let mut picked_u32 = Vec::with_capacity(num_picks);
        for c in sel_bytes.chunks_exact(4) {
            let eid = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            ensure!(
                (0..ROUTER_EXPERTS as i32).contains(&eid),
                "decode router returned out-of-range expert id {eid}"
            );
            picked_u32.push(eid as u32);
        }

        let mut w1_ptrs = Vec::with_capacity(num_picks);
        let mut w3_ptrs = Vec::with_capacity(num_picks);
        let mut w2_ptrs = Vec::with_capacity(num_picks);
        res.resolve_experts(&picked_u32, gpu, &mut w1_ptrs, &mut w3_ptrs, &mut w2_ptrs)?;

        gpu.copy_h2d(bytemuck_u64(&w1_ptrs), self.decode.slot_w1_ptrs)?;
        gpu.copy_h2d(bytemuck_u64(&w3_ptrs), self.decode.slot_w3_ptrs)?;
        gpu.copy_h2d(bytemuck_u64(&w2_ptrs), self.decode.slot_w2_ptrs)?;

        // 3. Fused `w1` (gate) + `w3` (up) (`fq4_e8f16_w13_persistent_moe_sm121` or `DFloat4`)
        self.launch_dfloat4_w13_pair(
            gpu,
            &res.w1,
            &res.w3,
            self.decode.a_packed,
            self.decode.a_scale,
            self.decode.a_scale2,
            self.decode.slot_w1_ptrs,
            self.decode.slot_w3_ptrs,
            self.decode.sel,
            self.decode.gate,
            self.decode.up,
            1,
            np_u32,
            stream,
        )?;

        // 4. Clamped weighted SwiGLU (`limit = 10.0`) + `w2` input `Q_in` + dynamic NVFP4 quantize
        KernelLaunch::new(gpu, self.k.swiglu_quant_w2)
            .grid([np_u32, 1, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(self.decode.gate)
            .arg_ptr(self.decode.up)
            .arg_ptr(self.decode.row_w)
            .arg_ptr(res.w2.q_in_signs_u32)
            .arg_ptr(self.decode.h_rot)
            .arg_ptr(self.decode.h_packed)
            .arg_ptr(self.decode.h_scale)
            .arg_ptr(self.decode.h_scale2)
            .arg_u32(1)
            .arg_u32(INTER as u32)
            .arg_f32(self.swiglu_limit)
            .launch(stream)?;

        // 5. `w2` (down) + FP32 sum over the 6 picks -> `out [t, 5120]` BF16
        self.launch_dfloat4_proj(
            gpu,
            &res.w2,
            self.decode.h_packed,
            self.decode.h_scale,
            self.decode.h_scale2,
            self.decode.slot_w2_ptrs,
            self.decode.sel,
            self.decode.down,
            1,
            np_u32,
            stream,
        )?;

        KernelLaunch::new(gpu, self.k.sum_picks)
            .grid([(HIDDEN as u32).div_ceil(BLOCK), t as u32, 1])
            .block([BLOCK, 1, 1])
            .arg_ptr(self.decode.down)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(out)
            .arg_u32(HIDDEN as u32)
            .arg_u32(t as u32)
            .launch(stream)
    }

    /// `M = 16` Tensor Core grouped prefill & SWA replay path, sub-batched to respect `lru_capacity`.
    fn forward_prefill(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        y: DevicePtr,
        out: DevicePtr,
        t_total: usize,
        stream: u64,
    ) -> Result<()> {
        let all_image_flags: Vec<u8> = {
            let guard = self.pass_tokens.lock().expect("pass_tokens poisoned");
            let ids = guard
                .as_ref()
                .context("DeepSeek-V4.1 FQ4 MoE: begin_pass was not called before forward")?;
            ensure!(
                ids.len() == t_total,
                "Fq4RoutedMoe: pass_tokens len {} != t {t_total}",
                ids.len()
            );
            image_rows(ids).into_iter().map(u8::from).collect()
        };

        let router = self.router(layer)?;
        let tb = self.layer_table(layer)?;
        let res = self.arena.layer(layer)?;

        let mut expert_buckets: Vec<Vec<usize>> = vec![Vec::new(); ROUTER_EXPERTS];
        let mut w1_ptrs: Vec<u64> = Vec::new();
        let mut w3_ptrs: Vec<u64> = Vec::new();
        let mut w2_ptrs: Vec<u64> = Vec::new();

        for t0 in (0..t_total).step_by(self.prefill.max_t) {
            let t = (t_total - t0).min(self.prefill.max_t);
            let y_sub = DevicePtr(y.0 + (t0 * HIDDEN * 2) as u64);
            let out_sub = DevicePtr(out.0 + (t0 * HIDDEN * 2) as u64);

            // 1. Chunk-invariant per-row FP32 router logits (bit-identical to Decode at every T!)
            let (r_kernel, r_w) = match router.gate_w_bf16 {
                Some(b) if std::env::var("ATLAS_DSV41_ROUTER_BF16").as_deref() != Ok("0") => {
                    (self.k.router_dec_bf16, b)
                }
                _ => (self.k.router_dec_f32, router.gate_w),
            };
            KernelLaunch::new(gpu, r_kernel)
                .grid([(ROUTER_EXPERTS as u32).div_ceil(ROUTER_WARPS), t as u32, 1])
                .block([32 * ROUTER_WARPS, 1, 1])
                .arg_ptr(y_sub)
                .arg_ptr(r_w)
                .arg_ptr(self.prefill.logits)
                .launch(stream)?;

            gpu.synchronize(stream)?;
            gpu.copy_h2d(&all_image_flags[t0..t0 + t], self.prefill.image)?;

            KernelLaunch::new(gpu, self.k.route_topk)
                .block([128, 1, 1])
                .grid([t as u32, 1, 1])
                .arg_ptr(self.prefill.logits)
                .arg_ptr(tb.bias)
                .arg_ptr(tb.bias_vl)
                .arg_ptr(self.prefill.image)
                .arg_ptr(self.all_resident_mask)
                .arg_ptr(self.prefill.route_idx)
                .arg_ptr(self.prefill.route_w)
                .arg_u32(TOP_K as u32)
                .arg_f32(self.route_scale)
                .launch(stream)?;

            gpu.synchronize(stream)?;
            let picks = t * TOP_K;
            let mut idx_bytes = vec![0u8; picks * 4];
            let mut w_bytes = vec![0u8; picks * 4];
            gpu.copy_d2h(self.prefill.route_idx, &mut idx_bytes)?;
            gpu.copy_d2h(self.prefill.route_w, &mut w_bytes)?;

            for b in &mut expert_buckets {
                b.clear();
            }
            for (p, chunk) in idx_bytes.chunks_exact(4).enumerate() {
                let eid = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                ensure!(
                    (0..ROUTER_EXPERTS as i32).contains(&eid),
                    "router returned out-of-range expert id {eid}"
                );
                expert_buckets[eid as usize].push(p);
            }

            let host_w: Vec<f32> = w_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            let mut slot_expert_ids: Vec<u32> = Vec::with_capacity(self.prefill.max_slots);
            let mut slot_src_tok: Vec<i32> = Vec::with_capacity(self.prefill.max_slots * M_TILE);
            let mut slot_row_w: Vec<f32> = Vec::with_capacity(self.prefill.max_slots * M_TILE);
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
                            slot_row_w.push(host_w[p]);
                            tok2row[p] = row_idx as i32;
                        } else {
                            slot_src_tok.push(-1);
                            slot_row_w.push(0.0);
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
            gpu.copy_h2d(bytemuck_f32(&slot_row_w), self.prefill.slot_row_w)?;
            gpu.copy_h2d(bytemuck_i32(&tok2row), self.prefill.tok2row)?;

            // 2. Gather all `num_slots * 16` rows + `Q_in` + exact per-row NVFP4 quantize once
            KernelLaunch::new(gpu, self.k.prep_grouped)
                .grid([num_slots as u32, 1, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(y_sub)
                .arg_ptr(self.prefill.slot_src_tok)
                .arg_ptr(res.w1.q_in_signs_u32)
                .arg_ptr(self.prefill.x_rot)
                .arg_ptr(self.prefill.a_packed)
                .arg_ptr(self.prefill.a_scale)
                .arg_ptr(self.prefill.a_scale2)
                .arg_u32(HIDDEN as u32)
                .launch(stream)?;

            // 3. Partition `[0..num_slots)` into sub-batches whose distinct unpinned experts
            //    never exceed `res.lru_capacity()` (1 sub-batch when 100%-resident or small T).
            let lru_cap = res.lru_capacity();
            let mut s0 = 0usize;
            while s0 < num_slots {
                let mut s1 = s0;
                if lru_cap == 0 {
                    s1 = num_slots;
                } else {
                    let mut unpinned_set: HashSet<u32> = HashSet::with_capacity(lru_cap);
                    while s1 < num_slots {
                        let eid = slot_expert_ids[s1];
                        let is_pin = res.is_pinned(eid as usize);
                        if !is_pin && !unpinned_set.contains(&eid) && unpinned_set.len() >= lru_cap
                        {
                            break;
                        }
                        if !is_pin {
                            unpinned_set.insert(eid);
                        }
                        s1 += 1;
                    }
                }
                let sub_ns = (s1 - s0) as u32;

                // Ensure any previous sub-batch's GPU kernels have finished reading LRU slots
                // before `resolve_experts` overwrites evicted LRU slots via `copy_h2d`!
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

                let d_w1_ptrs = DevicePtr(self.prefill.slot_w1_ptrs.0 + (s0 * 8) as u64);
                let d_w3_ptrs = DevicePtr(self.prefill.slot_w3_ptrs.0 + (s0 * 8) as u64);
                let d_w2_ptrs = DevicePtr(self.prefill.slot_w2_ptrs.0 + (s0 * 8) as u64);
                gpu.copy_h2d(bytemuck_u64(&w1_ptrs), d_w1_ptrs)?;
                gpu.copy_h2d(bytemuck_u64(&w3_ptrs), d_w3_ptrs)?;
                gpu.copy_h2d(bytemuck_u64(&w2_ptrs), d_w2_ptrs)?;

                let row_off = s0 * M_TILE;
                let d_eids = DevicePtr(self.prefill.slot_expert_ids.0 + (s0 * 4) as u64);
                let d_ap = DevicePtr(self.prefill.a_packed.0 + (row_off * (HIDDEN / 2)) as u64);
                let d_as = DevicePtr(self.prefill.a_scale.0 + (row_off * (HIDDEN / 16)) as u64);
                let d_as2 = DevicePtr(self.prefill.a_scale2.0 + (row_off * 4) as u64);
                let d_gate = DevicePtr(self.prefill.gate.0 + (row_off * INTER * 2) as u64);
                let d_up = DevicePtr(self.prefill.up.0 + (row_off * INTER * 2) as u64);
                let d_rw = DevicePtr(self.prefill.slot_row_w.0 + (row_off * 4) as u64);
                let d_hrot = DevicePtr(self.prefill.h_rot.0 + (row_off * INTER * 2) as u64);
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
                    d_w1_ptrs,
                    d_w3_ptrs,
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
                    .arg_ptr(d_rw)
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
                    d_w2_ptrs,
                    d_eids,
                    d_down,
                    M_TILE as u32,
                    sub_ns,
                    stream,
                )?;

                s0 = s1;
            }

            KernelLaunch::new(gpu, self.k.sum_picks)
                .grid([(HIDDEN as u32).div_ceil(BLOCK), t as u32, 1])
                .block([BLOCK, 1, 1])
                .arg_ptr(self.prefill.down)
                .arg_ptr(self.prefill.tok2row)
                .arg_ptr(out_sub)
                .arg_u32(HIDDEN as u32)
                .arg_u32(t as u32)
                .launch(stream)?;
        }

        Ok(())
    }
}

impl V41RoutedMoe for Fq4RoutedMoe {
    fn begin_pass(&self, token_ids: &[u32]) -> Result<()> {
        let ids64: Vec<i64> = token_ids.iter().map(|&id| i64::from(id)).collect();
        *self.pass_tokens.lock().expect("pass_tokens poisoned") = Some(ids64);
        if !token_ids.is_empty() && token_ids.len() <= MAX_DECODE_T {
            self.gpu
                .copy_h2d(bytemuck_u32(token_ids), self.decode.ids)?;
        }
        Ok(())
    }

    fn forward(
        &self,
        ops: &Ops,
        layer: usize,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
    ) -> Result<()> {
        ensure!(t > 0, "Fq4RoutedMoe::forward: t must be > 0");
        let gpu = self.gpu.as_ref();
        if t <= MAX_DECODE_T && super::ops::decode_pass() {
            return self.forward_decode(gpu, layer, y, out, t, ops.stream);
        }
        self.forward_prefill(gpu, layer, y, out, t, ops.stream)
    }
}
