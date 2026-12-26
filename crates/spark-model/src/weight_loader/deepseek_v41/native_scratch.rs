// SPDX-License-Identifier: AGPL-3.0-only

//! Kernels, routers and work buffers of [`super::native_moe`].

use anyhow::{Context, Result};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle, PinnedHostBuffer};

use super::attn_block::WINDOW;
use super::device_allocs::DeviceAllocs;
use super::moe::{COMBINE_MODULE, ROUTE_TOPK_FN, UNPERMUTE_SUM_FN};
use super::moe_decode::DECODE_MODULE;
use super::moe_forward::{ROUTER_EXPERTS, RouterF32, TOP_K};
use super::native_guess::GUESSES;
use super::native_plan::GROUP_INTS;
use super::ops::{BATCH_VERIFY_MAX_T, bytemuck_f32};

/// `kernels/gb10/deepseek-v4.1/cb3/native_fp4_moe.cu`.
pub const NATIVE_MODULE: &str = "native_fp4_moe";
pub const HIDDEN: usize = 5120;
pub const INTER: usize = 2304;
/// `GV_WARPS` of the kernels.
pub const GEMV_WARPS: usize = 8;
/// Rows of the large GEMM tile.
pub const TILE_M: usize = 128;
/// Rows of h the launches of a pass share, at least; a pass with more reuses them.
const H_ROWS: usize = 16384;
/// Rows of the longest pass through the GEMV kernels: a verify batch, or the replay of a prompt's
/// last tokens.
pub const MAX_GEMV_ROWS: usize = if BATCH_VERIFY_MAX_T > WINDOW {
    BATCH_VERIFY_MAX_T
} else {
    WINDOW
};

/// Rows of h a pass of up to `max_t` tokens has: never fewer than one expert can need (one row
/// per token), never more than there are.
pub fn h_rows(max_t: usize) -> usize {
    H_ROWS.max(max_t).min(max_t * TOP_K)
}

/// Plain-old-data the host and the kernels share in page-locked memory.
pub trait Shared: Copy {}
impl Shared for u8 {}
impl Shared for i32 {}
impl Shared for f32 {}
impl Shared for [i32; 4] {}

/// A page-locked array. The host touches it only while no launched kernel uses it.
pub struct Pinned<T> {
    buf: PinnedHostBuffer,
    of: std::marker::PhantomData<T>,
}

impl<T: Shared> Pinned<T> {
    pub fn new(gpu: &dyn GpuBackend, len: usize) -> Result<Self> {
        Ok(Self {
            buf: gpu.alloc_host_pinned((len * size_of::<T>()).max(256))?,
            of: std::marker::PhantomData,
        })
    }

    pub fn dev(&self) -> DevicePtr {
        self.at(0)
    }

    pub fn at(&self, i: usize) -> DevicePtr {
        DevicePtr(self.buf.as_ptr() as u64 + (i * size_of::<T>()) as u64)
    }

    pub fn slice(&mut self) -> &mut [T] {
        let len = self.buf.len() / size_of::<T>();
        // SAFETY: page-locked allocations are page (at least 64-byte) aligned and fully
        // initialized; every `Shared` type accepts any bit pattern; `&mut self` is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<T>(), len) }
    }
}

pub struct Kernels {
    pub router: KernelHandle,
    pub route_topk: KernelHandle,
    /// `{gate_up, down}` for up to 1, 2, 4 and 8 rows per expert.
    pub gemv: [[KernelHandle; 2]; 4],
    /// `{gate_up, down}` for the large and the small tile.
    pub gemm: [[KernelHandle; 2]; 2],
    pub sum_decode: KernelHandle,
    pub sum: KernelHandle,
}

impl Kernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        let kernel = |module: &str, name: &str| {
            gpu.kernel(module, name)
                .with_context(|| format!("resolving kernel {module}::{name}"))
        };
        let pair = |gate_up: &str, down: &str| -> Result<[KernelHandle; 2]> {
            Ok([
                kernel(NATIVE_MODULE, gate_up)?,
                kernel(NATIVE_MODULE, down)?,
            ])
        };
        Ok(Self {
            router: kernel(DECODE_MODULE, "dsv41_router_logits_batch_bf16w")?,
            route_topk: kernel(COMBINE_MODULE, ROUTE_TOPK_FN)?,
            gemv: [
                pair("dsv41_native_gateup_r1", "dsv41_native_down_r1")?,
                pair("dsv41_native_gateup_r2", "dsv41_native_down_r2")?,
                pair("dsv41_native_gateup_r4", "dsv41_native_down_r4")?,
                pair("dsv41_native_gateup_r8", "dsv41_native_down_r8")?,
            ],
            gemm: [
                pair("dsv41_native_gate_up_gemm", "dsv41_native_down_gemm")?,
                pair(
                    "dsv41_native_gate_up_gemm_m32",
                    "dsv41_native_down_gemm_m32",
                )?,
            ],
            sum_decode: kernel(DECODE_MODULE, "dsv41_moe_sum_decode")?,
            sum: kernel(COMBINE_MODULE, UNPERMUTE_SUM_FN)?,
        })
    }
}

pub struct LayerRouter {
    pub gate: DevicePtr,
    pub bias: DevicePtr,
    pub bias_vl: DevicePtr,
}

fn upload(gpu: &dyn GpuBackend, allocs: &mut DeviceAllocs, bytes: &[u8]) -> Result<DevicePtr> {
    let p = allocs.alloc(gpu, bytes.len())?;
    gpu.copy_h2d(bytes, p)?;
    Ok(p)
}

impl LayerRouter {
    pub fn load(gpu: &dyn GpuBackend, allocs: &mut DeviceAllocs, r: &RouterF32) -> Result<Self> {
        Ok(Self {
            gate: r
                .gate_w_bf16
                .context("the router weight is not in the store")?,
            bias: upload(gpu, allocs, bytemuck_f32(&r.bias))?,
            bias_vl: upload(gpu, allocs, bytemuck_f32(&r.bias_vl))?,
        })
    }
}

/// Work buffers, reused by every layer. Device memory except where the host fills or reads it.
pub struct Scratch {
    pub max_t: usize,
    pub all_routable: DevicePtr,
    pub logits: DevicePtr,
    pub h: DevicePtr,
    pub down: DevicePtr,
    pub image: Pinned<u8>,
    pub picks: Pinned<i32>,
    pub pick_w: Pinned<f32>,
    pub groups: Pinned<i32>,
    pub src_tok: Pinned<i32>,
    pub tok2row: Pinned<i32>,
    pub row_w: Pinned<f32>,
    pub tiles: Pinned<[i32; 4]>,
    /// What [`super::native_guess`] expects of the next layer, and weights nothing reads.
    pub guesses: Pinned<i32>,
    pub guess_w: DevicePtr,
}

impl Scratch {
    pub fn new(gpu: &dyn GpuBackend, allocs: &mut DeviceAllocs, max_t: usize) -> Result<Self> {
        let rows = max_t * TOP_K;
        Ok(Self {
            max_t,
            all_routable: upload(gpu, allocs, &[1u8; ROUTER_EXPERTS])?,
            logits: allocs.alloc(gpu, max_t * ROUTER_EXPERTS * 4)?,
            h: allocs.alloc(gpu, h_rows(max_t) * INTER * 2)?,
            down: allocs.alloc(gpu, rows * HIDDEN * 4)?,
            image: Pinned::new(gpu, max_t)?,
            picks: Pinned::new(gpu, rows)?,
            pick_w: Pinned::new(gpu, rows)?,
            groups: Pinned::new(gpu, MAX_GEMV_ROWS * TOP_K * GROUP_INTS)?,
            src_tok: Pinned::new(gpu, rows)?,
            tok2row: Pinned::new(gpu, rows)?,
            row_w: Pinned::new(gpu, rows)?,
            tiles: Pinned::new(gpu, rows / TILE_M + ROUTER_EXPERTS)?,
            guesses: Pinned::new(gpu, max_t * GUESSES)?,
            guess_w: allocs.alloc(gpu, max_t * GUESSES * 4)?,
        })
    }
}
