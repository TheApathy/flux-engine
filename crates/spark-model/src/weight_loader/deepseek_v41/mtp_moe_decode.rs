// SPDX-License-Identifier: AGPL-3.0-only

//! The DSpark (MTP block) routed MoE for the draft block: 128 experts, top-3, `T <= 8` rows.
//!
//! Supports three routed expert backends sharing the exact same router logits + top-3 routing
//! (`dsv41_mtp_router_logits` + `dsv41_mtp_route`, preserving 100% routing parity):
//! - **Native FP4** (`mtp_moe_decode.cu`): store-resident FP4 e2m1 tensors addressed via
//!   per-block `u64[128][6]` tables (`w1, s1, w3, s3, w2, s2`).
//! - **Block-32 Q2** (`ATLAS_DSV41_MTP_Q2=1`): on-GPU quantization from FP4 with immediate FP4
//!   reclamation.
//! - **MTP-QTIP-APEX** (`<model_dir>/fq15-k384/mtp/`): pre-packed ROW-ONLY variable-rate
//!   `QTIP-L12-APEX` (`QTIPA001`, 128 experts/block) reusing the shared 16 KB `LUT4096` and
//!   existing `fq15_ternary_moe` APEX kernels with zero FP4 boot spike.
//!
//! Implements [`V41RoutedMoe`] for layer ids `40 + k` (draft block `k`), which is how
//! `fwd::block` names them.

use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::device_allocs::{DeviceAllocs, SharedGpu};
use super::fq15_moe::{
    ApexVpGains, FQ15_TERNARY_MODULE, QTIPA_FLAG_HAD_1024_256, QTIPA_FLAG_HAS_SUH,
    QTIPA_FLAG_HAS_SVH, QTIPA_FLAG_VP_BAKED, QtipaLayout, SharedQtipLut, drop_page_cache,
    load_shared_qtip_lut, qtipa_header_bytes, read_qtipa_header_for_experts, resolve_qtip_lut_path,
    scale_apex_expert_rscales, upload_bytes,
};
use super::fwd::V41RoutedMoe;
use super::mtp::{DsparkWeights, Fp4Linear};
use super::ops::Ops;

/// `ATLAS_DSV41_MTP_Q2=1`: compress `mtp.0..2`'s 7.22 GB native FP4 routed experts on GPU
/// into Block-32 `Q2` (3.82 GB) and reclaim FP4 tensors (`-3.40 GB` UMA, `~1.8x` faster draft).
pub const MTP_Q2_ENV: &str = "ATLAS_DSV41_MTP_Q2";

/// `ATLAS_DSV41_MTP_VP_GAIN`: optional uniform variance-preserving rscale multiplier for
/// `MTP-QTIP-APEX` experts across all bit rates `B in 2..=7`.
pub const MTP_VP_GAIN_ENV: &str = "ATLAS_DSV41_MTP_VP_GAIN";

pub fn mtp_q2_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var(MTP_Q2_ENV).as_deref() == Ok("1"))
}

pub const MTP_MODULE: &str = "mtp_moe_decode";
pub const MTP_EXPERTS: usize = 128;
pub const MTP_TOP_K: usize = 3;
/// Max token rows supported in a single DSpark drafter pass (`MAX_BATCH_DSPARK * B = 16 * 5 = 80`).
pub const MTP_MAX_T: usize = 80;
/// Matches `MTP_MAXT = 32` in `mtp_moe_decode.cu` (`block = [32 * t, 1, 1] <= 1024`).
const MTP_ROUTE_MAX_T: usize = 32;
const MTP_LEGACY_MAX_T: usize = 8;
/// Layer id of draft block 0 (`fwd::block` is called with 40 + k).
pub const MTP_LAYER0: usize = 40;
const WARPS: u32 = 8;
/// Matches `MTP_GI = 2 + MTP_MAXR` (`MTP_MAXR = 8`) in `mtp_moe_decode.cu`.
const GROUP_INTS: usize = 2 + MTP_LEGACY_MAX_T;
const MAX_ROWS: usize = MTP_MAX_T * MTP_TOP_K;
const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const MTP_APEX_FORMAT: &str = "dsv41-mtp-qtip-apex-k128";
const APEX_VERIFY_SMEM: u32 = 20_480;
const APEX_TC16_VERIFY_SMEM: u32 = ((16 + 64) * 136 * 2) as u32;

struct RouterKernels {
    router: KernelHandle,
    route: KernelHandle,
}

struct MtpRouterBlock {
    gate: DevicePtr,
    bias: DevicePtr,
}

struct LegacyFp4State {
    gateup_r1: KernelHandle,
    gateup_r8: KernelHandle,
    down_r1: KernelHandle,
    down_r8: KernelHandle,
    q2_gateup_r8: Option<KernelHandle>,
    q2_down_r8: Option<KernelHandle>,
    sum: KernelHandle,
    use_q2: bool,
    /// Per-block `u64[128][6]` (FP4) or `u64[128][9]` (Q2) expert tensor addresses.
    block_ptrs: Vec<DevicePtr>,
    /// `[MAX_ROWS, INTER]` BF16 intermediate buffer.
    h: DevicePtr,
}

struct MtpApexBlock {
    layout: QtipaLayout,
    flags: u32,
    expert_ptrs: DevicePtr,
    meta_dev: DevicePtr,
    suh_dev: DevicePtr,
    svh_dev: DevicePtr,
}

#[derive(Clone, Copy)]
struct MtpApexV2Kernels {
    gate_up_d1: KernelHandle,
    down_picks_d1: KernelHandle,
    gate_up_d4: KernelHandle,
    down_d4: KernelHandle,
    tc16_verify_gate_up: KernelHandle,
    tc16_verify_down: KernelHandle,
    tc16_gate_up: KernelHandle,
    tc16_down: KernelHandle,
}

struct MtpApexState {
    _shared_lut: Arc<SharedQtipLut>,
    lut4096_dev: DevicePtr,
    lut4096_bf16_dev: DevicePtr,
    fwht1024_bf16: KernelHandle,
    fwht128_bf16: KernelHandle,
    fwht256_f32: KernelHandle,
    fwht128_f32: KernelHandle,
    build_tiles_16: KernelHandle,
    gate_up_v2: KernelHandle,
    down_v2: KernelHandle,
    gate_up_v2_verify: KernelHandle,
    down_v2_verify: KernelHandle,
    tc16_verify_gate_up: KernelHandle,
    tc16_verify_down: KernelHandle,
    v2_plane: Option<MtpApexV2Kernels>,
    sum_down_f32: KernelHandle,
    blocks: Vec<MtpApexBlock>,
    /// `[MTP_MAX_T, HIDDEN]` FP32 rotated input buffer.
    x_rot_dev: DevicePtr,
    /// `[MAX_ROWS, INTER]` FP32 SwiGLU + rotated intermediate buffer.
    h_buf_dev: DevicePtr,
    /// `[MAX_ROWS]` i32 sorted pick indices for `v2_verify` + `tc16_verify`.
    sorted_picks_dev: DevicePtr,
    /// `[1 + 4 * max_tiles]` i32 tile metadata for `v2_verify` + `tc16_verify`.
    tc_tiles_dev: DevicePtr,
}

enum MtpMoeBackend {
    Fp4OrQ2(Box<LegacyFp4State>),
    QtipApex(Box<MtpApexState>),
}

pub struct MtpMoeDecode {
    gpu: SharedGpu,
    router_k: RouterKernels,
    routers: Vec<MtpRouterBlock>,
    backend: MtpMoeBackend,
    logits: DevicePtr,
    groups: DevicePtr,
    row_w: DevicePtr,
    sel: DevicePtr,
    down: DevicePtr,
    limit: f32,
    route_scale: f32,
    _allocs: DeviceAllocs,
}

fn check(w: &Fp4Linear, n: usize, k: usize, what: &str) -> Result<()> {
    ensure!(
        w.n == n && w.k == k,
        "DSpark expert {what} is [{}, {}], expected [{n}, {k}]",
        w.n,
        w.k
    );
    Ok(())
}

fn mtp_apex_vp_gains_with_reader(
    vp_baked: bool,
    mut read_var: impl FnMut(&str) -> Option<f32>,
) -> ApexVpGains {
    if let Some(v) = read_var(MTP_VP_GAIN_ENV) {
        return ApexVpGains::uniform(v);
    }
    ApexVpGains::from_env_with_reader(vp_baked, read_var)
}

fn mtp_apex_vp_gains(vp_baked: bool) -> ApexVpGains {
    mtp_apex_vp_gains_with_reader(vp_baked, |name| {
        std::env::var(name).ok().and_then(|s| s.trim().parse().ok())
    })
}

fn resolve_mtp_shared_lut(
    shared: &SharedGpu,
    mtp_apex_dir: &Path,
    shared_lut: Option<Arc<SharedQtipLut>>,
) -> Result<Arc<SharedQtipLut>> {
    if let Some(lut) = shared_lut {
        return Ok(lut);
    }
    let lut_path = resolve_qtip_lut_path(mtp_apex_dir)
        .or_else(|| mtp_apex_dir.parent().and_then(resolve_qtip_lut_path))
        .unwrap_or_else(|| mtp_apex_dir.join("qtip_lut256_f16.bin"));
    load_shared_qtip_lut(shared, &lut_path)
}

impl MtpMoeDecode {
    pub fn new(
        shared: &SharedGpu,
        w: &DsparkWeights,
        limit: f32,
        route_scale: f32,
    ) -> Result<Self> {
        Self::new_with_store(shared, w, None, limit, route_scale)
    }

    pub fn new_with_store(
        shared: &SharedGpu,
        w: &DsparkWeights,
        store: Option<&WeightStore>,
        limit: f32,
        route_scale: f32,
    ) -> Result<Self> {
        Self::new_with_options(shared, w, store, None, None, limit, route_scale)
    }

    pub(crate) fn new_with_options(
        shared: &SharedGpu,
        w: &DsparkWeights,
        store: Option<&WeightStore>,
        mtp_apex_dir: Option<&Path>,
        shared_lut: Option<Arc<SharedQtipLut>>,
        limit: f32,
        route_scale: f32,
    ) -> Result<Self> {
        let gpu: &dyn GpuBackend = shared.as_ref();
        let mtp_k = |name: &str| {
            gpu.kernel(MTP_MODULE, name).with_context(|| {
                format!(
                    "{MTP_MODULE}::{name} is not in the compiled PTX (new .cu: touch crates/atlas-kernels/build.rs)"
                )
            })
        };
        let router_k = RouterKernels {
            router: mtp_k("dsv41_mtp_router_logits")?,
            route: mtp_k("dsv41_mtp_route")?,
        };
        let routers: Vec<MtpRouterBlock> = w
            .blocks
            .iter()
            .map(|b| MtpRouterBlock {
                gate: b.router.weight,
                bias: b.router.bias,
            })
            .collect();

        let mut allocs = DeviceAllocs::owned(shared.clone());
        let backend = if let Some(apex_dir) = mtp_apex_dir {
            let state = Self::load_qtip_apex(shared, w, apex_dir, shared_lut, &mut allocs)?;
            MtpMoeBackend::QtipApex(Box::new(state))
        } else {
            let state = Self::load_fp4_or_q2(gpu, w, store, &mtp_k, &mut allocs)?;
            MtpMoeBackend::Fp4OrQ2(Box::new(state))
        };

        let mut zalloc = |bytes: usize| -> Result<DevicePtr> {
            let sz = bytes.max(256);
            let p = allocs.alloc(gpu, sz)?;
            gpu.memset(p, 0, sz)?;
            Ok(p)
        };
        Ok(Self {
            gpu: shared.clone(),
            router_k,
            routers,
            backend,
            logits: zalloc(MTP_MAX_T * MTP_EXPERTS * 4)?,
            groups: zalloc((1 + MAX_ROWS * GROUP_INTS) * 4)?,
            row_w: zalloc(MAX_ROWS * 4)?,
            sel: zalloc(MAX_ROWS * 4)?,
            down: zalloc(MAX_ROWS * HIDDEN * 4)?,
            limit,
            route_scale,
            _allocs: allocs,
        })
    }

    fn load_qtip_apex(
        shared: &SharedGpu,
        w: &DsparkWeights,
        apex_dir: &Path,
        shared_lut: Option<Arc<SharedQtipLut>>,
        allocs: &mut DeviceAllocs,
    ) -> Result<MtpApexState> {
        let manifest_path = apex_dir.join("manifest.json");
        let manifest_raw = fs::read_to_string(&manifest_path)
            .with_context(|| format!("reading {}", manifest_path.display()))?;
        let manifest: Value = serde_json::from_str(&manifest_raw)
            .with_context(|| format!("parsing {}", manifest_path.display()))?;
        let fmt_str = manifest
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or_default();
        ensure!(
            fmt_str == MTP_APEX_FORMAT,
            "unexpected MTP QTIP-APEX manifest format `{fmt_str}` in {} (expected `{MTP_APEX_FORMAT}`)",
            manifest_path.display()
        );
        if let Some(nb) = manifest.get("num_blocks").and_then(Value::as_u64) {
            ensure!(
                nb as usize == w.blocks.len(),
                "MTP QTIP-APEX manifest num_blocks {nb} != {}",
                w.blocks.len()
            );
        }
        if let Some(epb) = manifest.get("experts_per_block").and_then(Value::as_u64) {
            ensure!(
                epb as usize == MTP_EXPERTS,
                "MTP QTIP-APEX manifest experts_per_block {epb} != {MTP_EXPERTS}"
            );
        }

        let gpu: &dyn GpuBackend = shared.as_ref();
        let lut = resolve_mtp_shared_lut(shared, apex_dir, shared_lut)?;
        let lut4096_dev = lut.lut4096_dev;
        let lut4096_bf16_dev = lut.lut4096_bf16_dev;

        let fwht1024_bf16 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_fwht1024_bf16_to_f32_sm121")?;
        let fwht128_bf16 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_fwht128_bf16_batched_sm121")?;
        let fwht256_f32 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_fwht256_f32_batched_sm121")?;
        let fwht128_f32 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_fwht128_f32_batched_sm121")?;
        let build_tiles_16 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_build_tc_tiles_bm16_sm121")?;
        let gate_up_v2 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_gate_up_v2_sm121")?;
        let down_v2 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_down_combine_v2_sm121")?;
        let gate_up_v2_verify = gpu.kernel(
            FQ15_TERNARY_MODULE,
            "fq15_qtip_apex_gate_up_v2_verify_sm121",
        )?;
        let down_v2_verify =
            gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_down_v2_verify_sm121")?;
        let tc16_verify_gate_up = gpu.kernel(
            FQ15_TERNARY_MODULE,
            "fq15_qtip_apex_tc16_verify_gate_up_sm121",
        )?;
        let tc16_verify_down =
            gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex_tc16_verify_down_sm121")?;
        let sum_down_f32 = gpu.kernel(FQ15_TERNARY_MODULE, "fq15_sum_down_f32_to_bf16_sm121")?;

        let hdr_bytes = qtipa_header_bytes(MTP_EXPERTS) as u64;
        let mut blocks = Vec::with_capacity(w.blocks.len());
        let mut total_bytes = 0usize;
        let mut any_v2 = false;
        for b in &w.blocks {
            let block_path = apex_dir.join(format!("mtp-{}.qtipa", b.k));
            let hdr = read_qtipa_header_for_experts(&block_path, MTP_EXPERTS, HIDDEN, INTER)?;
            if hdr.layout == QtipaLayout::PlaneU64V2 {
                any_v2 = true;
            }
            let file = File::open(&block_path)
                .with_context(|| format!("opening {}", block_path.display()))?;

            let mut sign_off = hdr_bytes;
            let suh_dev = if (hdr.flags & QTIPA_FLAG_HAS_SUH) != 0 {
                let mut suh = vec![0u8; HIDDEN / 8];
                file.read_exact_at(&mut suh, sign_off)?;
                sign_off += suh.len() as u64;
                upload_bytes(allocs, gpu, &suh)?
            } else {
                DevicePtr(0)
            };
            let svh_dev = if (hdr.flags & QTIPA_FLAG_HAS_SVH) != 0 {
                let mut svh = vec![0u8; INTER / 8];
                file.read_exact_at(&mut svh, sign_off)?;
                upload_bytes(allocs, gpu, &svh)?
            } else {
                DevicePtr(0)
            };

            let mut host_payload = vec![0u8; hdr.payload_bytes];
            file.read_exact_at(&mut host_payload, hdr.payload_offset)?;
            drop_page_cache(&file);

            let vp_baked = (hdr.flags & QTIPA_FLAG_VP_BAKED) != 0;
            let vp_gains = mtp_apex_vp_gains(vp_baked);
            if !vp_gains.is_identity() {
                for eid in 0..MTP_EXPERTS {
                    let start = hdr.rel_offsets[eid] as usize;
                    let end = hdr.rel_offsets[eid + 1] as usize;
                    scale_apex_expert_rscales(
                        &mut host_payload[start..end],
                        HIDDEN,
                        INTER,
                        hdr.meta[eid],
                        vp_gains,
                    );
                }
            }

            let slab_dev = allocs.alloc(gpu, host_payload.len())?;
            gpu.copy_h2d(&host_payload, slab_dev)?;
            total_bytes += host_payload.len();

            let ptrs: Vec<u64> = (0..MTP_EXPERTS)
                .map(|eid| slab_dev.0 + hdr.rel_offsets[eid])
                .collect();
            let p_bytes: Vec<u8> = ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
            let m_bytes: Vec<u8> = hdr.meta.iter().flat_map(|m| m.to_le_bytes()).collect();
            let expert_ptrs = upload_bytes(allocs, gpu, &p_bytes)?;
            let meta_dev = upload_bytes(allocs, gpu, &m_bytes)?;

            blocks.push(MtpApexBlock {
                layout: hdr.layout,
                flags: hdr.flags,
                expert_ptrs,
                meta_dev,
                suh_dev,
                svh_dev,
            });
        }

        let v2_plane = if any_v2 {
            Some(MtpApexV2Kernels {
                gate_up_d1: gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_gate_up_d1_sm121")?,
                down_picks_d1: gpu
                    .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_down_picks_d1_sm121")?,
                gate_up_d4: gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_gate_up_d4_sm121")?,
                down_d4: gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_down_d4_sm121")?,
                tc16_verify_gate_up: gpu.kernel(
                    FQ15_TERNARY_MODULE,
                    "fq15_qtip_apex2_tc16_verify_gate_up_sm121",
                )?,
                tc16_verify_down: gpu.kernel(
                    FQ15_TERNARY_MODULE,
                    "fq15_qtip_apex2_tc16_verify_down_sm121",
                )?,
                tc16_gate_up: gpu
                    .kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_tc16_gate_up_sm121")?,
                tc16_down: gpu.kernel(FQ15_TERNARY_MODULE, "fq15_qtip_apex2_tc16_down_sm121")?,
            })
        } else {
            None
        };

        tracing::info!(
            "dsv41: loaded {} DSpark MTP blocks ({} experts) from QTIP-APEX ({:.2} GiB, 0 FP4 boot spike)",
            blocks.len(),
            blocks.len() * MTP_EXPERTS,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let mut zalloc = |bytes: usize| -> Result<DevicePtr> {
            let sz = bytes.max(256);
            let p = allocs.alloc(gpu, sz)?;
            gpu.memset(p, 0, sz)?;
            Ok(p)
        };
        let max_tiles = MAX_ROWS.min(MTP_EXPERTS) + (MAX_ROWS / 16);
        Ok(MtpApexState {
            _shared_lut: lut,
            lut4096_dev,
            lut4096_bf16_dev,
            fwht1024_bf16,
            fwht128_bf16,
            fwht256_f32,
            fwht128_f32,
            build_tiles_16,
            gate_up_v2,
            down_v2,
            gate_up_v2_verify,
            down_v2_verify,
            tc16_verify_gate_up,
            tc16_verify_down,
            v2_plane,
            sum_down_f32,
            blocks,
            x_rot_dev: zalloc(MTP_MAX_T * HIDDEN * 4)?,
            h_buf_dev: zalloc(MAX_ROWS * INTER * 4)?,
            sorted_picks_dev: zalloc(MAX_ROWS * 4)?,
            tc_tiles_dev: zalloc((1 + 4 * max_tiles) * 4)?,
        })
    }

    fn load_fp4_or_q2(
        gpu: &dyn GpuBackend,
        w: &DsparkWeights,
        store: Option<&WeightStore>,
        mtp_k: &impl Fn(&str) -> Result<KernelHandle>,
        allocs: &mut DeviceAllocs,
    ) -> Result<LegacyFp4State> {
        let use_q2 = mtp_q2_enabled();
        let (q2_quant, q2_gateup_r8, q2_down_r8) = if use_q2 {
            (
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "dsv41_quant_fp4_to_q2_b32_sm121")?),
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "dsv41_mtp_q2_gateup_r8_sm121")?),
                Some(gpu.kernel(FQ15_TERNARY_MODULE, "dsv41_mtp_q2_down_r8_sm121")?),
            )
        } else {
            (None, None, None)
        };
        let gateup_r1 = mtp_k("dsv41_mtp_gateup_r1")?;
        let gateup_r8 = mtp_k("dsv41_mtp_gateup_r8")?;
        let down_r1 = mtp_k("dsv41_mtp_down_r1")?;
        let down_r8 = mtp_k("dsv41_mtp_down_r8")?;
        let sum = mtp_k("dsv41_mtp_sum")?;

        let mut block_ptrs = Vec::with_capacity(w.blocks.len());
        let t0 = std::time::Instant::now();
        let mut q2_total_bytes = 0usize;
        let mut fp4_freed_bytes = 0usize;
        for b in &w.blocks {
            ensure!(
                b.experts.len() == MTP_EXPERTS,
                "DSpark block {}: {} experts",
                b.k,
                b.experts.len()
            );
            let ptrs = if let Some(qkern) = q2_quant {
                let mut table: Vec<u64> = Vec::with_capacity(MTP_EXPERTS * 9);
                for e in &b.experts {
                    check(&e.w1, INTER, HIDDEN, "w1")?;
                    check(&e.w3, INTER, HIDDEN, "w3")?;
                    check(&e.w2, HIDDEN, INTER, "w2")?;
                    for m in [&e.w1, &e.w3, &e.w2] {
                        let q2_sz = m.n * (m.k / 4);
                        let bs_sz = m.n * (m.k / 32);
                        let rs_sz = m.n * 4;
                        let q2_p = allocs.alloc(gpu, q2_sz)?;
                        let bs_p = allocs.alloc(gpu, bs_sz)?;
                        let rs_p = allocs.alloc(gpu, rs_sz)?;
                        q2_total_bytes += q2_sz + bs_sz + rs_sz;
                        KernelLaunch::new(gpu, qkern)
                            .grid([m.n as u32, 1, 1])
                            .block([128, 1, 1])
                            .arg_ptr(m.weight)
                            .arg_ptr(m.scale)
                            .arg_ptr(q2_p)
                            .arg_ptr(bs_p)
                            .arg_ptr(rs_p)
                            .arg_i32(m.n as i32)
                            .arg_i32(m.k as i32)
                            .launch(0)?;
                        table.push(q2_p.0);
                        table.push(bs_p.0);
                        table.push(rs_p.0);
                    }
                }
                gpu.synchronize(0)?;
                if let Some(st) = store {
                    for (eid, e) in b.experts.iter().enumerate() {
                        for (mat_name, m) in [("w1", &e.w1), ("w3", &e.w3), ("w2", &e.w2)] {
                            let wp = format!("mtp.{}.ffn.experts.{eid}.{mat_name}.weight", b.k);
                            let sp = format!("mtp.{}.ffn.experts.{eid}.{mat_name}.scale", b.k);
                            fp4_freed_bytes +=
                                st.release_consumed_alias(&wp, m.weight, WeightDtype::UInt8, gpu)?;
                            fp4_freed_bytes +=
                                st.release_consumed_alias(&sp, m.scale, WeightDtype::FP8E8M0, gpu)?;
                        }
                    }
                }
                let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
                let p = allocs.alloc(gpu, bytes.len())?;
                gpu.copy_h2d(&bytes, p)?;
                p
            } else {
                let mut table: Vec<u64> = Vec::with_capacity(MTP_EXPERTS * 6);
                for e in &b.experts {
                    check(&e.w1, INTER, HIDDEN, "w1")?;
                    check(&e.w3, INTER, HIDDEN, "w3")?;
                    check(&e.w2, HIDDEN, INTER, "w2")?;
                    for p in [
                        e.w1.weight,
                        e.w1.scale,
                        e.w3.weight,
                        e.w3.scale,
                        e.w2.weight,
                        e.w2.scale,
                    ] {
                        // 16-byte row loads: every row start must stay aligned.
                        ensure!(
                            p.0 % 16 == 0,
                            "DSpark expert tensor at {:#x} is not 16-byte aligned",
                            p.0
                        );
                        table.push(p.0);
                    }
                }
                let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
                let p = allocs.alloc(gpu, bytes.len())?;
                gpu.copy_h2d(&bytes, p)?;
                p
            };
            block_ptrs.push(ptrs);
        }
        if use_q2 {
            tracing::info!(
                "dsv41: compressed {} DSpark MTP blocks (384 experts) to Block-32 Q2 \
                 ({:.2} GiB, reclaimed {:.2} GiB FP4) in {:.2}s",
                block_ptrs.len(),
                q2_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                fp4_freed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }
        let h_sz = (MAX_ROWS * INTER * 2).max(256);
        let h = allocs.alloc(gpu, h_sz)?;
        gpu.memset(h, 0, h_sz)?;
        Ok(LegacyFp4State {
            gateup_r1,
            gateup_r8,
            down_r1,
            down_r8,
            q2_gateup_r8,
            q2_down_r8,
            sum,
            use_q2,
            block_ptrs,
            h,
        })
    }

    /// Draft block `blk`: `y [t, 5120] -> out [t, 5120]` (routed experts only; the shared expert
    /// is `SharedExpert::forward`, as for the main layers).
    pub fn forward_block(
        &self,
        blk: usize,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            (1..=MTP_MAX_T).contains(&t),
            "DSpark MoE: t = {t} (max {MTP_MAX_T})"
        );
        let r = self
            .routers
            .get(blk)
            .with_context(|| format!("DSpark MoE: no block {blk}"))?;
        let gpu = self.gpu.as_ref();
        // Strip-mine larger batched drafts to fit kernel limits losslessly:
        // - Legacy FP4/Q2 groups cap at `MTP_LEGACY_MAX_T = 8` rows per expert (`MTP_MAXR = 8`).
        // - `dsv41_mtp_route` uses `block = [32 * t, 1, 1]` and `MTP_MAXT = 32` (`<= 1024` threads).
        let max_chunk = match &self.backend {
            MtpMoeBackend::Fp4OrQ2(_) => MTP_LEGACY_MAX_T,
            MtpMoeBackend::QtipApex(_) => MTP_ROUTE_MAX_T,
        };
        if t > max_chunk {
            let mut row = 0;
            while row < t {
                let chunk = (t - row).min(max_chunk);
                self.forward_block(
                    blk,
                    y.offset(row * HIDDEN * 2),
                    out.offset(row * HIDDEN * 2),
                    chunk,
                    stream,
                )?;
                row += chunk;
            }
            return Ok(());
        }
        KernelLaunch::new(gpu, self.router_k.router)
            .grid([(MTP_EXPERTS as u32).div_ceil(WARPS), t as u32, 1])
            .block([32 * WARPS, 1, 1])
            .arg_ptr(y)
            .arg_ptr(r.gate)
            .arg_ptr(self.logits)
            .launch(stream)?;
        KernelLaunch::new(gpu, self.router_k.route)
            .grid([1, 1, 1])
            .block([32 * t as u32, 1, 1])
            .arg_ptr(self.logits)
            .arg_ptr(r.bias)
            .arg_ptr(self.groups)
            .arg_ptr(self.row_w)
            .arg_ptr(self.sel)
            .arg_i32(t as i32)
            .arg_f32(self.route_scale)
            .launch(stream)?;

        match &self.backend {
            MtpMoeBackend::Fp4OrQ2(fp4) => {
                let ptrs = *fp4
                    .block_ptrs
                    .get(blk)
                    .with_context(|| format!("DSpark FP4 MoE: no block {blk}"))?;
                let max_groups = (t * MTP_TOP_K) as u32;
                let (gateup, down) = if fp4.use_q2 {
                    (
                        fp4.q2_gateup_r8.context("missing q2_gateup_r8")?,
                        fp4.q2_down_r8.context("missing q2_down_r8")?,
                    )
                } else if t == 1 {
                    (fp4.gateup_r1, fp4.down_r1)
                } else {
                    (fp4.gateup_r8, fp4.down_r8)
                };
                KernelLaunch::new(gpu, gateup)
                    .grid([(INTER as u32).div_ceil(WARPS), max_groups, 1])
                    .block([32 * WARPS, 1, 1])
                    .arg_ptr(ptrs)
                    .arg_ptr(y)
                    .arg_ptr(self.groups)
                    .arg_ptr(self.row_w)
                    .arg_ptr(fp4.h)
                    .arg_f32(self.limit)
                    .launch(stream)?;
                KernelLaunch::new(gpu, down)
                    .grid([(HIDDEN as u32).div_ceil(WARPS), max_groups, 1])
                    .block([32 * WARPS, 1, 1])
                    .arg_ptr(ptrs)
                    .arg_ptr(fp4.h)
                    .arg_ptr(self.groups)
                    .arg_ptr(self.down)
                    .launch(stream)?;
                KernelLaunch::new(gpu, fp4.sum)
                    .grid([(HIDDEN as u32).div_ceil(256), t as u32, 1])
                    .block([256, 1, 1])
                    .arg_ptr(self.down)
                    .arg_ptr(out)
                    .launch(stream)
            }
            MtpMoeBackend::QtipApex(apex) => {
                let ab = apex
                    .blocks
                    .get(blk)
                    .with_context(|| format!("DSpark QTIP-APEX MoE: no block {blk}"))?;
                let n_picks = t * MTP_TOP_K;

                if (ab.flags & QTIPA_FLAG_HAD_1024_256) != 0 {
                    KernelLaunch::new(gpu, apex.fwht1024_bf16)
                        .grid([(HIDDEN / 1024) as u32, t as u32, 1])
                        .block([256, 1, 1])
                        .arg_ptr(y)
                        .arg_ptr(apex.x_rot_dev)
                        .arg_ptr(ab.suh_dev)
                        .arg_i32(t as i32)
                        .arg_i32(HIDDEN as i32)
                        .launch(stream)?;
                } else {
                    KernelLaunch::new(gpu, apex.fwht128_bf16)
                        .grid([(HIDDEN / 128) as u32, t as u32, 1])
                        .block([32, 1, 1])
                        .arg_ptr(y)
                        .arg_ptr(apex.x_rot_dev)
                        .arg_i32(t as i32)
                        .arg_i32(HIDDEN as i32)
                        .launch(stream)?;
                }

                let launch_inter_fwht = || -> Result<()> {
                    if (ab.flags & QTIPA_FLAG_HAD_1024_256) != 0 {
                        KernelLaunch::new(gpu, apex.fwht256_f32)
                            .grid([(INTER / 256) as u32, n_picks as u32, 1])
                            .block([128, 1, 1])
                            .arg_ptr(apex.h_buf_dev)
                            .arg_ptr(ab.svh_dev)
                            .arg_i32(n_picks as i32)
                            .arg_i32(INTER as i32)
                            .launch(stream)
                    } else {
                        KernelLaunch::new(gpu, apex.fwht128_f32)
                            .grid([(INTER / 128) as u32, n_picks as u32, 1])
                            .block([32, 1, 1])
                            .arg_ptr(apex.h_buf_dev)
                            .arg_i32(n_picks as i32)
                            .arg_i32(INTER as i32)
                            .launch(stream)
                    }
                };

                if ab.layout == QtipaLayout::PlaneU64V2 {
                    let v2 = apex
                        .v2_plane
                        .as_ref()
                        .context("missing MTP QtipApexV2Kernels for QTIPA002 block")?;
                    if t == 1 {
                        const D1_SMEM: u32 = 16_384 + 256;
                        KernelLaunch::new(gpu, v2.gate_up_d1)
                            .grid([(INTER as u32).div_ceil(128), n_picks as u32, 1])
                            .block([128, 1, 1])
                            .shared_mem(D1_SMEM)
                            .arg_ptr(apex.lut4096_dev)
                            .arg_ptr(ab.expert_ptrs)
                            .arg_ptr(ab.meta_dev)
                            .arg_ptr(self.sel)
                            .arg_ptr(self.row_w)
                            .arg_ptr(apex.x_rot_dev)
                            .arg_ptr(apex.h_buf_dev)
                            .arg_i32(t as i32)
                            .arg_i32(MTP_TOP_K as i32)
                            .arg_i32(HIDDEN as i32)
                            .arg_i32(INTER as i32)
                            .arg_f32(self.limit)
                            .arg_i32(0)
                            .launch(stream)?;
                        launch_inter_fwht()?;
                        KernelLaunch::new(gpu, v2.down_picks_d1)
                            .grid([(HIDDEN as u32).div_ceil(128), n_picks as u32, 1])
                            .block([128, 1, 1])
                            .shared_mem(D1_SMEM)
                            .arg_ptr(apex.lut4096_dev)
                            .arg_ptr(ab.expert_ptrs)
                            .arg_ptr(ab.meta_dev)
                            .arg_ptr(self.sel)
                            .arg_ptr(apex.h_buf_dev)
                            .arg_ptr(self.down)
                            .arg_i32(t as i32)
                            .arg_i32(MTP_TOP_K as i32)
                            .arg_i32(HIDDEN as i32)
                            .arg_i32(INTER as i32)
                            .arg_i32(0)
                            .launch(stream)?;
                        return KernelLaunch::new(gpu, apex.sum_down_f32)
                            .grid([(HIDDEN as u32).div_ceil(256), t as u32, 1])
                            .block([256, 1, 1])
                            .arg_ptr(self.down)
                            .arg_ptr(out)
                            .arg_i32(t as i32)
                            .arg_i32(MTP_TOP_K as i32)
                            .arg_i32(HIDDEN as i32)
                            .launch(stream);
                    } else {
                        let max_tiles = (n_picks.min(MTP_EXPERTS) + (n_picks / 16)) as u32;
                        const D4_SMEM: u32 = 16_384 + 4 * 64 * 4;
                        const TC16_GU_SMEM: u32 = 16_384 + (16 + 256) * 40 * 2;
                        const TC16_DN_SMEM: u32 = 16_384 + (16 + 128) * 40 * 2;
                        KernelLaunch::new(gpu, apex.build_tiles_16)
                            .grid([1, 1, 1])
                            .block([384, 1, 1])
                            .arg_ptr(self.sel)
                            .arg_ptr(apex.sorted_picks_dev)
                            .arg_ptr(apex.tc_tiles_dev)
                            .arg_i32(n_picks as i32)
                            .launch(stream)?;
                        if t <= 16 {
                            KernelLaunch::new(gpu, v2.gate_up_d4)
                                .grid([(INTER as u32).div_ceil(256), max_tiles, 1])
                                .block([256, 1, 1])
                                .shared_mem(D4_SMEM)
                                .arg_ptr(apex.lut4096_dev)
                                .arg_ptr(ab.expert_ptrs)
                                .arg_ptr(ab.meta_dev)
                                .arg_ptr(apex.sorted_picks_dev)
                                .arg_ptr(apex.tc_tiles_dev)
                                .arg_ptr(self.row_w)
                                .arg_ptr(apex.x_rot_dev)
                                .arg_ptr(apex.h_buf_dev)
                                .arg_i32(MTP_TOP_K as i32)
                                .arg_i32(HIDDEN as i32)
                                .arg_i32(INTER as i32)
                                .arg_f32(self.limit)
                                .launch(stream)?;
                            if t >= 5 {
                                KernelLaunch::new(gpu, v2.tc16_verify_gate_up)
                                    .grid([(INTER as u32).div_ceil(128), max_tiles, 1])
                                    .block([256, 1, 1])
                                    .shared_mem(TC16_GU_SMEM)
                                    .arg_ptr(apex.lut4096_bf16_dev)
                                    .arg_ptr(ab.expert_ptrs)
                                    .arg_ptr(ab.meta_dev)
                                    .arg_ptr(apex.sorted_picks_dev)
                                    .arg_ptr(apex.tc_tiles_dev)
                                    .arg_ptr(self.row_w)
                                    .arg_ptr(apex.x_rot_dev)
                                    .arg_ptr(apex.h_buf_dev)
                                    .arg_i32(MTP_TOP_K as i32)
                                    .arg_i32(HIDDEN as i32)
                                    .arg_i32(INTER as i32)
                                    .arg_f32(self.limit)
                                    .launch(stream)?;
                            }
                        } else {
                            KernelLaunch::new(gpu, v2.tc16_gate_up)
                                .grid([(INTER as u32).div_ceil(128), max_tiles, 1])
                                .block([256, 1, 1])
                                .shared_mem(TC16_GU_SMEM)
                                .arg_ptr(apex.lut4096_bf16_dev)
                                .arg_ptr(ab.expert_ptrs)
                                .arg_ptr(ab.meta_dev)
                                .arg_ptr(apex.sorted_picks_dev)
                                .arg_ptr(apex.tc_tiles_dev)
                                .arg_ptr(self.row_w)
                                .arg_ptr(apex.x_rot_dev)
                                .arg_ptr(apex.h_buf_dev)
                                .arg_i32(MTP_TOP_K as i32)
                                .arg_i32(HIDDEN as i32)
                                .arg_i32(INTER as i32)
                                .arg_f32(self.limit)
                                .launch(stream)?;
                        }
                        launch_inter_fwht()?;
                        if t <= 16 {
                            KernelLaunch::new(gpu, v2.down_d4)
                                .grid([(HIDDEN as u32).div_ceil(256), max_tiles, 1])
                                .block([256, 1, 1])
                                .shared_mem(D4_SMEM)
                                .arg_ptr(apex.lut4096_dev)
                                .arg_ptr(ab.expert_ptrs)
                                .arg_ptr(ab.meta_dev)
                                .arg_ptr(apex.sorted_picks_dev)
                                .arg_ptr(apex.tc_tiles_dev)
                                .arg_ptr(apex.h_buf_dev)
                                .arg_ptr(self.down)
                                .arg_i32(HIDDEN as i32)
                                .arg_i32(INTER as i32)
                                .launch(stream)?;
                            if t >= 5 {
                                KernelLaunch::new(gpu, v2.tc16_verify_down)
                                    .grid([(HIDDEN as u32).div_ceil(128), max_tiles, 1])
                                    .block([256, 1, 1])
                                    .shared_mem(TC16_DN_SMEM)
                                    .arg_ptr(apex.lut4096_bf16_dev)
                                    .arg_ptr(ab.expert_ptrs)
                                    .arg_ptr(ab.meta_dev)
                                    .arg_ptr(apex.sorted_picks_dev)
                                    .arg_ptr(apex.tc_tiles_dev)
                                    .arg_ptr(apex.h_buf_dev)
                                    .arg_ptr(self.down)
                                    .arg_i32(HIDDEN as i32)
                                    .arg_i32(INTER as i32)
                                    .launch(stream)?;
                            }
                        } else {
                            KernelLaunch::new(gpu, v2.tc16_down)
                                .grid([(HIDDEN as u32).div_ceil(128), max_tiles, 1])
                                .block([256, 1, 1])
                                .shared_mem(TC16_DN_SMEM)
                                .arg_ptr(apex.lut4096_bf16_dev)
                                .arg_ptr(ab.expert_ptrs)
                                .arg_ptr(ab.meta_dev)
                                .arg_ptr(apex.sorted_picks_dev)
                                .arg_ptr(apex.tc_tiles_dev)
                                .arg_ptr(apex.h_buf_dev)
                                .arg_ptr(self.down)
                                .arg_i32(HIDDEN as i32)
                                .arg_i32(INTER as i32)
                                .launch(stream)?;
                        }
                        return KernelLaunch::new(gpu, apex.sum_down_f32)
                            .grid([(HIDDEN as u32).div_ceil(256), t as u32, 1])
                            .block([256, 1, 1])
                            .arg_ptr(self.down)
                            .arg_ptr(out)
                            .arg_i32(t as i32)
                            .arg_i32(MTP_TOP_K as i32)
                            .arg_i32(HIDDEN as i32)
                            .launch(stream);
                    }
                }

                if t == 1 {
                    let hidden_smem = ((HIDDEN >> 1).div_ceil(256) * 256 * 4) as u32;
                    let inter_smem = ((INTER >> 1).div_ceil(256) * 256 * 4) as u32;
                    KernelLaunch::new(gpu, apex.gate_up_v2)
                        .grid([(INTER as u32).div_ceil(16), n_picks as u32, 1])
                        .block([256, 1, 1])
                        .shared_mem(hidden_smem)
                        .arg_ptr(apex.lut4096_dev)
                        .arg_ptr(ab.expert_ptrs)
                        .arg_ptr(ab.meta_dev)
                        .arg_ptr(self.sel)
                        .arg_ptr(self.row_w)
                        .arg_ptr(apex.x_rot_dev)
                        .arg_ptr(apex.h_buf_dev)
                        .arg_i32(t as i32)
                        .arg_i32(MTP_TOP_K as i32)
                        .arg_i32(HIDDEN as i32)
                        .arg_i32(INTER as i32)
                        .arg_f32(self.limit)
                        .arg_i32(0)
                        .launch(stream)?;
                    launch_inter_fwht()?;
                    KernelLaunch::new(gpu, apex.down_v2)
                        .grid([(HIDDEN as u32).div_ceil(16), t as u32, 1])
                        .block([256, 1, 1])
                        .shared_mem(inter_smem)
                        .arg_ptr(apex.lut4096_dev)
                        .arg_ptr(ab.expert_ptrs)
                        .arg_ptr(ab.meta_dev)
                        .arg_ptr(self.sel)
                        .arg_ptr(apex.h_buf_dev)
                        .arg_ptr(out)
                        .arg_i32(t as i32)
                        .arg_i32(MTP_TOP_K as i32)
                        .arg_i32(HIDDEN as i32)
                        .arg_i32(INTER as i32)
                        .arg_i32(0)
                        .launch(stream)
                } else {
                    let max_tiles = (n_picks.min(MTP_EXPERTS) + (n_picks / 16)) as u32;
                    // `fq15_build_tc_tiles_bm16_sm121` always indexes 384 SMEM slots via tid=0..384.
                    KernelLaunch::new(gpu, apex.build_tiles_16)
                        .grid([1, 1, 1])
                        .block([384, 1, 1])
                        .arg_ptr(self.sel)
                        .arg_ptr(apex.sorted_picks_dev)
                        .arg_ptr(apex.tc_tiles_dev)
                        .arg_i32(n_picks as i32)
                        .launch(stream)?;
                    KernelLaunch::new(gpu, apex.gate_up_v2_verify)
                        .grid([(INTER as u32).div_ceil(16), max_tiles, 1])
                        .block([256, 1, 1])
                        .shared_mem(APEX_VERIFY_SMEM)
                        .arg_ptr(apex.lut4096_dev)
                        .arg_ptr(ab.expert_ptrs)
                        .arg_ptr(ab.meta_dev)
                        .arg_ptr(apex.sorted_picks_dev)
                        .arg_ptr(apex.tc_tiles_dev)
                        .arg_ptr(self.row_w)
                        .arg_ptr(apex.x_rot_dev)
                        .arg_ptr(apex.h_buf_dev)
                        .arg_i32(MTP_TOP_K as i32)
                        .arg_i32(HIDDEN as i32)
                        .arg_i32(INTER as i32)
                        .arg_f32(self.limit)
                        .launch(stream)?;
                    if t >= 5 {
                        KernelLaunch::new(gpu, apex.tc16_verify_gate_up)
                            .grid([(INTER as u32).div_ceil(64), max_tiles, 1])
                            .block([256, 1, 1])
                            .shared_mem(APEX_TC16_VERIFY_SMEM)
                            .arg_ptr(apex.lut4096_dev)
                            .arg_ptr(ab.expert_ptrs)
                            .arg_ptr(ab.meta_dev)
                            .arg_ptr(apex.sorted_picks_dev)
                            .arg_ptr(apex.tc_tiles_dev)
                            .arg_ptr(self.row_w)
                            .arg_ptr(apex.x_rot_dev)
                            .arg_ptr(apex.h_buf_dev)
                            .arg_i32(MTP_TOP_K as i32)
                            .arg_i32(HIDDEN as i32)
                            .arg_i32(INTER as i32)
                            .arg_f32(self.limit)
                            .launch(stream)?;
                    }
                    launch_inter_fwht()?;
                    KernelLaunch::new(gpu, apex.down_v2_verify)
                        .grid([(HIDDEN as u32).div_ceil(16), max_tiles, 1])
                        .block([256, 1, 1])
                        .shared_mem(APEX_VERIFY_SMEM)
                        .arg_ptr(apex.lut4096_dev)
                        .arg_ptr(ab.expert_ptrs)
                        .arg_ptr(ab.meta_dev)
                        .arg_ptr(apex.sorted_picks_dev)
                        .arg_ptr(apex.tc_tiles_dev)
                        .arg_ptr(apex.h_buf_dev)
                        .arg_ptr(self.down)
                        .arg_i32(HIDDEN as i32)
                        .arg_i32(INTER as i32)
                        .launch(stream)?;
                    if t >= 5 {
                        KernelLaunch::new(gpu, apex.tc16_verify_down)
                            .grid([(HIDDEN as u32).div_ceil(64), max_tiles, 1])
                            .block([256, 1, 1])
                            .shared_mem(APEX_TC16_VERIFY_SMEM)
                            .arg_ptr(apex.lut4096_dev)
                            .arg_ptr(ab.expert_ptrs)
                            .arg_ptr(ab.meta_dev)
                            .arg_ptr(apex.sorted_picks_dev)
                            .arg_ptr(apex.tc_tiles_dev)
                            .arg_ptr(apex.h_buf_dev)
                            .arg_ptr(self.down)
                            .arg_i32(HIDDEN as i32)
                            .arg_i32(INTER as i32)
                            .launch(stream)?;
                    }
                    KernelLaunch::new(gpu, apex.sum_down_f32)
                        .grid([(HIDDEN as u32).div_ceil(256), t as u32, 1])
                        .block([256, 1, 1])
                        .arg_ptr(self.down)
                        .arg_ptr(out)
                        .arg_i32(t as i32)
                        .arg_i32(MTP_TOP_K as i32)
                        .arg_i32(HIDDEN as i32)
                        .launch(stream)
                }
            }
        }
    }

    /// The last call's routing (ids [t, 3], weights [t, 3]); synchronous, for gates only.
    pub fn read_routing(&self, t: usize, stream: u64) -> Result<(Vec<i32>, Vec<f32>)> {
        ensure!(
            (1..=MTP_MAX_T).contains(&t),
            "DSpark MoE: t = {t} (max {MTP_MAX_T})"
        );
        let gpu = self.gpu.as_ref();
        gpu.synchronize(stream)?;
        let mut s = vec![0u8; t * MTP_TOP_K * 4];
        let mut w = vec![0u8; t * MTP_TOP_K * 4];
        gpu.copy_d2h(self.sel, &mut s)?;
        gpu.copy_d2h(self.row_w, &mut w)?;
        Ok((
            s.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            w.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ))
    }
}

impl V41RoutedMoe for MtpMoeDecode {
    fn forward(
        &self,
        ops: &Ops,
        layer: usize,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
    ) -> Result<()> {
        ensure!(
            layer >= MTP_LAYER0,
            "DSpark MoE called for main layer {layer}"
        );
        self.forward_block(layer - MTP_LAYER0, y, out, t, ops.stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_apex_vp_gains_honors_override_and_baked_flag() {
        let baked = mtp_apex_vp_gains_with_reader(true, |_| None);
        assert!(baked.is_identity());

        let unbaked = mtp_apex_vp_gains_with_reader(false, |_| None);
        assert!(!unbaked.is_identity());
        assert!((unbaked.for_bits(3) - 1.12).abs() < 1e-6);

        let override_baked = mtp_apex_vp_gains_with_reader(true, |k| match k {
            MTP_VP_GAIN_ENV => Some(1.03),
            _ => None,
        });
        for bits in 2..=7 {
            assert!(
                (override_baked.for_bits(bits) - 1.03).abs() < 1e-6,
                "bits={bits}"
            );
        }
    }
}
