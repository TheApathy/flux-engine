// SPDX-License-Identifier: AGPL-3.0-only

//! Host descriptors, weight packer, and safe CUDA launch helpers for Qwen4
//! SM121/SM120 Persistent Spine Fusion (`qwen4_spine_router_gate_fused.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

pub const QWEN4_SPINE_FUSED_MODULE: &str = "qwen4_spine_router_gate_fused";
pub const QWEN4_SPINE_ROUTER_GATE_ENTRY: &str = "qwen4_rmsnorm_router_shared_gate_fused_bf16";
pub const QWEN4_SPINE_HC_PDL_DECODE_ENTRY: &str = "qwen4_hc_pdl_decode_m64_bf16";
pub const QWEN4_SPINE_MOE_EPILOGUE_ENTRY: &str = "qwen4_moe_shared_blend_rmsnorm_fp8_epilogue";
pub const QWEN4_SPINE_SUPPORTED_HIDDEN: [u32; 2] = [2048, 2560];
pub const QWEN4_SPINE_SUPPORTED_EXPERTS: [u32; 2] = [256, 512];
pub const QWEN4_SPINE_MAX_DECODE_TOKENS: u32 = 64;
pub const QWEN4_SPINE_PACKED_ROW_ALIGN: u32 = 16;

/// Dispatch mode governing batch limits and SM90+ PDL overlap flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpineFusionMode {
    #[default]
    DecodePdl,
    DecodeStandard,
    PrefillEpilogue,
}

impl SpineFusionMode {
    /// Returns `true` when launches attach the SM90+ PDL attribute.
    #[must_use]
    pub const fn pdl_enabled(self) -> bool {
        matches!(self, Self::DecodePdl)
    }
}

/// Validated geometry for packed `[E + 16, H]` BF16 router and shared-gate weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PackedRouterSharedGateLayout {
    pub num_experts: u32,
    pub hidden_size: u32,
    pub shared_gate_row: u32,
    pub pad_rows: u32,
    pub packed_rows: u32,
    pub packed_elements: usize,
    pub packed_bytes: usize,
}

impl PackedRouterSharedGateLayout {
    /// Validate `(num_experts, hidden_size)` and compute `[E + 16, H]` layout.
    ///
    /// # Errors
    /// Fails if `hidden_size` not in `{2048, 2560}` or `num_experts` not in `{256, 512}`.
    pub fn try_new(num_experts: u32, hidden_size: u32) -> Result<Self> {
        ensure!(
            matches!(hidden_size, 2048 | 2560),
            "bad hidden={hidden_size}"
        );
        ensure!(
            matches!(num_experts, 256 | 512),
            "bad experts={num_experts}"
        );
        let packed_rows = num_experts + QWEN4_SPINE_PACKED_ROW_ALIGN;
        let packed_elements = (packed_rows as usize) * (hidden_size as usize);
        Ok(Self {
            num_experts,
            hidden_size,
            shared_gate_row: num_experts,
            pad_rows: QWEN4_SPINE_PACKED_ROW_ALIGN - 1,
            packed_rows,
            packed_elements,
            packed_bytes: packed_elements * 2,
        })
    }
}

/// Pack `gate.weight [E, H]`, `shared_expert_gate.weight [1, H]`, and 15 zero pad rows.
///
/// # Errors
/// Fails if shapes are unsupported or slice lengths do not match.
pub fn pack_router_and_shared_gate_bf16(
    router_weight_bf16: &[u16],
    shared_expert_gate_bf16: &[u16],
    num_experts: u32,
    hidden_size: u32,
) -> Result<(PackedRouterSharedGateLayout, Vec<u16>)> {
    let layout = PackedRouterSharedGateLayout::try_new(num_experts, hidden_size)?;
    let r_len = (num_experts as usize) * (hidden_size as usize);
    let g_len = hidden_size as usize;
    ensure!(router_weight_bf16.len() == r_len, "router len mismatch");
    ensure!(shared_expert_gate_bf16.len() == g_len, "gate len mismatch");
    let mut packed = vec![0u16; layout.packed_elements];
    packed[..r_len].copy_from_slice(router_weight_bf16);
    packed[r_len..r_len + g_len].copy_from_slice(shared_expert_gate_bf16);
    Ok((layout, packed))
}

/// Exact grid, block, and dynamic shared-memory sizing for one CUDA launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelGridPlan {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub smem_bytes: u32,
}

/// Complete launch plan covering all three Qwen4 persistent spine fusion kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Qwen4SpineFusedPlan {
    pub num_tokens: u32,
    pub hidden_size: u32,
    pub num_experts: u32,
    pub mode: SpineFusionMode,
    pub packed_layout: PackedRouterSharedGateLayout,
    pub router_gate: KernelGridPlan,
    pub hc_pdl_decode: KernelGridPlan,
    pub moe_epilogue: KernelGridPlan,
    pub fp8_blocks_per_token: u32,
}

/// Resolved CUDA kernel handles for `qwen4_spine_router_gate_fused.cu`.
#[derive(Clone, Copy, Debug)]
pub struct Qwen4SpineFusedHandles {
    pub router_gate: KernelHandle,
    pub hc_pdl_decode: KernelHandle,
    pub moe_epilogue: KernelHandle,
}

impl Qwen4SpineFusedHandles {
    /// Probe all three spine fusion entrypoints from the loaded GPU module.
    #[must_use]
    pub fn probe(gpu: &dyn GpuBackend) -> Self {
        let m = QWEN4_SPINE_FUSED_MODULE;
        Self {
            router_gate: crate::layers::try_kernel(gpu, m, QWEN4_SPINE_ROUTER_GATE_ENTRY),
            hc_pdl_decode: crate::layers::try_kernel(gpu, m, QWEN4_SPINE_HC_PDL_DECODE_ENTRY),
            moe_epilogue: crate::layers::try_kernel(gpu, m, QWEN4_SPINE_MOE_EPILOGUE_ENTRY),
        }
    }

    /// Returns `true` when all three kernel symbols are loaded.
    #[must_use]
    pub const fn is_ready(self) -> bool {
        self.router_gate.0 != 0 && self.hc_pdl_decode.0 != 0 && self.moe_epilogue.0 != 0
    }
}

impl Qwen4SpineFusedPlan {
    /// Validate dimensions and compute exact grid/block/smem launch plans.
    ///
    /// # Errors
    /// Fails closed on unsupported shapes or invalid `num_tokens` for `mode`.
    pub fn try_new(
        num_tokens: u32,
        hidden_size: u32,
        num_experts: u32,
        mode: SpineFusionMode,
    ) -> Result<Self> {
        let packed_layout = PackedRouterSharedGateLayout::try_new(num_experts, hidden_size)?;
        ensure!(num_tokens > 0, "num_tokens must be >= 1");
        if !matches!(mode, SpineFusionMode::PrefillEpilogue) {
            ensure!(num_tokens <= QWEN4_SPINE_MAX_DECODE_TOKENS, "decode M > 64");
        }
        let mk = |grid, smem_bytes| KernelGridPlan {
            grid,
            block: [256, 1, 1],
            smem_bytes,
        };
        let rg = [div_ceil(num_experts + 1, 8), div_ceil(num_tokens, 4), 1];
        Ok(Self {
            num_tokens,
            hidden_size,
            num_experts,
            mode,
            packed_layout,
            router_gate: mk(rg, num_tokens.min(4) * hidden_size * 2),
            hc_pdl_decode: mk([num_tokens, 1, 1], 4 * hidden_size * 2),
            moe_epilogue: mk([num_tokens, 1, 1], hidden_size * 2),
            fp8_blocks_per_token: hidden_size / 128,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        grid: KernelGridPlan,
        ptrs: &[DevicePtr],
        align16_mask: u32,
        u32s: &[u32],
        f32s: &[f32],
        stream: u64,
    ) -> Result<()> {
        ensure!(kernel.0 != 0, "kernel handle is null");
        let mut launch = KernelLaunch::new(gpu, kernel)
            .grid(grid.grid)
            .block(grid.block)
            .shared_mem(grid.smem_bytes)
            .pdl(self.mode.pdl_enabled());
        for (i, &ptr) in ptrs.iter().enumerate() {
            let align = 4u64 << (((align16_mask >> i) & 1) * 2);
            ensure!(!ptr.is_null() && ptr.0.is_multiple_of(align), "bad ptr");
            launch = launch.arg_ptr(ptr);
        }
        for &v in u32s {
            launch = launch.arg_u32(v);
        }
        for &v in f32s {
            ensure!(v.is_finite(), "non-finite float");
            launch = launch.arg_f32(v);
        }
        launch.launch(stream)
    }

    /// Launch `qwen4_rmsnorm_router_shared_gate_fused_bf16`.
    /// `ptrs`: `[input, rms_w, packed_gate, router_logits_f32, shared_gate_f32]`.
    ///
    /// # Errors
    /// Fails closed on null handle, `M > 64`, invalid pointers, or `eps <= 0`.
    pub fn launch_router_shared_gate(
        &self,
        gpu: &dyn GpuBackend,
        k: KernelHandle,
        ptrs: [DevicePtr; 5],
        eps: f32,
        weight_bias: f32,
        stream: u64,
    ) -> Result<()> {
        let ok = self.num_tokens <= QWEN4_SPINE_MAX_DECODE_TOKENS && eps > 0.0;
        ensure!(ok, "bad router_gate args");
        let u = [self.num_tokens, self.hidden_size, self.num_experts];
        let f = [eps, weight_bias];
        self.dispatch(gpu, k, self.router_gate, &ptrs, 0b0_0111, &u, &f, stream)
    }

    /// Launch `qwen4_hc_pdl_decode_m64_bf16` (`[hyper, norm_w, mix_l, col_l, mixed, out]`).
    ///
    /// # Errors
    /// Fails closed on null handle, `M > 64`, `sinkhorn_iters == 0`, or invalid args.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_hc_pdl_decode(
        &self,
        gpu: &dyn GpuBackend,
        k: KernelHandle,
        ptrs: [DevicePtr; 6],
        sinkhorn_iters: u32,
        alphas: [f32; 2],
        eps: f32,
        weight_bias: f32,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            self.num_tokens <= QWEN4_SPINE_MAX_DECODE_TOKENS && sinkhorn_iters > 0 && eps > 0.0,
            "bad hc args"
        );
        let u = [self.num_tokens, self.hidden_size, sinkhorn_iters];
        let f = [alphas[0], alphas[1], eps, weight_bias];
        let g = self.hc_pdl_decode;
        self.dispatch(gpu, k, g, &ptrs, 0b11_0011, &u, &f, stream)
    }

    /// Launch `qwen4_moe_shared_blend_rmsnorm_fp8_epilogue`.
    /// `ptrs`: `[res, routed, shared, gate_f32, next_w, out_res, out_fp8, out_scales]`.
    ///
    /// # Errors
    /// Fails closed on null handle, invalid pointers, or `eps <= 0`.
    pub fn launch_moe_epilogue(
        &self,
        gpu: &dyn GpuBackend,
        k: KernelHandle,
        ptrs: [DevicePtr; 8],
        eps: f32,
        weight_bias: f32,
        stream: u64,
    ) -> Result<()> {
        ensure!(eps > 0.0, "eps must be positive");
        let u = [self.num_tokens, self.hidden_size];
        let (f, g) = ([eps, weight_bias], self.moe_epilogue);
        self.dispatch(gpu, k, g, &ptrs, 0b0011_0111, &u, &f, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use SpineFusionMode::{DecodePdl, DecodeStandard, PrefillEpilogue};
    use spark_runtime::gpu::mock::MockGpuBackend;

    #[test]
    fn packed_router_and_shared_gate_layout_parity() {
        for (e, h) in [(256u32, 2048u32), (512u32, 2560u32)] {
            let r: Vec<u16> = (0..(e * h) as usize)
                .map(|i| (i % 251 + 1) as u16)
                .collect();
            let g: Vec<u16> = (0..h as usize).map(|i| (0x3c00 + i % 64) as u16).collect();
            let (l, pk) = pack_router_and_shared_gate_bf16(&r, &g, e, h).unwrap();
            let s = (e * h) as usize;
            assert_eq!(l.packed_rows, e + 16);
            assert_eq!((l.shared_gate_row, l.pad_rows), (e, 15));
            assert_eq!(l.packed_bytes, ((e + 16) * h) as usize * 2);
            assert_eq!(&pk[..s], &r[..]);
            assert_eq!(&pk[s..s + h as usize], &g[..]);
            assert!(pk[s + h as usize..].iter().all(|&v| v == 0));
        }
        assert!(pack_router_and_shared_gate_bf16(&[0; 8], &[0; 2048], 256, 2048).is_err());
        let ok_r = vec![0u16; 256 * 2048];
        assert!(pack_router_and_shared_gate_bf16(&ok_r, &[0; 8], 256, 2048).is_err());
    }

    #[test]
    fn grid_and_smem_sizing_across_m1_to_64_and_prefill() {
        for m in 1..=64u32 {
            let p35 = Qwen4SpineFusedPlan::try_new(m, 2048, 256, DecodePdl).unwrap();
            assert_eq!(p35.router_gate.grid, [33, m.div_ceil(4), 1]);
            assert_eq!(p35.router_gate.smem_bytes, m.min(4) * 4096);
            assert_eq!(p35.hc_pdl_decode.grid, [m, 1, 1]);
            assert_eq!(p35.hc_pdl_decode.smem_bytes, 16_384);
            assert_eq!(p35.moe_epilogue.smem_bytes, 4096);
            assert_eq!(p35.fp8_blocks_per_token, 16);
            let pfn = Qwen4SpineFusedPlan::try_new(m, 2560, 512, DecodeStandard).unwrap();
            assert_eq!(pfn.router_gate.grid, [65, m.div_ceil(4), 1]);
            assert_eq!(pfn.fp8_blocks_per_token, 20);
            assert!(!pfn.mode.pdl_enabled());
        }
        let pre = Qwen4SpineFusedPlan::try_new(16_384, 2560, 512, PrefillEpilogue).unwrap();
        assert_eq!(pre.moe_epilogue.grid, [16_384, 1, 1]);
        assert_eq!(pre.moe_epilogue.smem_bytes, 5120);
    }

    #[test]
    fn shape_validation_errors_and_safe_launch_guards() {
        let bad = [
            (0, 2048, 256, DecodePdl),
            (65, 2048, 256, DecodePdl),
            (65, 2560, 512, DecodeStandard),
            (8, 1024, 256, DecodePdl),
            (8, 2048, 128, DecodePdl),
            (0, 2560, 512, PrefillEpilogue),
        ];
        for (m, h, e, mode) in bad {
            assert!(Qwen4SpineFusedPlan::try_new(m, h, e, mode).is_err());
        }
        let gpu = MockGpuBackend::new();
        let pl = Qwen4SpineFusedPlan::try_new(48, 2560, 512, DecodePdl).unwrap();
        let p = |i: u64| DevicePtr(i * 0x1000);
        let r = [p(1), p(2), p(3), p(4), p(5)];
        let bad_r = [DevicePtr(0x1002), p(2), p(3), p(4), p(5)];
        let run_r = |k, b| pl.launch_router_shared_gate(&gpu, k, b, 1e-6, 1.0, 0);
        assert!(run_r(KernelHandle(0), r).is_err() && run_r(KernelHandle(1), bad_r).is_err());
        assert_eq!(gpu.launch_count(), 0);
        run_r(KernelHandle(1), r).unwrap();
        let hp = [p(1), p(2), p(3), p(4), p(5), p(6)];
        let ep = [p(1), p(2), p(3), p(4), p(5), p(6), p(7), p(8)];
        let k2 = KernelHandle(2);
        pl.launch_hc_pdl_decode(&gpu, k2, hp, 10, [0.75, 0.85], 1e-6, 1.0, 0)
            .unwrap();
        pl.launch_moe_epilogue(&gpu, KernelHandle(3), ep, 1e-6, 1.0, 0)
            .unwrap();
        assert_eq!(gpu.launch_count(), 3);
    }
}
