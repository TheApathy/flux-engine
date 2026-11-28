// SPDX-License-Identifier: AGPL-3.0-only

//! Auto-extracted from `weight_map.rs` during refactor wave 4a.

#![allow(unused_imports)]

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::*;

/// Dequantize an NVFP4 weight to BF16 on CPU, then upload to GPU.
///
/// Used at load time when projections are NVFP4-quantized on disk but need
/// BF16 format for dense GEMV/GEMM. One-time cost, not on hot path.
///
/// Auto-detects format:
/// - **compressed-tensors**: `weight_packed`, `weight_scale`, `weight_global_scale` (reciprocal)
/// - **Standard (modelopt)**: `weight`, `weight_scale`, `weight_scale_2` (direct multiplier)
pub(crate) fn dequant_nvfp4_to_bf16(
    store: &WeightStore,
    prefix: &str,
    n: usize,
    k: usize,
    gpu: &dyn GpuBackend,
) -> Result<DenseWeight> {
    ensure!(
        n > 0 && k > 0 && k.is_multiple_of(16),
        "dequant_nvfp4_to_bf16: invalid shape [{n}, {k}] for {prefix} (n, k > 0 and k % 16 == 0 required)"
    );
    let total = n.checked_mul(k).with_context(|| {
        format!("dequant_nvfp4_to_bf16: element count overflow for {prefix} [{n}, {k}]")
    })?;
    let packed_bytes = total / 2;
    let num_groups = total / 16;

    // Auto-detect format: compressed-tensors vs Standard
    let (packed_tensor, scale_tensor, global_scale, is_reciprocal) =
        if store.contains(&format!("{prefix}.weight_packed")) {
            // compressed-tensors: global_scale is reciprocal
            let pt = store.get(&format!("{prefix}.weight_packed"))?;
            let st = store.get(&format!("{prefix}.weight_scale"))?;
            let gs = scalar_f32(store, &format!("{prefix}.weight_global_scale"), gpu)?;
            (pt, st, gs, true)
        } else {
            // Standard/modelopt: weight_scale_2 is direct multiplier
            let pt = store.get(&format!("{prefix}.weight"))?;
            let st = store.get(&format!("{prefix}.weight_scale"))?;
            let gs = scalar_f32(store, &format!("{prefix}.weight_scale_2"), gpu)?;
            (pt, st, gs, false)
        };

    ensure!(
        global_scale.is_finite() && (!is_reciprocal || global_scale.abs() >= f32::MIN_POSITIVE),
        "dequant_nvfp4_to_bf16: invalid global scale {global_scale} for {prefix}"
    );
    ensure!(
        packed_tensor.byte_size() >= packed_bytes,
        "dequant_nvfp4_to_bf16: packed tensor for {prefix} has {} bytes, expected at least {packed_bytes}",
        packed_tensor.byte_size()
    );
    ensure!(
        scale_tensor.byte_size() >= num_groups,
        "dequant_nvfp4_to_bf16: scale tensor for {prefix} has {} bytes, expected at least {num_groups}",
        scale_tensor.byte_size()
    );

    // Fast path: dequantize directly on GPU via `w4a16_dequant_bf16` when
    // available (eliminates blocking D2H, single-threaded CPU dequant over
    // >1B LM-head elements, and 2.4 GiB H2D upload: ~1.05 s -> ~15 ms on GB10).
    let byte_len = total
        .checked_mul(std::mem::size_of::<u16>())
        .context("BF16 byte length overflow")?;
    ensure!(
        byte_len <= isize::MAX as usize,
        "BF16 byte length {byte_len} exceeds isize::MAX"
    );
    if !is_reciprocal
        && (gpu.transform_cache_identity().is_some() || gpu.sm_count().is_some())
        && let (Ok(n_u32), Ok(k_u32), Ok(grid_x)) = (
            u32::try_from(n),
            u32::try_from(k),
            u32::try_from(num_groups.div_ceil(256)),
        )
        && let Ok(dequant_k) = gpu.kernel("w4a16_dequant_bf16", "w4a16_dequant_bf16")
    {
        let buf = gpu.alloc(byte_len)?;
        let stream = gpu.default_stream();
        let launch_res = spark_runtime::kernel_args::KernelLaunch::new(gpu, dequant_k)
            .grid([grid_x, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(packed_tensor.ptr)
            .arg_ptr(scale_tensor.ptr)
            .arg_f32(global_scale)
            .arg_ptr(buf)
            .arg_u32(n_u32)
            .arg_u32(k_u32)
            .arg_u32(0)
            .arg_u32(0)
            .launch(stream)
            .and_then(|()| gpu.synchronize(stream));
        match launch_res {
            Ok(()) => return Ok(DenseWeight { weight: buf }),
            Err(err) => {
                let _ = gpu.free(buf);
                return Err(err);
            }
        }
    }

    let mut packed = vec![0u8; packed_bytes];
    let mut scales = vec![0u8; num_groups]; // FP8 E4M3, 1 byte each
    gpu.copy_d2h(packed_tensor.ptr, &mut packed)?;
    gpu.copy_d2h(scale_tensor.ptr, &mut scales)?;

    // E2M1 lookup table: 4-bit nibble → float value
    // Bits: [sign(1)][exp(2)][mantissa(1)]
    let e2m1_table: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    // Dequant to f32, then convert to BF16
    let mut bf16_out = vec![0u16; total];
    for group in 0..num_groups {
        let fp8_byte = scales[group];
        let block_scale = fp8_e4m3_to_f32(fp8_byte);
        // compressed-tensors: weight_global_scale is reciprocal → val = E2M1 * fp8_scale / global_scale
        // Standard/modelopt: weight_scale_2 is direct multiplier → val = E2M1 * fp8_scale * global_scale
        let combined_scale = if is_reciprocal {
            block_scale / global_scale
        } else {
            block_scale * global_scale
        };

        for elem in 0..16 {
            let flat_idx = group * 16 + elem;
            let byte_idx = flat_idx / 2;
            let nibble = if flat_idx % 2 == 0 {
                packed[byte_idx] & 0x0F
            } else {
                (packed[byte_idx] >> 4) & 0x0F
            };
            let val = e2m1_table[nibble as usize] * combined_scale;
            bf16_out[flat_idx] = f32_to_bf16(val);
        }
    }

    // Upload BF16 to GPU
    let byte_len = bf16_out
        .len()
        .checked_mul(std::mem::size_of::<u16>())
        .context("BF16 byte length overflow")?;
    ensure!(
        byte_len <= isize::MAX as usize,
        "BF16 byte length {byte_len} exceeds isize::MAX"
    );
    let buf = gpu.alloc(byte_len)?;
    // SAFETY: `bf16_out` is an initialized `Vec<u16>` of `total` elements with no
    // padding bytes, `u8` has alignment 1, `byte_len <= isize::MAX` was verified
    // above, and `bf16_out` is not mutated while `bf16_bytes` is live.
    let bf16_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(bf16_out.as_ptr() as *const u8, byte_len) };
    if let Err(err) = gpu.copy_h2d(bf16_bytes, buf) {
        let _ = gpu.free(buf);
        return Err(err);
    }
    Ok(DenseWeight { weight: buf })
}

/// FP8 E4M3 → f32 lookup table (256 entries, one per byte value).
///
/// OCP FP8 E4M3FN format: sign(1) | exponent(4) | mantissa(3), bias=7.
/// Special values: 0x7F / 0xFF = NaN (no infinities).
/// Max finite: ±448.0 (exp=15, mant=6).
///
/// Generated at compile time — eliminates all branching from the hot dequant loop.
pub(super) static FP8_E4M3_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i: u32 = 0;
    while i < 256 {
        let bits = i as u8;
        let sign = (bits >> 7) & 1;
        let exp = (bits >> 3) & 0x0F;
        let mantissa = bits & 0x07;

        // NaN: exp=15, mantissa=7
        // We store 0.0 for NaN entries — NaN weights should not appear in practice,
        // and 0.0 is safer than propagating NaN through the dequant pipeline.
        let val = if exp == 0 && mantissa == 0 {
            0.0f32
        } else if exp == 0x0F && mantissa == 0x07 {
            0.0f32
        } else if exp == 0 {
            // Subnormal: 2^(-6) * (mantissa / 8)
            // 2^(-6) = 0.015625, /8 = 0.001953125 per mantissa unit
            (mantissa as f32) * (0.015625f32 / 8.0)
        } else {
            // Normal: 2^(exp-7) * (1 + mantissa/8)
            // Use bit manipulation to construct f32 directly:
            //   f32 exponent = fp8_exp - 7 + 127 = fp8_exp + 120
            //   f32 mantissa = fp8_mant << 20  (3 bits → 23 bits, left-aligned)
            let f32_exp = (exp as u32 + 120) << 23;
            let f32_mant = (mantissa as u32) << 20;
            f32::from_bits(f32_exp | f32_mant)
        };

        table[i as usize] = if sign == 1 { -val } else { val };
        i += 1;
    }
    table
};

/// Convert FP8 E4M3 byte to f32 via LUT (branchless, single array lookup).
#[inline(always)]
pub(super) fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    FP8_E4M3_LUT[bits as usize]
}

/// Convert f32 to BF16 (truncation, no rounding).
pub(super) fn f32_to_bf16(val: f32) -> u16 {
    (val.to_bits() >> 16) as u16
}

/// Load dense FFN weights (gate_proj, up_proj, down_proj) as NVFP4.
///
/// Used by non-MoE models (e.g. Qwen3.5-27B) where the MLP is a standard
/// SwiGLU FFN instead of a mixture of experts.
pub(crate) fn load_dense_ffn(
    store: &WeightStore,
    prefix: &str,
    gpu: &dyn GpuBackend,
    variant: Nvfp4Variant,
    absmax_k: spark_runtime::gpu::KernelHandle,
    quantize_k: spark_runtime::gpu::KernelHandle,
    stream: u64,
    config: &atlas_core::config::ModelConfig,
) -> Result<crate::layers::dense_ffn::DenseFfnWeights> {
    use crate::layers::dense_ffn::DenseFfnWeights;
    match variant {
        Nvfp4Variant::Fp8Dequanted => {
            // Dense FFN uses `intermediate_size` (the standard SwiGLU FFN width).
            // `moe_intermediate_size` is the per-expert width for MoE models and
            // is unset (=0) for dense Qwen3.6-27B-FP8 — using it would request a
            // 0-byte allocation in `quantize_to_nvfp4`. Fall back to
            // `moe_intermediate_size` when it's set and `intermediate_size` is
            // not, to preserve compatibility with prior MoE-style configs.
            let inter = if config.intermediate_size > 0 {
                config.intermediate_size
            } else {
                config.moe_intermediate_size
            };
            let h = config.hidden_size;
            let gate = quantized_from_fp8(
                store,
                &format!("{prefix}.mlp.gate_proj"),
                inter,
                h,
                gpu,
                absmax_k,
                quantize_k,
                stream,
            )?;
            let up = quantized_from_fp8(
                store,
                &format!("{prefix}.mlp.up_proj"),
                inter,
                h,
                gpu,
                absmax_k,
                quantize_k,
                stream,
            )?;
            let down = quantized_from_fp8(
                store,
                &format!("{prefix}.mlp.down_proj"),
                h,
                inter,
                gpu,
                absmax_k,
                quantize_k,
                stream,
            )?;
            Ok(DenseFfnWeights {
                gate_proj: gate,
                up_proj: up,
                down_proj: down,
            })
        }
        Nvfp4Variant::Bf16Raw => {
            // Raw BF16 disk format (base Qwen3.6-27B). Load BF16, then
            // runtime-quantize to NVFP4 in-place for fast decode.
            let inter = if config.intermediate_size > 0 {
                config.intermediate_size
            } else {
                config.moe_intermediate_size
            };
            let h = config.hidden_size;
            use crate::weight_map::loaders_fp8::quantize_to_nvfp4;
            use crate::weight_map::model_a::dense;
            let gate_bf16 = dense(store, &format!("{prefix}.mlp.gate_proj.weight"))?;
            let up_bf16 = dense(store, &format!("{prefix}.mlp.up_proj.weight"))?;
            let down_bf16 = dense(store, &format!("{prefix}.mlp.down_proj.weight"))?;
            let gate = quantize_to_nvfp4(&gate_bf16, inter, h, gpu, absmax_k, quantize_k, stream)?;
            let up = quantize_to_nvfp4(&up_bf16, inter, h, gpu, absmax_k, quantize_k, stream)?;
            let down = quantize_to_nvfp4(&down_bf16, h, inter, gpu, absmax_k, quantize_k, stream)?;
            Ok(DenseFfnWeights {
                gate_proj: gate,
                up_proj: up,
                down_proj: down,
            })
        }
        _ => {
            // Mixed-precision compressed-tensors checkpoints can leave an
            // FP8 tail inside an otherwise-NVFP4 network. Dispatch each
            // projection from its own metadata instead of assuming the
            // checkpoint-wide variant applies to every FFN tensor.
            let inter = if config.intermediate_size > 0 {
                config.intermediate_size
            } else {
                config.moe_intermediate_size
            };
            let h = config.hidden_size;
            let qctx = QuantizeCtx {
                absmax_k,
                quantize_k,
                stream,
            };
            let gate = quantized_any(
                store,
                &format!("{prefix}.mlp.gate_proj"),
                inter,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let up = quantized_any(
                store,
                &format!("{prefix}.mlp.up_proj"),
                inter,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let down = quantized_any(
                store,
                &format!("{prefix}.mlp.down_proj"),
                h,
                inter,
                gpu,
                variant,
                qctx,
            )?;
            Ok(DenseFfnWeights {
                gate_proj: gate,
                up_proj: up,
                down_proj: down,
            })
        }
    }
}

/// Load MTP head weights for Qwen3.5.
/// Same key patterns as 80B MTP but with 256 experts.
#[allow(dead_code)]
pub(crate) fn load_mtp_qwen35(
    store: &WeightStore,
    num_experts: usize,
    gpu: &dyn GpuBackend,
    variant: Nvfp4Variant,
) -> Result<MtpWeights> {
    load_mtp(store, num_experts, gpu, variant)
}

/// GPU-concatenate two weight matrices row-wise: [A; B] → [A_rows + B_rows, K].
///
/// Both inputs must be contiguous BF16 matrices with the same K dimension.
/// Returns a new DenseWeight on GPU with the concatenated data.
pub(crate) fn gpu_concat_rows(
    a: &DenseWeight,
    a_rows: usize,
    b: &DenseWeight,
    b_rows: usize,
    k: usize,
    gpu: &dyn GpuBackend,
) -> Result<DenseWeight> {
    let a_bytes = a_rows * k * 2; // BF16
    let b_bytes = b_rows * k * 2;
    let total = a_bytes + b_bytes;
    let buf = gpu.alloc(total)?;
    gpu.copy_d2d(a.weight, buf, a_bytes)?;
    gpu.copy_d2d(b.weight, buf.offset(a_bytes), b_bytes)?;
    Ok(DenseWeight { weight: buf })
}

/// CPU-side interleave A and B weight rows into BA format for dense_gemv_ba_gates.
///
/// Expected output format per GQA group: [b_vh0, b_vh1, a_vh0, a_vh1] (vpg betas, then vpg alphas).
/// A: [nv, K] BF16 (alpha rows, one per value head)
/// B: [nv, K] BF16 (beta rows, one per value head)
/// Returns: [2*nv, K] BF16 on GPU in interleaved format.
pub(crate) fn interleave_ba(
    a_weight: &DenseWeight,
    b_weight: &DenseWeight,
    nv: usize,
    nk: usize,
    k: usize,
    gpu: &dyn GpuBackend,
) -> Result<DenseWeight> {
    ensure!(
        nk > 0 && nv.is_multiple_of(nk),
        "interleave_ba: nv={nv} must be a multiple of nk={nk} (> 0)"
    );
    let vpg = nv / nk; // value heads per key group
    let row_bytes = k * 2; // BF16
    let ba_size = nv * 2;

    // Download A and B to CPU
    let mut a_cpu = vec![0u8; nv * row_bytes];
    let mut b_cpu = vec![0u8; nv * row_bytes];
    gpu.copy_d2h(a_weight.weight, &mut a_cpu)?;
    gpu.copy_d2h(b_weight.weight, &mut b_cpu)?;

    // Interleave: for each group g, write [b_vpg_heads, a_vpg_heads]
    let mut ba_cpu = vec![0u8; ba_size * row_bytes];
    for g in 0..nk {
        for v in 0..vpg {
            let vh = g * vpg + v;
            // Beta (B) rows first in each group
            let dst_row = g * (2 * vpg) + v;
            ba_cpu[dst_row * row_bytes..(dst_row + 1) * row_bytes]
                .copy_from_slice(&b_cpu[vh * row_bytes..(vh + 1) * row_bytes]);
            // Alpha (A) rows second in each group
            let dst_row = g * (2 * vpg) + vpg + v;
            ba_cpu[dst_row * row_bytes..(dst_row + 1) * row_bytes]
                .copy_from_slice(&a_cpu[vh * row_bytes..(vh + 1) * row_bytes]);
        }
    }

    // Upload to GPU
    let buf = gpu.alloc(ba_size * row_bytes)?;
    gpu.copy_h2d(&ba_cpu, buf)?;
    Ok(DenseWeight { weight: buf })
}
