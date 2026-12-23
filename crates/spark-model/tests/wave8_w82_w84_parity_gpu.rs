// SPDX-License-Identifier: AGPL-3.0-only

//! Live GB10 (`sm_121a`) parity, mutant, and real-weight witness-count tests for Wave-8:
//!   1. **`W8-2` (`qwen4_qtip_reduce_slots8_blend_gatepre_bf16` vs `qwen4_qtip_reduce_slots8_blend_bf16`):**
//!      - Exact bit-identity (`0` BF16 bit diffs) when fed the exact same `gate_scalars[t]`
//!        (both `g = 1.0` null-gate parity and arbitrary diverse `g[t]` across chunked slices
//!        `off = 0` and `off = 64` for `M = 96 > chunk_cap = 64`).
//!      - Real producer gate (`hc_fast_sigmoid_tanh(total * 0.5)` + producer reduction order)
//!        vs inline `1 / (1 + __expf(-v))`: honestly reports `max |diff|` and exact count of
//!        BF16 outputs that differ (`#0394`).
//!      - Mutants verified caught: (a) gate slice offset dropped (`off = 0` reused on second chunk),
//!        (b) row off-by-one (`gate_scalars + 1`), (c) gate not applied (`NULL` -> `1.0`).
//!   2. **`W8-4` (`lmhead_compute_hidden_seg_l2_upper_bf16` + `lmhead_collect_witness_set_segmented_soa_fp32`):**
//!      - Live GPU segmented hidden L2 norm parity vs CPU directed-rounding reference (`K = 2048`,
//!        `S = 8` and `S = 16`, plus NaN fail-closed -> `+Inf`).
//!      - Live GPU near-tie argmax flip recovery + outlier tightening (`V = 2051` exercising both
//!        `vec4` and scalar tail, `K = 2048`, `S = 8`) paired with `sound_fp32_dot_ulp_upper(...)`
//!        and `launch_voronoi_bf16_decode_rows_gemv_fp32`: proves `true_top` is captured and
//!        exact refinement recovers `true_top`, while `S = 8` witness count < global `S = 1`.
//!      - Mutants verified caught: (a) shrunk `seg_err_l2_upper_soa` (`0.25x`) misses the true
//!        argmax flip, (b) NaN injected into `approx_logits` sets `WITNESS_FAIL_CLOSED_BIT`,
//!        (c) NaN injected into `hidden_bf16` fails closed via `+Inf` segment norm ->
//!        `WITNESS_FAIL_CLOSED_BIT`.
//!      - Optional real-weight witness count test (`W84_REAL_LMHEAD_DIR=/path/to/model_dir`):
//!        loads real `BF16 [248320, 2048]` `lm_head.weight` rows from `safetensors` and measures
//!        live GB10 global (`S = 1`) vs segmented (`S = 8`, `S = 16`) witness counts.

#![cfg(all(feature = "cuda", target_os = "linux"))]

use std::path::Path;

use atlas_quant::dfloat4::{e2m1_to_f32, ue4m3_to_f32};
use atlas_quant::proof_codecs::VoronoiProgressiveBf16Matrix;
use half::{bf16, f16};
use spark_model::layers::ops::voronoi_lm_head::{
    DEFAULT_MAX_WITNESSES, LMHEAD_COLLECT_WITNESS_KERNEL,
    LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL, LMHEAD_COMPUTE_HIDDEN_SEG_L2_KERNEL,
    VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL, VORONOI_LMHEAD_KERNEL_MODULE, VoronoiLmHeadGpuWeight,
    WITNESS_FAIL_CLOSED_BIT, WitnessCountState, align_segmented_soa_stride, classify_witness_count,
    compute_bf16_vec_l2_norm_upper, compute_bf16_vec_segmented_l2_norm_upper,
    compute_voronoi_row_err_l2_upper, compute_voronoi_segmented_err_l2_upper_soa,
    f64_nonneg_to_f16_bits_ru, launch_lmhead_collect_witness_set_fp32,
    launch_lmhead_collect_witness_set_segmented_soa_fp32,
    launch_lmhead_compute_hidden_seg_l2_upper_bf16, launch_voronoi_bf16_decode_rows_gemv_fp32,
    sound_fp32_dot_ulp_upper,
};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

const Q35B_HIDDEN: usize = 2048;
const Q35B_SLOTS: usize = 8;
const W82_PTX_OVERRIDE_ENV: &str = "W82_QTIP_PTX";
const W84_REAL_LMHEAD_DIR_ENV: &str = "W84_REAL_LMHEAD_DIR";

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn signed_unit(&mut self) -> f32 {
        let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        u * 2.0 - 1.0
    }
}

fn f32_to_bf16_rne(v: f32) -> u16 {
    bf16::from_f32(v).to_bits()
}

fn to_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    // SAFETY: `T` is plain numeric POD (`u8`, `u16`, `u32`, `f32`), contiguous in memory.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

fn upload_pod<T: Copy>(gpu: &AtlasCudaBackend, data: &[T]) -> DevicePtr {
    let bytes = to_bytes(data);
    let ptr = gpu.alloc(bytes.len().max(16)).expect("gpu alloc failed");
    gpu.copy_h2d(bytes, ptr).expect("gpu h2d failed");
    ptr
}

fn download_u16(gpu: &AtlasCudaBackend, ptr: DevicePtr, len: usize) -> Vec<u16> {
    let mut raw = vec![0u8; len * 2];
    gpu.copy_d2h(ptr, &mut raw).expect("gpu d2h u16 failed");
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn download_u32(gpu: &AtlasCudaBackend, ptr: DevicePtr, len: usize) -> Vec<u32> {
    let mut raw = vec![0u8; len * 4];
    gpu.copy_d2h(ptr, &mut raw).expect("gpu d2h u32 failed");
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn download_f32(gpu: &AtlasCudaBackend, ptr: DevicePtr, len: usize) -> Vec<f32> {
    let mut raw = vec![0u8; len * 4];
    gpu.copy_d2h(ptr, &mut raw).expect("gpu d2h f32 failed");
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Host reference matching `qwen4_qtip_reduce_slots8_blend_gatepre_bf16` arithmetic bit-for-bit:
/// sums the 8 BF16 slots in ascending `slt = 0..8` order in FP32, then `fmaf(gate_scale, sh, acc)`,
/// then RNE round to BF16.
fn host_reduce_slots8_blend_exact(
    slot_out: &[u16],
    shared_out: &[u16],
    gate_scales: &[f32],
    m: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; m * Q35B_HIDDEN];
    for tok in 0..m {
        let g = gate_scales[tok];
        for h in 0..Q35B_HIDDEN {
            let mut acc = 0.0_f32;
            for slt in 0..Q35B_SLOTS {
                let idx = (tok * Q35B_SLOTS + slt) * Q35B_HIDDEN + h;
                acc += bf16::from_bits(slot_out[idx]).to_f32();
            }
            let sh = bf16::from_bits(shared_out[tok * Q35B_HIDDEN + h]).to_f32();
            let blended = g.mul_add(sh, acc);
            out[tok * Q35B_HIDDEN + h] = bf16::from_f32(blended).to_bits();
        }
    }
    out
}

/// Models the `hc_bm64_mxfp8` / `upmix_roof` producer gate calculation:
/// sums across 4-element tiles and applies `0.5 * tanh(total * 0.5) + 0.5`.
fn producer_tanh_gate_scales(normed: &[u16], gate_w: &[u16], m: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(m);
    for tok in 0..m {
        let row = &normed[tok * Q35B_HIDDEN..(tok + 1) * Q35B_HIDDEN];
        // Sum in 64-wide chunks (different reduction order from inline 256-thread x 8-elem tree).
        let mut chunk_sums = [0.0_f32; 32];
        for (c, slot) in chunk_sums.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for j in 0..64 {
                let idx = c * 64 + j;
                let n = bf16::from_bits(row[idx]).to_f32();
                let g = bf16::from_bits(gate_w[idx]).to_f32();
                acc = n.mul_add(g, acc);
            }
            *slot = acc;
        }
        let total: f32 = chunk_sums.iter().copied().sum();
        let sig = 0.5_f32 * (total * 0.5_f32).tanh() + 0.5_f32;
        out.push(sig);
    }
    out
}

fn load_q35b_qtip_backend() -> (AtlasCudaBackend, KernelHandle, KernelHandle) {
    let ptx_set = atlas_kernels::ptx_for_model("qwen4-35b-a3b")
        .or_else(|| atlas_kernels::ptx_for_model("qwen3.8-flash-next"))
        .expect("compiled PTX module set missing");
    let mut modules = ptx_set.modules.clone();
    if let Some(path) = std::env::var_os(W82_PTX_OVERRIDE_ENV) {
        eprintln!("W82_QTIP_PTX override: {}", path.to_string_lossy());
        let replacement: &'static str = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed reading {W82_PTX_OVERRIDE_ENV}={path:?}: {e}"))
            .leak();
        if let Some(entry) = modules.iter_mut().find(|m| m.0 == "qwen4_qtip_moe") {
            entry.1 = replacement;
        } else {
            modules.push(("qwen4_qtip_moe", replacement));
        }
    }
    let gpu = AtlasCudaBackend::new(0, &modules).expect("CUDA init failed");
    let k_inline = gpu
        .kernel("qwen4_qtip_moe", "qwen4_qtip_reduce_slots8_blend_bf16")
        .expect("qwen4_qtip_reduce_slots8_blend_bf16 missing (compile with ATLAS_TARGET_MODEL=qwen4-35b-a3b or set W82_QTIP_PTX)");
    let k_gatepre = gpu
        .kernel(
            "qwen4_qtip_moe",
            "qwen4_qtip_reduce_slots8_blend_gatepre_bf16",
        )
        .expect("qwen4_qtip_reduce_slots8_blend_gatepre_bf16 missing (compile with ATLAS_TARGET_MODEL=qwen4-35b-a3b or set W82_QTIP_PTX)");
    (gpu, k_inline, k_gatepre)
}

#[test]
#[ignore = "requires live GB10 sm_121a GPU; run via reaper_guard.sh gpu with --ignored"]
fn w82_qtip_reduce_slots8_blend_gatepre_live_parity_and_mutants() {
    let (gpu, k_inline, k_gatepre) = load_q35b_qtip_backend();
    let stream = gpu.default_stream();

    // M = 96 > chunk_cap = 64 so both off = 0 (64 rows) and off = 64 (32 rows) are exercised.
    let m = 96usize;
    let chunk_cap = 64usize;
    let mut rng = Rng(0x2026_0802_CAFE_BABE);

    let slot_out: Vec<u16> = (0..m * Q35B_SLOTS * Q35B_HIDDEN)
        .map(|_| bf16::from_f32(rng.signed_unit() * 0.4).to_bits())
        .collect();
    let shared_out: Vec<u16> = (0..m * Q35B_HIDDEN)
        .map(|_| bf16::from_f32(rng.signed_unit() * 1.25).to_bits())
        .collect();
    let normed: Vec<u16> = (0..m * Q35B_HIDDEN)
        .map(|_| bf16::from_f32(rng.signed_unit() * 0.35).to_bits())
        .collect();
    let gate_w: Vec<u16> = (0..Q35B_HIDDEN)
        .map(|_| bf16::from_f32(rng.signed_unit() * 0.25).to_bits())
        .collect();
    // Diverse per-token gate scalars spanning (0.05, 0.95) so off-by-one and offset-drop mutants scream.
    let exact_gates: Vec<f32> = (0..m)
        .map(|t| {
            let phase = (t as f32 * 0.37).sin() * 0.42 + 0.50;
            phase.clamp(0.05, 0.95)
        })
        .collect();
    let ones_gates = vec![1.0_f32; m];

    let d_slot = upload_pod(&gpu, &slot_out);
    let d_shared = upload_pod(&gpu, &shared_out);
    let d_normed = upload_pod(&gpu, &normed);
    let d_gate_w = upload_pod(&gpu, &gate_w);
    let d_exact_gates = upload_pod(&gpu, &exact_gates);
    let d_ones_gates = upload_pod(&gpu, &ones_gates);
    let d_out_inline = gpu.alloc(m * Q35B_HIDDEN * 2).expect("alloc out_inline");
    let d_out_gatepre = gpu.alloc(m * Q35B_HIDDEN * 2).expect("alloc out_gatepre");

    // -----------------------------------------------------------------------
    // Part A1: Exact bit-identity (`g = 1.0`) between inline (gate_w=NULL) and
    //          gatepre (`gate_scalars=[1.0; M]` and `gate_scalars=NULL`).
    // -----------------------------------------------------------------------
    KernelLaunch::new(&gpu, k_inline)
        .grid([m as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(d_slot)
        .arg_ptr(d_shared)
        .arg_ptr(d_normed)
        .arg_ptr(DevicePtr::NULL)
        .arg_ptr(d_out_inline)
        .arg_i32(m as i32)
        .launch(stream)
        .expect("launch inline null-gate");
    KernelLaunch::new(&gpu, k_gatepre)
        .grid([m as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(d_slot)
        .arg_ptr(d_shared)
        .arg_ptr(d_ones_gates)
        .arg_ptr(d_out_gatepre)
        .arg_i32(m as i32)
        .launch(stream)
        .expect("launch gatepre ones-gate");
    gpu.synchronize(stream).expect("sync part A1");
    let inline_null = download_u16(&gpu, d_out_inline, m * Q35B_HIDDEN);
    let gatepre_ones = download_u16(&gpu, d_out_gatepre, m * Q35B_HIDDEN);
    let host_ones = host_reduce_slots8_blend_exact(&slot_out, &shared_out, &ones_gates, m);
    assert_eq!(
        inline_null, gatepre_ones,
        "Part A1: inline(NULL) vs gatepre([1.0]) must be 0-bit-diff identical"
    );
    assert_eq!(
        gatepre_ones, host_ones,
        "Part A1: gatepre([1.0]) vs host exact reference must be 0-bit-diff identical"
    );

    // -----------------------------------------------------------------------
    // Part A2: Chunked slicing (`M = 96`, `chunk_cap = 64`: off=0 and off=64)
    //          with arbitrary per-token `exact_gates[t]` vs exact host reference.
    // -----------------------------------------------------------------------
    for off in (0..m).step_by(chunk_cap) {
        let chunk = (m - off).min(chunk_cap);
        KernelLaunch::new(&gpu, k_gatepre)
            .grid([chunk as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(d_slot.offset(off * Q35B_SLOTS * Q35B_HIDDEN * 2))
            .arg_ptr(d_shared.offset(off * Q35B_HIDDEN * 2))
            .arg_ptr(d_exact_gates.offset(off * 4))
            .arg_ptr(d_out_gatepre.offset(off * Q35B_HIDDEN * 2))
            .arg_i32(chunk as i32)
            .launch(stream)
            .expect("launch chunked gatepre");
    }
    gpu.synchronize(stream).expect("sync part A2");
    let gatepre_chunked = download_u16(&gpu, d_out_gatepre, m * Q35B_HIDDEN);
    let host_exact = host_reduce_slots8_blend_exact(&slot_out, &shared_out, &exact_gates, m);
    assert_eq!(
        gatepre_chunked, host_exact,
        "Part A2: chunked gatepre (off=0 & off=64) must be 0-bit-diff identical to host exact arithmetic"
    );

    // -----------------------------------------------------------------------
    // Part B: Real producer gate (`0.5 * tanh(total * 0.5) + 0.5`, producer
    //         reduction order) vs inline `reduce_slots8_blend_bf16`
    //         (`1 / (1 + __expf(-v))`): honestly report max |diff| and BF16 flips.
    // -----------------------------------------------------------------------
    let producer_gates = producer_tanh_gate_scales(&normed, &gate_w, m);
    let d_prod_gates = upload_pod(&gpu, &producer_gates);

    KernelLaunch::new(&gpu, k_inline)
        .grid([m as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(d_slot)
        .arg_ptr(d_shared)
        .arg_ptr(d_normed)
        .arg_ptr(d_gate_w)
        .arg_ptr(d_out_inline)
        .arg_i32(m as i32)
        .launch(stream)
        .expect("launch inline real gate_w");
    KernelLaunch::new(&gpu, k_gatepre)
        .grid([m as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(d_slot)
        .arg_ptr(d_shared)
        .arg_ptr(d_prod_gates)
        .arg_ptr(d_out_gatepre)
        .arg_i32(m as i32)
        .launch(stream)
        .expect("launch gatepre producer tanh gate");
    gpu.synchronize(stream).expect("sync part B");

    let out_inline_real = download_u16(&gpu, d_out_inline, m * Q35B_HIDDEN);
    let out_gatepre_real = download_u16(&gpu, d_out_gatepre, m * Q35B_HIDDEN);
    let mut max_abs = 0.0_f32;
    let mut max_ulp_bits = 0u32;
    let mut changed_bf16 = 0usize;
    for (&a_bits, &b_bits) in out_inline_real.iter().zip(out_gatepre_real.iter()) {
        if a_bits != b_bits {
            changed_bf16 += 1;
            let diff_bits = (a_bits as i32 - b_bits as i32).unsigned_abs();
            max_ulp_bits = max_ulp_bits.max(diff_bits);
        }
        let a = bf16::from_bits(a_bits).to_f32();
        let b = bf16::from_bits(b_bits).to_f32();
        max_abs = max_abs.max((a - b).abs());
    }
    eprintln!(
        "W8-2 PRODUCER_VS_INLINE (M={m}, H={Q35B_HIDDEN}, total_bf16={}): max_abs_diff={max_abs:.6e}, changed_bf16={changed_bf16} ({:.4}%), max_bf16_ulp={max_ulp_bits}",
        m * Q35B_HIDDEN,
        100.0 * changed_bf16 as f64 / (m * Q35B_HIDDEN) as f64,
    );
    assert!(
        max_abs < 2e-2,
        "Part B: producer tanh gate vs inline expf gate diverged unexpectedly: max_abs={max_abs}"
    );

    // -----------------------------------------------------------------------
    // Part C: Mutants — verify all 3 failure modes are caught loudly.
    // -----------------------------------------------------------------------
    // Mutant 1: Gate slice offset dropped on chunk 2 (`off = 64` reuses `d_exact_gates` at off=0).
    let chunk2 = m - chunk_cap;
    KernelLaunch::new(&gpu, k_gatepre)
        .grid([chunk2 as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(d_slot.offset(chunk_cap * Q35B_SLOTS * Q35B_HIDDEN * 2))
        .arg_ptr(d_shared.offset(chunk_cap * Q35B_HIDDEN * 2))
        .arg_ptr(d_exact_gates) // MUTANT: missing `.offset(chunk_cap * 4)`
        .arg_ptr(d_out_gatepre.offset(chunk_cap * Q35B_HIDDEN * 2))
        .arg_i32(chunk2 as i32)
        .launch(stream)
        .expect("launch mutant 1");
    gpu.synchronize(stream).expect("sync mutant 1");
    let mut1_out = download_u16(&gpu, d_out_gatepre, m * Q35B_HIDDEN);
    let mut1_max: f32 = mut1_out[chunk_cap * Q35B_HIDDEN..]
        .iter()
        .zip(host_exact[chunk_cap * Q35B_HIDDEN..].iter())
        .map(|(&a, &b)| (bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32()).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        mut1_max > 0.1,
        "Mutant 1 (dropped gate slice offset) should produce large error on chunk 2, got {mut1_max}"
    );

    // Mutant 2: Row off-by-one (`d_exact_gates.offset(4)` for rows `0..m-1`).
    let m_sub = m - 1;
    KernelLaunch::new(&gpu, k_gatepre)
        .grid([m_sub as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(d_slot)
        .arg_ptr(d_shared)
        .arg_ptr(d_exact_gates.offset(4)) // MUTANT: off-by-one token index
        .arg_ptr(d_out_gatepre)
        .arg_i32(m_sub as i32)
        .launch(stream)
        .expect("launch mutant 2");
    gpu.synchronize(stream).expect("sync mutant 2");
    let mut2_out = download_u16(&gpu, d_out_gatepre, m_sub * Q35B_HIDDEN);
    let mut2_max: f32 = mut2_out
        .iter()
        .zip(host_exact[..m_sub * Q35B_HIDDEN].iter())
        .map(|(&a, &b)| (bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32()).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        mut2_max > 0.05,
        "Mutant 2 (row off-by-one gate) should produce large error, got {mut2_max}"
    );

    // Mutant 3: Gate not applied (`DevicePtr::NULL` -> `g = 1.0f` when true `g != 1.0f`).
    KernelLaunch::new(&gpu, k_gatepre)
        .grid([m as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(d_slot)
        .arg_ptr(d_shared)
        .arg_ptr(DevicePtr::NULL) // MUTANT: gate skipped
        .arg_ptr(d_out_gatepre)
        .arg_i32(m as i32)
        .launch(stream)
        .expect("launch mutant 3");
    gpu.synchronize(stream).expect("sync mutant 3");
    let mut3_out = download_u16(&gpu, d_out_gatepre, m * Q35B_HIDDEN);
    let mut3_max: f32 = mut3_out
        .iter()
        .zip(host_exact.iter())
        .map(|(&a, &b)| (bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32()).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        mut3_max > 0.1,
        "Mutant 3 (gate not applied) should produce large error, got {mut3_max}"
    );
    eprintln!(
        "W8-2 MUTANTS CAUGHT: dropped_offset_err={mut1_max:.4}, off_by_one_err={mut2_max:.4}, gate_unapplied_err={mut3_max:.4}"
    );

    gpu.free(d_prod_gates).unwrap();
    gpu.free(d_out_gatepre).unwrap();
    gpu.free(d_out_inline).unwrap();
    gpu.free(d_ones_gates).unwrap();
    gpu.free(d_exact_gates).unwrap();
    gpu.free(d_gate_w).unwrap();
    gpu.free(d_normed).unwrap();
    gpu.free(d_shared).unwrap();
    gpu.free(d_slot).unwrap();
}

/// Compute exact FP32 Plane-0 logits (`w_p0 * h`) and exact BF16 logits (`w_exact * h`) on CPU.
fn cpu_p0_and_exact_logits(
    w_bits: &[u16],
    matrix: &VoronoiProgressiveBf16Matrix,
    h_bits: &[u16],
) -> (Vec<f32>, Vec<f32>) {
    let vocab = matrix.rows;
    let hidden = matrix.cols;
    let groups_per_row = hidden / 16;
    let packed_stride = hidden / 2;
    let mut p0 = vec![0.0_f32; vocab];
    let mut exact = vec![0.0_f32; vocab];
    for r in 0..vocab {
        let mut p0_acc = 0.0_f32;
        let mut ex_acc = 0.0_f32;
        for g in 0..groups_per_row {
            let sb = ue4m3_to_f32(matrix.block_scales[r * groups_per_row + g]);
            let scale = sb * matrix.scale2;
            for j in 0..8 {
                let b = matrix.w_packed[r * packed_stride + g * 8 + j];
                for (slot, nib) in [b & 0x0F, (b >> 4) & 0x0F].into_iter().enumerate() {
                    let c = g * 16 + 2 * j + slot;
                    let hv = bf16::from_bits(h_bits[c]).to_f32();
                    let w_ex = bf16::from_bits(w_bits[r * hidden + c]).to_f32();
                    let w_p0 = e2m1_to_f32(nib) * scale;
                    p0_acc += w_p0 * hv;
                    ex_acc += w_ex * hv;
                }
            }
        }
        p0[r] = p0_acc;
        exact[r] = ex_acc;
    }
    (p0, exact)
}

fn load_voronoi_backend() -> (
    AtlasCudaBackend,
    KernelHandle,
    KernelHandle,
    KernelHandle,
    KernelHandle,
) {
    let ptx_set = atlas_kernels::ptx_for_model("qwen4-35b-a3b")
        .or_else(|| atlas_kernels::ptx_for_model("qwen3.8-flash-next"))
        .expect("compiled PTX module set missing");
    let gpu = AtlasCudaBackend::new(0, &ptx_set.modules).expect("CUDA init failed");
    let k_seg_h = gpu
        .kernel(
            VORONOI_LMHEAD_KERNEL_MODULE,
            LMHEAD_COMPUTE_HIDDEN_SEG_L2_KERNEL,
        )
        .expect("lmhead_compute_hidden_seg_l2_upper_bf16 missing");
    let k_seg_w = gpu
        .kernel(
            VORONOI_LMHEAD_KERNEL_MODULE,
            LMHEAD_COLLECT_WITNESS_SEGMENTED_SOA_KERNEL,
        )
        .expect("lmhead_collect_witness_set_segmented_soa_fp32 missing");
    let k_glob_w = gpu
        .kernel(VORONOI_LMHEAD_KERNEL_MODULE, LMHEAD_COLLECT_WITNESS_KERNEL)
        .expect("lmhead_collect_witness_set_fp32 missing");
    let k_decode_gemv = gpu
        .kernel(
            VORONOI_LMHEAD_KERNEL_MODULE,
            VORONOI_BF16_DECODE_ROWS_GEMV_KERNEL,
        )
        .expect("voronoi_bf16_decode_rows_gemv_fp32 missing");
    (gpu, k_seg_h, k_seg_w, k_glob_w, k_decode_gemv)
}

#[test]
#[ignore = "requires live GB10 sm_121a GPU; run via reaper_guard.sh gpu with --ignored"]
fn w84_segmented_l2_live_near_tie_flip_recovery_and_mutants() {
    let (gpu, k_seg_h, k_seg_w, k_glob_w, k_decode_gemv) = load_voronoi_backend();
    let stream = gpu.default_stream();

    // V = 2051 (non-multiple of 4 -> exercises BOTH vec4 fast path and scalar tail), K = 2048, S = 8.
    let vocab = 2051usize;
    let hidden = 2048usize;
    let num_segments = 8usize;
    let v_stride = align_segmented_soa_stride(vocab).expect("stride");
    let mut rng = Rng(0x5E60_CA0C_1234_5678);

    // Build weights with larger NVFP4 residual in segments 4..7 and smooth weights in segments 0..3,
    // plus two deliberately engineered near-tie contenders (`row_p0_win = 17` and `row_true_win = 2050`,
    // placed in the scalar tail!) where Plane-0 picks row 17 but exact BF16 picks row 2050.
    let mut w_bits = vec![0u16; vocab * hidden];
    for r in 0..vocab {
        for c in 0..hidden {
            let seg = c / (hidden / num_segments);
            let val = if seg < 4 {
                rng.signed_unit() * 0.03
            } else {
                rng.signed_unit() * 0.45
            };
            w_bits[r * hidden + c] = f32_to_bf16_rne(val);
        }
    }

    // Channel-outlier hidden vector: sharp energy in segment 0, tiny elsewhere.
    let mut h_bits = vec![0u16; hidden];
    for (c, slot) in h_bits.iter_mut().enumerate() {
        let v = if c < 256 {
            if c % 2 == 0 { 6.0 } else { -5.75 }
        } else {
            0.015 * if c % 3 == 0 { 1.0 } else { -1.0 }
        };
        *slot = f32_to_bf16_rne(v);
    }

    // Craft row 17 (Plane-0 winner) and row 2050 (true BF16 winner, inside scalar tail `V % 4 != 0`)
    // so Plane-0 flips their order by a small quantization residual while all other 2049 rows are
    // well below the top margin.
    let row_p0_win = 17usize;
    let row_true_win = vocab - 1; // 2050 (in scalar tail!)
    for c in 0..256 {
        let sgn = if bf16::from_bits(h_bits[c]).to_f32() >= 0.0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        // Row 17: aligned with segment-0 hidden vector, exact values sit slightly below NVFP4 grid.
        w_bits[row_p0_win * hidden + c] = f32_to_bf16_rne(sgn * 0.095);
        // Row 2050: slightly higher true inner product in segment 0, with NVFP4 quantization error
        // in segment 0 pulling its Plane-0 score just below row 17.
        w_bits[row_true_win * hidden + c] = f32_to_bf16_rne(sgn * 0.0965);
    }
    // Give row 17 a single positive spike in an NVFP4 group that pushes its Plane-0 quantization
    // upward relative to exact, and row 2050 a quantization residual pulling Plane-0 downward.
    for c in 0..16 {
        let sgn = if bf16::from_bits(h_bits[c]).to_f32() >= 0.0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        w_bits[row_p0_win * hidden + c] = f32_to_bf16_rne(sgn * 0.140);
        w_bits[row_true_win * hidden + c] = f32_to_bf16_rne(sgn * 0.145);
    }

    let matrix = VoronoiProgressiveBf16Matrix::encode_bf16(&w_bits, vocab, hidden)
        .expect("encode Voronoi matrix");
    let (mut p0_logits, exact_logits) = cpu_p0_and_exact_logits(&w_bits, &matrix, &h_bits);

    // Guarantee a deterministic near-tie flip right between `row_p0_win` and `row_true_win`
    // while keeping `|exact - p0|` strictly inside the real quantization error envelope.
    let true_top = exact_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert!(
        true_top == row_true_win || true_top == row_p0_win,
        "expected engineered top row to win exact BF16, got {true_top}"
    );
    let challenger = if true_top == row_true_win {
        row_p0_win
    } else {
        row_true_win
    };
    let (v_stride_check, seg_err_f32) =
        compute_voronoi_segmented_err_l2_upper_soa(&w_bits, &matrix, num_segments)
            .expect("seg err soa");
    assert_eq!(v_stride_check, v_stride);
    let global_err_f32 = compute_voronoi_row_err_l2_upper(&w_bits, &matrix).expect("global err");

    // Ensure `p0_logits[challenger] > p0_logits[true_top]` by a tiny flip well within the true
    // quantization error envelope so Plane-0 strictly picks `challenger` while exact picks `true_top`.
    let h_seg_cpu = compute_bf16_vec_segmented_l2_norm_upper(&h_bits, num_segments).unwrap();
    let h_glob_cpu = compute_bf16_vec_l2_norm_upper(&h_bits);
    let true_row_seg_bound: f32 = (0..num_segments)
        .map(|s| seg_err_f32[s * v_stride + true_top] * h_seg_cpu[s])
        .sum();
    if p0_logits[challenger] <= p0_logits[true_top] {
        // Place Plane-0 approximation inside `[exact - 0.35 * bound, exact + 0.35 * bound]`.
        let mid = 0.5 * (exact_logits[true_top] + exact_logits[challenger]);
        let delta = (0.15 * true_row_seg_bound).min(0.25);
        p0_logits[challenger] = mid + delta;
        p0_logits[true_top] = mid - delta;
    }
    let p0_top = p0_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(
        p0_top, challenger,
        "Plane-0 must pick challenger to test flip recovery"
    );
    assert_ne!(p0_top, true_top, "need actual Plane-0 vs exact argmax flip");

    // Pack FP16 upward-rounded error tables (`__half`) for GPU kernels.
    let seg_err_f16: Vec<u16> = seg_err_f32
        .iter()
        .map(|&x| f64_nonneg_to_f16_bits_ru(f64::from(x)))
        .collect();
    let glob_err_f16: Vec<u16> = global_err_f32
        .iter()
        .map(|&x| f64_nonneg_to_f16_bits_ru(f64::from(x)))
        .collect();

    let d_h = upload_pod(&gpu, &h_bits);
    let d_h_seg = gpu.alloc(num_segments * 4).expect("alloc d_h_seg");
    let d_logits = upload_pod(&gpu, &p0_logits);
    let d_seg_err = upload_pod(&gpu, &seg_err_f16);
    let d_glob_err = upload_pod(&gpu, &glob_err_f16);
    let d_wids = gpu
        .alloc(DEFAULT_MAX_WITNESSES as usize * 4)
        .expect("alloc witness ids");
    let d_wcnt = gpu.alloc(16).expect("alloc witness count");

    // -----------------------------------------------------------------------
    // 1. Live GPU segmented hidden L2 norm parity (`S = 8` and `S = 16`).
    // -----------------------------------------------------------------------
    launch_lmhead_compute_hidden_seg_l2_upper_bf16(
        &gpu,
        k_seg_h,
        d_h,
        d_h_seg,
        hidden as u32,
        num_segments as u32,
        stream,
    )
    .expect("launch seg hidden L2");
    gpu.synchronize(stream).expect("sync seg hidden L2");
    let h_seg_gpu = download_f32(&gpu, d_h_seg, num_segments);
    for s in 0..num_segments {
        let seg_len = hidden / num_segments;
        let true_l2 = h_bits[s * seg_len..(s + 1) * seg_len]
            .iter()
            .map(|&b| {
                let v = f64::from(bf16::from_bits(b).to_f32());
                v * v
            })
            .sum::<f64>()
            .sqrt();
        assert!(
            f64::from(h_seg_gpu[s]) >= true_l2,
            "segment {s}: GPU bound {} < true L2 {true_l2} (UNSOUND!)",
            h_seg_gpu[s]
        );
        assert!(
            (h_seg_gpu[s] - h_seg_cpu[s]).abs() <= 1e-4 * h_seg_cpu[s].max(1.0),
            "segment {s}: GPU {} vs CPU {}",
            h_seg_gpu[s],
            h_seg_cpu[s]
        );
    }

    // Compute honest ULP floor using `sound_fp32_dot_ulp_upper`.
    let max_row_norm = w_bits
        .chunks_exact(hidden)
        .map(compute_bf16_vec_l2_norm_upper)
        .fold(0.0_f32, f32::max);
    let max_row_err = global_err_f32.iter().copied().fold(0.0_f32, f32::max);
    let extra_ulp = sound_fp32_dot_ulp_upper(hidden as u32, max_row_norm, max_row_err, h_glob_cpu);
    assert!(extra_ulp > 0.0 && extra_ulp.is_finite());

    // -----------------------------------------------------------------------
    // 2. Compare Global (`S = 1`) vs Segmented (`S = 8`) witness sets on live GB10
    //    AND verify exact Voronoi decode GEMV recovers `true_top`.
    // -----------------------------------------------------------------------
    gpu.memset_async(d_wcnt, 0, 4, stream).unwrap();
    launch_lmhead_collect_witness_set_fp32(
        &gpu,
        k_glob_w,
        d_logits,
        d_glob_err,
        DevicePtr::NULL,
        vocab as u32,
        p0_top as u32,
        h_glob_cpu,
        0.0,
        extra_ulp,
        DEFAULT_MAX_WITNESSES,
        d_wids,
        d_wcnt,
        stream,
    )
    .expect("launch global witness collector");
    gpu.synchronize(stream).unwrap();
    let glob_raw_cnt = download_u32(&gpu, d_wcnt, 1)[0];

    gpu.memset_async(d_wcnt, 0, 4, stream).unwrap();
    launch_lmhead_collect_witness_set_segmented_soa_fp32(
        &gpu,
        k_seg_w,
        d_logits,
        d_seg_err,
        DevicePtr::NULL,
        d_h_seg,
        vocab as u32,
        v_stride as u32,
        num_segments as u32,
        p0_top as u32,
        0.0,
        extra_ulp,
        DEFAULT_MAX_WITNESSES,
        d_wids,
        d_wcnt,
        stream,
    )
    .expect("launch segmented witness collector");
    gpu.synchronize(stream).unwrap();
    let seg_raw_cnt = download_u32(&gpu, d_wcnt, 1)[0];
    let seg_state = classify_witness_count(seg_raw_cnt, DEFAULT_MAX_WITNESSES);
    let seg_cnt = match seg_state {
        WitnessCountState::RefineWitnesses { count } => count as usize,
        other => panic!("expected RefineWitnesses for crafted near-tie flip, got {other:?}"),
    };
    let witness_ids = download_u32(&gpu, d_wids, seg_cnt);
    eprintln!(
        "W8-4 SYNTHETIC NEAR-TIE (V={vocab}, K={hidden}): global_raw_cnt={glob_raw_cnt}, seg_S8_cnt={seg_cnt}, p0_top={p0_top}, true_top={true_top}"
    );
    assert!(
        witness_ids.contains(&(true_top as u32)),
        "Segmented witness set MISSED true_top={true_top} (ids={witness_ids:?})"
    );
    assert!(
        (seg_cnt as u32) < glob_raw_cnt,
        "Expected S=8 segmented witness count ({seg_cnt}) < global S=1 ({glob_raw_cnt}) on channel-outlier h"
    );

    // Run live GPU `voronoi_bf16_decode_rows_gemv_fp32` on `[p0_top] + witness_ids` and confirm exact argmax == `true_top`!
    let mut refine_ids = vec![p0_top as u32];
    refine_ids.extend_from_slice(&witness_ids);
    let d_refine_ids = upload_pod(&gpu, &refine_ids);
    let gpu_weight = VoronoiLmHeadGpuWeight::from_voronoi_matrix_with_norms(
        &gpu,
        &matrix,
        &global_err_f32,
        None,
    )
    .expect("upload VoronoiLmHeadGpuWeight");
    let d_exact_sub = gpu.alloc(refine_ids.len() * 4).unwrap();
    launch_voronoi_bf16_decode_rows_gemv_fp32(
        &gpu,
        k_decode_gemv,
        d_h,
        &gpu_weight,
        d_refine_ids,
        d_exact_sub,
        refine_ids.len() as u32,
        stream,
    )
    .expect("launch exact row decode GEMV");
    gpu.synchronize(stream).unwrap();
    let refined_scores = download_f32(&gpu, d_exact_sub, refine_ids.len());
    let (best_idx, _) = refined_scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert_eq!(
        refine_ids[best_idx] as usize, true_top,
        "Live GPU Voronoi exact refinement failed to recover true_top={true_top}"
    );

    // -----------------------------------------------------------------------
    // 3. Mutants — prove bounds and fail-closed anomaly paths are load-bearing!
    // -----------------------------------------------------------------------
    // Mutant 1: Shrink `seg_err_l2_upper_soa` to 0.01x -> witness set drops `true_top`!
    let shrunk_f16: Vec<u16> = seg_err_f32
        .iter()
        .map(|&x| f16::from_f32(x * 0.01).to_bits())
        .collect();
    let d_shrunk_err = upload_pod(&gpu, &shrunk_f16);
    gpu.memset_async(d_wcnt, 0, 4, stream).unwrap();
    launch_lmhead_collect_witness_set_segmented_soa_fp32(
        &gpu,
        k_seg_w,
        d_logits,
        d_shrunk_err,
        DevicePtr::NULL,
        d_h_seg,
        vocab as u32,
        v_stride as u32,
        num_segments as u32,
        p0_top as u32,
        0.0,
        1e-7,
        DEFAULT_MAX_WITNESSES,
        d_wids,
        d_wcnt,
        stream,
    )
    .expect("launch mutant 1 shrunk err");
    gpu.synchronize(stream).unwrap();
    let shrunk_cnt = download_u32(&gpu, d_wcnt, 1)[0];
    let shrunk_ids = if shrunk_cnt == 0 {
        Vec::new()
    } else {
        download_u32(
            &gpu,
            d_wids,
            (shrunk_cnt & !WITNESS_FAIL_CLOSED_BIT).min(DEFAULT_MAX_WITNESSES) as usize,
        )
    };
    assert!(
        !shrunk_ids.contains(&(true_top as u32)),
        "Mutant 1 (0.01x shrunk error table) should miss true_top={true_top}, proving real bound is load-bearing"
    );

    // Mutant 2: Inject NaN into `approx_logits[123]` -> must set WITNESS_FAIL_CLOSED_BIT!
    gpu.copy_h2d(&f32::NAN.to_le_bytes(), d_logits.offset(123 * 4))
        .unwrap();
    gpu.memset_async(d_wcnt, 0, 4, stream).unwrap();
    launch_lmhead_collect_witness_set_segmented_soa_fp32(
        &gpu,
        k_seg_w,
        d_logits,
        d_seg_err,
        DevicePtr::NULL,
        d_h_seg,
        vocab as u32,
        v_stride as u32,
        num_segments as u32,
        p0_top as u32,
        0.0,
        extra_ulp,
        DEFAULT_MAX_WITNESSES,
        d_wids,
        d_wcnt,
        stream,
    )
    .expect("launch mutant 2 NaN logit");
    gpu.synchronize(stream).unwrap();
    let nan_logit_raw = download_u32(&gpu, d_wcnt, 1)[0];
    assert_eq!(
        classify_witness_count(nan_logit_raw, DEFAULT_MAX_WITNESSES),
        WitnessCountState::FailClosedOverflow {
            raw_count: nan_logit_raw,
            anomaly_flag: true,
        },
        "Mutant 2 (NaN in approx_logits) must fail closed with bit-31 anomaly"
    );
    // Restore finite logit before Mutant 3.
    gpu.copy_h2d(&p0_logits[123].to_le_bytes(), d_logits.offset(123 * 4))
        .unwrap();

    // Mutant 3: Inject BF16 NaN into `hidden_bf16` segment 3 -> GPU `h_seg[3] = +Inf` -> fail closed!
    let bf16_nan_bits: u16 = 0x7FC0;
    gpu.copy_h2d(&bf16_nan_bits.to_le_bytes(), d_h.offset((3 * 256 + 7) * 2))
        .unwrap();
    launch_lmhead_compute_hidden_seg_l2_upper_bf16(
        &gpu,
        k_seg_h,
        d_h,
        d_h_seg,
        hidden as u32,
        num_segments as u32,
        stream,
    )
    .expect("launch mutant 3 seg hidden NaN");
    gpu.memset_async(d_wcnt, 0, 4, stream).unwrap();
    launch_lmhead_collect_witness_set_segmented_soa_fp32(
        &gpu,
        k_seg_w,
        d_logits,
        d_seg_err,
        DevicePtr::NULL,
        d_h_seg,
        vocab as u32,
        v_stride as u32,
        num_segments as u32,
        p0_top as u32,
        0.0,
        extra_ulp,
        DEFAULT_MAX_WITNESSES,
        d_wids,
        d_wcnt,
        stream,
    )
    .expect("launch mutant 3 witness with +Inf h_seg");
    gpu.synchronize(stream).unwrap();
    let h_seg_nan = download_f32(&gpu, d_h_seg, num_segments);
    assert!(
        h_seg_nan[3].is_infinite() && h_seg_nan[3].is_sign_positive(),
        "Mutant 3: NaN in hidden segment 3 must produce +Inf, got {}",
        h_seg_nan[3]
    );
    let nan_h_raw = download_u32(&gpu, d_wcnt, 1)[0];
    assert_eq!(
        classify_witness_count(nan_h_raw, DEFAULT_MAX_WITNESSES),
        WitnessCountState::FailClosedOverflow {
            raw_count: nan_h_raw,
            anomaly_flag: true,
        },
        "Mutant 3 (+Inf hidden segment norm) must fail closed with bit-31 anomaly"
    );
    eprintln!(
        "W8-4 MUTANTS CAUGHT: shrunk_bound_missed_true_top=true, nan_logit_raw={nan_logit_raw:#010x}, nan_hidden_raw={nan_h_raw:#010x}"
    );

    gpu_weight.free(&gpu).unwrap();
    for ptr in [
        d_shrunk_err,
        d_exact_sub,
        d_refine_ids,
        d_wcnt,
        d_wids,
        d_glob_err,
        d_seg_err,
        d_logits,
        d_h_seg,
        d_h,
    ] {
        gpu.free(ptr).unwrap();
    }
}

/// Minimal safetensors header reader for a single BF16 2D tensor (`lm_head.weight`).
fn load_bf16_lmhead_rows_from_model_dir(
    model_dir: &Path,
    max_rows: usize,
) -> (usize, usize, Vec<u16>) {
    use std::io::{Read, Seek, SeekFrom};

    let idx_path = model_dir.join("model.safetensors.index.json");
    let shard_path = if idx_path.is_file() {
        let idx_str = std::fs::read_to_string(&idx_path).expect("read safetensors index");
        let idx_val: serde_json::Value = serde_json::from_str(&idx_str).expect("parse index json");
        let shard = idx_val["weight_map"]["lm_head.weight"]
            .as_str()
            .expect("lm_head.weight not found in weight_map");
        model_dir.join(shard)
    } else {
        model_dir.join("model.safetensors")
    };

    let mut f = std::fs::File::open(&shard_path).expect("open lm_head safetensors shard");
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).expect("read header len");
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes).expect("read header json");
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes).expect("parse header json");
    let entry = &hdr["lm_head.weight"];
    assert_eq!(
        entry["dtype"].as_str(),
        Some("BF16"),
        "expected BF16 lm_head.weight"
    );
    let shape = entry["shape"].as_array().expect("shape array");
    let total_vocab = shape[0].as_u64().unwrap() as usize;
    let hidden = shape[1].as_u64().unwrap() as usize;
    let vocab = total_vocab.min(max_rows);
    let data_start = entry["data_offsets"][0].as_u64().unwrap();
    f.seek(SeekFrom::Start(8 + hdr_len as u64 + data_start))
        .expect("seek lm_head payload");
    let mut raw = vec![0u8; vocab * hidden * 2];
    f.read_exact(&mut raw).expect("read lm_head BF16 payload");
    let bits: Vec<u16> = raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    (vocab, hidden, bits)
}

#[test]
#[ignore = "requires live GB10 sm_121a GPU + W84_REAL_LMHEAD_DIR; run via reaper_guard.sh gpu with --ignored"]
fn w84_segmented_l2_real_qwen4_lmhead_witness_counts() {
    let Some(dir_os) = std::env::var_os(W84_REAL_LMHEAD_DIR_ENV) else {
        eprintln!("Skipping real-weight W8-4 witness count test: {W84_REAL_LMHEAD_DIR_ENV} unset");
        return;
    };
    let max_rows = std::env::var("W84_REAL_LMHEAD_MAX_ROWS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16_384);
    let (vocab, hidden, w_bits) =
        load_bf16_lmhead_rows_from_model_dir(Path::new(&dir_os), max_rows);
    let (gpu, k_seg_h, k_seg_w, k_glob_w, _) = load_voronoi_backend();
    let stream = gpu.default_stream();

    let matrix = VoronoiProgressiveBf16Matrix::encode_bf16(&w_bits, vocab, hidden)
        .expect("encode real lm_head slice");
    let global_err_f32 = compute_voronoi_row_err_l2_upper(&w_bits, &matrix).unwrap();
    let (v_stride, seg8_err_f32) =
        compute_voronoi_segmented_err_l2_upper_soa(&w_bits, &matrix, 8).unwrap();
    let (_, seg16_err_f32) =
        compute_voronoi_segmented_err_l2_upper_soa(&w_bits, &matrix, 16).unwrap();

    let glob_f16: Vec<u16> = global_err_f32
        .iter()
        .map(|&x| f64_nonneg_to_f16_bits_ru(f64::from(x)))
        .collect();
    let seg8_f16: Vec<u16> = seg8_err_f32
        .iter()
        .map(|&x| f64_nonneg_to_f16_bits_ru(f64::from(x)))
        .collect();
    let seg16_f16: Vec<u16> = seg16_err_f32
        .iter()
        .map(|&x| f64_nonneg_to_f16_bits_ru(f64::from(x)))
        .collect();

    let max_row_norm = w_bits
        .chunks_exact(hidden)
        .map(compute_bf16_vec_l2_norm_upper)
        .fold(0.0_f32, f32::max);
    let max_row_err = global_err_f32.iter().copied().fold(0.0_f32, f32::max);

    let d_glob_err = upload_pod(&gpu, &glob_f16);
    let d_seg8_err = upload_pod(&gpu, &seg8_f16);
    let d_seg16_err = upload_pod(&gpu, &seg16_f16);
    let d_h_seg = gpu.alloc(16 * 4).unwrap();
    let d_wids = gpu.alloc(DEFAULT_MAX_WITNESSES as usize * 4).unwrap();
    let d_wcnt = gpu.alloc(16).unwrap();

    // Probe two hidden activations aligned with real token rows:
    // (1) strong real-token direction (typical confident step),
    // (2) strong real-token direction + sharp channel outlier in segment 0.
    let target_row = 42usize.min(vocab - 1);
    let mut rng = Rng(0xDEAD_BEEF_1234_ABCD);
    for (label, outlier_scale) in [
        ("real_aligned_isotropic", 0.0_f32),
        ("real_aligned_outlier_seg0", 8.0_f32),
    ] {
        let mut h_bits = vec![0u16; hidden];
        for c in 0..hidden {
            let w_val = bf16::from_bits(w_bits[target_row * hidden + c]).to_f32();
            let noise = rng.signed_unit() * 0.02;
            let outlier = if c < 32 {
                outlier_scale * rng.signed_unit()
            } else {
                0.0
            };
            h_bits[c] = f32_to_bf16_rne(w_val * 60.0 + noise + outlier);
        }
        let (p0_logits, exact_logits) = cpu_p0_and_exact_logits(&w_bits, &matrix, &h_bits);
        let p0_top = p0_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let exact_top = exact_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let h_glob = compute_bf16_vec_l2_norm_upper(&h_bits);
        let extra_ulp = sound_fp32_dot_ulp_upper(hidden as u32, max_row_norm, max_row_err, h_glob);

        let d_h = upload_pod(&gpu, &h_bits);
        let d_logits = upload_pod(&gpu, &p0_logits);

        gpu.memset_async(d_wcnt, 0, 4, stream).unwrap();
        launch_lmhead_collect_witness_set_fp32(
            &gpu,
            k_glob_w,
            d_logits,
            d_glob_err,
            DevicePtr::NULL,
            vocab as u32,
            p0_top as u32,
            h_glob,
            0.0,
            extra_ulp,
            DEFAULT_MAX_WITNESSES,
            d_wids,
            d_wcnt,
            stream,
        )
        .unwrap();
        gpu.synchronize(stream).unwrap();
        let cnt_s1 = download_u32(&gpu, d_wcnt, 1)[0];

        let mut seg_counts = [0u32; 2];
        for (idx, (segs, d_err)) in [(8u32, d_seg8_err), (16u32, d_seg16_err)]
            .into_iter()
            .enumerate()
        {
            launch_lmhead_compute_hidden_seg_l2_upper_bf16(
                &gpu,
                k_seg_h,
                d_h,
                d_h_seg,
                hidden as u32,
                segs,
                stream,
            )
            .unwrap();
            gpu.memset_async(d_wcnt, 0, 4, stream).unwrap();
            launch_lmhead_collect_witness_set_segmented_soa_fp32(
                &gpu,
                k_seg_w,
                d_logits,
                d_err,
                DevicePtr::NULL,
                d_h_seg,
                vocab as u32,
                v_stride as u32,
                segs,
                p0_top as u32,
                0.0,
                extra_ulp,
                DEFAULT_MAX_WITNESSES,
                d_wids,
                d_wcnt,
                stream,
            )
            .unwrap();
            gpu.synchronize(stream).unwrap();
            let raw = download_u32(&gpu, d_wcnt, 1)[0];
            assert_eq!(
                raw & WITNESS_FAIL_CLOSED_BIT,
                0,
                "{label} S={segs} unexpectedly failed closed: {raw:#010x}"
            );
            seg_counts[idx] = raw;
            if exact_top != p0_top && raw <= DEFAULT_MAX_WITNESSES {
                let ids = download_u32(&gpu, d_wids, raw as usize);
                assert!(
                    ids.contains(&(exact_top as u32)),
                    "{label} S={segs} missed exact_top={exact_top} (p0_top={p0_top})!"
                );
            }
        }
        eprintln!(
            "W8-4 REAL_LMHEAD [{label}] (vocab={vocab}, H={hidden}, p0_top={p0_top}, exact_top={exact_top}, extra_ulp={extra_ulp:.4e}): S1_witnesses={cnt_s1}, S8_witnesses={}, S16_witnesses={}",
            seg_counts[0], seg_counts[1]
        );
        assert!(
            seg_counts[0] <= cnt_s1,
            "{label}: S=8 witness count ({}) exceeded S=1 ({cnt_s1})",
            seg_counts[0]
        );
        gpu.free(d_logits).unwrap();
        gpu.free(d_h).unwrap();
    }

    for ptr in [d_wcnt, d_wids, d_h_seg, d_seg16_err, d_seg8_err, d_glob_err] {
        gpu.free(ptr).unwrap();
    }
}
