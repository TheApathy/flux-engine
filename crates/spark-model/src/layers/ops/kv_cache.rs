// SPDX-License-Identifier: AGPL-3.0-only

//! Auto-extracted from `ops.rs` during refactor wave 4a.

#![allow(unused_imports)]

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use crate::layers::moe;
use crate::weight_map::{DenseWeight, Fp8DenseWeight, Fp8Weight, QuantizedWeight};

use super::*;

/// Fill paged-KV slot mappings on-device from a persistent block table.
///
/// Kernel: `fill_slots_from_block_table(slots, block_table, start_pos, count, block_size)`
/// Grid: (ceil(count/256), 1, 1)  Block: (256, 1, 1)
pub fn fill_slots_from_block_table(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    slots: DevicePtr,
    block_table: DevicePtr,
    start_pos: u32,
    count: u32,
    block_size: u32,
    stream: u64,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(count, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(slots)
        .arg_ptr(block_table)
        .arg_u32(start_pos)
        .arg_u32(count)
        .arg_u32(block_size)
        .launch(stream)
}

// ── KV cache ───────────────────────────────────────────────────────

/// Write K/V to paged BF16 cache using `slot_mapping` (direct copy, no quantization).
///
/// Kernel: `reshape_and_cache_flash(key, value, k_cache, v_cache,
///          slot_mapping, num_kv_heads, head_dim, block_size,
///          key_stride, value_stride)`
/// Grid: (num_tokens, 1, 1)  Block: (256, 1, 1)
///
/// `slot_mapping` is a device pointer to `i64[num_tokens]`.
#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    key: DevicePtr,
    value: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    slot_mapping: DevicePtr,
    num_tokens: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    key_stride: u32,
    value_stride: u32,
    _cache_stride: u64,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([num_tokens, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(key)
        .arg_ptr(value)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(slot_mapping)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .launch(stream)
}

/// Write K/V to paged Bf16K + Turbo3V (TurboQuant+ safer-asym) cache.
///
/// K is written as raw BF16 (NHD contiguous), V as 3-bit Lloyd-Max + FP8
/// per-group scale with matched-norm correction. K and V pools have separate
/// strides because K is 2 b/elem and V is ~0.5 b/elem + scale.
///
/// Kernel: `reshape_and_cache_flash_bf16k_turbo3v(key, value, k_cache, v_cache,
///          slot_mapping, num_kv_heads, head_dim, block_size,
///          key_stride, value_stride, k_block_stride_bytes,
///          v_block_stride_bytes, v_data_section_bytes)`
/// Grid: (num_tokens, 1, 1)  Block: (256, 1, 1)
#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_bf16k_turbo3v(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    key: DevicePtr,
    value: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    slot_mapping: DevicePtr,
    num_tokens: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    key_stride: u32,
    value_stride: u32,
    k_block_stride_bytes: u64,
    v_block_stride_bytes: u64,
    v_data_section_bytes: u64,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([num_tokens, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(key)
        .arg_ptr(value)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(slot_mapping)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .arg_u64(k_block_stride_bytes)
        .arg_u64(v_block_stride_bytes)
        .arg_u64(v_data_section_bytes)
        .launch(stream)
}

/// Paged decode attention for Bf16K + Turbo3V asymmetric KV cache.
///
/// K is read as BF16 NHD (vector loads), V as 3-bit Lloyd-Max packed bytes
/// with FP8 per-group scale (sparse V on batched AND remainder paths).
///
/// Kernel: `paged_decode_attn_bf16k_turbo3v(Q, K_cache, V_cache, O,
///          block_tables, seq_lens, max_blocks_per_seq, num_q_heads,
///          num_kv_heads, head_dim, block_size, inv_sqrt_d, q_stride,
///          v_block_stride_bytes, v_data_section_bytes, sliding_window)`
/// Grid: (num_q_heads, num_seqs, 1)  Block: (256, 1, 1)
#[allow(clippy::too_many_arguments)]
pub fn paged_decode_attn_bf16k_turbo3v(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    output: DevicePtr,
    block_tables: DevicePtr,
    seq_lens: DevicePtr,
    max_blocks_per_seq: u32,
    num_seqs: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    inv_sqrt_d: f32,
    q_stride: u32,
    v_block_stride_bytes: u64,
    v_data_section_bytes: u64,
    sliding_window: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([num_q_heads, num_seqs, 1])
        .block([256, 1, 1])
        .arg_ptr(q)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(output)
        .arg_ptr(block_tables)
        .arg_ptr(seq_lens)
        .arg_u32(max_blocks_per_seq)
        .arg_u32(num_q_heads)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_f32(inv_sqrt_d)
        .arg_u32(q_stride)
        .arg_u64(v_block_stride_bytes)
        .arg_u64(v_data_section_bytes)
        .arg_u32(sliding_window)
        .launch(stream)
}

/// Write K/V to paged Bf16K + Turbo4V (TurboQuant+ safer-asym) cache.
///
/// K written as raw BF16 NHD, V as 4-bit Lloyd-Max + FP8 per-group scale with
/// matched-norm correction. K and V pools have separate strides.
#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_bf16k_turbo4v(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    key: DevicePtr,
    value: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    slot_mapping: DevicePtr,
    num_tokens: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    key_stride: u32,
    value_stride: u32,
    k_block_stride_bytes: u64,
    v_block_stride_bytes: u64,
    v_data_section_bytes: u64,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([num_tokens, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(key)
        .arg_ptr(value)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(slot_mapping)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .arg_u64(k_block_stride_bytes)
        .arg_u64(v_block_stride_bytes)
        .arg_u64(v_data_section_bytes)
        .launch(stream)
}

/// Write K/V to paged Bf16K + Turbo2V (TurboQuant+ safer-asym) cache (6.4x V comp).
#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_bf16k_turbo2v(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    key: DevicePtr,
    value: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    slot_mapping: DevicePtr,
    num_tokens: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    key_stride: u32,
    value_stride: u32,
    k_block_stride_bytes: u64,
    v_block_stride_bytes: u64,
    v_data_section_bytes: u64,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([num_tokens, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(key)
        .arg_ptr(value)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(slot_mapping)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .arg_u64(k_block_stride_bytes)
        .arg_u64(v_block_stride_bytes)
        .arg_u64(v_data_section_bytes)
        .launch(stream)
}

/// Paged decode attention for Bf16K + Turbo4V asymmetric KV cache.
///
/// K read as BF16 NHD, V as 4-bit Lloyd-Max packed bytes + FP8 per-group scale
/// (sparse V on batched + remainder paths).
#[allow(clippy::too_many_arguments)]
pub fn paged_decode_attn_bf16k_turbo4v(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    output: DevicePtr,
    block_tables: DevicePtr,
    seq_lens: DevicePtr,
    max_blocks_per_seq: u32,
    num_seqs: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    inv_sqrt_d: f32,
    q_stride: u32,
    v_block_stride_bytes: u64,
    v_data_section_bytes: u64,
    sliding_window: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([num_q_heads, num_seqs, 1])
        .block([256, 1, 1])
        .arg_ptr(q)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(output)
        .arg_ptr(block_tables)
        .arg_ptr(seq_lens)
        .arg_u32(max_blocks_per_seq)
        .arg_u32(num_q_heads)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_f32(inv_sqrt_d)
        .arg_u32(q_stride)
        .arg_u64(v_block_stride_bytes)
        .arg_u64(v_data_section_bytes)
        .arg_u32(sliding_window)
        .launch(stream)
}

/// Paged decode attention for Bf16K + Turbo2V asymmetric KV cache (6.4x V comp).
#[allow(clippy::too_many_arguments)]
pub fn paged_decode_attn_bf16k_turbo2v(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    output: DevicePtr,
    block_tables: DevicePtr,
    seq_lens: DevicePtr,
    max_blocks_per_seq: u32,
    num_seqs: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    inv_sqrt_d: f32,
    q_stride: u32,
    v_block_stride_bytes: u64,
    v_data_section_bytes: u64,
    sliding_window: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([num_q_heads, num_seqs, 1])
        .block([256, 1, 1])
        .arg_ptr(q)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(output)
        .arg_ptr(block_tables)
        .arg_ptr(seq_lens)
        .arg_u32(max_blocks_per_seq)
        .arg_u32(num_q_heads)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_f32(inv_sqrt_d)
        .arg_u32(q_stride)
        .arg_u64(v_block_stride_bytes)
        .arg_u64(v_data_section_bytes)
        .arg_u32(sliding_window)
        .launch(stream)
}

/// Write K/V to paged FP8 cache using `slot_mapping`.
///
/// Kernel: `reshape_and_cache_flash_fp8(key, value, k_cache, v_cache,
///          slot_mapping, num_kv_heads, head_dim, block_size,
///          k_scale, v_scale, key_stride, value_stride, cache_stride)`
/// Grid: (num_tokens, 1, 1)  Block: (256, 1, 1)
///
/// `slot_mapping` is a device pointer to `i64[num_tokens]`.
/// `k_cache`/`v_cache` are the full pool base pointers.
/// `cache_stride` is in elements (block_size * num_kv_heads * head_dim).
pub fn reshape_and_cache_fp8(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    key: DevicePtr,
    value: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    slot_mapping: DevicePtr,
    num_tokens: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    k_scale: f32,
    v_scale: f32,
    key_stride: u32,
    value_stride: u32,
    cache_stride: u64,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([num_tokens, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(key)
        .arg_ptr(value)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(slot_mapping)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_f32(k_scale)
        .arg_f32(v_scale)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .arg_u64(cache_stride)
        .launch(stream)
}

/// MLA batched GEMV: output[head, n] = sum_k(weight[head, n, k] * input[head, k])
/// Replaces 32 sequential dense_gemv calls with a single kernel launch.
pub fn mla_batched_gemv(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    input: DevicePtr,
    weight: DevicePtr,
    output: DevicePtr,
    n_out: u32,
    k: u32,
    num_heads: u32,
    input_stride: u32,
    output_stride: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(n_out, 8), num_heads, 1]) // N_PER_BLOCK*2=8
        .block([256, 1, 1])
        .arg_ptr(input)
        .arg_ptr(weight)
        .arg_ptr(output)
        .arg_u32(n_out)
        .arg_u32(k)
        .arg_u32(input_stride)
        .arg_u32(output_stride)
        .launch(stream)
}

/// Batched V extraction for N-token MLA prefill.
/// For each (token, head): output[token, head, :] = W_UV[head] @ input[token, head, 0..k]
/// where input has input_head_stride elements per head (only first k are used).
///
/// Grid: (ceil(n_out/8), num_heads, n_tokens)  Block: (256, 1, 1)
#[allow(clippy::too_many_arguments)]
pub fn mla_v_extract_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    input: DevicePtr,
    weight: DevicePtr,
    output: DevicePtr,
    n_out: u32,
    k: u32,
    num_heads: u32,
    input_head_stride: u32,
    output_head_stride: u32,
    n_tokens: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(n_out, 8), num_heads, n_tokens])
        .block([256, 1, 1])
        .arg_ptr(input)
        .arg_ptr(weight)
        .arg_ptr(output)
        .arg_u32(n_out)
        .arg_u32(k)
        .arg_u32(num_heads)
        .arg_u32(input_head_stride)
        .arg_u32(output_head_stride)
        .launch(stream)
}

/// MLA Q_rope scatter: copy rope portion from q_full to strided q_absorbed_buf. 1 kernel replaces 32 D2D copies.
#[allow(clippy::too_many_arguments)]
pub fn mla_q_rope_scatter(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q_full: DevicePtr,
    q_absorbed_buf: DevicePtr,
    q_rope_contiguous: DevicePtr,
    nq: u32,
    hd: u32,
    nope: u32,
    rope: u32,
    kv_lora: u32,
    mla_cache_dim: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(q_full)
        .arg_ptr(q_absorbed_buf)
        .arg_ptr(q_rope_contiguous)
        .arg_u32(nq)
        .arg_u32(hd)
        .arg_u32(nope)
        .arg_u32(rope)
        .arg_u32(kv_lora)
        .arg_u32(mla_cache_dim)
        .launch(stream)
}

/// MLA Q_rope writeback: scatter RoPE'd rope portions to strided layout. 1 kernel replaces 32 D2D copies.
pub fn mla_q_rope_writeback(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q_rope_direct: DevicePtr,
    q_absorbed_buf: DevicePtr,
    nq: u32,
    rope: u32,
    kv_lora: u32,
    mla_cache_dim: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(q_rope_direct)
        .arg_ptr(q_absorbed_buf)
        .arg_u32(nq)
        .arg_u32(rope)
        .arg_u32(kv_lora)
        .arg_u32(mla_cache_dim)
        .launch(stream)
}

/// MLA cache assembly: fuse [kv_latent|k_rope]→K and [kv_latent|zeros]→V into 1 kernel.
pub fn mla_cache_assemble(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    kv_latent: DevicePtr,
    k_rope: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    kv_lora: u32,
    rope: u32,
    mla_cache_dim: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([1, 1, 1])
        .block([mla_cache_dim.max(256), 1, 1])
        .arg_ptr(kv_latent)
        .arg_ptr(k_rope)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_u32(kv_lora)
        .arg_u32(rope)
        .arg_u32(mla_cache_dim)
        .launch(stream)
}

/// Multi-sequence head-parallel BF16 KV cache write (`grid = (num_seqs, num_kv_heads)`).
///
/// Bit-exact with `num_seqs` launches of [`reshape_and_cache`].
///
/// Kernel: `reshape_and_cache_flash_multi_seq`
#[expect(
    clippy::too_many_arguments,
    reason = "matches reshape_and_cache_flash_multi_seq CUDA kernel ABI"
)]
pub fn reshape_and_cache_multi_seq(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    key: DevicePtr,
    value: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    slot_mapping: DevicePtr,
    num_seqs: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    key_stride: u32,
    value_stride: u32,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        num_seqs > 0 && num_kv_heads > 0,
        "reshape_and_cache_multi_seq requires positive num_seqs and num_kv_heads"
    );
    KernelLaunch::new(gpu, kernel)
        .grid([num_seqs, num_kv_heads, 1])
        .block([64, 1, 1])
        .arg_ptr(key)
        .arg_ptr(value)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(slot_mapping)
        .arg_u32(num_seqs)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .launch(stream)
}

/// Multi-sequence head-parallel FP8 E4M3 KV cache write (`grid = (num_seqs, num_kv_heads)`).
///
/// Bit-exact with `num_seqs` launches of [`reshape_and_cache_fp8`].
///
/// Kernel: `reshape_and_cache_flash_fp8_multi_seq`
#[expect(
    clippy::too_many_arguments,
    reason = "matches reshape_and_cache_flash_fp8_multi_seq CUDA kernel ABI"
)]
pub fn reshape_and_cache_fp8_multi_seq(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    key: DevicePtr,
    value: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    slot_mapping: DevicePtr,
    num_seqs: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    k_scale: f32,
    v_scale: f32,
    key_stride: u32,
    value_stride: u32,
    cache_stride: u64,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        num_seqs > 0 && num_kv_heads > 0,
        "reshape_and_cache_fp8_multi_seq requires positive num_seqs and num_kv_heads"
    );
    KernelLaunch::new(gpu, kernel)
        .grid([num_seqs, num_kv_heads, 1])
        .block([128, 1, 1])
        .arg_ptr(key)
        .arg_ptr(value)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(slot_mapping)
        .arg_u32(num_seqs)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_f32(k_scale)
        .arg_f32(v_scale)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .arg_u64(cache_stride)
        .launch(stream)
}

/// Multi-sequence head-parallel NVFP4 E2M1 KV cache write (`grid = (num_seqs, num_kv_heads)`).
///
/// Bit-exact with `num_seqs` launches of `reshape_and_cache_nvfp4`.
///
/// Kernel: `reshape_and_cache_flash_nvfp4_multi_seq`
#[expect(
    clippy::too_many_arguments,
    reason = "matches reshape_and_cache_flash_nvfp4_multi_seq CUDA kernel ABI"
)]
pub fn reshape_and_cache_nvfp4_multi_seq(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    key: DevicePtr,
    value: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    slot_mapping: DevicePtr,
    num_seqs: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    key_stride: u32,
    value_stride: u32,
    block_stride_bytes: u64,
    data_section_bytes: u64,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        num_seqs > 0 && num_kv_heads > 0,
        "reshape_and_cache_nvfp4_multi_seq requires positive num_seqs and num_kv_heads"
    );
    KernelLaunch::new(gpu, kernel)
        .grid([num_seqs, num_kv_heads, 1])
        .block([32, 1, 1])
        .arg_ptr(key)
        .arg_ptr(value)
        .arg_ptr(k_cache)
        .arg_ptr(v_cache)
        .arg_ptr(slot_mapping)
        .arg_u32(num_seqs)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(block_size)
        .arg_u32(key_stride)
        .arg_u32(value_stride)
        .arg_u64(block_stride_bytes)
        .arg_u64(data_section_bytes)
        .launch(stream)
}

/// Single-launch Q/K/V scratch scatter + optional Q/Gate deinterleave into `qkv_buf`.
///
/// Replaces `3 * num_seqs` D2D copies + `num_seqs` `deinterleave_qg` launches.
///
/// Kernel: `strided_copy_rows::scatter_qkv_multi_seq`
#[expect(
    clippy::too_many_arguments,
    reason = "matches scatter_qkv_multi_seq CUDA kernel ABI"
)]
pub fn scatter_qkv_multi_seq(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q_src: DevicePtr,
    k_src: DevicePtr,
    v_src: DevicePtr,
    qkv_dst: DevicePtr,
    num_seqs: u32,
    q_proj_dim: u32,
    kv_dim: u32,
    dst_stride_bf16: u32,
    num_q_heads: u32,
    head_dim: u32,
    gated: bool,
    stream: u64,
) -> Result<()> {
    let total = q_proj_dim + 2 * kv_dim;
    anyhow::ensure!(
        num_seqs > 0 && total > 0 && dst_stride_bf16 >= total,
        "scatter_qkv_multi_seq invalid geometry: num_seqs={num_seqs} total={total} stride={dst_stride_bf16}"
    );
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(total, 256), num_seqs, 1])
        .block([256, 1, 1])
        .arg_ptr(q_src)
        .arg_ptr(k_src)
        .arg_ptr(v_src)
        .arg_ptr(qkv_dst)
        .arg_u32(num_seqs)
        .arg_u32(q_proj_dim)
        .arg_u32(kv_dim)
        .arg_u32(dst_stride_bf16)
        .arg_u32(num_q_heads)
        .arg_u32(head_dim)
        .arg_u32(u32::from(gated))
        .launch(stream)
}

/// Quantize contiguous BF16 KV vectors (`[num_vecs, head_dim]`) into `wht_int4`
/// packets (`[num_vecs, head_dim / 2 + 4]` bytes) using zero-SMEM warp shuffles.
///
/// Matches `wht_int4_quantize_bf16` in `kernels/gb10/common/wht_int4_kv_sm120.cu`.
pub fn wht_int4_quantize_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    input_bf16: DevicePtr,
    output_packets: DevicePtr,
    num_vecs: u32,
    head_dim: u32,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        spark_runtime::wht_int4::supports_dim(head_dim as usize),
        "wht_int4_quantize_bf16 unsupported head_dim={head_dim}"
    );
    if num_vecs == 0 {
        return Ok(());
    }
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_vecs, 8), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(input_bf16)
        .arg_ptr(output_packets)
        .arg_u32(num_vecs)
        .arg_u32(head_dim)
        .launch(stream)
}

/// Dequantize `wht_int4` packets (`[num_vecs, head_dim / 2 + 4]` bytes) back into
/// contiguous BF16 KV vectors (`[num_vecs, head_dim]`) using zero-SMEM warp shuffles.
///
/// Matches `wht_int4_dequantize_bf16` in `kernels/gb10/common/wht_int4_kv_sm120.cu`.
pub fn wht_int4_dequantize_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    input_packets: DevicePtr,
    output_bf16: DevicePtr,
    num_vecs: u32,
    head_dim: u32,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        spark_runtime::wht_int4::supports_dim(head_dim as usize),
        "wht_int4_dequantize_bf16 unsupported head_dim={head_dim}"
    );
    if num_vecs == 0 {
        return Ok(());
    }
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(num_vecs, 8), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(input_packets)
        .arg_ptr(output_bf16)
        .arg_u32(num_vecs)
        .arg_u32(head_dim)
        .launch(stream)
}

// ── Batched prefill variants (N tokens) ──
