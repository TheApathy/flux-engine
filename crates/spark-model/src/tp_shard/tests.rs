// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

/// Validate the slice-offset math without exercising the GPU.
#[test]
fn column_parallel_offsets() {
    // Out=4096, in=3072, BF16, tp=4, rank=2.
    // local_out = 1024; row_bytes = 6144; local_bytes = 6_291_456;
    // src_offset = 2 * 1024 * 6144 = 12_582_912.
    let out_dim = 4096usize;
    let in_dim = 3072usize;
    let tp_size = 4usize;
    let tp_rank = 2usize;
    let local_out = out_dim / tp_size;
    let row_bytes = in_dim * BF16_BYTES;
    let local_bytes = local_out * row_bytes;
    let src_offset = tp_rank * local_out * row_bytes;
    assert_eq!(local_out, 1024);
    assert_eq!(row_bytes, 6144);
    assert_eq!(local_bytes, 6_291_456);
    assert_eq!(src_offset, 12_582_912);
}

#[test]
fn row_parallel_offsets() {
    // Out=3072, in=4096, BF16, tp=2, rank=1.
    // local_in = 2048; local_row_bytes = 4096;
    // col_offset_bytes = 1 * 4096 = 4096.
    // For row 0: src_off = 0*8192 + 4096 = 4096; dst_off = 0.
    let _out_dim = 3072usize;
    let in_dim = 4096usize;
    let tp_size = 2usize;
    let tp_rank = 1usize;
    let local_in = in_dim / tp_size;
    let local_row_bytes = local_in * BF16_BYTES;
    let src_row_bytes = in_dim * BF16_BYTES;
    let col_offset_bytes = tp_rank * local_row_bytes;
    assert_eq!(local_in, 2048);
    assert_eq!(local_row_bytes, 4096);
    assert_eq!(src_row_bytes, 8192);
    assert_eq!(col_offset_bytes, 4096);

    // Row 5: src_off = 5*8192 + 4096 = 45_056; dst_off = 5*4096 = 20_480.
    let r = 5usize;
    assert_eq!(r * src_row_bytes + col_offset_bytes, 45_056);
    assert_eq!(r * local_row_bytes, 20_480);
}

#[test]
fn divisibility_check() {
    // The non-divisible cases are caught by `ensure!` at runtime, not at
    // compile time — verify the math fails the precondition.
    let out_dim = 4097usize;
    let tp_size = 4usize;
    assert_ne!(out_dim % tp_size, 0);
}

#[test]
fn rejects_zero_tp_size_oob_rank_overflow_and_indivisible_moe_dims() {
    use crate::weight_map::{Fp8Weight, QuantizedWeight};
    use spark_runtime::gpu::mock::MockGpuBackend;

    let gpu = MockGpuBackend::new();
    let ptr = gpu.alloc(64).unwrap();

    // tp_size == 0 or tp_rank >= tp_size must fail before the tp_size == 1 fast path.
    assert!(shard_dense_bf16(ptr, 4, 4, TpShardKind::ColumnParallel, 0, 0, &gpu).is_err());
    assert!(shard_dense_bf16(ptr, 4, 4, TpShardKind::Replicated, 7, 1, &gpu).is_err());
    assert!(shard_dense_1d_bf16(ptr, 4, 0, 0, &gpu).is_err());
    assert!(shard_dense_1d_bf16(ptr, 4, 1, 1, &gpu).is_err());

    let q = QuantizedWeight {
        weight: ptr,
        weight_scale: ptr,
        weight_scale_2: 1.0,
        input_scale: DevicePtr::NULL,
    };
    assert!(shard_quantized_nvfp4(&q, 4, 32, TpShardKind::ColumnParallel, 0, 0, 16, &gpu).is_err());
    assert!(shard_quantized_nvfp4(&q, 4, 32, TpShardKind::Replicated, 2, 1, 16, &gpu).is_err());
    assert!(shard_quantized_nvfp4(&q, 4, 32, TpShardKind::Replicated, 0, 1, 0, &gpu).is_err());

    let f = Fp8Weight {
        weight: ptr,
        row_scale: ptr,
        n: 128,
        k: 128,
    };
    assert!(shard_fp8_block_scaled(&f, TpShardKind::ColumnParallel, 0, 0, 128, &gpu).is_err());
    assert!(shard_fp8_block_scaled(&f, TpShardKind::Replicated, 1, 1, 128, &gpu).is_err());
    assert!(shard_fp8_block_scaled(&f, TpShardKind::Replicated, 0, 1, 0, &gpu).is_err());

    // Overflowing `in_dim * BF16_BYTES` must fail cleanly instead of wrapping.
    assert!(
        shard_dense_bf16(
            ptr,
            4,
            1usize << 63,
            TpShardKind::ColumnParallel,
            0,
            2,
            &gpu
        )
        .is_err()
    );

    // TpMoeDims::from_config rejects non-divisible moe_intermediate_size.
    let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
    cfg.tp_world_size = 2;
    cfg.tp_rank = 0;
    cfg.moe_intermediate_size = 1;
    assert!(TpMoeDims::from_config(&cfg).is_err());
    cfg.moe_intermediate_size = 128;
    let ok = TpMoeDims::from_config(&cfg).unwrap();
    assert_eq!(ok.local_inter, 64);

    gpu.free(ptr).unwrap();
}

#[test]
fn quant_shard_rolls_back_weight_allocation_on_scale_alloc_failure() {
    use crate::weight_map::{Fp8Weight, QuantizedWeight};
    use spark_runtime::gpu::KernelHandle;
    use spark_runtime::gpu::mock::MockGpuBackend;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FailNthAllocGpu {
        inner: MockGpuBackend,
        alloc_calls: AtomicUsize,
        fail_at: usize,
    }

    impl GpuBackend for FailNthAllocGpu {
        fn alloc(&self, bytes: usize) -> Result<DevicePtr> {
            let idx = self.alloc_calls.fetch_add(1, Ordering::SeqCst);
            if idx == self.fail_at {
                anyhow::bail!("injected OOM at alloc {idx}");
            }
            self.inner.alloc(bytes)
        }
        fn alloc_managed(&self, bytes: usize) -> Result<DevicePtr> {
            self.alloc(bytes)
        }
        fn free(&self, ptr: DevicePtr) -> Result<()> {
            self.inner.free(ptr)
        }
        fn copy_h2d(&self, src: &[u8], dst: DevicePtr) -> Result<()> {
            self.inner.copy_h2d(src, dst)
        }
        fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8]) -> Result<()> {
            self.inner.copy_d2h(src, dst)
        }
        fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, bytes: usize) -> Result<()> {
            self.inner.copy_d2d(src, dst, bytes)
        }
        fn launch(
            &self,
            kernel: KernelHandle,
            grid: [u32; 3],
            block: [u32; 3],
            shared: u32,
            stream: u64,
            params: &mut [*mut std::ffi::c_void],
        ) -> Result<()> {
            self.inner
                .launch(kernel, grid, block, shared, stream, params)
        }
        fn synchronize(&self, stream: u64) -> Result<()> {
            self.inner.synchronize(stream)
        }
        fn default_stream(&self) -> u64 {
            self.inner.default_stream()
        }
        fn kernel(&self, module: &str, name: &str) -> Result<KernelHandle> {
            self.inner.kernel(module, name)
        }
        fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> Result<()> {
            self.inner.memset(ptr, value, bytes)
        }
        fn memset_async(&self, ptr: DevicePtr, value: u8, bytes: usize, stream: u64) -> Result<()> {
            self.inner.memset_async(ptr, value, bytes, stream)
        }
        fn total_memory(&self) -> Result<usize> {
            self.inner.total_memory()
        }
        fn free_memory(&self) -> Result<usize> {
            self.inner.free_memory()
        }
    }

    let gpu = FailNthAllocGpu {
        inner: MockGpuBackend::new(),
        alloc_calls: AtomicUsize::new(0),
        fail_at: 3, // alloc 0,1 = src weight+scale; alloc 2 = w_dst; alloc 3 = s_dst fails!
    };
    let src_w = gpu.alloc(4 * 16).unwrap();
    let src_s = gpu.alloc(4 * 2).unwrap();
    let q = QuantizedWeight {
        weight: src_w,
        weight_scale: src_s,
        weight_scale_2: 1.0,
        input_scale: DevicePtr::NULL,
    };
    assert!(shard_quantized_nvfp4(&q, 4, 32, TpShardKind::ColumnParallel, 0, 2, 16, &gpu).is_err());
    assert_eq!(
        gpu.inner.alloc_count(),
        2,
        "w_dst must be reclaimed when s_dst allocation fails"
    );

    // Same for FP8 block-scaled shard.
    let gpu_fp8 = FailNthAllocGpu {
        inner: MockGpuBackend::new(),
        alloc_calls: AtomicUsize::new(0),
        fail_at: 3,
    };
    let fw = gpu_fp8.alloc(256 * 128).unwrap();
    let fs = gpu_fp8.alloc(2 * 2).unwrap();
    let fp8 = Fp8Weight {
        weight: fw,
        row_scale: fs,
        n: 256,
        k: 128,
    };
    assert!(
        shard_fp8_block_scaled(&fp8, TpShardKind::ColumnParallel, 0, 2, 128, &gpu_fp8).is_err()
    );
    assert_eq!(
        gpu_fp8.inner.alloc_count(),
        2,
        "FP8 w_dst must be reclaimed when s_dst allocation fails"
    );
}
