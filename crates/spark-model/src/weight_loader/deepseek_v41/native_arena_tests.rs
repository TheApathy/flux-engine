// SPDX-License-Identifier: AGPL-3.0-only

//! Tests of [`super`].

use super::super::native_index::tests::{payload_byte, scratch_dir, write_checkpoint};
use super::*;
use spark_runtime::gpu::mock::MockGpuBackend;

/// The tensors the table points at for `id`, sampled against the file's contents.
fn verify(a: &NativeExpertArena, dir: &Path, id: usize) {
    let x = a.index.extent(id).unwrap();
    let mut len = [0u8; 8];
    let mut file = std::fs::File::open(dir.join("m-1.safetensors")).unwrap();
    std::io::Read::read_exact(&mut file, &mut len).unwrap();
    let base = 8 + u64::from_le_bytes(len);
    for part in 0..PTRS {
        let o = (id * PTRS + part) * 8;
        // SAFETY: the table holds `index.len() * PTRS` addresses.
        let ptr = unsafe { a.table.as_ptr().add(o).cast::<u64>().read() } as *const u8;
        let (at, len) = if part % 2 == 0 {
            (x.weights + u64::from(x.weight_at[part / 2]), 5_898_240)
        } else {
            (x.scales + u64::from(x.scale_at[part / 2]), 368_640)
        };
        assert_eq!(ptr as usize % 8, at as usize % 8);
        for i in (0..len).step_by(4093).chain([len - 1]) {
            // SAFETY: the held expert's tensor is `len` initialized bytes at `ptr`.
            let got = unsafe { ptr.add(i).read() };
            assert_eq!(
                got,
                payload_byte(at - base + i as u64),
                "expert {id} part {part} byte {i}"
            );
        }
    }
}

#[test]
fn slots_hold_the_checkpoint_bytes_through_eviction() {
    for pad in [0, 8] {
        let dir = scratch_dir(&format!("arena{pad}"));
        // A dozen experts: all 384 would be a 7 GB test file.
        write_checkpoint(&dir, 12, pad, false);
        let index = NativeExpertIndex::open_partial(&dir, 12).unwrap();
        let gpu = MockGpuBackend::new();
        let mut a = NativeExpertArena::with_index(index, &gpu, 8, 0).unwrap();
        for round in 0..3 {
            for id in 0..12 {
                a.cache().advance(1);
                a.cache().used(id, 1 + round);
                assert!(a.hold(id, Want::Now).unwrap());
                a.wait(id).unwrap();
                assert_eq!(a.arrived(id), Some(true));
                verify(&a, &dir, id);
                a.launched([id]);
                a.synced();
            }
        }
        let s = a.take_stats();
        assert_eq!(s.hits + s.misses, 36);
        assert!(s.misses >= 12);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn dropped_read_aheads_leave_no_trace() {
    let dir = scratch_dir("ahead");
    write_checkpoint(&dir, 24, 8, false);
    let index = NativeExpertIndex::open_partial(&dir, 24).unwrap();
    let gpu = MockGpuBackend::new();
    let mut a = NativeExpertArena::with_index(index, &gpu, 16, 0).unwrap();
    for round in 0..40 {
        let guess = [round % 24, (round + 7) % 24];
        let held: Vec<usize> = guess
            .into_iter()
            .filter(|&id| a.arrived(id).is_none() && a.hold(id, Want::Ahead).unwrap())
            .collect();
        for &id in &held {
            a.drop_read_ahead(id);
        }
        // What is wanted next may take the very slots those reads were filling.
        let id = (round * 5 + 3) % 24;
        while !a.hold(id, Want::Now).unwrap() {
            std::thread::yield_now();
        }
        a.wait(id).unwrap();
        assert_eq!(a.arrived(id), Some(true));
        verify(&a, &dir, id);
        a.launched([id]);
        a.synced();
    }
    let s = a.take_stats();
    assert!(s.ahead > 0 && s.ahead_used == 0, "{s:?}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_failed_read_ahead_is_an_error_not_an_arrival() {
    let dir = scratch_dir("failed");
    write_checkpoint(&dir, 9, 8, false);
    let index = NativeExpertIndex::open_partial(&dir, 9).unwrap();
    let shard = index.files[0].clone();
    let gpu = MockGpuBackend::new();
    let mut a = NativeExpertArena::with_index(index, &gpu, 8, 0).unwrap();
    // The shard shrinks under the server.
    std::fs::OpenOptions::new()
        .write(true)
        .open(shard)
        .unwrap()
        .set_len(4096)
        .unwrap();
    assert!(a.hold(5, Want::Ahead).unwrap());
    while !a.slots[a.cache.slot_of(5).unwrap() as usize].is_free_of_reads() {
        std::thread::yield_now();
    }
    assert_eq!(a.arrived(5), Some(false));
    assert!(a.hold(5, Want::Now).unwrap());
    assert!(a.wait(5).is_err());
    assert_eq!(a.arrived(5), None);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_slot_is_not_reused_before_the_gpu_is_done_with_it() {
    let dir = scratch_dir("busy");
    write_checkpoint(&dir, 9, 8, false);
    let index = NativeExpertIndex::open_partial(&dir, 9).unwrap();
    let gpu = MockGpuBackend::new();
    let mut a = NativeExpertArena::with_index(index, &gpu, 8, 0).unwrap();
    for id in 0..8 {
        assert!(a.hold(id, Want::Now).unwrap());
        a.wait(id).unwrap();
    }
    assert!(!a.hold(8, Want::Now).unwrap(), "all slots are held");
    a.launched(0..8);
    assert!(!a.hold(8, Want::Now).unwrap(), "launched, not finished");
    a.synced();
    assert!(a.hold(8, Want::Now).unwrap());
    a.wait(8).unwrap();
    verify(&a, &dir, 8);
    std::fs::remove_dir_all(dir).unwrap();
}
