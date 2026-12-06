// SPDX-License-Identifier: AGPL-3.0-only

//! Backend-agnostic virtual-memory "sparse" device buffers.
//!
//! A [`SparseGpuBuffer`] reserves one contiguous virtual device address range
//! `[base_ptr, base_ptr + reserved_bytes)` up front and backs it with physical
//! memory lazily, one `chunk_bytes`-sized page at a time, through
//! [`SparseGpuBuffer::map_until`]. Because the virtual range never moves,
//! device pointers baked into captured CUDA graphs stay valid while the
//! physical commitment grows (or shrinks via [`SparseGpuBuffer::trim_to`]).
//!
//! The design follows `uzu`'s `SparseBuffer::map(until)`. Physical pages are
//! always mapped as a dense prefix `[base_ptr, base_ptr + mapped_bytes)`, so a
//! paged-KV allocator only ever has to ask "is block `n` below the high-water
//! mark?".
//!
//! [`HostMockSparseBuffer`] implements the same contract on the host so that
//! scheduler and pool logic can be unit-tested without a GPU, including
//! deterministic out-of-memory injection.

use std::fmt;

/// Errors raised by sparse virtual-memory buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RuntimeError {
    /// The requested geometry is invalid (zero sizes, overflow, ...).
    InvalidConfig(String),
    /// `map_until` asked for more bytes than the virtual reservation holds.
    ExceedsReservation {
        /// Bytes the caller asked to have mapped.
        requested: usize,
        /// Size of the virtual reservation.
        reserved: usize,
    },
    /// Physical memory ran out while growing the mapping. The buffer was
    /// rolled back to `mapped` bytes, its size before the call.
    OutOfMemory {
        /// Bytes the caller asked to have mapped.
        requested: usize,
        /// Bytes still mapped after the rollback.
        mapped: usize,
    },
    /// A CUDA driver call returned a non-success status.
    Driver {
        /// Name of the failing driver entry point.
        call: &'static str,
        /// Raw `CUresult` code.
        code: i32,
    },
    /// The backend (driver library, symbol, or device feature) is missing.
    Unavailable(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid sparse buffer config: {msg}"),
            Self::ExceedsReservation {
                requested,
                reserved,
            } => write!(
                f,
                "requested {requested} bytes exceeds the {reserved}-byte virtual reservation"
            ),
            Self::OutOfMemory { requested, mapped } => write!(
                f,
                "out of physical memory mapping {requested} bytes (rolled back to {mapped} bytes)"
            ),
            Self::Driver { call, code } => write!(f, "{call} failed with CUresult {code}"),
            Self::Unavailable(msg) => write!(f, "sparse buffer backend unavailable: {msg}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

/// Rounds `bytes` up to the next multiple of `multiple`.
///
/// Returns `None` when `multiple` is zero or the result overflows `usize`.
pub fn round_up_to_multiple(bytes: usize, multiple: usize) -> Option<usize> {
    if multiple == 0 {
        return None;
    }
    bytes.checked_next_multiple_of(multiple)
}

/// Validated geometry of a sparse buffer: a virtual reservation that is an
/// exact multiple of a physical chunk, which is itself an exact multiple of
/// the backend's allocation granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseLayout {
    reserved_bytes: usize,
    chunk_bytes: usize,
}

impl SparseLayout {
    /// Builds a layout from requested sizes and the backend granularity.
    ///
    /// `chunk_request` is rounded up to a multiple of `granularity` (a zero
    /// request selects one granule) and `reserved_request` is rounded up to a
    /// multiple of the resulting chunk.
    ///
    /// # Errors
    ///
    /// [`RuntimeError::InvalidConfig`] if `granularity` or `reserved_request`
    /// is zero, or if rounding overflows.
    pub fn new(
        reserved_request: usize,
        chunk_request: usize,
        granularity: usize,
    ) -> Result<Self, RuntimeError> {
        if granularity == 0 {
            return Err(RuntimeError::InvalidConfig(
                "allocation granularity must be non-zero".into(),
            ));
        }
        if reserved_request == 0 {
            return Err(RuntimeError::InvalidConfig(
                "reserved size must be non-zero".into(),
            ));
        }
        let chunk_bytes =
            round_up_to_multiple(chunk_request.max(1), granularity).ok_or_else(|| {
                RuntimeError::InvalidConfig(format!("chunk size {chunk_request} overflows"))
            })?;
        let reserved_bytes =
            round_up_to_multiple(reserved_request, chunk_bytes).ok_or_else(|| {
                RuntimeError::InvalidConfig(format!("reserved size {reserved_request} overflows"))
            })?;
        Ok(Self {
            reserved_bytes,
            chunk_bytes,
        })
    }

    /// Size of the virtual reservation in bytes.
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    /// Size of one physical chunk in bytes.
    pub fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    /// Total number of chunks the reservation can hold.
    pub fn max_chunks(&self) -> usize {
        self.reserved_bytes / self.chunk_bytes
    }

    /// Number of chunks needed to cover `bytes`.
    ///
    /// # Errors
    ///
    /// [`RuntimeError::ExceedsReservation`] if `bytes > reserved_bytes`.
    pub fn chunks_for(&self, bytes: usize) -> Result<usize, RuntimeError> {
        if bytes > self.reserved_bytes {
            return Err(RuntimeError::ExceedsReservation {
                requested: bytes,
                reserved: self.reserved_bytes,
            });
        }
        Ok(bytes.div_ceil(self.chunk_bytes))
    }

    /// Byte offset of chunk `index` from the start of the reservation.
    pub fn chunk_offset(&self, index: usize) -> usize {
        index * self.chunk_bytes
    }
}

/// A device buffer with a fixed virtual address range and on-demand physical
/// backing.
///
/// Invariants every implementation upholds:
/// - [`base_ptr`](Self::base_ptr) and [`reserved_bytes`](Self::reserved_bytes)
///   never change for the lifetime of the buffer.
/// - The mapped region is always the dense prefix
///   `[base_ptr, base_ptr + mapped_bytes)` and `mapped_bytes` is a multiple of
///   [`chunk_bytes`](Self::chunk_bytes).
/// - A failed [`map_until`](Self::map_until) leaves `mapped_bytes` exactly as
///   it was before the call.
pub trait SparseGpuBuffer {
    /// Device address of the start of the virtual reservation.
    fn base_ptr(&self) -> u64;

    /// Size of the virtual reservation in bytes.
    fn reserved_bytes(&self) -> usize;

    /// Physical mapping step in bytes (a multiple of the backend granularity).
    fn chunk_bytes(&self) -> usize;

    /// Bytes currently backed by physical memory.
    fn mapped_bytes(&self) -> usize;

    /// Ensures at least `required_bytes` from the base are physically backed,
    /// mapping new chunks only for the uncovered tail. Never unmaps.
    ///
    /// Returns the mapped size after the call.
    ///
    /// # Errors
    ///
    /// [`RuntimeError::ExceedsReservation`] if `required_bytes` exceeds the
    /// reservation, [`RuntimeError::OutOfMemory`] if physical memory runs out
    /// (all chunks mapped by this call are rolled back first), or a backend
    /// error.
    fn map_until(&mut self, required_bytes: usize) -> Result<usize, RuntimeError>;

    /// Releases physical chunks beyond the one covering `keep_bytes`. Never
    /// maps; a `keep_bytes` above the current mapping is a no-op.
    ///
    /// The caller must ensure no in-flight device work still reads or writes
    /// the released tail.
    ///
    /// Returns the mapped size after the call.
    ///
    /// # Errors
    ///
    /// A backend error if unmapping fails; chunks released before the failure
    /// stay released.
    fn trim_to(&mut self, keep_bytes: usize) -> Result<usize, RuntimeError>;
}

/// Synthetic base address reported by [`HostMockSparseBuffer`].
const MOCK_BASE_PTR: u64 = 0x7f00_0000_0000;

/// Host-only [`SparseGpuBuffer`] for deterministic tests.
///
/// It tracks chunk "handles" instead of touching any device and can simulate a
/// limited physical memory pool to exercise out-of-memory rollback.
#[derive(Debug)]
pub struct HostMockSparseBuffer {
    layout: SparseLayout,
    physical_limit_bytes: Option<usize>,
    mapped_chunks: usize,
    total_created: usize,
    total_released: usize,
}

impl HostMockSparseBuffer {
    /// Creates a mock buffer with unlimited physical memory.
    ///
    /// # Errors
    ///
    /// See [`SparseLayout::new`].
    pub fn new(
        reserved_bytes: usize,
        chunk_bytes: usize,
        granularity: usize,
    ) -> Result<Self, RuntimeError> {
        Ok(Self {
            layout: SparseLayout::new(reserved_bytes, chunk_bytes, granularity)?,
            physical_limit_bytes: None,
            mapped_chunks: 0,
            total_created: 0,
            total_released: 0,
        })
    }

    /// Caps the physical memory the mock may commit; a chunk that would cross
    /// the cap fails like a `cuMemCreate` out-of-memory error.
    #[must_use]
    pub fn with_physical_limit(mut self, limit_bytes: usize) -> Self {
        self.physical_limit_bytes = Some(limit_bytes);
        self
    }

    /// Geometry of this buffer.
    pub fn layout(&self) -> SparseLayout {
        self.layout
    }

    /// Number of physical chunks ever created (including rolled-back ones).
    pub fn total_created(&self) -> usize {
        self.total_created
    }

    /// Number of physical chunks ever released.
    pub fn total_released(&self) -> usize {
        self.total_released
    }

    /// Physical chunks currently alive.
    pub fn live_chunks(&self) -> usize {
        self.total_created - self.total_released
    }

    fn try_create_chunk(&mut self, live: usize) -> bool {
        let committed_after = (live + 1).saturating_mul(self.layout.chunk_bytes());
        if self
            .physical_limit_bytes
            .is_some_and(|limit| committed_after > limit)
        {
            return false;
        }
        self.total_created += 1;
        true
    }
}

impl SparseGpuBuffer for HostMockSparseBuffer {
    fn base_ptr(&self) -> u64 {
        MOCK_BASE_PTR
    }

    fn reserved_bytes(&self) -> usize {
        self.layout.reserved_bytes()
    }

    fn chunk_bytes(&self) -> usize {
        self.layout.chunk_bytes()
    }

    fn mapped_bytes(&self) -> usize {
        self.layout.chunk_offset(self.mapped_chunks)
    }

    fn map_until(&mut self, required_bytes: usize) -> Result<usize, RuntimeError> {
        let target = self.layout.chunks_for(required_bytes)?;
        let start = self.mapped_chunks;
        for live in start..target {
            if !self.try_create_chunk(live) {
                // Roll back every chunk this call created.
                self.total_released += live - start;
                return Err(RuntimeError::OutOfMemory {
                    requested: required_bytes,
                    mapped: self.layout.chunk_offset(start),
                });
            }
        }
        self.mapped_chunks = self.mapped_chunks.max(target);
        Ok(self.mapped_bytes())
    }

    fn trim_to(&mut self, keep_bytes: usize) -> Result<usize, RuntimeError> {
        let keep = keep_bytes
            .div_ceil(self.layout.chunk_bytes())
            .min(self.mapped_chunks);
        self.total_released += self.mapped_chunks - keep;
        self.mapped_chunks = keep;
        Ok(self.mapped_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn sparse_round_up_handles_zero_and_overflow() {
        assert_eq!(round_up_to_multiple(0, 4), Some(0));
        assert_eq!(round_up_to_multiple(5, 4), Some(8));
        assert_eq!(round_up_to_multiple(8, 4), Some(8));
        assert_eq!(round_up_to_multiple(5, 0), None);
        assert_eq!(round_up_to_multiple(usize::MAX, 2), None);
    }

    #[test]
    fn sparse_layout_rounds_chunk_to_granularity_and_reservation_to_chunk() {
        let layout = SparseLayout::new(100 * MIB, 3 * MIB, 2 * MIB).unwrap();
        assert_eq!(layout.chunk_bytes(), 4 * MIB);
        assert_eq!(layout.reserved_bytes(), 100 * MIB);
        assert_eq!(layout.max_chunks(), 25);

        let layout = SparseLayout::new(65 * MIB, 32 * MIB, 2 * MIB).unwrap();
        assert_eq!(layout.reserved_bytes(), 96 * MIB);

        // Zero chunk request selects a single granule.
        let layout = SparseLayout::new(MIB, 0, 2 * MIB).unwrap();
        assert_eq!(layout.chunk_bytes(), 2 * MIB);
        assert_eq!(layout.reserved_bytes(), 2 * MIB);
    }

    #[test]
    fn sparse_layout_rejects_invalid_geometry() {
        assert!(matches!(
            SparseLayout::new(MIB, MIB, 0),
            Err(RuntimeError::InvalidConfig(_))
        ));
        assert!(matches!(
            SparseLayout::new(0, MIB, MIB),
            Err(RuntimeError::InvalidConfig(_))
        ));
        assert!(matches!(
            SparseLayout::new(usize::MAX, 3 * MIB, 2 * MIB),
            Err(RuntimeError::InvalidConfig(_))
        ));
    }

    #[test]
    fn sparse_mock_map_until_grows_monotonically_by_chunks() {
        let mut buf = HostMockSparseBuffer::new(64 * MIB, 2 * MIB, 2 * MIB).unwrap();
        assert_eq!(buf.mapped_bytes(), 0);
        assert_eq!(buf.map_until(1).unwrap(), 2 * MIB);
        assert_eq!(buf.map_until(2 * MIB).unwrap(), 2 * MIB);
        assert_eq!(buf.map_until(2 * MIB + 1).unwrap(), 4 * MIB);
        // Smaller requests never unmap.
        assert_eq!(buf.map_until(0).unwrap(), 4 * MIB);
        assert_eq!(buf.live_chunks(), 2);
        assert_eq!(buf.total_created(), 2);
        assert_eq!(buf.map_until(64 * MIB).unwrap(), 64 * MIB);
        assert_eq!(buf.live_chunks(), 32);
        assert_eq!(buf.base_ptr(), MOCK_BASE_PTR);
    }

    #[test]
    fn sparse_mock_rejects_requests_past_the_reservation() {
        let mut buf = HostMockSparseBuffer::new(8 * MIB, 2 * MIB, 2 * MIB).unwrap();
        buf.map_until(4 * MIB).unwrap();
        assert_eq!(
            buf.map_until(8 * MIB + 1),
            Err(RuntimeError::ExceedsReservation {
                requested: 8 * MIB + 1,
                reserved: 8 * MIB,
            })
        );
        assert_eq!(buf.mapped_bytes(), 4 * MIB);
    }

    #[test]
    fn sparse_mock_partial_map_rolls_back_on_oom() {
        let mut buf = HostMockSparseBuffer::new(64 * MIB, 2 * MIB, 2 * MIB)
            .unwrap()
            .with_physical_limit(10 * MIB);
        buf.map_until(4 * MIB).unwrap();
        // Needs 8 chunks; only 5 fit, so the 3 created by this call roll back.
        let err = buf.map_until(16 * MIB).unwrap_err();
        assert_eq!(
            err,
            RuntimeError::OutOfMemory {
                requested: 16 * MIB,
                mapped: 4 * MIB,
            }
        );
        assert_eq!(buf.mapped_bytes(), 4 * MIB);
        assert_eq!(buf.live_chunks(), 2);
        assert_eq!(buf.total_created(), 5);
        assert_eq!(buf.total_released(), 3);
        // A request that fits still succeeds afterwards.
        assert_eq!(buf.map_until(10 * MIB).unwrap(), 10 * MIB);
        assert_eq!(buf.live_chunks(), 5);
    }

    #[test]
    fn sparse_mock_trim_to_releases_the_tail_only() {
        let mut buf = HostMockSparseBuffer::new(32 * MIB, 4 * MIB, 2 * MIB).unwrap();
        buf.map_until(20 * MIB).unwrap();
        assert_eq!(buf.live_chunks(), 5);
        // Keeping 5 MiB keeps the two chunks that cover it.
        assert_eq!(buf.trim_to(5 * MIB).unwrap(), 8 * MIB);
        assert_eq!(buf.live_chunks(), 2);
        // Trimming above the mapping is a no-op.
        assert_eq!(buf.trim_to(30 * MIB).unwrap(), 8 * MIB);
        assert_eq!(buf.trim_to(0).unwrap(), 0);
        assert_eq!(buf.live_chunks(), 0);
        assert_eq!(buf.total_created(), buf.total_released());
        // Base pointer and reservation are stable across trim and remap.
        assert_eq!(buf.map_until(12 * MIB).unwrap(), 12 * MIB);
        assert_eq!(buf.base_ptr(), MOCK_BASE_PTR);
        assert_eq!(buf.reserved_bytes(), 32 * MIB);
    }
}
