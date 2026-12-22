// SPDX-License-Identifier: AGPL-3.0-only
//
// Group identity for the high-speed-swap layer.
//
// A *group* is the unit of NVMe ↔ HBM movement: one (layer, block, kv_head)
// tuple's K-stripe or V-stripe. Each group is `block_size × head_dim ×
// elem_bytes` bytes contiguous on disk, sized to round up to the device's
// optimal I/O block (typically 4 KiB).
//
// The bijection (layer, block, kv_head) ⇆ group_id is computed deterministically
// from the dimensions; we never store the inverse mapping. Group IDs are dense
// 64-bit integers.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GroupId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvKind {
    K = 0,
    V = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GroupKey {
    pub layer: u32,
    pub block: u32,
    pub kv_head: u16,
    pub kv_kind: KvKind,
}

impl GroupKey {
    pub fn new(layer: u32, block: u32, kv_head: u16, kv_kind: KvKind) -> Self {
        Self {
            layer,
            block,
            kv_head,
            kv_kind,
        }
    }
    pub fn kind(self) -> KvKind {
        self.kv_kind
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GroupLayout {
    pub num_layers: u32,
    pub num_blocks: u32,
    pub num_kv_heads: u16,
    /// `block_size × head_dim × elem_bytes`, rounded up to fs_block_size.
    pub group_stride: u64,
    /// Filesystem block size (4 KiB on most NVMe). Group stride is a multiple.
    pub fs_block_size: u64,
}

impl GroupLayout {
    pub fn new(
        num_layers: u32,
        num_blocks: u32,
        num_kv_heads: u16,
        block_size: u32,
        head_dim: u32,
        elem_bytes: u32,
        fs_block_size: u64,
    ) -> Self {
        assert!(
            fs_block_size > 0,
            "GroupLayout::new: fs_block_size must be > 0"
        );
        let raw = u64::from(block_size)
            .checked_mul(u64::from(head_dim))
            .and_then(|v| v.checked_mul(u64::from(elem_bytes)))
            .expect("GroupLayout::new: raw group byte size overflowed u64");
        let group_stride = raw
            .div_ceil(fs_block_size)
            .checked_mul(fs_block_size)
            .expect("GroupLayout::new: aligned group_stride overflowed u64");
        Self {
            num_layers,
            num_blocks,
            num_kv_heads,
            group_stride,
            fs_block_size,
        }
    }

    /// Bytes occupied by one full layer in its file (K + V across all blocks).
    pub fn bytes_per_layer(&self) -> u64 {
        2u64.checked_mul(u64::from(self.num_blocks))
            .and_then(|v| v.checked_mul(u64::from(self.num_kv_heads)))
            .and_then(|v| v.checked_mul(self.group_stride))
            .expect("GroupLayout::bytes_per_layer overflowed u64")
    }

    /// Total bytes occupied across all layer files (`num_layers × bytes_per_layer`),
    /// returning `None` on `u64` overflow.
    pub fn checked_total_bytes(&self) -> Option<u64> {
        let per_layer = 2u64
            .checked_mul(u64::from(self.num_blocks))?
            .checked_mul(u64::from(self.num_kv_heads))?
            .checked_mul(self.group_stride)?;
        u64::from(self.num_layers).checked_mul(per_layer)
    }

    /// Total bytes occupied across all layer files (`num_layers × bytes_per_layer`).
    pub fn total_bytes(&self) -> u64 {
        self.checked_total_bytes()
            .expect("GroupLayout::total_bytes overflowed u64")
    }

    /// File offset for `key` within its layer's file.
    pub fn file_offset(&self, key: GroupKey) -> u64 {
        assert!(
            key.block < self.num_blocks,
            "GroupLayout::file_offset: block {} >= num_blocks {}",
            key.block,
            self.num_blocks
        );
        assert!(
            key.kv_head < self.num_kv_heads,
            "GroupLayout::file_offset: kv_head {} >= num_kv_heads {}",
            key.kv_head,
            self.num_kv_heads
        );
        let kv_stride = u64::from(self.num_kv_heads)
            .checked_mul(self.group_stride)
            .expect("GroupLayout::file_offset: kv_stride overflowed u64");
        let block_stride = 2u64
            .checked_mul(kv_stride)
            .expect("GroupLayout::file_offset: block_stride overflowed u64");
        u64::from(key.block)
            .checked_mul(block_stride)
            .and_then(|off| off.checked_add((key.kv_kind as u64).checked_mul(kv_stride)?))
            .and_then(|off| off.checked_add(u64::from(key.kv_head).checked_mul(self.group_stride)?))
            .expect("GroupLayout::file_offset overflowed u64")
    }

    /// Dense `GroupId` for `key`.
    pub fn group_id(&self, key: GroupKey) -> GroupId {
        assert!(
            key.layer < self.num_layers,
            "GroupLayout::group_id: layer {} >= num_layers {}",
            key.layer,
            self.num_layers
        );
        assert!(
            key.block < self.num_blocks,
            "GroupLayout::group_id: block {} >= num_blocks {}",
            key.block,
            self.num_blocks
        );
        assert!(
            key.kv_head < self.num_kv_heads,
            "GroupLayout::group_id: kv_head {} >= num_kv_heads {}",
            key.kv_head,
            self.num_kv_heads
        );
        let per_block = 2u64
            .checked_mul(u64::from(self.num_kv_heads))
            .expect("GroupLayout::group_id: per_block overflowed u64");
        let per_layer = per_block
            .checked_mul(u64::from(self.num_blocks))
            .expect("GroupLayout::group_id: per_layer overflowed u64");
        let id = u64::from(key.layer)
            .checked_mul(per_layer)
            .and_then(|v| v.checked_add(u64::from(key.block).checked_mul(per_block)?))
            .and_then(|v| {
                v.checked_add((key.kv_kind as u64).checked_mul(u64::from(self.num_kv_heads))?)
            })
            .and_then(|v| v.checked_add(u64::from(key.kv_head)))
            .expect("GroupLayout::group_id overflowed u64");
        GroupId(id)
    }

    /// Number of bytes a single group occupies on disk (== group_stride).
    pub fn group_bytes(&self) -> u64 {
        self.group_stride
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offset_and_id_are_consistent() {
        let l = GroupLayout::new(80, 4096, 8, 16, 128, 2, 4096);
        // BF16: 16 * 128 * 2 = 4096 bytes — already aligned.
        assert_eq!(l.group_stride, 4096);
        let k0 = GroupKey::new(0, 0, 0, KvKind::K);
        assert_eq!(l.file_offset(k0), 0);
        let k1 = GroupKey::new(0, 0, 0, KvKind::V);
        assert_eq!(l.file_offset(k1), (8u64) * 4096);
        let k2 = GroupKey::new(0, 1, 0, KvKind::K);
        assert_eq!(l.file_offset(k2), 2 * 8 * 4096);
        let k3 = GroupKey::new(0, 0, 7, KvKind::V);
        assert_eq!(l.file_offset(k3), 8 * 4096 + 7 * 4096);
    }

    #[test]
    fn rounds_up_to_fs_block() {
        // Hypothetical odd shape: block_size=16, head_dim=96, BF16 → 3 KiB raw.
        let l = GroupLayout::new(1, 1, 1, 16, 96, 2, 4096);
        assert_eq!(l.group_stride, 4096);
    }

    #[test]
    fn bytes_per_layer_correct() {
        let l = GroupLayout::new(1, 4, 2, 16, 128, 2, 4096);
        // 4 blocks * 2 kv_heads * 4096 bytes * 2 (K+V) = 65536
        assert_eq!(l.bytes_per_layer(), 65536);
    }

    #[test]
    #[should_panic(expected = "fs_block_size must be > 0")]
    fn rejects_zero_fs_block_size() {
        let _ = GroupLayout::new(1, 1, 1, 16, 128, 2, 0);
    }

    #[test]
    #[should_panic(expected = "group_stride overflowed u64")]
    fn rejects_group_stride_overflow() {
        // raw = (2^32 - 1)^2 = 2^64 - 2^33 + 1; rounding up to 2^34 reaches 2^64 > u64::MAX.
        let _ = GroupLayout::new(1, 1, 1, u32::MAX, u32::MAX, 1, 1u64 << 34);
    }

    #[test]
    #[should_panic(expected = "raw group byte size overflowed u64")]
    fn rejects_raw_group_size_overflow() {
        let _ = GroupLayout::new(1, 1, 1, u32::MAX, u32::MAX, 2, 4096);
    }

    #[test]
    #[should_panic(expected = "GroupLayout::group_id: layer")]
    fn group_id_rejects_out_of_bounds_layer() {
        let l = GroupLayout::new(2, 4, 2, 16, 128, 2, 4096);
        let _ = l.group_id(GroupKey::new(2, 0, 0, KvKind::K));
    }
}
