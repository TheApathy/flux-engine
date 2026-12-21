// SPDX-License-Identifier: AGPL-3.0-only

//! Exact full-prompt leaf logits cache paired with Marconi [`SsmSnapshotPool`] slots.
//!
//! When a cold prefill finishes on a block-aligned prompt of length `L`,
//! `finalize_last` saves the post-prompt recurrent state (`GDN h`, `conv`, `PLE`)
//! into Marconi snapshot slot `snap_id` and records the already-computed final
//! position logits (`decode_logits_ptr`) here.
//!
//! On a subsequent warm replay of the exact same `L`-token prompt, restoring
//! `snap_id` yields the exact recurrent state *after* token `L - 1`, while
//! copying the cached leaf logits back into `decode_logits_ptr` emits exact
//! first-token logits without replaying token `L - 1` (which would otherwise
//! double-advance recurrent state).

use std::collections::HashMap;

use anyhow::Result;
use parking_lot::Mutex;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LeafLogitsMeta {
    token_len: usize,
    tokens_digest: u64,
    session_hash: u64,
    cache_salt: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArmedLeafHit {
    snap_id: usize,
    meta: LeafLogitsMeta,
}

pub(crate) struct LeafLogitsCache {
    slab: DevicePtr,
    num_slots: usize,
    logits_bytes: usize,
    entries: Mutex<HashMap<usize, LeafLogitsMeta>>,
    armed_slots: Mutex<HashMap<usize, ArmedLeafHit>>,
}

/// Collision-resistant 64-bit SplitMix/FNV digest over full token slice + length.
#[inline]
fn digest_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 =
        0xcbf2_9ce4_8422_2325 ^ (tokens.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &tok in tokens {
        let mut z = (tok as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= z ^ (z >> 31);
        h = h.rotate_left(27).wrapping_mul(0x100_0000_01b3);
    }
    h
}

impl LeafLogitsCache {
    pub(crate) fn new(num_slots: usize, logits_bytes: usize, gpu: &dyn GpuBackend) -> Result<Self> {
        if num_slots == 0 || logits_bytes == 0 {
            return Ok(Self {
                slab: DevicePtr::NULL,
                num_slots: 0,
                logits_bytes: 0,
                entries: Mutex::new(HashMap::new()),
                armed_slots: Mutex::new(HashMap::new()),
            });
        }
        let total_bytes = num_slots
            .checked_mul(logits_bytes)
            .ok_or_else(|| anyhow::anyhow!("leaf logits cache capacity overflow"))?;
        let mut owned = crate::device_allocations::DeviceAllocations::new(gpu);
        let slab = owned.alloc(total_bytes)?;
        owned.commit();
        Ok(Self {
            slab,
            num_slots,
            logits_bytes,
            entries: Mutex::new(HashMap::new()),
            armed_slots: Mutex::new(HashMap::new()),
        })
    }

    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        self.num_slots > 0 && self.logits_bytes > 0 && self.slab != DevicePtr::NULL
    }

    pub(crate) fn invalidate(&self, snap_id: usize) {
        if self.num_slots == 0 {
            return;
        }
        self.entries.lock().remove(&snap_id);
    }

    pub(crate) fn clear_seq_slot(&self, seq_slot: usize) {
        if self.num_slots == 0 {
            return;
        }
        self.armed_slots.lock().remove(&seq_slot);
    }

    pub(crate) fn save(
        &self,
        snap_id: usize,
        tokens: &[u32],
        session_hash: u64,
        cache_salt: u64,
        src_logits: DevicePtr,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        if !self.is_enabled() || snap_id >= self.num_slots || src_logits == DevicePtr::NULL {
            return Ok(());
        }
        let dst = self.slab.offset(snap_id * self.logits_bytes);
        gpu.copy_d2d_async(src_logits, dst, self.logits_bytes, stream)?;
        self.entries.lock().insert(
            snap_id,
            LeafLogitsMeta {
                token_len: tokens.len(),
                tokens_digest: digest_tokens(tokens),
                session_hash,
                cache_salt,
            },
        );
        Ok(())
    }

    pub(crate) fn matches(
        &self,
        snap_id: usize,
        tokens: &[u32],
        session_hash: u64,
        cache_salt: u64,
    ) -> bool {
        if !self.is_enabled() || snap_id >= self.num_slots {
            return false;
        }
        let Some(&meta) = self.entries.lock().get(&snap_id) else {
            return false;
        };
        let session_ok =
            session_hash == 0 || meta.session_hash == 0 || meta.session_hash == session_hash;
        session_ok
            && meta.cache_salt == cache_salt
            && meta.token_len == tokens.len()
            && meta.tokens_digest == digest_tokens(tokens)
    }

    pub(crate) fn arm_seq_slot(
        &self,
        seq_slot: usize,
        snap_id: usize,
        tokens: &[u32],
        session_hash: u64,
        cache_salt: u64,
    ) {
        if !self.is_enabled() || snap_id >= self.num_slots {
            return;
        }
        self.armed_slots.lock().insert(
            seq_slot,
            ArmedLeafHit {
                snap_id,
                meta: LeafLogitsMeta {
                    token_len: tokens.len(),
                    tokens_digest: digest_tokens(tokens),
                    session_hash,
                    cache_salt,
                },
            },
        );
    }

    pub(crate) fn take_and_restore_seq_slot(
        &self,
        seq_slot: usize,
        tokens: &[u32],
        session_hash: u64,
        cache_salt: u64,
        dst_logits: DevicePtr,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<bool> {
        if !self.is_enabled() || dst_logits == DevicePtr::NULL {
            return Ok(false);
        }
        let Some(armed) = self.armed_slots.lock().remove(&seq_slot) else {
            return Ok(false);
        };
        if armed.snap_id >= self.num_slots
            || armed.meta.cache_salt != cache_salt
            || armed.meta.token_len != tokens.len()
            || armed.meta.tokens_digest != digest_tokens(tokens)
            || (session_hash != 0
                && armed.meta.session_hash != 0
                && armed.meta.session_hash != session_hash)
        {
            return Ok(false);
        }
        let still_live = self.entries.lock().get(&armed.snap_id).copied() == Some(armed.meta);
        if !still_live {
            return Ok(false);
        }
        let src = self.slab.offset(armed.snap_id * self.logits_bytes);
        gpu.copy_d2d_async(src, dst_logits, self.logits_bytes, stream)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_digest_distinguishes_length_order_and_tail_mutation() {
        let a: Vec<u32> = (0..32_768).collect();
        let mut b = a.clone();
        b[32_767] ^= 1;
        let mut c = a.clone();
        c.swap(10, 11);
        assert_ne!(digest_tokens(&a), digest_tokens(&b));
        assert_ne!(digest_tokens(&a), digest_tokens(&c));
        assert_ne!(digest_tokens(&a), digest_tokens(&a[..32_752]));
    }

    #[test]
    fn disabled_cache_never_matches_or_restores() {
        let cache = LeafLogitsCache {
            slab: DevicePtr::NULL,
            num_slots: 0,
            logits_bytes: 0,
            entries: Mutex::new(HashMap::new()),
            armed_slots: Mutex::new(HashMap::new()),
        };
        let toks = [1u32, 2, 3, 4];
        assert!(!cache.is_enabled());
        assert!(!cache.matches(0, &toks, 0, 0));
    }

    #[test]
    fn invalidate_and_cache_salt_gate_restore_eligibility() {
        let toks = [10u32, 20, 30, 40];
        let meta = LeafLogitsMeta {
            token_len: toks.len(),
            tokens_digest: digest_tokens(&toks),
            session_hash: 42,
            cache_salt: 0xABCD,
        };
        let cache = LeafLogitsCache {
            slab: DevicePtr(0x1000),
            num_slots: 4,
            logits_bytes: 64,
            entries: Mutex::new(HashMap::from([(2, meta)])),
            armed_slots: Mutex::new(HashMap::new()),
        };
        assert!(cache.matches(2, &toks, 42, 0xABCD));
        assert!(!cache.matches(2, &toks, 99, 0xABCD));
        assert!(!cache.matches(2, &toks, 42, 0));
        assert!(!cache.matches(2, &toks, 42, 0x1234));
        cache.arm_seq_slot(0, 2, &toks, 42, 0xABCD);
        cache.invalidate(2);
        assert!(!cache.matches(2, &toks, 42, 0xABCD));
    }
}
