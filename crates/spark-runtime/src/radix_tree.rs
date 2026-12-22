// SPDX-License-Identifier: AGPL-3.0-only

//! Radix tree prefix cache for KV block reuse.
//!
//! Token sequences are chunked at `block_size` granularity. Each node in
//! the tree corresponds to one KV cache block. Lookup walks the tree
//! matching block-aligned chunks, returning cached physical block indices.
//!
//! Thread-safe via `Mutex<RadixTreeInner>`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use parking_lot::Mutex;

use crate::byte_resume::{ByteResumeMatch, heal_bpe_boundary_drift};
use crate::gdsf_clock::{
    AncestorPromotionResult, D2hOffloadGateConfig, D2hOffloadTask, EvictionPolicyKind, GdsfMetrics,
    PrefixBlockCostModel, eviction_policy_from_env,
};
pub use crate::prefix_cache::{DEFAULT_PREFETCH_TTL, ProtectionClass};
use crate::prefix_cache::{
    EvictedBlocks, EvictedSnapshot, NonCausalSpan, PrefixCache, PrefixMatch, PrefixProbeMode,
    is_interior_of_noncausal_span,
};

mod inner;
mod snapshot;
mod snapshot_ladder;

#[cfg(test)]
mod tests;

use inner::{QsaFilter, RadixTreeInner};
use snapshot::SsmSnapshotIndex;
pub use snapshot_ladder::ssm_snap_ladder_base;

/// Maximum number of recent diverging branches probed during Byte Resume healing.
const MAX_BYTE_RESUME_CANDIDATES: usize = 8;

pub(crate) const fn prefix_hash_seed() -> u64 {
    0xcbf29ce484222325 // FNV-1a basis
}

pub(crate) const fn prefix_hash_seed_salted(cache_salt: u64) -> u64 {
    if cache_salt == 0 {
        prefix_hash_seed()
    } else {
        let mut h = prefix_hash_seed() ^ 0x5341_4c54_5f56_3100;
        h ^= cache_salt;
        h = h.wrapping_mul(0x100000001b3);
        h ^= cache_salt >> 32;
        h.wrapping_mul(0x100000001b3)
    }
}

pub(crate) const fn prefix_hash_push(mut h: u64, token: u32) -> u64 {
    h ^= token as u64;
    h.wrapping_mul(0x100000001b3)
}

/// FNV-1a-ish stable hash for the first `count` tokens — used to key
/// snapshots independently of the radix tree (allows the same prefix
/// hash to be reproduced across requests).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn hash_token_prefix(tokens: &[u32], count: usize) -> u64 {
    hash_token_prefix_salted(tokens, count, 0)
}

pub(crate) fn hash_token_prefix_salted(tokens: &[u32], count: usize, cache_salt: u64) -> u64 {
    let mut h = prefix_hash_seed_salted(cache_salt);
    for &t in &tokens[..count] {
        h = prefix_hash_push(h, t);
    }
    h
}

/// Thread-safe radix tree prefix cache.
///
/// SSM snapshots are stored in a separate `SsmSnapshotIndex`, decoupled from
/// tree node lifetime. This ensures snapshots survive KV cache eviction.
/// Lock ordering: acquire `inner` first (then release), then `snapshot_index`.
pub struct RadixTree {
    inner: Mutex<RadixTreeInner>,
    snapshot_index: Mutex<SsmSnapshotIndex>,
    paired_truncate_to_snapshot_floor: AtomicBool,
}

impl Default for RadixTree {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixTree {
    pub fn new() -> Self {
        Self::with_eviction_policy(eviction_policy_from_env())
    }

    /// Construct a radix tree with an explicit eviction policy (`Lru` or `GdsfCostDensity`).
    #[must_use]
    pub fn with_eviction_policy(policy: EvictionPolicyKind) -> Self {
        Self::with_gdsf_config(
            policy,
            PrefixBlockCostModel::hybrid_default(),
            D2hOffloadGateConfig::default(),
        )
    }

    /// Construct a radix tree with explicit GDSF cost model and D2H offload gate bounds.
    #[must_use]
    pub fn with_gdsf_config(
        policy: EvictionPolicyKind,
        cost_model: PrefixBlockCostModel,
        offload_config: D2hOffloadGateConfig,
    ) -> Self {
        let strict_floor_env = std::env::var("FLUX_PC_STRICT_SNAPSHOT_FLOOR").as_deref() == Ok("1");
        Self {
            inner: Mutex::new(RadixTreeInner::with_policy_and_offload(
                policy,
                cost_model,
                offload_config,
            )),
            snapshot_index: Mutex::new(SsmSnapshotIndex::new()),
            paired_truncate_to_snapshot_floor: AtomicBool::new(strict_floor_env),
        }
    }

    /// Active eviction policy configured on this radix tree.
    #[must_use]
    pub fn eviction_policy(&self) -> EvictionPolicyKind {
        self.inner.lock().eviction_policy()
    }

    /// Live hit, eviction, promotion, and gated D2H offload telemetry snapshot.
    #[must_use]
    pub fn gdsf_metrics(&self) -> GdsfMetrics {
        self.inner.lock().gdsf_metrics()
    }

    /// Dispatch up to one decode quantum of gated background D2H offload tasks.
    #[must_use]
    pub fn dispatch_d2h_offload_quantum(&self) -> Vec<D2hOffloadTask> {
        self.inner.lock().dispatch_d2h_offload_quantum()
    }

    /// Mark an in-flight D2H offload transfer of `bytes` as completed.
    pub fn complete_d2h_offload(&self, bytes: u64) {
        self.inner.lock().complete_d2h_offload(bytes);
    }

    /// Start a new decode quantum for the D2H offload gate.
    pub fn reset_d2h_offload_quantum(&self) {
        self.inner.lock().reset_d2h_offload_quantum();
    }

    /// Atomically verify and promote every ancestor along `tokens` from root to leaf.
    ///
    /// On [`AncestorPromotionResult::Promoted`], every node along the full-block lineage
    /// is pinned (`ref_count += 1`) and tagged with `class`; the caller balances those
    /// pins via [`PrefixCache::release`]. If any ancestor is missing, no partial pins
    /// are mutated and [`AncestorPromotionResult::NeedsAncestorReload`] is returned so
    /// the caller can reload missing ancestors and retry cleanly.
    #[must_use]
    pub fn promote_prefix_ancestor_safe(
        &self,
        tokens: &[u32],
        block_size: usize,
        class: ProtectionClass,
    ) -> AncestorPromotionResult {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        self.inner
            .lock()
            .promote_prefix_ancestor_safe_salted(tokens, block_size, class, cache_salt)
    }

    /// KV walk plus snapshot-index lookup with hit/miss telemetry.
    fn lookup_filtered(
        &self,
        tokens: &[u32],
        block_size: usize,
        session_hash: u64,
        qsa_filter: QsaFilter,
    ) -> PrefixMatch {
        if block_size == 0 {
            crate::prefix_cache::record_cache_miss();
            return PrefixMatch::empty();
        }
        let cache_salt = crate::prefix_cache::current_cache_salt();
        let (matched_blocks, matched_disk_block_ids, matched_tokens) = self
            .inner
            .lock()
            .walk_and_pin_salted(tokens, block_size, qsa_filter, cache_salt);
        let (ssm_snapshot, ssm_snapshot_tokens) = if matched_tokens > 0 {
            let mut idx = self.snapshot_index.lock();
            match idx.lookup_salted(tokens, matched_tokens, session_hash, cache_salt) {
                Some((snap_id, tok_count)) => (Some(snap_id), tok_count),
                None => (None, 0),
            }
        } else {
            (None, 0)
        };
        let matched_disk_block_ids = if matched_disk_block_ids.iter().all(|&id| id == u32::MAX) {
            Vec::new()
        } else {
            matched_disk_block_ids
        };
        let prefix_match = PrefixMatch {
            matched_blocks,
            matched_disk_block_ids,
            matched_tokens,
            ssm_snapshot,
            ssm_snapshot_tokens,
        };
        if prefix_match.matched_tokens > 0 {
            crate::prefix_cache::record_cache_hit(prefix_match.matched_tokens);
        } else {
            crate::prefix_cache::record_cache_miss();
        }
        prefix_match
    }

    fn lookup_paired_filtered(
        &self,
        tokens: &[u32],
        block_size: usize,
        session_hash: u64,
        qsa_filter: QsaFilter,
    ) -> PrefixMatch {
        if block_size == 0 {
            crate::prefix_cache::record_cache_miss();
            return PrefixMatch::empty();
        }
        let cache_salt = crate::prefix_cache::current_cache_salt();
        let (matched_blocks, mut matched_disk_block_ids, full_matched_tokens, full_blocks) = {
            let mut inner = self.inner.lock();
            let (mut blocks, mut disk, raw_matched) =
                inner.walk_salted(tokens, block_size, qsa_filter, cache_salt);
            let full_blocks = raw_matched / block_size;
            let full_matched = full_blocks * block_size;
            // Strip any unaligned sub-block partial suffix: hybrid prefill/decode
            // must never reuse a partially-filled shared cached block in place.
            blocks.truncate(full_blocks);
            disk.truncate(full_blocks);
            if full_matched > 0 {
                inner.inc_refs_salted(tokens, block_size, full_matched, cache_salt);
            }
            (blocks, disk, full_matched, full_blocks)
        };

        let (ssm_snapshot, ssm_snapshot_tokens) = if full_matched_tokens > 0 {
            let mut idx = self.snapshot_index.lock();
            match idx.lookup_aligned_salted(
                tokens,
                full_matched_tokens,
                block_size,
                session_hash,
                cache_salt,
            ) {
                Some((snap_id, tok_count)) => (Some(snap_id), tok_count),
                None => (None, 0),
            }
        } else {
            (None, 0)
        };

        if matched_disk_block_ids.iter().all(|&id| id == u32::MAX) {
            matched_disk_block_ids.clear();
        }

        let mut prefix_match = PrefixMatch {
            matched_blocks,
            matched_disk_block_ids,
            matched_tokens: full_matched_tokens,
            ssm_snapshot,
            ssm_snapshot_tokens,
        };

        if let Some(snap_tok) = prefix_match.paired_ssm_tokens() {
            if self
                .paired_truncate_to_snapshot_floor
                .load(Ordering::Acquire)
                && prefix_match.matched_tokens > snap_tok
            {
                // PC_WRITE_FLOOR: release tree refs past `snap_blocks` and truncate
                // `matched_blocks` so recomputing `[snap_tok..]` allocates private
                // blocks rather than overwriting shared cached KV/QSA pages.
                let snap_blocks = snap_tok / block_size;
                self.inner.lock().dec_refs_range_salted(
                    tokens,
                    block_size,
                    snap_blocks,
                    full_blocks,
                    cache_salt,
                );
                prefix_match.matched_blocks.truncate(snap_blocks);
                if !prefix_match.matched_disk_block_ids.is_empty() {
                    prefix_match.matched_disk_block_ids.truncate(snap_blocks);
                }
                prefix_match.matched_tokens = snap_tok;
            }
            crate::prefix_cache::record_cache_hit(prefix_match.matched_tokens);
            prefix_match
        } else {
            if full_matched_tokens > 0 {
                tracing::info!(
                    "Prefix cache miss: {} KV tokens ({} blocks) without a restorable SSM snapshot — full prefill",
                    full_matched_tokens,
                    prefix_match.matched_blocks.len(),
                );
                self.inner.lock().dec_refs_matched_salted(
                    tokens,
                    block_size,
                    full_matched_tokens,
                    cache_salt,
                );
            }
            crate::prefix_cache::record_cache_miss();
            PrefixMatch::empty()
        }
    }

    /// Probe cached branches at the first mismatch boundary to heal BPE
    /// token-boundary drift (`"\n"+"n"` vs `"\n\n"`, `</think>` whitespace splits)
    /// while preserving exact ID matching for special/control tokens.
    fn find_byte_resume_rewrite<'a>(
        &self,
        tokens: &[u32],
        block_size: usize,
        token_bytes: impl Fn(u32) -> Option<&'a [u8]>,
        is_special_or_added: impl Fn(u32) -> bool,
    ) -> Option<ByteResumeMatch> {
        if block_size == 0 || tokens.len() < block_size {
            return None;
        }
        let cache_salt = crate::prefix_cache::current_cache_salt();
        let (raw_prefix_tokens, candidates) = {
            let inner = self.inner.lock();
            inner.candidate_cached_sequences_salted(
                tokens,
                block_size,
                MAX_BYTE_RESUME_CANDIDATES,
                cache_salt,
            )
        };
        let mut best: Option<ByteResumeMatch> = None;
        for cand in &candidates {
            if let Some(healed) =
                heal_bpe_boundary_drift(cand, tokens, &token_bytes, &is_special_or_added)
            {
                let aligned_gain = healed.block_aligned_cached_tokens(block_size);
                if aligned_gain <= raw_prefix_tokens {
                    continue;
                }
                let replace = match &best {
                    None => true,
                    Some(prev) => {
                        (aligned_gain, healed.cached_end)
                            > (
                                prev.block_aligned_cached_tokens(block_size),
                                prev.cached_end,
                            )
                    }
                };
                if replace {
                    best = Some(healed);
                }
            }
        }
        best
    }

    /// Attention-only lookup with automatic ExpertAtlas Byte Resume fallback.
    ///
    /// When BPE token-boundary drift is healed across at least one additional
    /// full KV block, returns the hit against `healed.rewritten_tokens` along
    /// with `Some(healed)` (safely backed off to full KV blocks when the seam
    /// sits mid-block).
    pub fn lookup_with_byte_resume<'a>(
        &self,
        tokens: &[u32],
        block_size: usize,
        session_hash: u64,
        token_bytes: impl Fn(u32) -> Option<&'a [u8]>,
        is_special_or_added: impl Fn(u32) -> bool,
    ) -> (PrefixMatch, Option<ByteResumeMatch>) {
        if let Some(healed) =
            self.find_byte_resume_rewrite(tokens, block_size, token_bytes, is_special_or_added)
        {
            let mut pm = self.lookup(&healed.rewritten_tokens, block_size, session_hash);
            let safe_cap = healed.block_aligned_cached_tokens(block_size);
            if !healed.is_block_aligned(block_size) && pm.matched_tokens > safe_cap {
                let safe_blocks = safe_cap / block_size;
                let cache_salt = crate::prefix_cache::current_cache_salt();
                self.inner.lock().dec_refs_tail_salted(
                    &healed.rewritten_tokens,
                    block_size,
                    safe_blocks,
                    pm.matched_tokens,
                    cache_salt,
                );
                pm.matched_blocks.truncate(safe_blocks);
                if !pm.matched_disk_block_ids.is_empty() {
                    pm.matched_disk_block_ids.truncate(safe_blocks);
                }
                pm.matched_tokens = safe_cap;
                if pm.ssm_snapshot_tokens > safe_cap {
                    if safe_cap > 0 {
                        let mut idx = self.snapshot_index.lock();
                        match idx.lookup_salted(
                            &healed.rewritten_tokens,
                            safe_cap,
                            session_hash,
                            cache_salt,
                        ) {
                            Some((snap_id, tok_count)) => {
                                pm.ssm_snapshot = Some(snap_id);
                                pm.ssm_snapshot_tokens = tok_count;
                            }
                            None => {
                                pm.ssm_snapshot = None;
                                pm.ssm_snapshot_tokens = 0;
                            }
                        }
                    } else {
                        pm.ssm_snapshot = None;
                        pm.ssm_snapshot_tokens = 0;
                    }
                }
            }
            if pm.matched_tokens > 0 {
                return (pm, Some(healed));
            }
        }
        (self.lookup(tokens, block_size, session_hash), None)
    }

    /// Hybrid (KV + SSM/PLE snapshot) lookup with automatic ExpertAtlas Byte Resume.
    pub fn lookup_paired_with_byte_resume<'a>(
        &self,
        tokens: &[u32],
        block_size: usize,
        session_hash: u64,
        token_bytes: impl Fn(u32) -> Option<&'a [u8]>,
        is_special_or_added: impl Fn(u32) -> bool,
    ) -> (PrefixMatch, Option<ByteResumeMatch>) {
        if let Some(healed) =
            self.find_byte_resume_rewrite(tokens, block_size, token_bytes, is_special_or_added)
        {
            let mut pm = self.lookup_paired(&healed.rewritten_tokens, block_size, session_hash);
            let safe_cap = healed.block_aligned_cached_tokens(block_size);
            if !healed.is_block_aligned(block_size) && pm.matched_tokens > safe_cap {
                let safe_blocks = safe_cap / block_size;
                let cache_salt = crate::prefix_cache::current_cache_salt();
                self.inner.lock().dec_refs_tail_salted(
                    &healed.rewritten_tokens,
                    block_size,
                    safe_blocks,
                    pm.matched_tokens,
                    cache_salt,
                );
                pm.matched_blocks.truncate(safe_blocks);
                if !pm.matched_disk_block_ids.is_empty() {
                    pm.matched_disk_block_ids.truncate(safe_blocks);
                }
                pm.matched_tokens = safe_cap;
                if pm.ssm_snapshot_tokens > safe_cap {
                    if safe_cap > 0 {
                        let mut idx = self.snapshot_index.lock();
                        match idx.lookup_aligned_salted(
                            &healed.rewritten_tokens,
                            safe_cap,
                            block_size,
                            session_hash,
                            cache_salt,
                        ) {
                            Some((snap_id, tok_count)) => {
                                pm.ssm_snapshot = Some(snap_id);
                                pm.ssm_snapshot_tokens = tok_count;
                            }
                            None => {
                                pm.ssm_snapshot = None;
                                pm.ssm_snapshot_tokens = 0;
                            }
                        }
                    } else {
                        pm.ssm_snapshot = None;
                        pm.ssm_snapshot_tokens = 0;
                    }
                }
            }
            if let Some(snap_tok) = pm.paired_ssm_tokens() {
                if self
                    .paired_truncate_to_snapshot_floor
                    .load(Ordering::Acquire)
                    && pm.matched_tokens > snap_tok
                {
                    let snap_blocks = snap_tok / block_size;
                    let cache_salt = crate::prefix_cache::current_cache_salt();
                    self.inner.lock().dec_refs_range_salted(
                        &healed.rewritten_tokens,
                        block_size,
                        snap_blocks,
                        pm.matched_tokens / block_size,
                        cache_salt,
                    );
                    pm.matched_blocks.truncate(snap_blocks);
                    if !pm.matched_disk_block_ids.is_empty() {
                        pm.matched_disk_block_ids.truncate(snap_blocks);
                    }
                    pm.matched_tokens = snap_tok;
                }
                return (pm, Some(healed));
            }
            if pm.matched_tokens > 0 {
                let cache_salt = crate::prefix_cache::current_cache_salt();
                self.inner.lock().dec_refs_matched_salted(
                    &healed.rewritten_tokens,
                    block_size,
                    pm.matched_tokens,
                    cache_salt,
                );
            }
        }
        (self.lookup_paired(tokens, block_size, session_hash), None)
    }
    /// Tag all live full-block nodes matching `tokens` with TripleKV [`ProtectionClass`].
    /// Returns the number of nodes tagged along the matched prefix.
    #[must_use]
    pub fn set_prefix_protection(
        &self,
        tokens: &[u32],
        block_size: usize,
        class: ProtectionClass,
    ) -> usize {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        self.inner
            .lock()
            .set_prefix_protection_salted(tokens, block_size, class, cache_salt)
    }

    /// Inspect the [`ProtectionClass`] assigned to each live full-block node matching `tokens`.
    #[must_use]
    pub fn prefix_protection(&self, tokens: &[u32], block_size: usize) -> Vec<ProtectionClass> {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        self.inner
            .lock()
            .prefix_protection_salted(tokens, block_size, cache_salt)
    }

    /// Evict up to `num_blocks` cached blocks evaluated at monotonic instant `now`.
    #[must_use]
    pub fn evict_at(&self, num_blocks: usize, now: Instant) -> EvictedBlocks {
        let (physical, disk) = self.inner.lock().evict_at(num_blocks, now);
        let disk_block_ids: Vec<u32> = disk.into_iter().filter(|&id| id != u32::MAX).collect();
        EvictedBlocks {
            physical,
            disk_block_ids,
        }
    }

    #[cfg(test)]
    pub(crate) fn salt_root_count(&self) -> usize {
        self.inner.lock().salt_root_count()
    }
}

impl PrefixCache for RadixTree {
    fn lookup(&self, tokens: &[u32], block_size: usize, session_hash: u64) -> PrefixMatch {
        self.lookup_filtered(tokens, block_size, session_hash, QsaFilter::Any)
    }

    fn lookup_qsa(&self, tokens: &[u32], block_size: usize, session_hash: u64) -> PrefixMatch {
        self.lookup_filtered(
            tokens,
            block_size,
            session_hash,
            QsaFilter::RequirePopulated,
        )
    }

    fn lookup_paired(&self, tokens: &[u32], block_size: usize, session_hash: u64) -> PrefixMatch {
        self.lookup_paired_filtered(tokens, block_size, session_hash, QsaFilter::Any)
    }

    fn lookup_paired_qsa(
        &self,
        tokens: &[u32],
        block_size: usize,
        session_hash: u64,
    ) -> PrefixMatch {
        self.lookup_paired_filtered(
            tokens,
            block_size,
            session_hash,
            QsaFilter::RequirePopulated,
        )
    }

    fn mark_blocks_qsa_populated(&self, tokens: &[u32], block_table: &[u32], block_size: usize) {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        self.inner.lock().mark_blocks_qsa_populated_salted(
            tokens,
            block_table,
            block_size,
            cache_salt,
        );
    }

    fn peek_matched_tokens(
        &self,
        tokens: &[u32],
        block_size: usize,
        session_hash: u64,
        mode: PrefixProbeMode,
    ) -> usize {
        if block_size == 0 {
            return 0;
        }
        let cache_salt = crate::prefix_cache::current_cache_salt();
        let (paired, qsa_filter) = match mode {
            PrefixProbeMode::Attention => (false, QsaFilter::Any),
            PrefixProbeMode::AttentionQsa => (false, QsaFilter::RequirePopulated),
            PrefixProbeMode::PairedHybrid => (true, QsaFilter::Any),
            PrefixProbeMode::PairedHybridQsa => (true, QsaFilter::RequirePopulated),
        };
        let raw_matched = {
            let inner = self.inner.lock();
            let (_blocks, _disk, matched) =
                inner.walk_salted(tokens, block_size, qsa_filter, cache_salt);
            matched
        };
        if !paired {
            return raw_matched;
        }
        let full_matched = (raw_matched / block_size) * block_size;
        if full_matched == 0 {
            return 0;
        }
        let mut idx = self.snapshot_index.lock();
        match idx.lookup_aligned_salted(tokens, full_matched, block_size, session_hash, cache_salt)
        {
            Some((_snap_id, tok_count)) if tok_count > 0 && tok_count <= full_matched => tok_count,
            _ => 0,
        }
    }

    fn acquire_full_blocks_quiet(&self, tokens: &[u32], block_size: usize) -> Vec<u32> {
        if block_size == 0 {
            return Vec::new();
        }
        let cache_salt = crate::prefix_cache::current_cache_salt();
        let mut inner = self.inner.lock();
        let (mut blocks, _disk, raw_matched) =
            inner.walk_salted(tokens, block_size, QsaFilter::Any, cache_salt);
        let full_blocks = raw_matched / block_size;
        let full_matched = full_blocks * block_size;
        blocks.truncate(full_blocks);
        if full_matched > 0 {
            inner.inc_refs_salted(tokens, block_size, full_matched, cache_salt);
        }
        blocks
    }

    fn insert(
        &self,
        tokens: &[u32],
        block_table: &[u32],
        disk_block_ids: &[u32],
        block_size: usize,
        matched_tokens: usize,
    ) -> Vec<u32> {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        self.inner.lock().insert_salted(
            tokens,
            block_table,
            disk_block_ids,
            block_size,
            matched_tokens,
            cache_salt,
        )
    }

    fn insert_with_snapshot(
        &self,
        tokens: &[u32],
        block_table: &[u32],
        disk_block_ids: &[u32],
        block_size: usize,
        snapshot_id: usize,
        session_hash: u64,
        matched_tokens: usize,
    ) -> (Option<usize>, Vec<u32>) {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        // Phase 1: insert tree nodes (lock inner, then release)
        let newly_acquired = self.inner.lock().insert_salted(
            tokens,
            block_table,
            disk_block_ids,
            block_size,
            matched_tokens,
            cache_salt,
        );
        // Phase 2: register snapshot in index (lock snapshot_index, inner NOT held)
        let prefix_hash = hash_token_prefix_salted(tokens, tokens.len(), cache_salt);
        let mut idx = self.snapshot_index.lock();
        let displaced = idx.insert_salted(
            prefix_hash,
            snapshot_id,
            session_hash,
            tokens.len(),
            cache_salt,
        );
        idx.stamp_ladder_salted(tokens, session_hash, cache_salt);
        (displaced, newly_acquired)
    }

    fn insert_intermediate_snapshot(
        &self,
        tokens: &[u32],
        _block_table: &[u32],
        _disk_block_ids: &[u32],
        _block_size: usize,
        snapshot_id: usize,
        session_hash: u64,
        _matched_tokens: usize,
    ) -> Option<usize> {
        // Intermediate snapshots go directly into the index with the correct
        // token boundary (tokens.len()). Tree nodes are already inserted by
        // a prior `insert()` call, which handled the ref_count bookkeeping.
        let cache_salt = crate::prefix_cache::current_cache_salt();
        let prefix_hash = hash_token_prefix_salted(tokens, tokens.len(), cache_salt);
        let mut idx = self.snapshot_index.lock();
        let displaced = idx.insert_salted(
            prefix_hash,
            snapshot_id,
            session_hash,
            tokens.len(),
            cache_salt,
        );
        idx.stamp_ladder_salted(tokens, session_hash, cache_salt);
        displaced
    }

    fn release(&self, tokens: &[u32], block_size: usize) {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        self.inner
            .lock()
            .dec_refs_salted(tokens, block_size, cache_salt);
    }

    fn release_matched(&self, tokens: &[u32], block_size: usize, matched_tokens: usize) {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        self.inner
            .lock()
            .dec_refs_matched_salted(tokens, block_size, matched_tokens, cache_salt);
    }

    fn evict(&self, num_blocks: usize) -> EvictedBlocks {
        self.evict_at(num_blocks, Instant::now())
    }

    fn evict_at(&self, num_blocks: usize, now: Instant) -> EvictedBlocks {
        RadixTree::evict_at(self, num_blocks, now)
    }

    fn set_prefix_protection(
        &self,
        tokens: &[u32],
        block_size: usize,
        class: ProtectionClass,
    ) -> usize {
        RadixTree::set_prefix_protection(self, tokens, block_size, class)
    }

    fn drain_displaced_partials(&self) -> EvictedBlocks {
        let (physical, disk) = self.inner.lock().drain_displaced_partials();
        let disk_block_ids: Vec<u32> = disk.into_iter().filter(|&id| id != u32::MAX).collect();
        EvictedBlocks {
            physical,
            disk_block_ids,
        }
    }

    fn take_newly_adopted_physical_blocks(&self) -> Vec<u32> {
        self.inner.lock().take_newly_adopted_physical_blocks()
    }

    fn evict_snapshot_lru(&self) -> Option<usize> {
        self.snapshot_index.lock().evict_lru()
    }

    fn evict_snapshot_lru_entry(&self) -> Option<EvictedSnapshot> {
        self.snapshot_index.lock().evict_lru_entry()
    }

    fn set_paired_truncate_to_snapshot_floor(&self, enabled: bool) {
        self.paired_truncate_to_snapshot_floor
            .store(enabled, Ordering::Release);
    }

    fn insert_with_noncausal_spans(
        &self,
        tokens: &[u32],
        block_table: &[u32],
        disk_block_ids: &[u32],
        block_size: usize,
        matched_tokens: usize,
        noncausal_spans: &[NonCausalSpan],
    ) -> Vec<u32> {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        self.inner.lock().insert_with_spans_salted(
            tokens,
            block_table,
            disk_block_ids,
            block_size,
            matched_tokens,
            noncausal_spans,
            cache_salt,
        )
    }

    fn insert_with_snapshot_and_noncausal_spans(
        &self,
        tokens: &[u32],
        block_table: &[u32],
        disk_block_ids: &[u32],
        block_size: usize,
        snapshot_id: usize,
        session_hash: u64,
        matched_tokens: usize,
        noncausal_spans: &[NonCausalSpan],
    ) -> (Option<usize>, Vec<u32>) {
        let cache_salt = crate::prefix_cache::current_cache_salt();
        let newly_acquired = self.inner.lock().insert_with_spans_salted(
            tokens,
            block_table,
            disk_block_ids,
            block_size,
            matched_tokens,
            noncausal_spans,
            cache_salt,
        );
        if is_interior_of_noncausal_span(tokens.len(), noncausal_spans) {
            return (Some(snapshot_id), newly_acquired);
        }
        let prefix_hash = hash_token_prefix_salted(tokens, tokens.len(), cache_salt);
        let mut idx = self.snapshot_index.lock();
        let displaced = idx.insert_salted(
            prefix_hash,
            snapshot_id,
            session_hash,
            tokens.len(),
            cache_salt,
        );
        idx.stamp_ladder_with_spans_salted(tokens, session_hash, noncausal_spans, cache_salt);
        (displaced, newly_acquired)
    }

    fn insert_intermediate_snapshot_with_noncausal_spans(
        &self,
        tokens: &[u32],
        _block_table: &[u32],
        _disk_block_ids: &[u32],
        _block_size: usize,
        snapshot_id: usize,
        session_hash: u64,
        _matched_tokens: usize,
        noncausal_spans: &[NonCausalSpan],
    ) -> Option<usize> {
        if is_interior_of_noncausal_span(tokens.len(), noncausal_spans) {
            return Some(snapshot_id);
        }
        let cache_salt = crate::prefix_cache::current_cache_salt();
        let prefix_hash = hash_token_prefix_salted(tokens, tokens.len(), cache_salt);
        let mut idx = self.snapshot_index.lock();
        let displaced = idx.insert_salted(
            prefix_hash,
            snapshot_id,
            session_hash,
            tokens.len(),
            cache_salt,
        );
        idx.stamp_ladder_with_spans_salted(tokens, session_hash, noncausal_spans, cache_salt);
        displaced
    }

    fn snapshot_count(&self) -> usize {
        self.snapshot_index.lock().len()
    }

    fn stats(&self) -> (usize, usize) {
        let inner = self.inner.lock();
        let entries = inner.num_entries();
        (entries, entries)
    }
}

#[cfg(test)]
mod layer2_audit_tests {
    use super::*;

    #[test]
    fn p0_1_subblock_pin_never_stolen_by_concurrent_partial_suffix_release() {
        // Test BOTH release orders: partial-suffix borrower first AND child borrower first.
        for release_partial_first in [true, false] {
            let tree = RadixTree::new();
            let bs = 4;

            // Seq A inserts N1 (block 10) + partial_suffix ([5, 6], block 20), then releases.
            tree.insert(&[1, 2, 3, 4, 5, 6], &[10, 20], &[], bs, 0);
            tree.release(&[1, 2, 3, 4, 5, 6], bs);

            // Seq B matches N1 + partial_suffix (block 20).
            let m_b = tree.lookup(&[1, 2, 3, 4, 5, 6], bs, 0);
            assert_eq!(m_b.matched_tokens, 6);
            assert_eq!(m_b.matched_blocks, vec![10, 20]);

            // Seq C inserts full child N2 ([5,6,7,8], block 30) and releases.
            // Block 20 is displaced but must stay deferred while Seq B is live.
            tree.insert(&[1, 2, 3, 4, 5, 6, 7, 8], &[10, 30], &[], bs, 0);
            tree.release(&[1, 2, 3, 4, 5, 6, 7, 8], bs);

            // Seq D matches N1 + sub-block child N2 (block 30).
            let m_d = tree.lookup(&[1, 2, 3, 4, 5, 6], bs, 0);
            assert_eq!(m_d.matched_tokens, 6);
            assert_eq!(m_d.matched_blocks, vec![10, 30]);

            // Unrelated sequence matching only N1 (full block) and releasing with a different
            // trailing suffix `[99, 100]` must not disturb either `(N1, [5, 6])` pin.
            let m_extra = tree.lookup(&[1, 2, 3, 4], bs, 0);
            assert_eq!(m_extra.matched_tokens, 4);
            tree.release(&[1, 2, 3, 4, 99, 100], bs);

            // Whichever of Seq B or Seq D finishes first, NEITHER block 20 nor block 30 may be evicted!
            if release_partial_first {
                tree.release_matched(&[1, 2, 3, 4, 5, 6], bs, m_b.matched_tokens);
            } else {
                tree.release_matched(&[1, 2, 3, 4, 5, 6], bs, m_d.matched_tokens);
            }
            let mid_evict = tree.evict(10);
            assert!(
                mid_evict.physical.is_empty(),
                "release_partial_first={release_partial_first}: live borrower's KV block was evicted: {:?}",
                mid_evict.physical
            );

            // Once BOTH Seq B and Seq D have released, all blocks become cleanly evictable.
            if release_partial_first {
                tree.release_matched(&[1, 2, 3, 4, 5, 6], bs, m_d.matched_tokens);
            } else {
                tree.release_matched(&[1, 2, 3, 4, 5, 6], bs, m_b.matched_tokens);
            }
            let final_evict = tree.evict(10);
            assert!(final_evict.physical.contains(&20));
            assert!(final_evict.physical.contains(&30));
            assert!(final_evict.physical.contains(&10));
        }
    }

    #[test]
    fn p0_2_case_a_partial_suffix_grown_to_full_block_no_leak_or_zombie() {
        let tree = RadixTree::new();
        let bs = 4;

        // Seq A caches N1 (block 10) + partial_suffix ([5,6], block 20) and releases.
        tree.insert(&[1, 2, 3, 4, 5, 6], &[10, 20], &[], bs, 0);
        tree.release(&[1, 2, 3, 4, 5, 6], bs);

        // Seq B matches 6 tokens (N1 + partial_suffix).
        let m_b = tree.lookup(&[1, 2, 3, 4, 5, 6], bs, 0);
        assert_eq!(m_b.matched_tokens, 6);
        assert_eq!(m_b.matched_blocks, vec![10, 20]);

        // Seq B decodes to 8 tokens (full block 21), inserts with matched_tokens = 6, then releases.
        tree.insert(&[1, 2, 3, 4, 5, 6, 7, 8], &[10, 21], &[], bs, 6);
        tree.release(&[1, 2, 3, 4, 5, 6, 7, 8], bs);

        // Newly cached full block 21 must retain baseline ref_count == 1 (not zombie 0!).
        let verify = tree.lookup(&[1, 2, 3, 4, 5, 6, 7, 8], bs, 0);
        assert_eq!(verify.matched_tokens, 8);
        assert_eq!(verify.matched_blocks, vec![10, 21]);
        tree.release(&[1, 2, 3, 4, 5, 6, 7, 8], bs);

        // All three blocks (orphaned partial 20, full 21, parent 10) must be cleanly evictable
        // with zero leaked partial_suffix_refs!
        let evicted = tree.evict(10);
        assert!(
            evicted.physical.contains(&20),
            "leaked displaced partial 20: {:?}",
            evicted.physical
        );
        assert!(
            evicted.physical.contains(&21),
            "leaked new full block 21: {:?}",
            evicted.physical
        );
        assert!(
            evicted.physical.contains(&10),
            "leaked parent block 10: {:?}",
            evicted.physical
        );
        assert_eq!(tree.stats(), (0, 0));
    }

    #[test]
    fn p0_2_case_b_subblock_child_grown_to_full_block_no_stale_nodeid_uaf() {
        let tree = RadixTree::new();
        let bs = 4;

        // Seq A caches [1..8] -> blocks [10, 30] and releases.
        tree.insert(&[1, 2, 3, 4, 5, 6, 7, 8], &[10, 30], &[], bs, 0);
        tree.release(&[1, 2, 3, 4, 5, 6, 7, 8], bs);

        // Seq B matches sub-block child N2 at 6 tokens.
        let m_b = tree.lookup(&[1, 2, 3, 4, 5, 6], bs, 0);
        assert_eq!(m_b.matched_tokens, 6);
        assert_eq!(m_b.matched_blocks, vec![10, 30]);

        // Seq B extends to [1..8] (same child N2), inserts with matched_tokens = 6, then releases.
        tree.insert(&[1, 2, 3, 4, 5, 6, 7, 8], &[10, 30], &[], bs, 6);
        tree.release(&[1, 2, 3, 4, 5, 6, 7, 8], bs);

        // Evict N2 (block 30) so its NodeId is recycled onto free_nodes.
        let ev1 = tree.evict(1);
        assert_eq!(ev1.physical, vec![30]);

        // Unrelated live Tenant X inserts a fresh prefix, allocating the recycled NodeId with ref=2.
        tree.insert(&[100, 101, 102, 103], &[99], &[], bs, 0);

        // Seq E inserts a partial suffix on N1 for [5,6], looks it up, and releases.
        // Must NOT pop any stale NodeId pointing at live Tenant X (block 99)!
        tree.insert(&[1, 2, 3, 4, 5, 6], &[10, 40], &[], bs, 0);
        tree.release(&[1, 2, 3, 4, 5, 6], bs);
        let m_e = tree.lookup(&[1, 2, 3, 4, 5, 6], bs, 0);
        assert_eq!(m_e.matched_tokens, 6);
        tree.release_matched(&[1, 2, 3, 4, 5, 6], bs, m_e.matched_tokens);

        // Live Tenant X (block 99) must NOT be evicted!
        let ev2 = tree.evict(10);
        assert!(
            !ev2.physical.contains(&99),
            "stale NodeId decremented unrelated live Tenant X: {:?}",
            ev2.physical
        );
        tree.release(&[100, 101, 102, 103], bs);
        let ev3 = tree.evict(10);
        assert_eq!(ev3.physical, vec![99]);

        // Case B2: sub-block child grown into a DIVERGING full block [5,6,9,10].
        let tree2 = RadixTree::new();
        tree2.insert(&[1, 2, 3, 4, 5, 6, 7, 8], &[10, 30], &[], bs, 0);
        tree2.release(&[1, 2, 3, 4, 5, 6, 7, 8], bs);
        let m2 = tree2.lookup(&[1, 2, 3, 4, 5, 6], bs, 0);
        assert_eq!(m2.matched_tokens, 6);
        tree2.insert(&[1, 2, 3, 4, 5, 6, 9, 10], &[10, 31], &[], bs, 6);
        tree2.release(&[1, 2, 3, 4, 5, 6, 9, 10], bs);
        let hit_new = tree2.lookup(&[1, 2, 3, 4, 5, 6, 9, 10], bs, 0);
        assert_eq!(hit_new.matched_tokens, 8);
        assert_eq!(hit_new.matched_blocks, vec![10, 31]);
        tree2.release(&[1, 2, 3, 4, 5, 6, 9, 10], bs);
        let all_ev = tree2.evict(10);
        assert!(all_ev.physical.contains(&30));
        assert!(all_ev.physical.contains(&31));
        assert!(all_ev.physical.contains(&10));
        assert_eq!(tree2.stats(), (0, 0));
    }

    #[test]
    fn p1_7_zero_block_size_and_byte_resume_midblock_backoff_truncates_snapshot() {
        let tree = RadixTree::new();
        // block_size == 0 must not panic on division by zero.
        assert!(tree.insert(&[1, 2, 3, 4], &[10], &[], 0, 0).is_empty());

        // Byte-resume vocab with BPE merge (3,3)->5 and unknown/diverging tail.
        let vocab = |id: u32| -> Option<&'static [u8]> {
            match id {
                1 => Some(b"a"),
                2 => Some(b"b"),
                3 => Some(b"\n"),
                4 => Some(b"c"),
                5 => Some(b"\n\n"),
                6 => Some(b"d"),
                7 => Some(b"e"),
                99 => Some(b"z"),
                _ => None,
            }
        };
        let is_special = |id: u32| id == 1000;

        // Cache 12 tokens (3 full blocks of 4):
        // Block 0: [1, 2, 1, 2]
        // Block 1: [3, 3, 4, 6]
        // Block 2: [1, 2, 1000, 7] (special token 1000 at index 10)
        // Store snapshot 50 at 8 tokens (block 1) and snapshot 70 at 12 tokens (block 2).
        let cached = vec![1, 2, 1, 2, 3, 3, 4, 6, 1, 2, 1000, 7];
        tree.insert(&cached, &[10, 20, 30], &[], 4, 0);
        tree.insert_intermediate_snapshot(&cached[..8], &[10, 20], &[], 4, 50, 7, 0);
        tree.insert_intermediate_snapshot(&cached[..10], &[10, 20, 30], &[], 4, 60, 7, 0);
        tree.insert_intermediate_snapshot(&cached[..12], &[10, 20, 30], &[], 4, 70, 7, 0);
        tree.release(&cached, 4);

        // Incoming merges (3,3)->5 inside block 1, matches [4,6,1,2] up to cached_end=10
        // (mid-block 2!), then diverges at index 10 (99 != special 1000).
        // `healed.cached_end == 10`, `!healed.is_block_aligned(4)`, `safe_cap == 8`.
        // Note `rewritten_tokens` = [1,2,1,2, 3,3,4,6, 1,2, 99]:
        //   - Attention `lookup` matches 10 tokens (2 full blocks + sub-block [1,2] on N3)
        //     and finds snapshot 60 at 10 tokens!
        //   - Backoff must cap `matched_tokens` to 8 AND cap `ssm_snapshot_tokens <= 8` (snapshot 50)!
        let incoming = vec![1, 2, 1, 2, 5, 4, 6, 1, 2, 99];
        let (pm, healed) = tree.lookup_with_byte_resume(&incoming, 4, 7, vocab, is_special);
        let healed = healed.expect("mid-block BPE seam should heal");
        assert_eq!(healed.cached_end, 10);
        assert!(!healed.is_block_aligned(4));
        assert_eq!(pm.matched_tokens, 8);
        assert_eq!(pm.matched_blocks, vec![10, 20]);
        assert!(
            pm.ssm_snapshot_tokens <= pm.matched_tokens,
            "snapshot_tokens {} exceeded capped matched_tokens {}",
            pm.ssm_snapshot_tokens,
            pm.matched_tokens
        );
        assert_eq!(pm.ssm_snapshot, Some(50));
        assert_eq!(pm.ssm_snapshot_tokens, 8);
        tree.release_matched(&healed.rewritten_tokens, 4, pm.matched_tokens);

        // Verify paired Byte Resume also enforces backoff when a rewritten sequence matches
        // beyond an unaligned seam (e.g. incoming resumes with tokens matching block 2 after a
        // mid-block special-token barrier that ended healing at index 10).
        // Construct a tree where `cached` has [1,2,1,2, 3,3,4,6, 1,2, 99, 7] (block 2 = [1,2,99,7])
        // and incoming has an unknown token 888 at index 10? Instead, use another cached branch
        // [1,2,1,2, 3,3,4,6, 1,2, 99, 7] with snapshot 90 at 12 and NO snapshot at 8:
        let tree_paired = RadixTree::new();
        let branch_a = vec![1, 2, 1, 2, 3, 3, 4, 6, 1, 2, 1000, 7];
        let branch_b = vec![1, 2, 1, 2, 3, 3, 4, 6, 1, 2, 99, 7];
        tree_paired.insert(&branch_a, &[10, 20, 30], &[], 4, 0);
        tree_paired.release(&branch_a, 4);
        tree_paired.insert_with_snapshot(&branch_b, &[10, 20, 40], &[], 4, 90, 7, 0);
        tree_paired.release(&branch_b, 4);
        // Make branch_a newer so it is probed, or incoming matches branch_a up to 10 (diverging
        // from 1000 with 99, 7) -> rewritten_tokens == branch_b (12 tokens) -> lookup_paired hits
        // 12 tokens + snapshot 90, THEN unaligned backoff caps to 8 tokens where NO snapshot exists,
        // so paired lookup must release refs cleanly and return empty!
        let _touch = tree_paired.lookup(&branch_a, 4, 7);
        tree_paired.release(&branch_a, 4);
        let incoming_paired = vec![1, 2, 1, 2, 5, 4, 6, 1, 2, 99, 7];
        let (pm_p, healed_p) =
            tree_paired.lookup_paired_with_byte_resume(&incoming_paired, 4, 7, vocab, is_special);
        if let Some(ref h) = healed_p {
            assert!(pm_p.ssm_snapshot_tokens <= pm_p.matched_tokens);
            if !h.is_block_aligned(4) {
                assert!(pm_p.matched_tokens <= h.block_aligned_cached_tokens(4));
            }
            tree_paired.release_matched(&h.rewritten_tokens, 4, pm_p.matched_tokens);
        } else {
            assert!(pm_p.is_empty());
        }
        // Zero leaked refs across all blocks in tree_paired!
        let ev_p = tree_paired.evict(10);
        assert!(ev_p.physical.contains(&30));
        assert!(ev_p.physical.contains(&40));
        assert!(ev_p.physical.contains(&20));
        assert!(ev_p.physical.contains(&10));
    }
}
