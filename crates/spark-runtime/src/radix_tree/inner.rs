// SPDX-License-Identifier: AGPL-3.0-only

//! Single-threaded radix-tree state — wrapped behind a `Mutex` in the
//! [`super::RadixTree`] public API. Token sequences are chunked at
//! `block_size` granularity; each node holds one physical KV block index.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::time::Instant;

use crate::gdsf_clock::{
    AncestorPromotionResult, D2hOffloadGateConfig, D2hOffloadTask, EvictionPolicyKind,
    GdsfClockPolicy, GdsfMetrics, PrefixBlockCostModel,
};
use crate::prefix_cache::ProtectionClass;

type NodeId = usize;

/// Whether a radix-tree walk requires populated Qwen4 QSA side-cache pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QsaFilter {
    /// Reuse any live cached block regardless of QSA side-cache state.
    Any,
    /// Stop before any block whose QSA side-cache pages were not populated.
    RequirePopulated,
}

pub(super) struct RadixNode {
    /// Children keyed by the token chunk (block_size tokens).
    children: HashMap<Vec<u32>, NodeId>,
    /// Physical KV cache block index stored at this node.
    block_idx: u32,
    /// `--high-speed-swap` disk-block ID (Phase 6.1.e). `u32::MAX` when HSS
    /// is not in use. The cache holds a refcount on this disk_id (bumped
    /// at insert time, dropped at evict time) parallel to its physical-
    /// block ref bookkeeping.
    disk_block_id: u32,
    /// Context hash: FNV-1a chain of this node's tokens + parent's context_hash.
    /// Ensures a block is only reused when the ENTIRE causal prefix matches,
    /// preventing cross-request KV contamination (vLLM-style parent-hash chain).
    context_hash: u64,
    /// Number of active sequences referencing this node.
    ref_count: u32,
    /// Monotonic access counter for LRU eviction.
    last_access: u64,
    /// Parent node (None for root).
    parent: Option<NodeId>,
    /// Token chunk that leads from parent to this node (for cleanup).
    parent_key: Option<Vec<u32>>,
    /// Partial (sub-block) suffix: the last incomplete block in a cached
    /// sequence. Stores `(partial_tokens, block_idx, disk_block_id)`
    /// where `partial_tokens.len() < block_size`. `disk_block_id == u32::MAX`
    /// when HSS isn't in use. Matched after all full blocks to cover the
    /// trailing remainder.
    partial_suffix: Option<(Vec<u32>, u32, u32)>,
    /// Number of active sequences borrowing a sub-block match on `partial_suffix`.
    /// Prevents eviction and defers reclaiming displaced partial blocks until
    /// all active borrowers release.
    partial_suffix_refs: u32,
    /// Displaced `(physical_block, disk_block_id)` pairs deferred while
    /// `partial_suffix_refs > 0`; flushed to `orphaned_*` once refs reach 0.
    pending_displaced_partials: Vec<(Option<u32>, Option<u32>)>,
    /// Minimum matched full-block depth required for this node to be a valid
    /// causal prefix match. Equals `depth` (`i + 1`) for ordinary causal blocks,
    /// and `span.end.div_ceil(block_size)` (or `usize::MAX` if `span.end` exceeds
    /// the inserted full blocks) when this block's token range overlaps a
    /// non-causal/bidirectional span `(span.start, span.end)` that has not yet
    /// closed at `(i + 1) * block_size`.
    min_commit_blocks: usize,
    /// True when any non-causal span `(span.start, span.end)` overlaps this
    /// block's token range, forbidding sub-block prefix reuse (`< block_size`).
    has_noncausal: bool,
    /// True iff Qwen4 QSA side-cache pages (`raw_ring` + `compressed_keys`)
    /// were populated for this node's physical `block_idx`. Defaults to
    /// `false` on insert and is set only when the owner of `block_idx` calls
    /// [`RadixTreeInner::mark_blocks_qsa_populated`].
    qsa_populated: bool,
    /// TripleKV eviction protection tier (`Cached` < `Backup` < active `Prefetched`).
    /// Defaults to [`ProtectionClass::Cached`], preserving exact legacy LRU order
    /// when no nodes are tagged.
    protection: ProtectionClass,
    /// 1-based full-block depth from the tree root (`0` for root/sentinel nodes).
    depth_blocks: usize,
    /// Block size (tokens) associated with this node when inserted.
    block_size_tokens: usize,
    /// Cumulative access/hit frequency for GDSF cost-density scoring.
    hit_count: u64,
    /// Cached GDSF priority `H(i) = L + (freq * cost_ms) / bytes`.
    gdsf_priority: f64,
}

fn block_overlaps_noncausal_span(
    block_idx: usize,
    block_size: usize,
    spans: &[crate::prefix_cache::NonCausalSpan],
) -> bool {
    let block_start = block_idx * block_size;
    let block_end = block_start + block_size;
    spans
        .iter()
        .any(|s| s.end > s.start && block_end > s.start && block_start < s.end)
}

/// Minimum full-block match depth required to commit block `block_idx` (`0`-indexed,
/// covering `[block_start, block_end)` where `block_end = (block_idx + 1) * block_size`).
fn required_commit_blocks_for_spans(
    block_idx: usize,
    block_size: usize,
    inserted_full_blocks: usize,
    spans: &[crate::prefix_cache::NonCausalSpan],
) -> usize {
    let block_start = block_idx * block_size;
    let block_end = block_start + block_size;
    let mut min_blocks = block_idx + 1;
    for span in spans {
        if span.end <= span.start {
            continue;
        }
        // If this block contains any token from `[span.start, span.end)` AND
        // the span has not finished by `block_end` (`block_end < span.end`), OR
        // `span.end` is unaligned inside a later block, require matching through
        // `span.end.div_ceil(block_size)` full blocks (or `usize::MAX` if the
        // inserted sequence never completed that full block).
        let overlaps_span = block_end > span.start && block_start < span.end;
        if overlaps_span {
            let close_blocks = span.end.div_ceil(block_size);
            if close_blocks > inserted_full_blocks {
                return usize::MAX;
            }
            if close_blocks > min_blocks {
                min_blocks = close_blocks;
            }
        }
    }
    min_blocks
}

/// Combine a parent context hash with a token chunk to produce a child context hash.
/// Uses FNV-1a for speed (~ns per block). The chain guarantees that two nodes with
/// identical token chunks but different prefixes get different context_hashes.
fn context_hash_combine(parent_hash: u64, tokens: &[u32]) -> u64 {
    let mut h = parent_hash;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3); // FNV-1a prime
    }
    h
}

/// Tracks active sub-block borrows anchored at `(parent_node_id, suffix_tokens)`.
///
/// Because `PrefixCache::release` / `release_matched` identifies a borrow solely by
/// `(tokens, block_size, matched_tokens)`, two concurrent live sequences with identical
/// `(parent, suffix)` can pin different underlying targets (e.g. an older `partial_suffix`
/// vs a newly inserted full child node) and release in arbitrary order. Holding one shared
/// pin on every target in the group until `active_refs` reaches zero ensures neither
/// sequence can steal the other's pin or expose a live physical block to eviction.
#[derive(Default)]
struct SubblockPinGroup {
    active_refs: u32,
    pinned_children: Vec<NodeId>,
    holds_partial_ref: bool,
}

enum SubblockMatch {
    Child { child_id: NodeId, suffix: Vec<u32> },
    Partial { suffix: Vec<u32> },
}

/// Inner state protected by mutex.
pub(super) struct RadixTreeInner {
    nodes: Vec<RadixNode>,
    /// Indices of deleted nodes available for reuse.
    free_nodes: Vec<NodeId>,
    root: NodeId,
    /// Per-salt sentinel root nodes for non-zero `cache_salt` isolation (`0` uses `root`).
    /// Reclaimed automatically onto `free_nodes` once their last child block is evicted.
    salt_roots: HashMap<u64, NodeId>,
    access_counter: u64,
    /// Active sub-block pin groups acquired by `walk_and_pin`, keyed by
    /// `(parent_node_id, suffix_tokens)`.
    subblock_pins: HashMap<(NodeId, Vec<u32>), SubblockPinGroup>,
    /// Orphaned physical KV blocks displaced when a `partial_suffix` was
    /// cleared or replaced; drained by `drain_displaced_partials` or `evict`.
    orphaned_phys: Vec<u32>,
    /// Orphaned HSS disk-block IDs displaced when a `partial_suffix` was
    /// cleared or replaced; drained by `drain_displaced_partials` or `evict`.
    orphaned_disk: Vec<u32>,
    /// Physical KV block IDs newly adopted into the tree by recent `insert*`
    /// calls so the caller can `inc_ref` each block in `PagedKvCache` exactly
    /// once.
    newly_adopted_phys: Vec<u32>,
    /// Active eviction strategy (defaults to `Lru` so existing behavior is unchanged).
    eviction_policy: EvictionPolicyKind,
    /// Compute-time cost-density GDSF clock & gated D2H offload queue.
    gdsf_clock: GdsfClockPolicy,
}

impl RadixTreeInner {
    pub(super) fn with_policy_and_offload(
        eviction_policy: EvictionPolicyKind,
        cost_model: PrefixBlockCostModel,
        offload_config: D2hOffloadGateConfig,
    ) -> Self {
        let root = RadixNode {
            children: HashMap::new(),
            block_idx: u32::MAX,     // sentinel — root has no block
            disk_block_id: u32::MAX, // sentinel — root has no disk slot either
            context_hash: 0,         // root context hash is 0
            ref_count: 0,
            last_access: 0,
            parent: None,
            parent_key: None,
            partial_suffix: None,
            partial_suffix_refs: 0,
            pending_displaced_partials: Vec::new(),
            min_commit_blocks: 0,
            has_noncausal: false,
            qsa_populated: true,
            protection: ProtectionClass::Cached,
            depth_blocks: 0,
            block_size_tokens: 0,
            hit_count: 0,
            gdsf_priority: 0.0,
        };
        Self {
            nodes: vec![root],
            free_nodes: Vec::new(),
            root: 0,
            salt_roots: HashMap::new(),
            access_counter: 0,
            subblock_pins: HashMap::new(),
            orphaned_phys: Vec::new(),
            orphaned_disk: Vec::new(),
            newly_adopted_phys: Vec::new(),
            eviction_policy,
            gdsf_clock: GdsfClockPolicy::with_offload_config(cost_model, offload_config),
        }
    }

    pub(super) const fn eviction_policy(&self) -> EvictionPolicyKind {
        self.eviction_policy
    }

    pub(super) const fn gdsf_metrics(&self) -> GdsfMetrics {
        self.gdsf_clock.metrics()
    }

    pub(super) fn dispatch_d2h_offload_quantum(&mut self) -> Vec<D2hOffloadTask> {
        self.gdsf_clock.offload_gate_mut().dispatch_quantum()
    }

    pub(super) fn complete_d2h_offload(&mut self, bytes: u64) {
        self.gdsf_clock.offload_gate_mut().complete_inflight(bytes);
    }

    pub(super) fn reset_d2h_offload_quantum(&mut self) {
        self.gdsf_clock.offload_gate_mut().reset_quantum();
    }

    fn record_node_hit(&mut self, node_id: NodeId) {
        let node = &mut self.nodes[node_id];
        node.hit_count = node.hit_count.saturating_add(1);
        let freq = node.hit_count;
        let depth = node.depth_blocks;
        let block_size = node.block_size_tokens;
        node.gdsf_priority = self.gdsf_clock.record_hit(freq, depth, block_size);
    }

    #[inline]
    fn root_for_salt(&self, cache_salt: u64) -> Option<NodeId> {
        if cache_salt == 0 {
            Some(self.root)
        } else {
            self.salt_roots.get(&cache_salt).copied()
        }
    }

    fn ensure_root_for_salt(&mut self, cache_salt: u64) -> NodeId {
        if cache_salt == 0 {
            return self.root;
        }
        if let Some(&id) = self.salt_roots.get(&cache_salt) {
            return id;
        }
        let node = RadixNode {
            children: HashMap::new(),
            block_idx: u32::MAX,     // sentinel — salt root has no block
            disk_block_id: u32::MAX, // sentinel — salt root has no disk slot
            context_hash: cache_salt,
            ref_count: 0,
            last_access: 0,
            parent: None,
            parent_key: None,
            partial_suffix: None,
            partial_suffix_refs: 0,
            pending_displaced_partials: Vec::new(),
            min_commit_blocks: 0,
            has_noncausal: false,
            qsa_populated: true,
            protection: ProtectionClass::Cached,
            depth_blocks: 0,
            block_size_tokens: 0,
            hit_count: 0,
            gdsf_priority: 0.0,
        };
        let id = self.alloc_node(node);
        self.salt_roots.insert(cache_salt, id);
        id
    }

    pub(super) fn next_access(&mut self) -> u64 {
        self.access_counter += 1;
        self.access_counter
    }

    pub(super) fn alloc_node(&mut self, node: RadixNode) -> NodeId {
        if let Some(id) = self.free_nodes.pop() {
            self.nodes[id] = node;
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(node);
            id
        }
    }

    /// Walk the tree matching block-aligned token chunks, optionally stopping
    /// before any node whose `qsa_populated` flag is `false`
    /// (`QsaFilter::RequirePopulated`).
    /// Returns (matched_blocks, matched_disk_block_ids, matched_tokens). The
    /// disk-id vec parallels matched_blocks; entries are `u32::MAX` on nodes
    /// that were inserted before HSS engaged (caller's responsibility to
    /// filter / treat MAX as "no disk-side ref to bump"). Snapshot lookup is
    /// now handled by the separate SsmSnapshotIndex after the walk completes.
    pub(super) fn walk_salted(
        &self,
        tokens: &[u32],
        block_size: usize,
        qsa_filter: QsaFilter,
        cache_salt: u64,
    ) -> (Vec<u32>, Vec<u32>, usize) {
        let Some(mut current) = self.root_for_salt(cache_salt) else {
            return (Vec::new(), Vec::new(), 0);
        };
        let require_qsa = matches!(qsa_filter, QsaFilter::RequirePopulated);
        let mut matched_blocks = Vec::new();
        let mut matched_disk = Vec::new();
        let mut matched_min_commit = Vec::new();
        let mut matched_tokens = 0;
        let mut parent_ctx_hash: u64 = cache_salt;

        let num_full_blocks = tokens.len() / block_size;
        for i in 0..num_full_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            let expected_hash = context_hash_combine(parent_ctx_hash, chunk);
            match self.nodes[current].children.get(chunk) {
                Some(&child)
                    if self.nodes[child].context_hash == expected_hash
                        && self.nodes[child].ref_count > 0
                        && (!require_qsa || self.nodes[child].qsa_populated) =>
                {
                    // Context chain matches AND block is still live — tentatively record.
                    matched_blocks.push(self.nodes[child].block_idx);
                    matched_disk.push(self.nodes[child].disk_block_id);
                    matched_min_commit.push(self.nodes[child].min_commit_blocks);
                    matched_tokens += block_size;
                    parent_ctx_hash = expected_hash;
                    current = child;
                }
                _ => break, // Token match but context mismatch, freed block, or unpopulated QSA — stop.
            }
        }

        // Enforce non-causal/bidirectional span closure: any block whose
        // `min_commit_blocks` exceeds the matched full-block depth lies inside
        // an unclosed non-causal span `(span.start, span.end)` and must roll
        // back to the deepest causal checkpoint `<= span.start`.
        let raw_full_blocks = matched_blocks.len();
        let mut valid_full_blocks = raw_full_blocks;
        while valid_full_blocks > 0 {
            if let Some(violating_idx) =
                (0..valid_full_blocks).rfind(|&idx| matched_min_commit[idx] > valid_full_blocks)
            {
                valid_full_blocks = violating_idx;
            } else {
                break;
            }
        }
        if valid_full_blocks < raw_full_blocks {
            matched_blocks.truncate(valid_full_blocks);
            matched_disk.truncate(valid_full_blocks);
            matched_tokens = valid_full_blocks * block_size;
            return (matched_blocks, matched_disk, matched_tokens);
        }

        // Sub-block matching: when remaining tokens don't fill a full block,
        // check two locations for a match:
        // 1. A child node whose key starts with the remaining tokens (the child
        //    covers a full block but we only need a prefix of it — safe ONLY
        //    when that child node is purely causal, i.e., `min_commit_blocks <= num_full_blocks + 1`,
        //    actually strictly causal `min_commit_blocks == num_full_blocks + 1` and not non-causal!).
        // 2. A partial suffix stored on the current node.
        let remainder = tokens.len() - matched_tokens;
        if remainder > 0 && remainder < block_size && matched_tokens == num_full_blocks * block_size
        {
            let suffix = &tokens[matched_tokens..];
            let mut found = false;
            for (key, &child_id) in &self.nodes[current].children {
                if key.len() >= suffix.len() && &key[..suffix.len()] == suffix {
                    let expected = context_hash_combine(parent_ctx_hash, key);
                    if self.nodes[child_id].context_hash == expected
                        && self.nodes[child_id].ref_count > 0
                        && (!require_qsa || self.nodes[child_id].qsa_populated)
                        && !self.nodes[child_id].has_noncausal
                        && self.nodes[child_id].min_commit_blocks == num_full_blocks + 1
                    {
                        matched_blocks.push(self.nodes[child_id].block_idx);
                        matched_disk.push(self.nodes[child_id].disk_block_id);
                        matched_tokens += remainder;
                        found = true;
                        break;
                    }
                }
            }
            if !found
                && !require_qsa
                && let Some((ref partial_toks, partial_block, partial_disk)) =
                    self.nodes[current].partial_suffix
                && partial_toks.len() >= suffix.len()
                && &partial_toks[..suffix.len()] == suffix
            {
                matched_blocks.push(partial_block);
                matched_disk.push(partial_disk);
                matched_tokens += remainder;
            }
        }

        (matched_blocks, matched_disk, matched_tokens)
    }

    /// Walk the tree and atomically pin every matched node — including any
    /// sub-block child match or `partial_suffix` match — so concurrent `evict`
    /// cannot free any physical KV block returned in the match before the
    /// caller calls `release` / `release_matched`.
    pub(super) fn walk_and_pin_salted(
        &mut self,
        tokens: &[u32],
        block_size: usize,
        qsa_filter: QsaFilter,
        cache_salt: u64,
    ) -> (Vec<u32>, Vec<u32>, usize) {
        let Some(mut current) = self.root_for_salt(cache_salt) else {
            return (Vec::new(), Vec::new(), 0);
        };
        let require_qsa = matches!(qsa_filter, QsaFilter::RequirePopulated);
        let mut matched_nodes = Vec::new();
        let mut matched_blocks = Vec::new();
        let mut matched_disk = Vec::new();
        let mut matched_min_commit = Vec::new();
        let mut matched_tokens = 0;
        let mut parent_ctx_hash: u64 = cache_salt;

        let num_full_blocks = tokens.len() / block_size;
        for i in 0..num_full_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            let expected_hash = context_hash_combine(parent_ctx_hash, chunk);
            match self.nodes[current].children.get(chunk) {
                Some(&child)
                    if self.nodes[child].context_hash == expected_hash
                        && self.nodes[child].ref_count > 0
                        && (!require_qsa || self.nodes[child].qsa_populated) =>
                {
                    matched_nodes.push(child);
                    matched_blocks.push(self.nodes[child].block_idx);
                    matched_disk.push(self.nodes[child].disk_block_id);
                    matched_min_commit.push(self.nodes[child].min_commit_blocks);
                    matched_tokens += block_size;
                    parent_ctx_hash = expected_hash;
                    current = child;
                }
                _ => break,
            }
        }

        let raw_full_blocks = matched_blocks.len();
        let mut valid_full_blocks = raw_full_blocks;
        while valid_full_blocks > 0 {
            if let Some(violating_idx) =
                (0..valid_full_blocks).rfind(|&idx| matched_min_commit[idx] > valid_full_blocks)
            {
                valid_full_blocks = violating_idx;
            } else {
                break;
            }
        }
        if valid_full_blocks < raw_full_blocks {
            matched_nodes.truncate(valid_full_blocks);
            matched_blocks.truncate(valid_full_blocks);
            matched_disk.truncate(valid_full_blocks);
            matched_tokens = valid_full_blocks * block_size;
            if !matched_nodes.is_empty() {
                let access = self.next_access();
                for node_id in matched_nodes {
                    self.nodes[node_id].ref_count += 1;
                    self.nodes[node_id].last_access = access;
                    if matches!(
                        self.nodes[node_id].protection,
                        ProtectionClass::Prefetched { .. }
                    ) {
                        self.nodes[node_id].protection = ProtectionClass::Cached;
                    }
                    self.record_node_hit(node_id);
                }
            }
            return (matched_blocks, matched_disk, matched_tokens);
        }

        let mut subblock_match: Option<SubblockMatch> = None;
        let remainder = tokens.len() - matched_tokens;
        if remainder > 0 && remainder < block_size && matched_tokens == num_full_blocks * block_size
        {
            let suffix = &tokens[matched_tokens..];
            for (key, &child_id) in &self.nodes[current].children {
                if key.len() >= suffix.len() && &key[..suffix.len()] == suffix {
                    let expected = context_hash_combine(parent_ctx_hash, key);
                    if self.nodes[child_id].context_hash == expected
                        && self.nodes[child_id].ref_count > 0
                        && (!require_qsa || self.nodes[child_id].qsa_populated)
                        && !self.nodes[child_id].has_noncausal
                        && self.nodes[child_id].min_commit_blocks == num_full_blocks + 1
                    {
                        matched_blocks.push(self.nodes[child_id].block_idx);
                        matched_disk.push(self.nodes[child_id].disk_block_id);
                        matched_tokens += remainder;
                        subblock_match = Some(SubblockMatch::Child {
                            child_id,
                            suffix: suffix.to_vec(),
                        });
                        break;
                    }
                }
            }
            if subblock_match.is_none()
                && !require_qsa
                && let Some((ref partial_toks, partial_block, partial_disk)) =
                    self.nodes[current].partial_suffix
                && partial_toks.len() >= suffix.len()
                && &partial_toks[..suffix.len()] == suffix
            {
                matched_blocks.push(partial_block);
                matched_disk.push(partial_disk);
                matched_tokens += remainder;
                subblock_match = Some(SubblockMatch::Partial {
                    suffix: suffix.to_vec(),
                });
            }
        }

        if matched_tokens > 0 {
            let access = self.next_access();
            for node_id in matched_nodes {
                self.nodes[node_id].ref_count += 1;
                self.nodes[node_id].last_access = access;
                if matches!(
                    self.nodes[node_id].protection,
                    ProtectionClass::Prefetched { .. }
                ) {
                    self.nodes[node_id].protection = ProtectionClass::Cached;
                }
                self.record_node_hit(node_id);
            }
            match subblock_match {
                Some(SubblockMatch::Child { child_id, suffix }) => {
                    self.nodes[child_id].last_access = access;
                    if matches!(
                        self.nodes[child_id].protection,
                        ProtectionClass::Prefetched { .. }
                    ) {
                        self.nodes[child_id].protection = ProtectionClass::Cached;
                    }
                    self.record_node_hit(child_id);
                    let group = self.subblock_pins.entry((current, suffix)).or_default();
                    group.active_refs += 1;
                    if !group.pinned_children.contains(&child_id) {
                        group.pinned_children.push(child_id);
                        self.nodes[child_id].ref_count += 1;
                    }
                }
                Some(SubblockMatch::Partial { suffix }) => {
                    let group = self.subblock_pins.entry((current, suffix)).or_default();
                    group.active_refs += 1;
                    if !group.holds_partial_ref {
                        group.holds_partial_ref = true;
                        self.nodes[current].partial_suffix_refs += 1;
                    }
                }
                None => {}
            }
        }

        (matched_blocks, matched_disk, matched_tokens)
    }

    /// Mark full-block nodes along `tokens` as QSA-populated only where the
    /// stored physical `block_idx` equals `block_table[i]`.
    pub(super) fn mark_blocks_qsa_populated_salted(
        &mut self,
        tokens: &[u32],
        block_table: &[u32],
        block_size: usize,
        cache_salt: u64,
    ) {
        if block_size == 0 {
            return;
        }
        let Some(mut current) = self.root_for_salt(cache_salt) else {
            return;
        };
        let mut parent_ctx_hash: u64 = cache_salt;
        let num_blocks = (tokens.len() / block_size).min(block_table.len());
        for i in 0..num_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            let expected_hash = context_hash_combine(parent_ctx_hash, chunk);
            match self.nodes[current].children.get(chunk) {
                Some(&child) if self.nodes[child].context_hash == expected_hash => {
                    if self.nodes[child].block_idx == block_table[i] {
                        self.nodes[child].qsa_populated = true;
                    }
                    parent_ctx_hash = expected_hash;
                    current = child;
                }
                _ => break,
            }
        }
    }

    /// Increment ref_count on all nodes along the matched path.
    pub(super) fn inc_refs_salted(
        &mut self,
        tokens: &[u32],
        block_size: usize,
        num_matched: usize,
        cache_salt: u64,
    ) {
        let Some(mut current) = self.root_for_salt(cache_salt) else {
            return;
        };
        let access = self.next_access();
        let num_blocks = num_matched / block_size;

        for i in 0..num_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            if let Some(&child) = self.nodes[current].children.get(chunk) {
                self.nodes[child].ref_count += 1;
                self.nodes[child].last_access = access;
                if matches!(
                    self.nodes[child].protection,
                    ProtectionClass::Prefetched { .. }
                ) {
                    self.nodes[child].protection = ProtectionClass::Cached;
                }
                self.record_node_hit(child);
                current = child;
            } else {
                break;
            }
        }
    }

    /// Tag all live full-block nodes matching `tokens` with TripleKV `class`.
    /// Returns the number of nodes tagged along the matched prefix.
    pub(super) fn set_prefix_protection_salted(
        &mut self,
        tokens: &[u32],
        block_size: usize,
        class: ProtectionClass,
        cache_salt: u64,
    ) -> usize {
        if block_size == 0 {
            return 0;
        }
        let Some(mut current) = self.root_for_salt(cache_salt) else {
            return 0;
        };
        let mut parent_ctx_hash: u64 = cache_salt;
        let mut tagged = 0usize;
        let num_full_blocks = tokens.len() / block_size;
        for i in 0..num_full_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            let expected_hash = context_hash_combine(parent_ctx_hash, chunk);
            match self.nodes[current].children.get(chunk) {
                Some(&child)
                    if self.nodes[child].context_hash == expected_hash
                        && self.nodes[child].ref_count > 0 =>
                {
                    self.nodes[child].protection = class;
                    tagged += 1;
                    parent_ctx_hash = expected_hash;
                    current = child;
                }
                _ => break,
            }
        }
        tagged
    }

    /// Return the [`ProtectionClass`] of each live full-block node matching `tokens`.
    pub(super) fn prefix_protection_salted(
        &self,
        tokens: &[u32],
        block_size: usize,
        cache_salt: u64,
    ) -> Vec<ProtectionClass> {
        if block_size == 0 {
            return Vec::new();
        }
        let Some(mut current) = self.root_for_salt(cache_salt) else {
            return Vec::new();
        };
        let mut parent_ctx_hash: u64 = cache_salt;
        let mut classes = Vec::new();
        let num_full_blocks = tokens.len() / block_size;
        for i in 0..num_full_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            let expected_hash = context_hash_combine(parent_ctx_hash, chunk);
            match self.nodes[current].children.get(chunk) {
                Some(&child)
                    if self.nodes[child].context_hash == expected_hash
                        && self.nodes[child].ref_count > 0 =>
                {
                    classes.push(self.nodes[child].protection);
                    parent_ctx_hash = expected_hash;
                    current = child;
                }
                _ => break,
            }
        }
        classes
    }

    /// Atomically verify and promote every ancestor along `tokens` from root to leaf.
    ///
    /// If any ancestor block is missing, leaves all node refcounts and protection tiers
    /// unchanged and reports the first missing ancestor index so the caller can reload
    /// the missing lineage and retry cleanly.
    pub(super) fn promote_prefix_ancestor_safe_salted(
        &mut self,
        tokens: &[u32],
        block_size: usize,
        class: ProtectionClass,
        cache_salt: u64,
    ) -> AncestorPromotionResult {
        if block_size == 0 {
            self.gdsf_clock.record_ancestor_retry();
            return AncestorPromotionResult::NeedsAncestorReload {
                valid_prefix_blocks: 0,
                missing_block_index: 0,
                total_blocks: 0,
            };
        }
        let num_full_blocks = tokens.len() / block_size;
        if num_full_blocks == 0 {
            return AncestorPromotionResult::Promoted {
                pinned_blocks: Vec::new(),
                lineage_depth: 0,
            };
        }
        let Some(mut current) = self.root_for_salt(cache_salt) else {
            self.gdsf_clock.record_ancestor_retry();
            return AncestorPromotionResult::NeedsAncestorReload {
                valid_prefix_blocks: 0,
                missing_block_index: 0,
                total_blocks: num_full_blocks,
            };
        };

        let mut lineage_nodes = Vec::with_capacity(num_full_blocks);
        let mut pinned_blocks = Vec::with_capacity(num_full_blocks);
        let mut parent_ctx_hash = cache_salt;
        for i in 0..num_full_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            let expected_hash = context_hash_combine(parent_ctx_hash, chunk);
            match self.nodes[current].children.get(chunk) {
                Some(&child)
                    if self.nodes[child].context_hash == expected_hash
                        && self.nodes[child].ref_count > 0
                        && self.nodes[child].block_idx != u32::MAX =>
                {
                    lineage_nodes.push(child);
                    pinned_blocks.push(self.nodes[child].block_idx);
                    parent_ctx_hash = expected_hash;
                    current = child;
                }
                _ => {
                    self.gdsf_clock.record_ancestor_retry();
                    return AncestorPromotionResult::NeedsAncestorReload {
                        valid_prefix_blocks: i,
                        missing_block_index: i,
                        total_blocks: num_full_blocks,
                    };
                }
            }
        }

        let access = self.next_access();
        for node_id in lineage_nodes {
            self.nodes[node_id].ref_count += 1;
            self.nodes[node_id].last_access = access;
            self.nodes[node_id].protection = class;
            self.record_node_hit(node_id);
        }
        self.gdsf_clock.record_promotion();
        AncestorPromotionResult::Promoted {
            pinned_blocks,
            lineage_depth: num_full_blocks,
        }
    }

    /// Decrement ref_count on all nodes along the matched path (including any
    /// sub-block child or `partial_suffix` pin acquired by `walk_and_pin`).
    pub(super) fn dec_refs_salted(&mut self, tokens: &[u32], block_size: usize, cache_salt: u64) {
        self.dec_refs_matched_salted(tokens, block_size, tokens.len(), cache_salt);
    }

    /// Decrement the nodes acquired by a lookup of `num_matched` tokens,
    /// including any sub-block child or `partial_suffix` pin when
    /// `num_matched % block_size != 0`.
    pub(super) fn dec_refs_matched_salted(
        &mut self,
        tokens: &[u32],
        block_size: usize,
        num_matched: usize,
        cache_salt: u64,
    ) {
        if block_size == 0 {
            return;
        }
        self.dec_refs_tail_salted(tokens, block_size, 0, num_matched, cache_salt);
    }

    /// Decrement `ref_count` on full-block nodes in `[keep_blocks, prev_full_blocks)`
    /// AND unpin any sub-block tail at `prev_matched_tokens` (when
    /// `prev_matched_tokens % block_size != 0` and `prev_full_blocks >= keep_blocks`).
    pub(super) fn dec_refs_tail_salted(
        &mut self,
        tokens: &[u32],
        block_size: usize,
        keep_blocks: usize,
        prev_matched_tokens: usize,
        cache_salt: u64,
    ) {
        if block_size == 0 {
            return;
        }
        let Some(mut current) = self.root_for_salt(cache_salt) else {
            return;
        };
        let prev = prev_matched_tokens.min(tokens.len());
        let prev_full_blocks = prev / block_size;
        let has_subblock = !prev.is_multiple_of(block_size);
        let mut reached_full = 0usize;

        for i in 0..prev_full_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            if let Some(&child) = self.nodes[current].children.get(chunk) {
                if i >= keep_blocks && self.nodes[child].ref_count > 0 {
                    self.nodes[child].ref_count -= 1;
                }
                current = child;
                reached_full = i + 1;
            } else {
                break;
            }
        }

        if has_subblock && reached_full == prev_full_blocks && prev_full_blocks >= keep_blocks {
            let suffix = &tokens[prev_full_blocks * block_size..prev];
            self.release_subblock_pin(current, suffix);
        }
    }

    fn release_subblock_pin(&mut self, parent: NodeId, suffix: &[u32]) {
        let pin_key = (parent, suffix.to_vec());
        let should_remove = match self.subblock_pins.get_mut(&pin_key) {
            Some(group) => {
                group.active_refs = group.active_refs.saturating_sub(1);
                group.active_refs == 0
            }
            None => false,
        };
        if !should_remove {
            return;
        }
        if let Some(group) = self.subblock_pins.remove(&pin_key) {
            for child_id in group.pinned_children {
                if self.nodes[child_id].block_idx != u32::MAX && self.nodes[child_id].ref_count > 0
                {
                    self.nodes[child_id].ref_count -= 1;
                }
            }
            if group.holds_partial_ref && self.nodes[parent].partial_suffix_refs > 0 {
                self.nodes[parent].partial_suffix_refs -= 1;
                if self.nodes[parent].partial_suffix_refs == 0 {
                    let deferred =
                        std::mem::take(&mut self.nodes[parent].pending_displaced_partials);
                    for (phys, disk) in deferred {
                        if let Some(b) = phys {
                            self.orphaned_phys.push(b);
                        }
                        if let Some(d) = disk {
                            self.orphaned_disk.push(d);
                        }
                    }
                }
            }
        }
    }

    fn scrub_node_from_subblock_pins(&mut self, evicted_id: NodeId) {
        self.subblock_pins.retain(|(parent_id, _), group| {
            if *parent_id == evicted_id {
                return false;
            }
            group.pinned_children.retain(|&cid| cid != evicted_id);
            group.active_refs > 0 && (!group.pinned_children.is_empty() || group.holds_partial_ref)
        });
    }

    /// Decrement `ref_count` on full-block nodes in `[start_block, end_block)`
    /// along `tokens`. Used when paired hybrid lookup trims deeper KV blocks
    /// down to `PC_WRITE_FLOOR` (`ssm_snapshot_tokens / block_size`).
    pub(super) fn dec_refs_range_salted(
        &mut self,
        tokens: &[u32],
        block_size: usize,
        start_block: usize,
        end_block: usize,
        cache_salt: u64,
    ) {
        if block_size == 0 || start_block >= end_block {
            return;
        }
        self.dec_refs_tail_salted(
            tokens,
            block_size,
            start_block,
            end_block * block_size,
            cache_salt,
        );
    }

    fn record_displaced_partial(
        &mut self,
        node_id: NodeId,
        old_phys: Option<u32>,
        old_disk: Option<u32>,
    ) {
        if old_phys.is_none() && old_disk.is_none() {
            return;
        }
        if self.nodes[node_id].partial_suffix_refs > 0 {
            self.nodes[node_id]
                .pending_displaced_partials
                .push((old_phys, old_disk));
        } else {
            if let Some(b) = old_phys {
                self.orphaned_phys.push(b);
            }
            if let Some(d) = old_disk {
                self.orphaned_disk.push(d);
            }
        }
    }

    pub(super) fn drain_displaced_partials(&mut self) -> (Vec<u32>, Vec<u32>) {
        (
            std::mem::take(&mut self.orphaned_phys),
            std::mem::take(&mut self.orphaned_disk),
        )
    }

    pub(super) fn take_newly_adopted_physical_blocks(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.newly_adopted_phys)
    }

    /// Reconstruct up to `max_candidates` live cached token sequences diverging
    /// at the deepest full-block match of `tokens`, ordered by `last_access`
    /// descending so recent multi-turn sessions are probed first.
    pub(super) fn candidate_cached_sequences_salted(
        &self,
        tokens: &[u32],
        block_size: usize,
        max_candidates: usize,
        cache_salt: u64,
    ) -> (usize, Vec<Vec<u32>>) {
        if block_size == 0 || max_candidates == 0 {
            return (0, Vec::new());
        }
        let Some(mut current) = self.root_for_salt(cache_salt) else {
            return (0, Vec::new());
        };
        let mut parent_ctx_hash: u64 = cache_salt;
        let mut matched_full_blocks = 0usize;
        let num_full_blocks = tokens.len() / block_size;

        for i in 0..num_full_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            let expected_hash = context_hash_combine(parent_ctx_hash, chunk);
            match self.nodes[current].children.get(chunk) {
                Some(&child)
                    if self.nodes[child].context_hash == expected_hash
                        && self.nodes[child].ref_count > 0 =>
                {
                    matched_full_blocks += 1;
                    parent_ctx_hash = expected_hash;
                    current = child;
                }
                _ => break,
            }
        }

        let matched_prefix_len = matched_full_blocks * block_size;
        let base_prefix = &tokens[..matched_prefix_len];

        let mut child_branches: Vec<(&[u32], NodeId, u64)> = self.nodes[current]
            .children
            .iter()
            .filter_map(|(chunk, &child_id)| {
                let expected = context_hash_combine(parent_ctx_hash, chunk);
                let node = &self.nodes[child_id];
                (node.context_hash == expected && node.ref_count > 0).then_some((
                    chunk.as_slice(),
                    child_id,
                    node.last_access,
                ))
            })
            .collect();
        child_branches.sort_by(|a, b| b.2.cmp(&a.2));
        child_branches.truncate(max_candidates);

        let mut out = Vec::with_capacity(child_branches.len() + 1);
        for (first_chunk, start_id, _) in child_branches {
            let mut seq = Vec::with_capacity(base_prefix.len() + block_size * 4);
            seq.extend_from_slice(base_prefix);
            seq.extend_from_slice(first_chunk);
            let mut cursor = start_id;
            let mut cursor_hash = self.nodes[cursor].context_hash;
            loop {
                let next_best = self.nodes[cursor]
                    .children
                    .iter()
                    .filter_map(|(chunk, &cid)| {
                        let expected = context_hash_combine(cursor_hash, chunk);
                        let n = &self.nodes[cid];
                        (n.context_hash == expected && n.ref_count > 0).then_some((
                            chunk.as_slice(),
                            cid,
                            n.last_access,
                        ))
                    })
                    .max_by_key(|&(_, _, access)| access);
                if let Some((chunk, cid, _)) = next_best {
                    seq.extend_from_slice(chunk);
                    cursor = cid;
                    cursor_hash = self.nodes[cursor].context_hash;
                } else {
                    if let Some((ref partial_toks, _, _)) = self.nodes[cursor].partial_suffix {
                        seq.extend_from_slice(partial_toks);
                    }
                    break;
                }
            }
            out.push(seq);
        }

        if let Some((ref partial_toks, _, _)) = self.nodes[current].partial_suffix
            && matched_prefix_len > 0
            && out.len() < max_candidates
        {
            let mut seq = Vec::with_capacity(base_prefix.len() + partial_toks.len());
            seq.extend_from_slice(base_prefix);
            seq.extend_from_slice(partial_toks);
            out.push(seq);
        }

        (matched_prefix_len, out)
    }

    /// Insert blocks into the tree. Skips blocks that already exist.
    /// Snapshot storage is handled externally by SsmSnapshotIndex.
    ///
    /// `matched_tokens` is the prefix length the inserting sequence already
    /// acquired via `lookup()`'s `inc_refs` (those nodes' ref_count was
    /// bumped by walk and will be balanced by the eventual `release`). For
    /// blocks past that offset the inserting sequence holds no walk-ref but
    /// `release` will still dec_ref them — so we pre-bump here to keep the
    /// cache's baseline ref (=1) alive across the release. Without this the
    /// very first sequence to cache a prompt immediately renders its own
    /// cache entry un-findable on exit (`walk` requires `ref_count > 0`).
    pub(super) fn insert_salted(
        &mut self,
        tokens: &[u32],
        block_table: &[u32],
        disk_block_ids: &[u32],
        block_size: usize,
        matched_tokens: usize,
        cache_salt: u64,
    ) -> Vec<u32> {
        self.insert_with_spans_salted(
            tokens,
            block_table,
            disk_block_ids,
            block_size,
            matched_tokens,
            &[],
            cache_salt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert_with_spans_salted(
        &mut self,
        tokens: &[u32],
        block_table: &[u32],
        disk_block_ids: &[u32],
        block_size: usize,
        matched_tokens: usize,
        noncausal_spans: &[crate::prefix_cache::NonCausalSpan],
        cache_salt: u64,
    ) -> Vec<u32> {
        if block_size == 0 {
            return Vec::new();
        }
        let matched = matched_tokens.min(tokens.len());
        let matched_full_blocks = matched / block_size;
        let matched_full_tokens = matched_full_blocks * block_size;
        let matched_has_subblock = matched > matched_full_tokens;

        let num_full_blocks = tokens.len() / block_size;
        let num_blocks = num_full_blocks.min(block_table.len());
        if num_blocks == 0 {
            if matched_has_subblock
                && matched_full_blocks == 0
                && tokens.len() > matched
                && let Some(start_root) = self.root_for_salt(cache_salt)
            {
                self.release_subblock_pin(start_root, &tokens[..matched]);
            }
            return Vec::new();
        }
        let access = self.next_access();
        let start_root = self.ensure_root_for_salt(cache_salt);
        let mut current = start_root;
        let mut parent_ctx_hash: u64 = cache_salt;
        let hss_active = !disk_block_ids.is_empty();
        debug_assert!(
            !hss_active || disk_block_ids.len() == block_table.len(),
            "disk_block_ids length mismatch: {} vs {}",
            disk_block_ids.len(),
            block_table.len(),
        );

        let mut newly_acquired: Vec<u32> = Vec::new();

        for i in 0..num_blocks {
            let chunk = &tokens[i * block_size..(i + 1) * block_size];
            let ctx_hash = context_hash_combine(parent_ctx_hash, chunk);
            let token_start = i * block_size;
            if matched_has_subblock && i == matched_full_blocks {
                // This sequence grew a sub-block match into a full block; release
                // its prior sub-block pin now because its eventual `release` will
                // walk full blocks and will not release `(current, old_suffix)`.
                self.release_subblock_pin(current, &tokens[matched_full_tokens..matched]);
            }
            let is_seq_owned = token_start >= matched_full_tokens;
            let min_commit =
                required_commit_blocks_for_spans(i, block_size, num_blocks, noncausal_spans);
            let has_noncausal = block_overlaps_noncausal_span(i, block_size, noncausal_spans);
            let disk_id = if hss_active {
                disk_block_ids[i]
            } else {
                u32::MAX
            };

            if let Some(&child) = self.nodes[current].children.get(chunk) {
                self.nodes[child].last_access = access;
                self.nodes[child].context_hash = ctx_hash;
                if min_commit > self.nodes[child].min_commit_blocks {
                    self.nodes[child].min_commit_blocks = min_commit;
                }
                self.nodes[child].has_noncausal |= has_noncausal;
                if self.nodes[child].ref_count == 0 {
                    self.nodes[child].ref_count = 1; // restore cache's ref
                }
                // When a full-prefill sequence (`is_seq_owned`) inserts fresh
                // physical blocks over an idle cached prefix whose node holds
                // a different physical block (`ref_count <= 1`), adopt the
                // active sequence's block and orphan the idle duplicate so the
                // two copies do not both stay pinned and exhaust the KV pool.
                if is_seq_owned
                    && self.nodes[child].ref_count <= 1
                    && self.nodes[child].partial_suffix_refs == 0
                    && self.nodes[child].block_idx != u32::MAX
                    && self.nodes[child].block_idx != block_table[i]
                {
                    let old_phys = self.nodes[child].block_idx;
                    let old_disk = self.nodes[child].disk_block_id;
                    self.orphaned_phys.push(old_phys);
                    if old_disk != u32::MAX && old_disk != disk_id {
                        self.orphaned_disk.push(old_disk);
                    }
                    self.nodes[child].block_idx = block_table[i];
                    self.nodes[child].disk_block_id = disk_id;
                    self.nodes[child].qsa_populated = false;
                    self.newly_adopted_phys.push(block_table[i]);
                    if hss_active && disk_id != u32::MAX {
                        newly_acquired.push(disk_id);
                    }
                } else if hss_active
                    && self.nodes[child].disk_block_id == u32::MAX
                    && disk_id != u32::MAX
                {
                    self.nodes[child].disk_block_id = disk_id;
                    newly_acquired.push(disk_id);
                }
                if is_seq_owned {
                    self.nodes[child].ref_count += 1;
                }
                self.record_node_hit(child);
                parent_ctx_hash = ctx_hash;
                current = child;
            } else {
                let prior_partial = self.nodes[current].partial_suffix.take();
                let prior_partial_phys = prior_partial.as_ref().map(|p| p.1);
                let prior_partial_disk = prior_partial.as_ref().map(|p| p.2);
                if let Some((_, old_block, old_disk)) = prior_partial {
                    let disp_phys = (old_block != block_table[i]).then_some(old_block);
                    let disp_disk =
                        (old_disk != u32::MAX && old_disk != disk_id).then_some(old_disk);
                    self.record_displaced_partial(current, disp_phys, disp_disk);
                }
                let depth_blocks = i + 1;
                let gdsf_priority = self.gdsf_clock.initial_priority(depth_blocks, block_size);
                let node = RadixNode {
                    children: HashMap::new(),
                    block_idx: block_table[i],
                    disk_block_id: disk_id,
                    context_hash: ctx_hash,
                    ref_count: if is_seq_owned { 2 } else { 1 },
                    last_access: access,
                    parent: Some(current),
                    parent_key: Some(chunk.to_vec()),
                    partial_suffix: None,
                    partial_suffix_refs: 0,
                    pending_displaced_partials: Vec::new(),
                    min_commit_blocks: min_commit,
                    has_noncausal,
                    qsa_populated: false,
                    protection: ProtectionClass::Cached,
                    depth_blocks,
                    block_size_tokens: block_size,
                    hit_count: 1,
                    gdsf_priority,
                };
                let child_id = self.alloc_node(node);
                self.nodes[current]
                    .children
                    .insert(chunk.to_vec(), child_id);
                if prior_partial_phys != Some(block_table[i]) {
                    self.newly_adopted_phys.push(block_table[i]);
                }
                if hss_active && disk_id != u32::MAX && prior_partial_disk != Some(disk_id) {
                    newly_acquired.push(disk_id);
                }
                parent_ctx_hash = ctx_hash;
                current = child_id;
            }
        }

        if matched_has_subblock && num_blocks == matched_full_blocks && tokens.len() > matched {
            self.release_subblock_pin(current, &tokens[matched_full_tokens..matched]);
        }

        let remainder = tokens.len() % block_size;
        let partial_start = num_full_blocks * block_size;
        let partial_touches_noncausal = noncausal_spans
            .iter()
            .any(|s| s.end > s.start && tokens.len() > s.start && partial_start < s.end);
        if remainder > 0
            && !partial_touches_noncausal
            && block_table.len() > num_full_blocks
            && current != start_root
        {
            let partial_toks = tokens[partial_start..].to_vec();
            let partial_block = block_table[num_full_blocks];
            let partial_disk = if hss_active && disk_block_ids.len() > num_full_blocks {
                disk_block_ids[num_full_blocks]
            } else {
                u32::MAX
            };
            let prior = self.nodes[current].partial_suffix.replace((
                partial_toks,
                partial_block,
                partial_disk,
            ));
            let prior_phys = prior.as_ref().map(|p| p.1);
            let prior_disk = prior.as_ref().map(|p| p.2);
            if prior_phys != Some(partial_block) {
                self.newly_adopted_phys.push(partial_block);
            }
            if let Some((_, old_block, old_disk)) = prior {
                let disp_phys = (old_block != partial_block).then_some(old_block);
                let disp_disk =
                    (old_disk != u32::MAX && old_disk != partial_disk).then_some(old_disk);
                self.record_displaced_partial(current, disp_phys, disp_disk);
            }
            if hss_active && partial_disk != u32::MAX && prior_disk != Some(partial_disk) {
                newly_acquired.push(partial_disk);
            }
        }

        newly_acquired
    }

    /// Evict up to `num_blocks` cached blocks (reclaiming orphaned displaced
    /// partial-suffix blocks first, then LRU leaf nodes at baseline refcount
    /// `ref_count <= 1` with no active borrowers).
    ///
    /// Evicting a leaf that also owns a `partial_suffix` frees both its full
    /// block and its partial block (so up to `num_blocks + 1` physical blocks
    /// may be returned). Returns physical block indices that were freed plus
    /// disk-block IDs (Phase 6.1.e). When HSS isn't in use, `u32::MAX`
    /// sentinels are filtered out by the public-trait wrapper into
    /// `EvictedBlocks::disk_block_ids`.
    /// Evict up to `num_blocks` cached blocks evaluated at monotonic instant `now`.
    ///
    /// Leaf victim selection follows TripleKV's 3-queue protection priority:
    /// `Cached` (incl. expired `Prefetched`) -> `Backup` -> active `Prefetched`,
    /// with strict LRU (`last_access` ascending) within each protection tier.
    /// When all nodes remain in the default `Cached` tier, behavior is identical
    /// to legacy LRU.
    pub(super) fn evict_at(&mut self, num_blocks: usize, now: Instant) -> (Vec<u32>, Vec<u32>) {
        let mut freed_phys = Vec::new();
        let mut freed_disk = Vec::new();
        if num_blocks == 0 {
            return (freed_phys, freed_disk);
        }

        // First reclaim any orphaned blocks/disk refs displaced when a
        // `partial_suffix` was cleared or overwritten on a prior insert.
        while freed_phys.len() < num_blocks {
            let Some(phys) = self.orphaned_phys.pop() else {
                break;
            };
            freed_phys.push(phys);
        }
        if !self.orphaned_disk.is_empty() {
            freed_disk.append(&mut self.orphaned_disk);
        }

        loop {
            if freed_phys.len() >= num_blocks {
                break;
            }

            let mut best: Option<(NodeId, ProtectionClass, f64, u64)> = None;
            for (id, node) in self.nodes.iter().enumerate() {
                if id == self.root {
                    continue;
                }
                if node.ref_count <= 1
                    && node.partial_suffix_refs == 0
                    && node.children.is_empty()
                    && node.block_idx != u32::MAX
                {
                    let is_better = match best {
                        None => true,
                        Some((_, best_prot, best_prio, best_access)) => {
                            match self.eviction_policy {
                                EvictionPolicyKind::Lru => {
                                    (node.protection.eviction_priority(now), node.last_access)
                                        < (best_prot.eviction_priority(now), best_access)
                                }
                                EvictionPolicyKind::GdsfCostDensity => {
                                    GdsfClockPolicy::compare_candidates(
                                        node.protection,
                                        node.gdsf_priority,
                                        node.last_access,
                                        best_prot,
                                        best_prio,
                                        best_access,
                                        now,
                                    ) == Ordering::Less
                                }
                            }
                        }
                    };
                    if is_better {
                        best = Some((id, node.protection, node.gdsf_priority, node.last_access));
                    }
                }
            }

            match best {
                Some((node_id, _, victim_priority, _)) => {
                    let block = self.nodes[node_id].block_idx;
                    let disk = self.nodes[node_id].disk_block_id;
                    let victim_depth = self.nodes[node_id].depth_blocks;
                    if self.eviction_policy == EvictionPolicyKind::GdsfCostDensity {
                        let _ = self.gdsf_clock.record_eviction_and_offload(
                            victim_priority,
                            block,
                            victim_depth,
                        );
                    }
                    freed_phys.push(block);
                    freed_disk.push(disk);

                    if let Some((_, partial_block, partial_disk)) =
                        self.nodes[node_id].partial_suffix.take()
                    {
                        freed_phys.push(partial_block);
                        freed_disk.push(partial_disk);
                    }
                    let deferred =
                        std::mem::take(&mut self.nodes[node_id].pending_displaced_partials);
                    for (phys, d) in deferred {
                        if let Some(b) = phys {
                            freed_phys.push(b);
                        }
                        if let Some(did) = d {
                            freed_disk.push(did);
                        }
                    }

                    if let Some(parent_id) = self.nodes[node_id].parent
                        && let Some(key) = self.nodes[node_id].parent_key.clone()
                    {
                        self.nodes[parent_id].children.remove(&key);
                        if parent_id != self.root
                            && self.nodes[parent_id].parent.is_none()
                            && self.nodes[parent_id].block_idx == u32::MAX
                            && self.nodes[parent_id].children.is_empty()
                            && self.nodes[parent_id].partial_suffix.is_none()
                            && self.nodes[parent_id].partial_suffix_refs == 0
                        {
                            let salt = self.nodes[parent_id].context_hash;
                            self.salt_roots.remove(&salt);
                            self.nodes[parent_id].context_hash = 0;
                            self.nodes[parent_id].qsa_populated = false;
                            self.scrub_node_from_subblock_pins(parent_id);
                            self.free_nodes.push(parent_id);
                        }
                    }

                    self.scrub_node_from_subblock_pins(node_id);
                    self.nodes[node_id].block_idx = u32::MAX;
                    self.nodes[node_id].disk_block_id = u32::MAX;
                    self.nodes[node_id].children.clear();
                    self.nodes[node_id].parent = None;
                    self.nodes[node_id].parent_key = None;
                    self.nodes[node_id].partial_suffix = None;
                    self.nodes[node_id].partial_suffix_refs = 0;
                    self.nodes[node_id].qsa_populated = false;
                    self.nodes[node_id].protection = ProtectionClass::Cached;
                    self.nodes[node_id].depth_blocks = 0;
                    self.nodes[node_id].block_size_tokens = 0;
                    self.nodes[node_id].hit_count = 0;
                    self.nodes[node_id].gdsf_priority = 0.0;
                    self.free_nodes.push(node_id);
                }
                None => break,
            }
        }

        (freed_phys, freed_disk)
    }

    pub(super) fn num_entries(&self) -> usize {
        // Count non-root, non-deleted nodes.
        self.nodes
            .iter()
            .enumerate()
            .filter(|(id, n)| *id != self.root && n.block_idx != u32::MAX)
            .count()
    }

    #[cfg(test)]
    pub(super) fn salt_root_count(&self) -> usize {
        self.salt_roots.len()
    }
}
