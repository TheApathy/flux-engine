// SPDX-License-Identifier: AGPL-3.0-only

//! Compute-time cost-density GDSF clock policy and gated D2H offload queue.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;
use std::str::FromStr;
use std::time::Instant;

use crate::prefix_cache::ProtectionClass;

/// Environment variable selecting the [`crate::radix_tree::RadixTree`] eviction policy.
pub const PREFIX_CACHE_POLICY_ENV: &str = "ATLAS_PREFIX_CACHE_POLICY";

/// Eviction strategy used by [`crate::radix_tree::RadixTree`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EvictionPolicyKind {
    #[default]
    Lru,
    GdsfCostDensity,
}

/// Error returned when parsing an unrecognized [`EvictionPolicyKind`] name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseEvictionPolicyError(String);

impl fmt::Display for ParseEvictionPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown policy {:?}; expected lru or gdsf", self.0)
    }
}
impl std::error::Error for ParseEvictionPolicyError {}

impl FromStr for EvictionPolicyKind {
    type Err = ParseEvictionPolicyError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lru" => Ok(Self::Lru),
            "gdsf" | "gdsf_cost_density" | "gdsf-cost-density" => Ok(Self::GdsfCostDensity),
            _ => Err(ParseEvictionPolicyError(s.to_string())),
        }
    }
}

/// Resolve [`EvictionPolicyKind`] from `ATLAS_PREFIX_CACHE_POLICY` (default: `Lru`).
#[must_use]
pub fn eviction_policy_from_env() -> EvictionPolicyKind {
    eviction_policy_from_lookup(|k| std::env::var(k).ok())
}

/// Pure testable helper for [`eviction_policy_from_env`].
#[must_use]
pub fn eviction_policy_from_lookup(
    mut f: impl FnMut(&str) -> Option<String>,
) -> EvictionPolicyKind {
    f(PREFIX_CACHE_POLICY_ENV)
        .filter(|s| !s.trim().is_empty())
        .and_then(|s| s.parse().ok())
        .unwrap_or(EvictionPolicyKind::Lru)
}

/// Analytical recomputation-cost and footprint model for hybrid Attention + GDN/KDA blocks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefixBlockCostModel {
    pub num_attention_layers: u32,
    pub num_linear_layers: u32,
    pub attn_ms_per_layer_block_ktok: f64,
    pub linear_ms_per_layer_block: f64,
    pub base_ffn_ms_per_block: f64,
    pub attn_kv_bytes_per_block: u64,
    pub linear_snapshot_bytes_per_block: u64,
}

impl Default for PrefixBlockCostModel {
    fn default() -> Self {
        Self::hybrid_default()
    }
}

impl PrefixBlockCostModel {
    /// Default model calibrated for 3:1 GDN/KDA + Attention hybrid architectures.
    #[must_use]
    pub const fn hybrid_default() -> Self {
        Self {
            num_attention_layers: 16,
            num_linear_layers: 48,
            attn_ms_per_layer_block_ktok: 0.015,
            linear_ms_per_layer_block: 0.008,
            base_ffn_ms_per_block: 0.05,
            attn_kv_bytes_per_block: 131_072,
            linear_snapshot_bytes_per_block: 4_096,
        }
    }

    /// Pure linear-recurrent (GDN/KDA) cost model with tiny snapshot footprint.
    #[must_use]
    pub const fn linear_recurrent(
        num_linear_layers: u32,
        linear_snapshot_bytes_per_block: u64,
    ) -> Self {
        Self {
            num_attention_layers: 0,
            num_linear_layers,
            attn_ms_per_layer_block_ktok: 0.0,
            attn_kv_bytes_per_block: 0,
            linear_snapshot_bytes_per_block,
            ..Self::hybrid_default()
        }
    }

    /// Marginal recomputation cost (ms) for one block at 1-based `depth_blocks`.
    #[must_use]
    pub fn block_recompute_cost_ms(&self, depth_blocks: usize, block_size: usize) -> f64 {
        let tokens = depth_blocks
            .saturating_mul(block_size)
            .max(block_size.max(1));
        let ktok = tokens as f64 / 1024.0;
        let attn = f64::from(self.num_attention_layers)
            * self.attn_ms_per_layer_block_ktok.max(0.0)
            * ktok;
        let lin = f64::from(self.num_linear_layers) * self.linear_ms_per_layer_block.max(0.0);
        let total = self.base_ffn_ms_per_block.max(0.0) + attn + lin;
        if total.is_finite() && total > 0.0 {
            total
        } else {
            1e-6
        }
    }

    /// Cumulative recomputation time (ms) for an entire prefix of `num_blocks` blocks.
    #[must_use]
    pub fn prefix_recompute_cost_ms(&self, num_blocks: usize, block_size: usize) -> f64 {
        if num_blocks == 0 || block_size == 0 {
            return 0.0;
        }
        let n = num_blocks as f64;
        let lin = self.base_ffn_ms_per_block.max(0.0)
            + f64::from(self.num_linear_layers) * self.linear_ms_per_layer_block.max(0.0);
        let tri = (n * (n + 1.0) * 0.5) * (block_size as f64 / 1024.0);
        let attn_k =
            f64::from(self.num_attention_layers) * self.attn_ms_per_layer_block_ktok.max(0.0);
        n * lin + attn_k * tri
    }

    /// Total cache bytes held for one block (clamped to >= 1 byte).
    #[must_use]
    pub const fn block_bytes_held(&self) -> u64 {
        let total = self
            .attn_kv_bytes_per_block
            .saturating_add(self.linear_snapshot_bytes_per_block);
        if total == 0 { 1 } else { total }
    }
}

/// Outcome of an ancestor-safe prefix lineage promotion attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AncestorPromotionResult {
    Promoted {
        pinned_blocks: Vec<u32>,
        lineage_depth: usize,
    },
    NeedsAncestorReload {
        valid_prefix_blocks: usize,
        missing_block_index: usize,
        total_blocks: usize,
    },
}

/// Configuration for [`D2hOffloadGate`], bounding background D2H traffic per decode quantum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D2hOffloadGateConfig {
    pub max_inflight_bytes: u64,
    pub quantum_budget_bytes: u64,
    pub max_queue_depth: usize,
}

impl Default for D2hOffloadGateConfig {
    fn default() -> Self {
        Self {
            max_inflight_bytes: 32 << 20,
            quantum_budget_bytes: 8 << 20,
            max_queue_depth: 1024,
        }
    }
}

/// One queued background D2H offload job for an evicted or demoted KV block.
#[derive(Clone, Copy, Debug)]
pub struct D2hOffloadTask {
    pub block_idx: u32,
    pub depth_blocks: usize,
    pub bytes: u64,
    pub priority_score: f64,
}

impl PartialEq for D2hOffloadTask {
    fn eq(&self, other: &Self) -> bool {
        self.block_idx == other.block_idx
            && self.depth_blocks == other.depth_blocks
            && self.bytes == other.bytes
            && self.priority_score.to_bits() == other.priority_score.to_bits()
    }
}

impl Eq for D2hOffloadTask {}
impl PartialOrd for D2hOffloadTask {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for D2hOffloadTask {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority_score
            .total_cmp(&other.priority_score)
            .then_with(|| self.depth_blocks.cmp(&other.depth_blocks))
            .then_with(|| other.block_idx.cmp(&self.block_idx))
            .then_with(|| self.bytes.cmp(&other.bytes))
    }
}

/// Result of attempting to enqueue a [`D2hOffloadTask`] onto [`D2hOffloadGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnqueueOutcome {
    Enqueued,
    DroppedQueueFull,
    RejectedOversized,
    RejectedInvalidPriority,
}

/// Live telemetry snapshot for [`D2hOffloadGate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D2hOffloadMetrics {
    pub enqueued: u64,
    pub dispatched: u64,
    pub completed: u64,
    pub dropped: u64,
    pub throttled_quanta: u64,
    pub inflight_bytes: u64,
    pub queued_bytes: u64,
    pub total_bytes_dispatched: u64,
}

/// Bounded background D2H offload gate preventing DMA traffic from starving decode bandwidth.
#[derive(Debug)]
pub struct D2hOffloadGate {
    config: D2hOffloadGateConfig,
    queue: BinaryHeap<D2hOffloadTask>,
    quantum_dispatched_bytes: u64,
    metrics: D2hOffloadMetrics,
}

impl D2hOffloadGate {
    #[must_use]
    pub fn new(config: D2hOffloadGateConfig) -> Self {
        Self {
            config,
            queue: BinaryHeap::new(),
            quantum_dispatched_bytes: 0,
            metrics: D2hOffloadMetrics::default(),
        }
    }

    pub fn enqueue(&mut self, task: D2hOffloadTask) -> EnqueueOutcome {
        if !task.priority_score.is_finite() {
            self.metrics.dropped += 1;
            return EnqueueOutcome::RejectedInvalidPriority;
        }
        let cap = self
            .config
            .max_inflight_bytes
            .min(self.config.quantum_budget_bytes);
        if task.bytes == 0 || task.bytes > cap {
            self.metrics.dropped += 1;
            return EnqueueOutcome::RejectedOversized;
        }
        if self.queue.len() >= self.config.max_queue_depth {
            self.metrics.dropped += 1;
            return EnqueueOutcome::DroppedQueueFull;
        }
        self.metrics.enqueued += 1;
        self.metrics.queued_bytes = self.metrics.queued_bytes.saturating_add(task.bytes);
        self.queue.push(task);
        EnqueueOutcome::Enqueued
    }

    pub fn dispatch_quantum(&mut self) -> Vec<D2hOffloadTask> {
        let mut out = Vec::new();
        while let Some(&next) = self.queue.peek() {
            let Some(nq) = self.quantum_dispatched_bytes.checked_add(next.bytes) else {
                self.metrics.throttled_quanta += 1;
                break;
            };
            let Some(ni) = self.metrics.inflight_bytes.checked_add(next.bytes) else {
                self.metrics.throttled_quanta += 1;
                break;
            };
            if nq > self.config.quantum_budget_bytes || ni > self.config.max_inflight_bytes {
                self.metrics.throttled_quanta += 1;
                break;
            }
            let Some(task) = self.queue.pop() else { break };
            self.quantum_dispatched_bytes = nq;
            self.metrics.inflight_bytes = ni;
            self.metrics.queued_bytes = self.metrics.queued_bytes.saturating_sub(task.bytes);
            self.metrics.dispatched += 1;
            self.metrics.total_bytes_dispatched = self
                .metrics
                .total_bytes_dispatched
                .saturating_add(task.bytes);
            out.push(task);
        }
        out
    }

    pub fn complete_inflight(&mut self, bytes: u64) {
        self.metrics.inflight_bytes = self.metrics.inflight_bytes.saturating_sub(bytes);
        self.metrics.completed += 1;
    }

    pub fn reset_quantum(&mut self) {
        self.quantum_dispatched_bytes = 0;
    }

    #[must_use]
    pub const fn metrics(&self) -> D2hOffloadMetrics {
        self.metrics
    }
}

/// Live hit, eviction, promotion, and offload telemetry for [`GdsfClockPolicy`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GdsfMetrics {
    pub clock_l: f64,
    pub hits: u64,
    pub evictions: u64,
    pub promotions: u64,
    pub ancestor_retries: u64,
    pub offload: D2hOffloadMetrics,
}

/// Compute-time cost-density GDSF clock (`H(i) = L + (freq_i * cost_ms_i) / bytes_held_i`).
#[derive(Debug)]
pub struct GdsfClockPolicy {
    cost_model: PrefixBlockCostModel,
    clock_l: f64,
    hits: u64,
    evictions: u64,
    promotions: u64,
    ancestor_retries: u64,
    offload_gate: D2hOffloadGate,
}

impl GdsfClockPolicy {
    #[must_use]
    pub fn new(cost_model: PrefixBlockCostModel) -> Self {
        Self::with_offload_config(cost_model, D2hOffloadGateConfig::default())
    }

    #[must_use]
    pub fn with_offload_config(
        cost_model: PrefixBlockCostModel,
        cfg: D2hOffloadGateConfig,
    ) -> Self {
        Self {
            cost_model,
            clock_l: 0.0,
            hits: 0,
            evictions: 0,
            promotions: 0,
            ancestor_retries: 0,
            offload_gate: D2hOffloadGate::new(cfg),
        }
    }

    #[must_use]
    pub const fn clock_l(&self) -> f64 {
        self.clock_l
    }

    #[must_use]
    pub fn compute_priority(&self, freq: u64, depth_blocks: usize, block_size: usize) -> f64 {
        let cost = self
            .cost_model
            .block_recompute_cost_ms(depth_blocks, block_size);
        let bytes = self.cost_model.block_bytes_held() as f64;
        self.clock_l + (freq.max(1) as f64 * cost) / bytes
    }

    #[must_use]
    pub fn initial_priority(&self, depth_blocks: usize, block_size: usize) -> f64 {
        self.compute_priority(1, depth_blocks, block_size)
    }

    pub fn record_hit(&mut self, new_freq: u64, depth_blocks: usize, block_size: usize) -> f64 {
        self.hits += 1;
        self.compute_priority(new_freq, depth_blocks, block_size)
    }

    pub fn record_eviction(&mut self, victim_priority: f64) {
        self.evictions += 1;
        if victim_priority.is_finite() && victim_priority > self.clock_l {
            self.clock_l = victim_priority;
        }
    }

    pub fn record_eviction_and_offload(
        &mut self,
        victim_priority: f64,
        block_idx: u32,
        depth_blocks: usize,
    ) -> EnqueueOutcome {
        self.record_eviction(victim_priority);
        self.offload_gate.enqueue(D2hOffloadTask {
            block_idx,
            depth_blocks,
            bytes: self.cost_model.block_bytes_held(),
            priority_score: victim_priority,
        })
    }

    /// Compare two candidates: TripleKV tier first, then GDSF `H(i)`, then `last_access`.
    #[must_use]
    pub fn compare_candidates(
        l_prot: ProtectionClass,
        l_prio: f64,
        l_acc: u64,
        r_prot: ProtectionClass,
        r_prio: f64,
        r_acc: u64,
        now: Instant,
    ) -> Ordering {
        l_prot
            .eviction_priority(now)
            .cmp(&r_prot.eviction_priority(now))
            .then_with(|| l_prio.total_cmp(&r_prio))
            .then_with(|| l_acc.cmp(&r_acc))
    }

    pub fn record_promotion(&mut self) {
        self.promotions += 1;
    }

    pub fn record_ancestor_retry(&mut self) {
        self.ancestor_retries += 1;
    }

    pub fn offload_gate_mut(&mut self) -> &mut D2hOffloadGate {
        &mut self.offload_gate
    }

    #[must_use]
    pub const fn metrics(&self) -> GdsfMetrics {
        GdsfMetrics {
            clock_l: self.clock_l,
            hits: self.hits,
            evictions: self.evictions,
            promotions: self.promotions,
            ancestor_retries: self.ancestor_retries,
            offload: self.offload_gate.metrics(),
        }
    }
}
