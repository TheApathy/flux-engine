// SPDX-License-Identifier: AGPL-3.0-only

//! Integration tests for Compute-Time Cost-Density GDSF eviction, TripleKV
//! protection ordering, gated D2H offload, and ancestor-safe retry promotion
//! in [`RadixTree`].

use std::cmp::Ordering;
use std::time::{Duration, Instant};

use crate::gdsf_clock::{
    AncestorPromotionResult, D2hOffloadGate, D2hOffloadGateConfig, D2hOffloadTask, EnqueueOutcome,
    EvictionPolicyKind, GdsfClockPolicy, PREFIX_CACHE_POLICY_ENV, PrefixBlockCostModel,
    eviction_policy_from_lookup,
};
use crate::prefix_cache::{DEFAULT_PREFETCH_TTL, PrefixCache, ProtectionClass};
use crate::radix_tree::RadixTree;

#[test]
fn gdsf_cost_model_clock_tiers_and_d2h_gate_invariants() {
    assert_eq!(
        eviction_policy_from_lookup(|_| None),
        EvictionPolicyKind::Lru
    );
    let parsed =
        eviction_policy_from_lookup(|k| (k == PREFIX_CACHE_POLICY_ENV).then(|| "gdsf".into()));
    assert_eq!(parsed, EvictionPolicyKind::GdsfCostDensity);
    assert!("invalid".parse::<EvictionPolicyKind>().is_err());

    let hybrid = PrefixBlockCostModel::hybrid_default();
    assert!(
        hybrid.block_recompute_cost_ms(4096, 16) > hybrid.block_recompute_cost_ms(128, 16) * 10.0
    );
    let lin = PrefixBlockCostModel::linear_recurrent(48, 4_096);
    assert!(
        (lin.block_recompute_cost_ms(4096, 16) - lin.block_recompute_cost_ms(128, 16)).abs() < 1e-9
    );
    assert!(lin.prefix_recompute_cost_ms(4096, 16) > lin.prefix_recompute_cost_ms(128, 16) * 30.0);

    let mut pol = GdsfClockPolicy::new(hybrid);
    let (hs, hl) = (
        pol.initial_priority(128, 16),
        pol.initial_priority(4096, 16),
    );
    pol.record_eviction(hs);
    pol.record_eviction(hs * 0.5);
    assert_eq!(pol.clock_l(), hs);

    let now = Instant::now();
    let pf = ProtectionClass::prefetched_until(now, Duration::from_secs(60));
    let cmp = GdsfClockPolicy::compare_candidates;
    assert_eq!(
        cmp(
            ProtectionClass::Cached,
            hl,
            9,
            ProtectionClass::Backup,
            hs,
            1,
            now
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp(ProtectionClass::Backup, hl, 9, pf, hs, 1, now),
        Ordering::Less
    );

    let mut gate = D2hOffloadGate::new(D2hOffloadGateConfig {
        max_inflight_bytes: 256 << 10,
        quantum_budget_bytes: 192 << 10,
        max_queue_depth: 2,
    });
    let t1 = D2hOffloadTask {
        block_idx: 1,
        depth_blocks: 64,
        bytes: 128 << 10,
        priority_score: 1.0,
    };
    let t2 = D2hOffloadTask {
        block_idx: 2,
        depth_blocks: 128,
        bytes: 128 << 10,
        priority_score: 5.0,
    };
    assert_eq!(gate.enqueue(t1), EnqueueOutcome::Enqueued);
    assert_eq!(gate.enqueue(t2), EnqueueOutcome::Enqueued);
    assert_eq!(gate.enqueue(t1), EnqueueOutcome::DroppedQueueFull);
    assert_eq!(gate.dispatch_quantum()[0].block_idx, 2);
    gate.reset_quantum();
    assert_eq!(gate.dispatch_quantum()[0].block_idx, 1);
    gate.reset_quantum();
    assert!(gate.dispatch_quantum().is_empty());
    gate.complete_inflight(256 << 10);
    assert_eq!(gate.metrics().inflight_bytes, 0);
}

fn make_prefix_tokens(prefix_tag: u32, num_blocks: usize, block_size: usize) -> Vec<u32> {
    let total = num_blocks * block_size;
    (0..total as u32)
        .map(|i| prefix_tag.wrapping_mul(1_000_003).wrapping_add(i + 1))
        .collect()
}

#[test]
fn gdsf_retains_hybrid_64k_prefix_under_pressure_where_lru_evicts_it() {
    // 128 tokens/block: 512 blocks = 65,536 tokens (64K), 16 blocks = 2,048 tokens (2K).
    let block_size = 128usize;
    let long_blocks = 512usize;
    let short_blocks = 16usize;

    let long_tokens = make_prefix_tokens(1, long_blocks, block_size);
    let short_a = make_prefix_tokens(2, short_blocks, block_size);
    let short_b = make_prefix_tokens(3, short_blocks, block_size);

    let long_phys: Vec<u32> = (0..long_blocks as u32).collect();
    let short_a_phys: Vec<u32> = (10_000..10_000 + short_blocks as u32).collect();
    let short_b_phys: Vec<u32> = (20_000..20_000 + short_blocks as u32).collect();

    // 1. Under LRU: 64K prefix was inserted first (oldest), so evicting 32 blocks
    //    destroys the tail of the 64K prefix while keeping both newer 2K prefixes.
    let lru_tree = RadixTree::with_eviction_policy(EvictionPolicyKind::Lru);
    lru_tree.insert(&long_tokens, &long_phys, &[], block_size, 0);
    lru_tree.release(&long_tokens, block_size);
    lru_tree.insert(&short_a, &short_a_phys, &[], block_size, 0);
    lru_tree.release(&short_a, block_size);
    lru_tree.insert(&short_b, &short_b_phys, &[], block_size, 0);
    lru_tree.release(&short_b, block_size);

    let lru_evicted = lru_tree.evict(short_blocks * 2);
    assert_eq!(lru_evicted.len(), short_blocks * 2);
    let lru_long_match = lru_tree.lookup(&long_tokens, block_size, 0);
    assert_eq!(
        lru_long_match.matched_tokens,
        (long_blocks - short_blocks * 2) * block_size,
        "LRU should have evicted blocks from the older 64K prefix"
    );
    lru_tree.release(&long_tokens, block_size);

    // 2. Under GDSF cost-density: 64K hybrid QSA+GDN prefix has ~17x higher marginal
    //    recompute cost density than 2K prefixes, so evicting 32 blocks reclaims both
    //    2K prefixes completely while retaining 100% of the 64K prefix!
    let gdsf_tree = RadixTree::with_eviction_policy(EvictionPolicyKind::GdsfCostDensity);
    assert_eq!(
        gdsf_tree.eviction_policy(),
        EvictionPolicyKind::GdsfCostDensity
    );
    gdsf_tree.insert(&long_tokens, &long_phys, &[], block_size, 0);
    gdsf_tree.release(&long_tokens, block_size);
    gdsf_tree.insert(&short_a, &short_a_phys, &[], block_size, 0);
    gdsf_tree.release(&short_a, block_size);
    gdsf_tree.insert(&short_b, &short_b_phys, &[], block_size, 0);
    gdsf_tree.release(&short_b, block_size);

    let gdsf_evicted = gdsf_tree.evict(short_blocks * 2);
    assert_eq!(gdsf_evicted.len(), short_blocks * 2);
    for &phys in &gdsf_evicted.physical {
        assert!(
            phys >= 10_000,
            "GDSF must evict 2K prefix blocks (>= 10_000), not 64K block {phys}"
        );
    }

    let gdsf_long_match = gdsf_tree.lookup(&long_tokens, block_size, 0);
    assert_eq!(
        gdsf_long_match.matched_tokens,
        long_blocks * block_size,
        "GDSF must retain 100% of the 64K prefix under pressure"
    );
    gdsf_tree.release(&long_tokens, block_size);

    assert_eq!(gdsf_tree.lookup(&short_a, block_size, 0).matched_tokens, 0);
    assert_eq!(gdsf_tree.lookup(&short_b, block_size, 0).matched_tokens, 0);

    let metrics = gdsf_tree.gdsf_metrics();
    assert_eq!(metrics.evictions, (short_blocks * 2) as u64);
    assert!(
        metrics.clock_l > 0.0,
        "monotonic clock L must advance on eviction"
    );
    assert!(metrics.hits >= long_blocks as u64);
}

#[test]
fn gdsf_respects_triplekv_protection_classes_and_monotonic_clock() {
    let block_size = 16usize;
    let tree = RadixTree::with_eviction_policy(EvictionPolicyKind::GdsfCostDensity);
    let now = Instant::now();

    // Insert a deeper prefix (8 blocks = 128 tokens, Cached), a shallow Backup (1 block),
    // and a shallow Prefetched (1 block). TripleKV protection must still evict Cached first!
    let deep_cached = make_prefix_tokens(10, 8, block_size);
    let shallow_backup = make_prefix_tokens(20, 1, block_size);
    let shallow_prefetched = make_prefix_tokens(30, 1, block_size);

    let deep_phys: Vec<u32> = (100..108).collect();
    tree.insert(&deep_cached, &deep_phys, &[], block_size, 0);
    tree.release(&deep_cached, block_size);

    tree.insert(&shallow_backup, &[200], &[], block_size, 0);
    tree.release(&shallow_backup, block_size);
    assert_eq!(
        tree.set_prefix_protection(&shallow_backup, block_size, ProtectionClass::Backup),
        1
    );

    tree.insert(&shallow_prefetched, &[300], &[], block_size, 0);
    tree.release(&shallow_prefetched, block_size);
    assert_eq!(
        tree.set_prefix_protection(
            &shallow_prefetched,
            block_size,
            ProtectionClass::prefetched_until(now, DEFAULT_PREFETCH_TTL),
        ),
        1
    );

    // Evicting 8 blocks must drain all 8 Cached blocks before touching Backup or Prefetched.
    let e1 = tree.evict_at(8, now);
    assert_eq!(e1.physical.len(), 8);
    assert!(e1.physical.iter().all(|&p| (100..108).contains(&p)));
    let clock_after_cached = tree.gdsf_metrics().clock_l;
    assert!(clock_after_cached > 0.0);

    // Next eviction reclaims Backup before active Prefetched.
    let e2 = tree.evict_at(1, now);
    assert_eq!(e2.physical, vec![200]);
    assert!(
        tree.gdsf_metrics().clock_l >= clock_after_cached,
        "clock L must never decrease"
    );

    // After TTL expiry, Prefetched demotes and is cleanly evictable.
    let e3 = tree.evict_at(1, now + DEFAULT_PREFETCH_TTL + Duration::from_secs(1));
    assert_eq!(e3.physical, vec![300]);
}

#[test]
fn gdsf_gated_d2h_offload_and_ancestor_safe_retry_promotion() {
    let block_size = 16usize;
    let cost_model = PrefixBlockCostModel {
        attn_kv_bytes_per_block: 64 * 1024,
        linear_snapshot_bytes_per_block: 0,
        ..PrefixBlockCostModel::hybrid_default()
    };
    let offload_cfg = D2hOffloadGateConfig {
        max_inflight_bytes: 192 * 1024,   // max 3 blocks in-flight
        quantum_budget_bytes: 128 * 1024, // max 2 blocks dispatched per quantum
        max_queue_depth: 64,
    };
    let tree =
        RadixTree::with_gdsf_config(EvictionPolicyKind::GdsfCostDensity, cost_model, offload_cfg);

    // Insert a 4-block prefix and evict its top 2 leaf blocks (simulating partial eviction).
    let tokens = make_prefix_tokens(50, 4, block_size);
    tree.insert(&tokens, &[10, 11, 12, 13], &[], block_size, 0);
    tree.release(&tokens, block_size);

    let evicted = tree.evict(2);
    assert_eq!(evicted.physical, vec![13, 12]);

    // Check D2H offload gate received the 2 evicted blocks and respects quantum cap.
    let q1 = tree.dispatch_d2h_offload_quantum();
    assert_eq!(q1.len(), 2);
    assert_eq!(
        q1[0].block_idx, 13,
        "deeper/higher-cost block dispatches first"
    );
    assert_eq!(tree.gdsf_metrics().offload.inflight_bytes, 128 * 1024);
    tree.complete_d2h_offload(128 * 1024);
    tree.reset_d2h_offload_quantum();
    assert_eq!(tree.gdsf_metrics().offload.inflight_bytes, 0);

    // Attempt ancestor-safe promotion of the full 4-block lineage while blocks 2..4 are missing.
    // Must NOT leave partial pins on blocks 0..2!
    let first_attempt =
        tree.promote_prefix_ancestor_safe(&tokens, block_size, ProtectionClass::Backup);
    assert_eq!(
        first_attempt,
        AncestorPromotionResult::NeedsAncestorReload {
            valid_prefix_blocks: 2,
            missing_block_index: 2,
            total_blocks: 4,
        }
    );
    assert_eq!(tree.gdsf_metrics().ancestor_retries, 1);
    assert_eq!(
        tree.prefix_protection(&tokens[..2 * block_size], block_size),
        vec![ProtectionClass::Cached, ProtectionClass::Cached],
        "failed promotion must not mutate ancestor protection classes"
    );

    // Reload missing blocks 2..4 (e.g., from compressed host RAM tier) using the standard
    // lookup -> insert -> release lifecycle, then retry ancestor-safe promotion.
    let m = tree.lookup(&tokens, block_size, 0);
    assert_eq!(m.matched_tokens, 2 * block_size);
    tree.insert(
        &tokens,
        &[10, 11, 112, 113],
        &[],
        block_size,
        m.matched_tokens,
    );
    tree.release(&tokens, block_size);

    let retry = tree.promote_prefix_ancestor_safe(&tokens, block_size, ProtectionClass::Backup);
    assert_eq!(
        retry,
        AncestorPromotionResult::Promoted {
            pinned_blocks: vec![10, 11, 112, 113],
            lineage_depth: 4,
        }
    );
    assert_eq!(tree.gdsf_metrics().promotions, 1);
    assert_eq!(
        tree.prefix_protection(&tokens, block_size),
        vec![ProtectionClass::Backup; 4]
    );
    // Because the promoted lineage is actively pinned (`ref_count >= 2`), eviction cannot touch it.
    assert!(tree.evict(4).is_empty());

    // Releasing the promoted pin makes it eligible for Backup-tier eviction again.
    tree.release(&tokens, block_size);
    assert_eq!(tree.evict(4).len(), 4);
}

#[test]
fn d2h_offload_gate_enforces_eq_ord_consistency_rejects_nonfinite_and_checks_u64_max_budget() {
    use std::cmp::Ordering;

    // -0.0 vs +0.0: Eq and Ord must agree (`a == b` iff `a.cmp(b) == Ordering::Equal`).
    let neg_zero = D2hOffloadTask {
        block_idx: 1,
        depth_blocks: 1,
        bytes: 100,
        priority_score: -0.0,
    };
    let pos_zero = D2hOffloadTask {
        block_idx: 1,
        depth_blocks: 1,
        bytes: 100,
        priority_score: 0.0,
    };
    assert_ne!(neg_zero, pos_zero);
    assert_eq!(neg_zero.cmp(&pos_zero), Ordering::Less);
    assert_eq!(neg_zero.cmp(&neg_zero), Ordering::Equal);

    // Non-finite priority_score must be rejected so NaN/+Inf cannot hijack the heap.
    let mut gate = D2hOffloadGate::new(D2hOffloadGateConfig {
        max_inflight_bytes: u64::MAX,
        quantum_budget_bytes: u64::MAX,
        max_queue_depth: 16,
    });
    for bad_score in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            gate.enqueue(D2hOffloadTask {
                block_idx: 99,
                depth_blocks: 0,
                bytes: 100,
                priority_score: bad_score,
            }),
            EnqueueOutcome::RejectedInvalidPriority
        );
    }

    // Dispatch budget near u64::MAX must use checked_add so a second task cannot bypass via saturation.
    assert_eq!(
        gate.enqueue(D2hOffloadTask {
            block_idx: 1,
            depth_blocks: 2,
            bytes: u64::MAX,
            priority_score: 10.0,
        }),
        EnqueueOutcome::Enqueued
    );
    assert_eq!(
        gate.enqueue(D2hOffloadTask {
            block_idx: 2,
            depth_blocks: 1,
            bytes: 1,
            priority_score: 5.0,
        }),
        EnqueueOutcome::Enqueued
    );
    let dispatched = gate.dispatch_quantum();
    assert_eq!(dispatched.len(), 1);
    assert_eq!(dispatched[0].block_idx, 1);
    assert_eq!(gate.metrics().throttled_quanta, 1);
}
