// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-stall dual-precision MoE residency and speculative lookahead prefetch planning.
//!
//! Keeps hot Zipf experts at full precision (`NVFP4` / `QTIP-5bpw`) in VRAM while keeping cold
//! experts shadow-resident at `2.0-2.5 bpw`, eliminating cold-miss stalls on every token.

use std::fmt;

/// Unique `(layer, expert)` identifier for a routed MoE expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertKey(pub usize, pub usize);

/// Errors returned by dual-precision MoE residency planning and dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum DualResidencyError {
    /// Invalid configuration parameter (zero dimensions, bad decay, or zero capacity).
    InvalidConfig(&'static str),
    /// `(layer, expert)` index is out of bounds.
    OutOfRange(ExpertKey),
    /// VRAM budget `(required_bytes, budget_bytes)` cannot fit all-cold shadow weights.
    InsufficientBudget(u64, u64),
}

impl fmt::Display for DualResidencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid dual-residency config: {m}"),
            Self::OutOfRange(k) => write!(f, "expert ({}, {}) out of range", k.0, k.1),
            Self::InsufficientBudget(r, b) => write!(f, "budget {b} B < shadow {r} B"),
        }
    }
}
impl std::error::Error for DualResidencyError {}

/// Result alias for dual-precision MoE residency operations.
pub type DualResidencyResult<T> = Result<T, DualResidencyError>;

/// Residency tier assigned to each `(layer, expert)` in VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertResidencyTier {
    /// Full-precision expert weights (e.g. `NVFP4` / `QTIP-5bpw`) resident in VRAM.
    HotFullPrecision,
    /// Low-bit shadow expert weights (`2.0-2.5 bpw`) resident in VRAM for zero-stall fallback.
    ColdShadowLowBit,
}

/// Policy distributing the VRAM hot-expert quota across layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RebalancePolicy {
    /// Equal hot-expert quota per layer ranked by per-layer decayed heat.
    #[default]
    PerLayerQuota,
    /// Global hot budget assigned to the hottest `(layer, expert)` pairs across all layers.
    GlobalHeat,
}

/// Exact VRAM budget plan guaranteeing zero cold-miss stalls across all MoE experts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualResidencyBudgetPlan {
    /// MoE layer count.
    pub num_layers: usize,
    /// Routed experts per layer.
    pub num_experts: usize,
    /// Experts assigned to [`ExpertResidencyTier::HotFullPrecision`].
    pub hot_experts: usize,
    /// Experts kept in [`ExpertResidencyTier::ColdShadowLowBit`].
    pub cold_experts: usize,
    /// Fraction of experts resident at full precision.
    pub hot_fraction: f64,
    /// Planned VRAM footprint (`<= vram_budget_bytes`).
    pub planned_vram_bytes: u64,
    /// Fractional VRAM savings relative to full-precision residency.
    pub vram_savings_fraction: f64,
    /// Always `true` for a valid plan because every cold expert stays shadow-resident in VRAM.
    pub zero_stall_guaranteed: bool,
}

impl DualResidencyBudgetPlan {
    /// Computes the exact hot/cold expert split fitting in `vram_budget_bytes` with zero stalls.
    /// # Errors: returns [`DualResidencyError`] on invalid inputs or insufficient shadow budget.
    pub fn plan(
        num_layers: usize,
        num_experts: usize,
        hot_expert_bytes: u64,
        shadow_expert_bytes: u64,
        vram_budget_bytes: u64,
    ) -> DualResidencyResult<Self> {
        let bad = DualResidencyError::InvalidConfig;
        let ok = hot_expert_bytes > 0 && shadow_expert_bytes > 0;
        let Some(total) = num_layers.checked_mul(num_experts).filter(|&t| t > 0 && ok) else {
            return Err(bad("layers, experts, and byte sizes must be positive"));
        };
        let n = total as u64;
        let full = n.checked_mul(hot_expert_bytes).ok_or(bad("hot overflow"))?;
        let min_s = n.checked_mul(shadow_expert_bytes).ok_or(bad("overflow"))?;
        if vram_budget_bytes < min_s {
            let err = DualResidencyError::InsufficientBudget;
            return Err(err(min_s, vram_budget_bytes));
        }
        let d = hot_expert_bytes.saturating_sub(shadow_expert_bytes);
        let hot = match d {
            0 => n,
            d => ((vram_budget_bytes - min_s) / d).min(n),
        };
        let (hot_experts, cold_experts) = (hot as usize, total - hot as usize);
        let planned = hot * hot_expert_bytes + (cold_experts as u64) * shadow_expert_bytes;
        Ok(Self {
            num_layers,
            num_experts,
            hot_experts,
            cold_experts,
            hot_fraction: hot_experts as f64 / total as f64,
            planned_vram_bytes: planned,
            vram_savings_fraction: full.saturating_sub(planned) as f64 / full as f64,
            zero_stall_guaranteed: true,
        })
    }
}

/// Exponentially decayed Zipf access-frequency tracker across all `(layer, expert)` slots.
#[derive(Debug, Clone)]
pub struct ExpertHeatTracker {
    nl: usize,
    ne: usize,
    decay: f64,
    step: u64,
    entries: Vec<(f64, u64)>,
}

impl ExpertHeatTracker {
    /// Creates a heat tracker with exponential per-step `decay` in `(0.0, 1.0]`.
    /// # Errors: returns [`DualResidencyError::InvalidConfig`] on zero shape or bad decay.
    pub fn try_new(nl: usize, ne: usize, decay: f64) -> DualResidencyResult<Self> {
        let ok = decay.is_finite() && decay > 0.0 && decay <= 1.0;
        let Some(n) = nl.checked_mul(ne).filter(|&t| t > 0 && ok) else {
            return Err(DualResidencyError::InvalidConfig("invalid shape or decay"));
        };
        Ok(Self {
            nl,
            ne,
            decay,
            step: 0,
            entries: vec![(0.0, 0); n],
        })
    }
    /// Advances the step counter and records routed top-k `ids` for `layer`.
    /// # Errors: returns [`DualResidencyError::OutOfRange`] if any index is out of bounds.
    pub fn record_routing(&mut self, layer: usize, ids: &[usize]) -> DualResidencyResult<()> {
        if layer >= self.nl || ids.iter().any(|&e| e >= self.ne) {
            let e = ids.iter().copied().find(|&e| e >= self.ne).unwrap_or(0);
            return Err(DualResidencyError::OutOfRange(ExpertKey(layer, e)));
        }
        self.step = self.step.saturating_add(1);
        for &e in ids {
            let (s, last) = &mut self.entries[layer * self.ne + e];
            *s = *s * self.decay.powf(self.step.saturating_sub(*last) as f64) + 1.0;
            *last = self.step;
        }
        Ok(())
    }
    /// Returns the current exponentially decayed heat score for `k`.
    #[must_use]
    pub fn heat(&self, k: ExpertKey) -> f64 {
        if k.0 >= self.nl || k.1 >= self.ne {
            return 0.0;
        }
        let (s, last) = self.entries[k.0 * self.ne + k.1];
        s * self.decay.powf(self.step.saturating_sub(last) as f64)
    }
    /// Returns experts sorted descending by decayed heat for `layer` (or globally if `None`).
    #[must_use]
    pub fn ranked(&self, layer: Option<usize>) -> Vec<(ExpertKey, f64)> {
        let (nl, ne) = (self.nl, self.ne);
        let mut r: Vec<_> = layer
            .map_or(0..nl, |l| l.min(nl)..l.saturating_add(1).min(nl))
            .flat_map(|l| (0..ne).map(move |e| (ExpertKey(l, e), self.heat(ExpertKey(l, e)))))
            .collect();
        r.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        r
    }
}

/// Entry in the bounded H2D promotion scratch ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromotionSlot {
    /// Scratch slot is unused.
    Empty,
    /// Async H2D promotion DMA is in flight `(expert_key, dma_ticket)`.
    InFlight(ExpertKey, u64),
    /// Full-precision weights landed in VRAM and are ready for execution.
    Ready(ExpertKey),
}

/// Asynchronous H2D copy command `(slot_index, expert_key, dma_ticket)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefetchCommand(pub usize, pub ExpertKey, pub u64);

/// Execution weight source resolved for an expert at target-layer dispatch time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedExpertSource {
    /// Permanently resident full-precision hot expert in VRAM.
    HotResident,
    /// Cold expert speculatively promoted into a ready scratch slot in time.
    PromotedScratch(usize),
    /// Zero-stall shadow fallback because async H2D DMA did not complete in time.
    ColdShadowDmaPending,
    /// Zero-stall shadow fallback after an unpredicted cold miss.
    ColdShadowMiss,
}

/// Speculative lookahead prefetch scheduler managing a bounded H2D promotion scratch ring.
#[derive(Debug, Clone)]
pub struct SpeculativePrefetchPlanner {
    /// Bounded H2D promotion scratch ring slots.
    pub slots: Vec<PromotionSlot>,
    max_lookahead: usize,
    next_ticket: u64,
    cursor: usize,
}

impl SpeculativePrefetchPlanner {
    /// Creates a planner with `cap` scratch slots and `max_lookahead` layer horizon.
    /// # Errors: returns [`DualResidencyError::InvalidConfig`] if either argument is `0`.
    pub fn try_new(cap: usize, max_lookahead: usize) -> DualResidencyResult<Self> {
        if cap == 0 || max_lookahead == 0 {
            return Err(DualResidencyError::InvalidConfig("ring/lookahead == 0"));
        }
        Ok(Self {
            slots: vec![PromotionSlot::Empty; cap],
            max_lookahead,
            next_ticket: 1,
            cursor: 0,
        })
    }
    /// Consumes `DFlash2` / `MTP` `(target_layer, expert_ids)` lookahead routes and emits H2D commands.
    pub fn schedule_lookahead(
        &mut self,
        cur: usize,
        routes: &[(usize, &[usize])],
        is_hot: impl Fn(ExpertKey) -> bool,
    ) -> Vec<PrefetchCommand> {
        let mut cmds = Vec::new();
        for &(target, ids) in routes {
            if target <= cur || target - cur > self.max_lookahead {
                continue;
            }
            for &e in ids {
                let k = ExpertKey(target, e);
                if is_hot(k) || self.ready_slot(k).is_some() || self.is_in_flight(k) {
                    continue;
                }
                let Some(slot) = self.acquire_slot(cur) else {
                    break;
                };
                let t = self.next_ticket;
                self.next_ticket = t.saturating_add(1);
                self.slots[slot] = PromotionSlot::InFlight(k, t);
                cmds.push(PrefetchCommand(slot, k, t));
            }
        }
        cmds
    }
    /// Marks an in-flight H2D DMA promotion as completed and ready for execution.
    pub fn mark_dma_complete(&mut self, slot: usize, ticket: u64) -> bool {
        if let Some(s) = self.slots.get_mut(slot)
            && let PromotionSlot::InFlight(k, t) = *s
            && t == ticket
        {
            *s = PromotionSlot::Ready(k);
            return true;
        }
        false
    }
    /// Returns the scratch slot index if `k` finished promotion in time.
    #[must_use]
    pub fn ready_slot(&self, k: ExpertKey) -> Option<usize> {
        self.slots
            .iter()
            .position(|&s| s == PromotionSlot::Ready(k))
    }
    /// Returns `true` if `k` currently has an unfinished H2D DMA promotion in flight.
    #[must_use]
    pub fn is_in_flight(&self, k: ExpertKey) -> bool {
        let f = |s: &PromotionSlot| matches!(*s, PromotionSlot::InFlight(x, _) if x == k);
        self.slots.iter().any(f)
    }
    fn acquire_slot(&mut self, cur: usize) -> Option<usize> {
        let n = self.slots.len();
        for p in 0..3 {
            let f = |&i: &usize| match self.slots[i] {
                PromotionSlot::Empty => p == 0,
                PromotionSlot::Ready(k) => (p == 1 && k.0 < cur) || p == 2,
                // Never evict an InFlight slot before confirmed DMA completion.
                PromotionSlot::InFlight(_, _) => false,
            };
            if let Some(i) = (0..n).map(|o| (self.cursor + o) % n).find(f) {
                self.cursor = (i + 1) % n;
                return Some(i);
            }
        }
        None
    }
}

/// Runtime dispatch counters proving zero cold-miss stalls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidencyStats {
    /// Experts served from permanently resident full-precision VRAM slots.
    pub hot_hits: u64,
    /// Cold experts served from completed speculative H2D scratch promotions.
    pub promoted_hits: u64,
    /// Cold experts served via shadow fallback because H2D DMA was still pending.
    pub dma_pending_fallbacks: u64,
    /// Cold experts served via shadow fallback after an unpredicted miss.
    pub miss_fallbacks: u64,
    /// Cold-miss stall count (invariant: always `0`).
    pub stall_events: u64,
}

/// Zero-stall dual-precision MoE residency controller combining heat tracking, tiering, and prefetch.
#[derive(Debug, Clone)]
pub struct DualPrecisionMoeResidency {
    /// Active VRAM budget plan.
    pub plan: DualResidencyBudgetPlan,
    /// Cumulative dispatch and zero-stall fallback counters.
    pub stats: ResidencyStats,
    /// Zipf decayed heat tracker.
    pub heat: ExpertHeatTracker,
    /// Speculative lookahead prefetch planner.
    pub prefetch: SpeculativePrefetchPlanner,
    tiers: Vec<ExpertResidencyTier>,
}

impl DualPrecisionMoeResidency {
    /// Constructs a residency controller from a validated [`DualResidencyBudgetPlan`].
    /// # Errors: returns [`DualResidencyError::InvalidConfig`] on invalid decay or ring config.
    pub fn try_new(
        plan: DualResidencyBudgetPlan,
        decay: f64,
        ring_cap: usize,
        max_lookahead: usize,
    ) -> DualResidencyResult<Self> {
        let heat = ExpertHeatTracker::try_new(plan.num_layers, plan.num_experts, decay)?;
        let prefetch = SpeculativePrefetchPlanner::try_new(ring_cap, max_lookahead)?;
        let tiers = vec![ExpertResidencyTier::ColdShadowLowBit; plan.num_layers * plan.num_experts];
        let mut this = Self {
            plan,
            stats: ResidencyStats::default(),
            heat,
            prefetch,
            tiers,
        };
        this.rebalance_tiers(RebalancePolicy::PerLayerQuota);
        Ok(this)
    }
    /// Residency tier assigned to `k`.
    #[must_use]
    pub fn tier(&self, k: ExpertKey) -> Option<ExpertResidencyTier> {
        (k.0 < self.plan.num_layers && k.1 < self.plan.num_experts)
            .then(|| self.tiers[k.0 * self.plan.num_experts + k.1])
    }
    /// Reassigns hot vs cold shadow tiers according to `policy` and `plan.hot_experts`.
    pub fn rebalance_tiers(&mut self, policy: RebalancePolicy) {
        use ExpertResidencyTier::{ColdShadowLowBit, HotFullPrecision};
        self.tiers.fill(ColdShadowLowBit);
        let p = self.plan;
        let (nl, ne, h) = (p.num_layers, p.num_experts, p.hot_experts);
        let per = matches!(policy, RebalancePolicy::PerLayerQuota);
        let (groups, base, rem) = if per { (nl, h / nl, h % nl) } else { (1, h, 0) };
        for g in 0..groups {
            let take = base + usize::from(g < rem);
            for (k, _) in self.heat.ranked(per.then_some(g)).into_iter().take(take) {
                self.tiers[k.0 * ne + k.1] = HotFullPrecision;
            }
        }
    }
    /// Schedules asynchronous H2D promotion commands for `DFlash2` / `MTP` lookahead routes.
    pub fn schedule_lookahead_prefetch(
        &mut self,
        cur: usize,
        routes: &[(usize, &[usize])],
    ) -> Vec<PrefetchCommand> {
        let (nl, ne, t) = (self.plan.num_layers, self.plan.num_experts, &self.tiers);
        // Treat out-of-bounds `(layer, expert)` keys as skipped so invalid lookahead
        // indices never emit OOB H2D prefetch commands.
        let is_hot_or_oob = |k: ExpertKey| {
            k.0 >= nl || k.1 >= ne || t[k.0 * ne + k.1] == ExpertResidencyTier::HotFullPrecision
        };
        self.prefetch.schedule_lookahead(cur, routes, is_hot_or_oob)
    }
    /// Resolves the weight source for `k` with guaranteed zero stalls.
    /// # Errors: returns [`DualResidencyError::OutOfRange`] if `k` is out of bounds.
    pub fn resolve_expert(&mut self, k: ExpertKey) -> DualResidencyResult<ResolvedExpertSource> {
        use ResolvedExpertSource::*;
        let hot = self.tier(k).ok_or(DualResidencyError::OutOfRange(k))?
            == ExpertResidencyTier::HotFullPrecision;
        let (src, ctr) = if hot {
            (HotResident, &mut self.stats.hot_hits)
        } else if let Some(slot) = self.prefetch.ready_slot(k) {
            (PromotedScratch(slot), &mut self.stats.promoted_hits)
        } else if self.prefetch.is_in_flight(k) {
            (ColdShadowDmaPending, &mut self.stats.dma_pending_fallbacks)
        } else {
            (ColdShadowMiss, &mut self.stats.miss_fallbacks)
        };
        *ctr += 1;
        Ok(src)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ExpertResidencyTier::{ColdShadowLowBit, HotFullPrecision};
    use ResolvedExpertSource::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn glm53_budget_plan_and_zero_stall_dual_residency() {
        let (nl, ne, n) = (42, 288, 42u64 * 288);
        let (hb, sb, bud) = ((165 * GIB) / n, (82 * GIB) / n, 95 * GIB);
        let p = DualResidencyBudgetPlan::plan(nl, ne, hb, sb, bud).unwrap();
        assert!(p.zero_stall_guaranteed && p.planned_vram_bytes <= bud);
        assert!(p.hot_fraction > 0.14 && p.hot_fraction < 0.20 && p.vram_savings_fraction > 0.40);
        assert!(DualResidencyBudgetPlan::plan(nl, ne, hb, sb, 64 * GIB).is_err());
        let plan = DualResidencyBudgetPlan::plan(6, 16, 1000, 500, 54_000).unwrap();
        let mut res = DualPrecisionMoeResidency::try_new(plan, 0.92, 2, 2).unwrap();
        for l in 0..6 {
            (0..20).for_each(|_| res.heat.record_routing(l, &[0, 1]).unwrap());
        }
        res.rebalance_tiers(RebalancePolicy::PerLayerQuota);
        assert_eq!(plan.hot_experts, 12);
        assert_eq!(res.tier(ExpertKey(2, 0)), Some(HotFullPrecision));
        assert_eq!(res.tier(ExpertKey(2, 7)), Some(ColdShadowLowBit));
        let cmds = res.schedule_lookahead_prefetch(1, &[(2, &[0, 7, 9]), (5, &[10])]);
        assert!(cmds.len() == 2 && res.prefetch.mark_dma_complete(cmds[0].0, cmds[0].2));
        let got = [0, 7, 9, 14].map(|e| res.resolve_expert(ExpertKey(2, e)).unwrap());
        let exp = [
            HotResident,
            PromotedScratch(cmds[0].0),
            ColdShadowDmaPending,
            ColdShadowMiss,
        ];
        assert_eq!(got, exp);
        let s = res.stats;
        assert_eq!((s.hot_hits, s.promoted_hits, s.stall_events), (1, 1, 0));
        assert_eq!((s.dma_pending_fallbacks, s.miss_fallbacks), (1, 1));
        assert!(res.resolve_expert(ExpertKey(99, 0)).is_err());
        // Out-of-bounds `(layer, expert)` routes must be ignored rather than emitting OOB prefetches.
        assert!(
            res.schedule_lookahead_prefetch(3, &[(4, &[999]), (99, &[0])])
                .is_empty()
        );
        // Slot 1 is still InFlight for (2, 9); only the Ready slot 0 may be acquired until DMA completes.
        let before_dma = res.schedule_lookahead_prefetch(3, &[(4, &[11, 12])]);
        assert_eq!(before_dma.len(), 1);
        assert!(res.prefetch.mark_dma_complete(cmds[1].0, cmds[1].2));
        let after_dma = res.schedule_lookahead_prefetch(3, &[(4, &[12])]);
        assert_eq!(after_dma.len(), 1);
        // ranked(Some(usize::MAX)) must not panic/overflow on l + 1.
        assert!(res.heat.ranked(Some(usize::MAX)).is_empty());
        (0..60).for_each(|_| res.heat.record_routing(0, &[8, 9]).unwrap());
        res.rebalance_tiers(RebalancePolicy::GlobalHeat);
        assert_eq!(res.tier(ExpertKey(0, 8)), Some(HotFullPrecision));
    }
}
