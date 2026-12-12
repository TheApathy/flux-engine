// SPDX-License-Identifier: AGPL-3.0-only
//
// Eviction policy for the high-speed-swap scratch pool.
//
// Lossless mode: every block needed for attention IS attended this step. So
// the policy doesn't decide which blocks to drop *from this step*; it
// decides which currently-resident slot to overwrite when a *new* block
// must be brought in. The objective is to minimise re-fetches across
// future steps — keep blocks that are likely to be needed again, evict the
// ones that aren't.
//
// Score: `(predictor_score, last_access_epoch)` lexicographic ascending.
// Lowest predictor score evicts first; ties break to the oldest access.
// `pinned` slots (currently in the active tile) are excluded.

use std::collections::HashSet;

#[derive(Debug)]
pub struct EvictionPolicy {
    /// Per-slot epoch of last access (touch). Monotonically increasing.
    last_access: Vec<u64>,
    /// Last-known predictor score per slot. Refreshed by the orchestrator
    /// after each `score_blocks` call.
    last_score: Vec<f32>,
    /// Per-slot access frequency for cost-density GDSF scoring.
    frequency: Vec<u64>,
    /// GDSF inflation clock `L` captured at each slot's most recent touch.
    slot_clock_l: Vec<f64>,
    /// Monotonic GDSF inflation clock `L` (advances on `evict_victim_gdsf`).
    gdsf_clock_l: f64,
    /// Monotonic epoch counter — bumped on every `touch`.
    epoch: u64,
}

impl EvictionPolicy {
    pub fn new(num_slots: u32) -> Self {
        let n = num_slots as usize;
        Self {
            last_access: vec![0; n],
            last_score: vec![f32::NEG_INFINITY; n],
            frequency: vec![0; n],
            slot_clock_l: vec![0.0; n],
            gdsf_clock_l: 0.0,
            epoch: 1,
        }
    }

    pub fn capacity(&self) -> u32 {
        self.last_access.len() as u32
    }

    /// Current monotonic GDSF inflation clock `L`.
    #[must_use]
    pub const fn gdsf_clock(&self) -> f64 {
        self.gdsf_clock_l
    }

    /// Mark `slot` as accessed at the current epoch and GDSF clock `L`.
    pub fn touch(&mut self, slot: u32) {
        let idx = slot as usize;
        self.last_access[idx] = self.epoch;
        self.epoch = self.epoch.wrapping_add(1);
        self.frequency[idx] = self.frequency[idx].saturating_add(1);
        self.slot_clock_l[idx] = self.gdsf_clock_l;
    }

    /// Update the predictor-score record for `slot`.
    ///
    /// Non-numeric `NaN` scores are clamped to `0.0` so unpredicted or corrupt
    /// scores degrade safely to LRU tie-breaking.
    pub fn record_score(&mut self, slot: u32, score: f32) {
        self.last_score[slot as usize] = if score.is_nan() { 0.0 } else { score };
    }

    /// Reset all bookkeeping (called on `ScratchPool::clear`).
    pub fn reset(&mut self) {
        for v in self.last_access.iter_mut() {
            *v = 0;
        }
        for v in self.last_score.iter_mut() {
            *v = f32::NEG_INFINITY;
        }
        for v in self.frequency.iter_mut() {
            *v = 0;
        }
        for v in self.slot_clock_l.iter_mut() {
            *v = 0.0;
        }
        self.gdsf_clock_l = 0.0;
        self.epoch = 1;
    }

    /// Return the single most-evictable unpinned slot under predictor-score + LRU ordering.
    #[must_use]
    pub fn evict_victim(&self, pinned: &[u32]) -> Option<u32> {
        let pinned_set: HashSet<u32> = pinned.iter().copied().collect();
        (0..self.capacity())
            .filter(|s| !pinned_set.contains(s))
            .min_by(|a, b| {
                let ai = *a as usize;
                let bi = *b as usize;
                self.last_score[ai]
                    .total_cmp(&self.last_score[bi])
                    .then(self.last_access[ai].cmp(&self.last_access[bi]))
            })
    }

    /// Compute cost-density GDSF priority `H(s) = L_s + (freq_s * recompute_ms_s) / bytes_s`
    /// for `slot`.
    fn slot_gdsf_priority(
        &self,
        slot: u32,
        recompute_ms_per_slot: &[f64],
        bytes_per_slot: &[u64],
    ) -> f64 {
        let idx = slot as usize;
        let freq = self.frequency[idx].max(1) as f64;
        let raw_cost = recompute_ms_per_slot.get(idx).copied().unwrap_or(0.0);
        let cost_ms = if raw_cost.is_finite() && raw_cost > 0.0 {
            raw_cost
        } else {
            0.0
        };
        let bytes = bytes_per_slot.get(idx).copied().unwrap_or(1).max(1) as f64;
        self.slot_clock_l[idx] + (freq * cost_ms) / bytes
    }

    /// Rank unpinned slots in GDSF eviction order (lowest cost-density `H(s)` first).
    #[must_use]
    pub fn rank_gdsf(
        &self,
        pinned: &[u32],
        recompute_ms_per_slot: &[f64],
        bytes_per_slot: &[u64],
    ) -> Vec<u32> {
        let pinned_set: HashSet<u32> = pinned.iter().copied().collect();
        let mut candidates: Vec<u32> = (0..self.capacity())
            .filter(|s| !pinned_set.contains(s))
            .collect();
        candidates.sort_by(|a, b| {
            let ha = self.slot_gdsf_priority(*a, recompute_ms_per_slot, bytes_per_slot);
            let hb = self.slot_gdsf_priority(*b, recompute_ms_per_slot, bytes_per_slot);
            ha.total_cmp(&hb)
                .then(self.last_access[*a as usize].cmp(&self.last_access[*b as usize]))
        });
        candidates
    }

    /// Select and evict the lowest cost-density unpinned slot, advancing the monotonic
    /// GDSF inflation clock `L` to `max(L, H(victim))` and resetting the victim's frequency.
    pub fn evict_victim_gdsf(
        &mut self,
        pinned: &[u32],
        recompute_ms_per_slot: &[f64],
        bytes_per_slot: &[u64],
    ) -> Option<u32> {
        let pinned_set: HashSet<u32> = pinned.iter().copied().collect();
        let mut best: Option<(u32, f64, u64)> = None;
        for slot in 0..self.capacity() {
            if pinned_set.contains(&slot) {
                continue;
            }
            let h = self.slot_gdsf_priority(slot, recompute_ms_per_slot, bytes_per_slot);
            let access = self.last_access[slot as usize];
            let replace = match best {
                None => true,
                Some((_, best_h, best_access)) => {
                    h.total_cmp(&best_h).then(access.cmp(&best_access)) == std::cmp::Ordering::Less
                }
            };
            if replace {
                best = Some((slot, h, access));
            }
        }
        let (victim, victim_h, _) = best?;
        if victim_h.is_finite() && victim_h > self.gdsf_clock_l {
            self.gdsf_clock_l = victim_h;
        }
        self.frequency[victim as usize] = 0;
        self.slot_clock_l[victim as usize] = self.gdsf_clock_l;
        Some(victim)
    }

    /// Return slot indices in eviction-preference order
    /// (most-evictable first), excluding `pinned` slots.
    pub fn rank(&self, pinned: &[u32]) -> Vec<u32> {
        let pinned_set: HashSet<u32> = pinned.iter().copied().collect();
        let mut candidates: Vec<u32> = (0..self.capacity())
            .filter(|s| !pinned_set.contains(s))
            .collect();
        candidates.sort_by(|a, b| {
            let ai = *a as usize;
            let bi = *b as usize;
            // Lower predictor score first; ties → older access first.
            // `total_cmp` enforces a strict total order even for non-finite values.
            self.last_score[ai]
                .total_cmp(&self.last_score[bi])
                .then(self.last_access[ai].cmp(&self.last_access[bi]))
        });
        candidates
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowest_score_evicts_first() {
        let mut p = EvictionPolicy::new(4);
        p.record_score(0, 10.0);
        p.record_score(1, 1.0); // weakest
        p.record_score(2, 5.0);
        p.record_score(3, 100.0); // strongest, never evicted
        let order = p.rank(&[]);
        assert_eq!(order[0], 1, "lowest score should evict first: {order:?}");
        assert_eq!(order.last(), Some(&3));
    }

    #[test]
    fn ties_break_to_oldest_access() {
        let mut p = EvictionPolicy::new(3);
        p.record_score(0, 5.0);
        p.record_score(1, 5.0);
        p.record_score(2, 5.0);
        p.touch(2); // most recent
        p.touch(0); // even more recent
        // 1 was never touched → oldest (epoch 0); 2 < 0
        let order = p.rank(&[]);
        assert_eq!(order[0], 1, "oldest should win the tie: {order:?}");
        assert_eq!(order[1], 2);
        assert_eq!(order[2], 0);
    }

    #[test]
    fn pinned_slots_excluded() {
        let mut p = EvictionPolicy::new(4);
        p.record_score(0, 1.0);
        p.record_score(1, 2.0);
        p.record_score(2, 3.0);
        p.record_score(3, 4.0);
        let order = p.rank(&[0, 1]);
        assert_eq!(order, vec![2, 3]);
    }

    #[test]
    fn reset_clears_state() {
        let mut p = EvictionPolicy::new(2);
        p.record_score(0, 1.0);
        p.record_score(1, 2.0);
        p.touch(0);
        p.touch(1);
        p.reset();
        assert_eq!(p.last_score, vec![f32::NEG_INFINITY; 2]);
        assert_eq!(p.last_access, vec![0; 2]);
        assert_eq!(p.epoch, 1);
    }

    #[test]
    fn nan_scores_clamp_to_zero_and_rank_never_panics() {
        let mut p = EvictionPolicy::new(5);
        p.record_score(0, 1.0);
        p.record_score(1, f32::NAN);
        p.record_score(2, -1.0);
        p.record_score(3, f32::NAN);
        p.record_score(4, f32::INFINITY);
        p.touch(3); // slot 1 is older than slot 3 among clamped 0.0 scores
        let order = p.rank(&[]);
        assert_eq!(order, vec![2, 1, 3, 0, 4]);
    }

    #[test]
    fn evict_victim_matches_rank_head_and_respects_pins() {
        let mut p = EvictionPolicy::new(4);
        p.record_score(0, 10.0);
        p.record_score(1, 1.0);
        p.record_score(2, 5.0);
        p.record_score(3, 20.0);
        assert_eq!(p.evict_victim(&[]), Some(1));
        assert_eq!(p.evict_victim(&[1]), Some(2));
        assert_eq!(p.evict_victim(&[0, 1, 2, 3]), None);
    }

    #[test]
    fn gdsf_evicts_lowest_cost_density_and_advances_monotonic_clock() {
        let mut p = EvictionPolicy::new(4);
        // Slot 0: expensive deep 64K block (16 ms, 128 KiB) -> high density
        // Slot 1: cheap 2K block (0.9 ms, 128 KiB) -> lowest density
        // Slot 2: compressed host block (4 ms, 36 KiB) -> high density per byte!
        // Slot 3: medium block (2 ms, 128 KiB) -> second lowest density
        let recompute_ms = [16.0, 0.9, 4.0, 2.0];
        let bytes = [131_072, 131_072, 36_864, 131_072];

        // Touch slot 1 most recently so pure LRU would spare it, while GDSF evicts it first.
        p.touch(0);
        p.touch(2);
        p.touch(3);
        p.touch(1);

        let v1 = p.evict_victim_gdsf(&[], &recompute_ms, &bytes);
        assert_eq!(v1, Some(1), "lowest cost-density slot 1 must evict first");
        let l1 = p.gdsf_clock();
        assert!(l1 > 0.0);

        // Pin slot 1 (simulating reload) and evict again -> slot 3 evicts before 0 and 2.
        let v2 = p.evict_victim_gdsf(&[1], &recompute_ms, &bytes);
        assert_eq!(
            v2,
            Some(3),
            "second lowest cost-density slot 3 must evict next"
        );
        assert!(p.gdsf_clock() >= l1, "GDSF clock L must be monotonic");

        // Re-touching slot 1 captures the inflated clock L so freshly accessed entries age in cleanly.
        p.touch(1);
        let order = p.rank_gdsf(&[], &recompute_ms, &bytes);
        assert!(
            order.last() == Some(&0) || order.last() == Some(&2),
            "high-cost-density slots must remain most protected: {order:?}"
        );
    }
}
