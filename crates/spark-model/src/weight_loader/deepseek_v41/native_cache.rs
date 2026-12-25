// SPDX-License-Identifier: AGPL-3.0-only

//! Which routed experts stay in memory: the replacement policy of [`super::native_arena`].
//!
//! One pool serves all layers, so a layer whose routing is concentrated gives slots to one whose
//! routing is spread. Most slots are MAIN and hold the experts with the highest heat; a small
//! first-in-first-out WINDOW takes the rest, so an expert read once does not displace one that is
//! used every few tokens, and a long prompt streams through the window.
//!
//! Heat is a use count that halves every [`HALF_LIFE`] decoded tokens. It is stored as
//! `log2(heat) + now / HALF_LIFE`, which decay leaves unchanged: the order of two experts moves only
//! when one of them is used, so the coldest is the first key of an ordered set.

use std::collections::{BTreeSet, VecDeque};

/// Tokens after which an unused expert's heat has halved.
const HALF_LIFE: f64 = 32.0;
/// How many decoded tokens a prefill pass counts for: enough to bring the prompt's experts in,
/// not enough for a long prompt to erase everything known before it.
const PREFILL_WEIGHT: f64 = 32.0;
/// What a layer's earlier heat keeps when a prefill pass reports the whole layer's routing.
const PREFILL_KEEP: f64 = 0.5;
const NONE: u32 = u32::MAX;

/// Totally ordered heat key.
#[derive(Clone, Copy, PartialEq)]
struct Key(f64);
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

#[derive(Clone, Copy)]
struct Expert {
    key: Key,
    slot: u32,
}

#[derive(Clone, Copy)]
struct Slot {
    expert: u32,
    main: bool,
}

/// Placement only: the arena decides when a slot may be overwritten (`free` below).
pub struct ExpertCache {
    experts: Vec<Expert>,
    slots: Vec<Slot>,
    main: BTreeSet<(Key, u32)>,
    window: VecDeque<u32>,
    unused: Vec<u32>,
    main_target: usize,
    /// Decoded tokens so far, over [`HALF_LIFE`].
    now: f64,
}

impl ExpertCache {
    /// `slots` slots for `experts` experts, `window` of them for the window.
    pub fn new(experts: usize, slots: usize, window: usize) -> Self {
        let cold = Expert {
            key: Key(f64::NEG_INFINITY),
            slot: NONE,
        };
        let empty = Slot {
            expert: NONE,
            main: false,
        };
        Self {
            experts: vec![cold; experts],
            slots: vec![empty; slots],
            main: BTreeSet::new(),
            window: VecDeque::with_capacity(window),
            unused: (0..slots as u32).rev().collect(),
            main_target: slots.saturating_sub(window),
            now: 0.0,
        }
    }

    pub fn slot_of(&self, expert: usize) -> Option<u32> {
        let s = self.experts[expert].slot;
        (s != NONE).then_some(s)
    }

    pub fn resident(&self) -> usize {
        self.slots.len() - self.unused.len()
    }

    /// `tokens` more tokens were decoded.
    pub fn advance(&mut self, tokens: usize) {
        self.now += tokens as f64 / HALF_LIFE;
    }

    fn heat(&self, expert: usize) -> f64 {
        (self.experts[expert].key.0 - self.now).exp2()
    }

    fn set_heat(&mut self, expert: usize, heat: f64) {
        let new = Key(heat.log2() + self.now);
        let Expert { key: old, slot } = self.experts[expert];
        self.experts[expert].key = new;
        if slot != NONE && self.slots[slot as usize].main {
            self.main.remove(&(old, slot));
            self.main.insert((new, slot));
        }
    }

    /// `picks` rows of a decode pass were routed to `expert`.
    pub fn used(&mut self, expert: usize, picks: u32) {
        self.set_heat(expert, self.heat(expert) + f64::from(picks));
    }

    /// A prefill pass of `rows` rows routed `picks[i]` of them to expert `first + i`.
    pub fn used_by_prompt(&mut self, first: usize, picks: &[u32], rows: usize) {
        let w = (PREFILL_WEIGHT / rows.max(1) as f64).min(1.0);
        for (i, &p) in picks.iter().enumerate() {
            let e = first + i;
            self.set_heat(e, self.heat(e) * PREFILL_KEEP + f64::from(p) * w);
        }
    }

    fn coldest_main(&self, free: &impl Fn(u32) -> bool) -> Option<(Key, u32)> {
        self.main.iter().copied().find(|&(_, s)| free(s))
    }

    /// Give a windowed expert a main slot if it is now hotter than the coldest one there. The two
    /// slots trade roles; no bytes move.
    pub fn promote(&mut self, expert: usize, free: impl Fn(u32) -> bool) {
        let Expert { key, slot } = self.experts[expert];
        if slot == NONE || self.slots[slot as usize].main {
            return;
        }
        let Some((cold, victim)) = self.coldest_main(&free).filter(|(c, _)| *c < key) else {
            return;
        };
        self.main.remove(&(cold, victim));
        self.slots[victim as usize].main = false;
        self.window.retain(|&s| s != slot);
        self.window.push_back(victim);
        self.slots[slot as usize].main = true;
        self.main.insert((key, slot));
    }

    /// Take a slot for a non-resident `expert`, evicting another expert if none is unused. Only
    /// slots `free` allows are reused; `None` when there is none. `stream` always uses the window.
    pub fn place(
        &mut self,
        expert: usize,
        stream: bool,
        free: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        debug_assert_eq!(self.experts[expert].slot, NONE);
        let key = self.experts[expert].key;
        let (slot, main) = if let Some(i) = self.unused.iter().rposition(|&s| free(s)) {
            (self.unused.remove(i), self.main.len() < self.main_target)
        } else if let Some((cold, s)) = self
            .coldest_main(&free)
            .filter(|(c, _)| !stream && *c < key)
        {
            self.main.remove(&(cold, s));
            (s, true)
        } else if let Some(i) = self.window.iter().position(|&s| free(s)) {
            (self.window.remove(i)?, false)
        } else {
            let (cold, s) = self.coldest_main(&free)?;
            self.main.remove(&(cold, s));
            (s, true)
        };
        let old = self.slots[slot as usize].expert;
        if old != NONE {
            self.experts[old as usize].slot = NONE;
        }
        self.slots[slot as usize] = Slot {
            expert: expert as u32,
            main,
        };
        self.experts[expert].slot = slot;
        if main {
            self.main.insert((key, slot));
        } else {
            self.window.push_back(slot);
        }
        Some(slot)
    }

    /// Forget a resident expert whose read failed or was dropped; its slot becomes unused.
    pub fn discard(&mut self, expert: usize) {
        let Expert { key, slot } = self.experts[expert];
        if slot == NONE {
            return;
        }
        if self.slots[slot as usize].main {
            self.main.remove(&(key, slot));
        } else {
            self.window.retain(|&s| s != slot);
        }
        self.experts[expert].slot = NONE;
        self.slots[slot as usize] = Slot {
            expert: NONE,
            main: false,
        };
        self.unused.push(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(c: &ExpertCache) {
        assert_eq!(
            c.main.len() + c.window.len() + c.unused.len(),
            c.slots.len()
        );
        for (i, s) in c.slots.iter().enumerate() {
            if s.expert != NONE {
                let e = c.experts[s.expert as usize];
                assert_eq!(e.slot, i as u32);
                assert_eq!(c.main.contains(&(e.key, i as u32)), s.main);
                assert_eq!(c.window.contains(&(i as u32)), !s.main);
            }
        }
    }

    fn access(c: &mut ExpertCache, e: usize) -> bool {
        c.used(e, 1);
        let hit = c.slot_of(e).is_some();
        if hit {
            c.promote(e, |_| true);
        } else {
            c.place(e, false, |_| true).unwrap();
        }
        check(c);
        hit
    }

    #[test]
    fn a_scan_does_not_evict_what_is_used_every_token() {
        let mut c = ExpertCache::new(1000, 10, 2);
        for _ in 0..20 {
            c.advance(1);
            for e in 0..8 {
                access(&mut c, e);
            }
        }
        for e in 100..400 {
            c.advance(1);
            assert!(!access(&mut c, e));
            // NEGATIVE CONTROL for the window: plain LRU over 10 slots would lose 0..8 here.
            if e % 20 == 0 {
                assert!((0..8).all(|e| c.slot_of(e).is_some()), "after {e}");
                for e in 0..8 {
                    assert!(access(&mut c, e));
                }
            }
        }
    }

    #[test]
    fn a_new_working_set_replaces_the_old_one() {
        let mut c = ExpertCache::new(100, 10, 2);
        for _ in 0..200 {
            c.advance(1);
            for e in 0..8 {
                access(&mut c, e);
            }
        }
        for _ in 0..400 {
            c.advance(1);
            for e in 50..58 {
                access(&mut c, e);
            }
        }
        assert!((50..58).all(|e| c.slot_of(e).is_some()));
    }

    #[test]
    fn busy_slots_are_never_reused() {
        let mut c = ExpertCache::new(100, 4, 2);
        for e in 0..4 {
            c.used(e, 1);
            c.place(e, false, |_| true).unwrap();
        }
        c.used(9, 100);
        assert_eq!(c.place(9, false, |_| false), None);
        let keep = c.slot_of(3).unwrap();
        for e in 10..40 {
            c.used(e, 100);
            assert_ne!(c.place(e, e % 2 == 0, |s| s != keep), Some(keep));
            check(&c);
        }
        assert_eq!(c.slot_of(3), Some(keep));
    }

    #[test]
    fn a_failed_read_leaves_no_trace() {
        let mut c = ExpertCache::new(10, 3, 1);
        for e in 0..3 {
            c.used(e, 1);
            c.place(e, false, |_| true).unwrap();
        }
        c.discard(1);
        c.discard(1);
        check(&c);
        assert_eq!((c.slot_of(1), c.resident()), (None, 2));
        // A dropped read may still be filling the slot, so an unused one has to be free too.
        assert_eq!(c.place(5, true, |_| false), None);
        c.place(5, false, |_| true)
            .expect("the discarded slot is unused");
        check(&c);
    }

    #[test]
    fn a_long_prompt_weighs_no_more_than_its_cap() {
        let mut c = ExpertCache::new(4, 2, 1);
        c.used_by_prompt(0, &[8192, 0, 64, 0], 8192);
        let share = PREFILL_WEIGHT / 8192.0;
        assert!((c.heat(0) - PREFILL_WEIGHT).abs() < 1e-6);
        assert!((c.heat(2) - 64.0 * share).abs() < 1e-6);
        assert_eq!(c.heat(1), 0.0);
    }
}
