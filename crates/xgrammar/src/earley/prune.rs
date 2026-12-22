// SPDX-License-Identifier: AGPL-3.0-only
//
// Dynamic Earley dead-state pruning — Tier 3a.
//
// ZapFormat-style pruning (arXiv:2506.01151, "Formatron / Earley-Driven
// Dynamic Pruning"). After every `advance` the parser's live scanable
// set accumulates states that can no longer lead to acceptance. Each one
// is re-scanned, re-predicted and walked for mask generation on every
// subsequent token — wasted work. This module identifies the provably
// dead ones and drops them before they enter the scanable history.
//
// The criterion (precise, conservative — see `is_node_productive`):
//
//   A live scanable Earley state sits at FSM node `n` of rule `r`. For
//   `r` to ever complete from `n` — and hence for any parent waiting on
//   `r` to advance — there must exist a path of FSM transitions from `n`
//   to an *end node* of `r`. If no such path exists, node `n` is
//   "non-productive": the rule can never finish from there, so the state
//   contributes to no accepting parse and is safe to drop.
//
// Productivity is a backward reachability over each per-rule FSM, the
// classic automaton "co-accessibility" analysis. It depends only on the
// grammar's FSM topology, so it is computed once per parser (the matcher
// reuses one parser across every token) and consulted with O(1) bitset
// lookups thereafter.
//
// Correctness: every FSM edge — char-range, epsilon, rule-ref,
// repeat-ref — is treated uniformly as "node `n` may transition to
// `edge.target`". Treating a rule-ref/repeat-ref edge as freely
// traversable is *conservative*: the referenced rule might not actually
// complete, so a node marked productive purely through such an edge may
// in truth be dead. That only ever causes a *missed* prune, never a
// wrong one. A node is marked non-productive only when NO edge of any
// kind can reach an end node — which is unconditionally dead. Pruning is
// therefore language-preserving: the accepted set, `is_completed`, and
// the acceptable-byte mask are byte-identical with and without it.
//
// A pruned state is one that is in the scanable history yet can never be
// scanned-then-completed. Dropping it removes it from the next
// `advance`'s scan loop and from every `acceptable_*` walk — exactly the
// wasted work ZapFormat targets — without changing any observable
// result, because a non-productive scanable state can contribute neither
// a completion nor an acceptable byte that leads anywhere.

use ahash::AHashMap;
use bitvec::vec::BitVec;

use super::state::ParserState;
use crate::grammar::GrammarData;

/// Master on/off switch for dead-state pruning. Pruning is a pure
/// optimization — flipping this to `false` must not change any
/// accept/reject decision or mask bit, only performance. Kept as a
/// `const` safety hatch (and so the no-prune path stays compiled).
pub(crate) const PRUNE_DEAD_STATES: bool = true;

/// Per-rule co-accessibility slice `[base, base + bits.len())`.
#[derive(Debug, Clone, Default)]
struct RuleProductivity {
    base: usize,
    bits: BitVec,
}

/// Per-rule co-accessibility (productivity) bitsets.
///
/// `productive[r]` stores one bit per node in rule `r`'s FSM slice; the
/// bit is set when that node can reach an end node of `r`. A rule with no
/// FSM (`per_rule_fsms[r] == None`) gets an empty slice and is never
/// consulted (its states are FSM-less and not pruned).
#[derive(Debug, Clone, Default)]
pub(crate) struct ProductivityTable {
    productive: Vec<RuleProductivity>,
}

impl ProductivityTable {
    /// Build the table for `grammar` by running backward reachability on
    /// every per-rule FSM. Runs once at parser construction.
    pub(crate) fn build(grammar: &GrammarData) -> Self {
        let mut productive = Vec::with_capacity(grammar.per_rule_fsms.len());
        for fsm in &grammar.per_rule_fsms {
            productive.push(match fsm {
                Some(f) => co_accessible_nodes(f),
                None => RuleProductivity::default(),
            });
        }
        Self { productive }
    }

    /// True if FSM node `node` of rule `rule_id` can reach an end node —
    /// i.e. the rule can still complete from there. Out-of-range rule or
    /// node ids return `true` (conservative: never prune what we cannot
    /// positively classify as dead).
    pub(crate) fn is_node_productive(&self, rule_id: i32, node: i32) -> bool {
        if rule_id < 0 || node < 0 {
            return true;
        }
        let Some(rule) = self.productive.get(rule_id as usize) else {
            return true;
        };
        let Some(local) = (node as usize).checked_sub(rule.base) else {
            return true;
        };
        match rule.bits.get(local) {
            Some(b) => *b,
            None => true,
        }
    }

    /// True if a live scanable `state` is provably dead — its FSM node
    /// can never reach its rule's end node, so no continuation completes
    /// the rule. FSM-less states (`rule_id == -1`) are never dead here:
    /// their productivity is not tracked, so they are kept conservatively.
    pub(crate) fn is_state_dead(&self, state: &ParserState) -> bool {
        state.rule_id != -1 && !self.is_node_productive(state.rule_id, state.element_id)
    }

    /// Remove every provably-dead state from `states` in place. A pure
    /// optimization: the retained set parses exactly the same language.
    /// No-ops when pruning is disabled or nothing is dead (the common
    /// case — the scan avoids the `retain` rewrite when it would be a
    /// copy of the same vector).
    pub(crate) fn prune(&self, states: &mut Vec<ParserState>) {
        if !PRUNE_DEAD_STATES || states.is_empty() {
            return;
        }
        if states.iter().any(|s| self.is_state_dead(s)) {
            states.retain(|s| !self.is_state_dead(s));
        }
    }
}

/// Backward reachability on one per-rule FSM: the set of nodes that can
/// reach an end node, computed in O(V_rule + E_rule) time over the rule's
/// own sub-FSM rather than the full shared `complete_fsm`.
fn co_accessible_nodes(fsm: &crate::fsm::CompactFsmWithStartEnd) -> RuleProductivity {
    let n = fsm.backing_num_states();
    if n == 0 {
        return RuleProductivity::default();
    }
    let base = fsm.ends_offset();
    let logical = fsm.num_states();
    let is_contiguous_slice =
        (base == 0 && logical == n) || (fsm.ends().len() == logical && base + logical <= n);
    if !is_contiguous_slice {
        return co_accessible_reachable(fsm);
    }

    let inner = fsm.fsm();
    let mut in_deg = vec![0usize; logical];
    let mut total_edges = 0usize;
    for local in 0..logical {
        for edge in inner.edges(base + local) {
            let t = edge.target;
            if t < 0 {
                continue;
            }
            let tu = t as usize;
            if tu >= base && tu < base + logical {
                in_deg[tu - base] += 1;
                total_edges += 1;
            } else {
                // Unexpected cross-slice edge: fall back to reachable traversal.
                return co_accessible_reachable(fsm);
            }
        }
    }

    let mut offsets = vec![0usize; logical + 1];
    for i in 0..logical {
        offsets[i + 1] = offsets[i] + in_deg[i];
    }
    let mut cursor = offsets[..logical].to_vec();
    let mut rev_src = vec![0usize; total_edges];
    for local in 0..logical {
        for edge in inner.edges(base + local) {
            let t = edge.target;
            if t < 0 {
                continue;
            }
            let tu = t as usize - base;
            let slot = cursor[tu];
            rev_src[slot] = local;
            cursor[tu] = slot + 1;
        }
    }

    let mut productive: BitVec = BitVec::repeat(false, logical);
    let mut stack: Vec<usize> = Vec::new();
    for (local, &is_end) in fsm.ends().iter().enumerate().take(logical) {
        if is_end {
            productive.set(local, true);
            stack.push(local);
        }
    }

    while let Some(node) = stack.pop() {
        for &pred in &rev_src[offsets[node]..offsets[node + 1]] {
            if !productive[pred] {
                productive.set(pred, true);
                stack.push(pred);
            }
        }
    }

    RuleProductivity {
        base,
        bits: productive,
    }
}

/// Fallback O(V_reachable + E_reachable) co-accessibility for non-offset views
/// into a larger backing FSM: explores only nodes reachable from `fsm.start()`.
fn co_accessible_reachable(fsm: &crate::fsm::CompactFsmWithStartEnd) -> RuleProductivity {
    let n = fsm.backing_num_states();
    let start = fsm.start();
    if start >= n {
        return RuleProductivity::default();
    }
    let inner = fsm.fsm();
    let mut global_to_local: AHashMap<usize, usize> = AHashMap::new();
    let mut nodes: Vec<usize> = Vec::new();
    global_to_local.insert(start, 0);
    nodes.push(start);

    let mut head = 0;
    while head < nodes.len() {
        let u = nodes[head];
        head += 1;
        for edge in inner.edges(u) {
            let t = edge.target;
            if t >= 0 && (t as usize) < n {
                let tu = t as usize;
                if !global_to_local.contains_key(&tu) {
                    let idx = nodes.len();
                    global_to_local.insert(tu, idx);
                    nodes.push(tu);
                }
            }
        }
    }

    let k = nodes.len();
    let mut in_deg = vec![0usize; k];
    let mut total_edges = 0usize;
    for &u in &nodes {
        for edge in inner.edges(u) {
            let t = edge.target;
            if t >= 0
                && let Some(&t_idx) = global_to_local.get(&(t as usize))
            {
                in_deg[t_idx] += 1;
                total_edges += 1;
            }
        }
    }
    let mut offsets = vec![0usize; k + 1];
    for i in 0..k {
        offsets[i + 1] = offsets[i] + in_deg[i];
    }
    let mut cursor = offsets[..k].to_vec();
    let mut rev_src = vec![0usize; total_edges];
    for (u_idx, &u) in nodes.iter().enumerate() {
        for edge in inner.edges(u) {
            let t = edge.target;
            if t >= 0
                && let Some(&t_idx) = global_to_local.get(&(t as usize))
            {
                let slot = cursor[t_idx];
                rev_src[slot] = u_idx;
                cursor[t_idx] = slot + 1;
            }
        }
    }

    let mut local_prod: BitVec = BitVec::repeat(false, k);
    let mut stack: Vec<usize> = Vec::new();
    for (u_idx, &u) in nodes.iter().enumerate() {
        if fsm.is_end_state(u) {
            local_prod.set(u_idx, true);
            stack.push(u_idx);
        }
    }
    while let Some(node) = stack.pop() {
        for &pred in &rev_src[offsets[node]..offsets[node + 1]] {
            if !local_prod[pred] {
                local_prod.set(pred, true);
                stack.push(pred);
            }
        }
    }

    let min_node = *nodes.iter().min().unwrap_or(&0);
    let max_node = *nodes.iter().max().unwrap_or(&0);
    let mut bits = BitVec::repeat(true, max_node - min_node + 1);
    for (u_idx, &u) in nodes.iter().enumerate() {
        bits.set(u - min_node, local_prod[u_idx]);
    }
    RuleProductivity {
        base: min_node,
        bits,
    }
}
