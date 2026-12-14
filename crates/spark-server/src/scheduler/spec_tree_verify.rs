// SPDX-License-Identifier: AGPL-3.0-only

//! `M <= 16` speculative token tree verification with exact stochastic coupling (`0.0000` KL).
//!
//! Fits a complete speculative draft tree (up to [`MAX_SPEC_TREE_NODES`] = 16 nodes) into a
//! single Blackwell SM121a Tensor-Core verify pass by computing:
//! - exact per-node ancestor visibility bitmasks (`u16`) for single-pass tree attention,
//! - exact per-node RoPE position offsets (`depth`),
//! - longest-branch greedy tree verification, and
//! - exact lossless multi-branch stochastic verification via iterative sibling residual
//!   redistribution (`|KL| < 1e-12` against the target distribution `p`).

use thiserror::Error;

/// Maximum number of nodes in a speculative verify tree.
///
/// Matches a single `M <= 16` Blackwell Tensor-Core verify tile so all tree nodes share one
/// weight-read pass and every node's ancestor bitmask fits in a `u16`.
pub const MAX_SPEC_TREE_NODES: usize = 16;

/// Default baseline mean accepted draft tokens per step for linear `K = 5` speculation.
///
/// Used by [`SpecTreeTelemetry::estimated_speedup_vs_linear_k5`] when no custom baseline is
/// supplied (`1 + 2.0 = 3.0` emitted tokens per verify pass).
pub const DEFAULT_LINEAR_K5_ACCEPTED: f64 = 2.0;

/// Numerical floor below which a residual distribution's total mass is treated as zero.
const RESIDUAL_MASS_EPS: f64 = 1e-15;

/// Errors returned when constructing or verifying a [`SpecTree`].
#[derive(Clone, Debug, Error, PartialEq)]
pub enum SpecTreeError {
    /// The tree contained zero nodes.
    #[error("speculative tree must contain at least one root node")]
    Empty,
    /// The tree exceeded [`MAX_SPEC_TREE_NODES`].
    #[error("speculative tree has {count} nodes, exceeding maximum {max}")]
    TooManyNodes { count: usize, max: usize },
    /// Node `0` specified a parent instead of `None`.
    #[error("root node 0 must not have a parent (got parent {parent})")]
    RootHasParent { parent: usize },
    /// A non-root node specified `parent: None`.
    #[error("node {index} has no parent; only root node 0 may have parent None")]
    MultipleRoots { index: usize },
    /// A node referenced a parent at index `>= index`, violating topological order or introducing a cycle.
    #[error("node {index} has non-topological parent {parent} (must satisfy parent < index)")]
    NonTopologicalParent { index: usize, parent: usize },
    /// A node's declared `depth` disagreed with its parent's depth plus one (or root depth `0`).
    #[error("node {index} depth mismatch: expected {expected}, got {actual}")]
    DepthMismatch {
        index: usize,
        expected: u8,
        actual: u8,
    },
    /// A node's `draft_prob` was non-finite or outside `[0.0, 1.0]`.
    #[error("node {index} has invalid draft_prob {prob} (must be finite in [0.0, 1.0])")]
    InvalidDraftProb { index: usize, prob: f32 },
    /// Input probability slices did not match the tree's node count.
    #[error("{kind} length {actual} does not match tree node count {expected}")]
    NodeCountMismatch {
        kind: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A probability distribution row was empty, contained negative/non-finite entries, or summed to zero.
    #[error("invalid {kind} probability distribution at node {node}: {reason}")]
    InvalidDistribution {
        kind: &'static str,
        node: usize,
        reason: &'static str,
    },
    /// Target `p` and draft `q` rows at a parent node had different vocabulary sizes.
    #[error("vocab size mismatch at node {node}: target p has {p_len}, draft q has {q_len}")]
    VocabSizeMismatch {
        node: usize,
        p_len: usize,
        q_len: usize,
    },
    /// A child node's `token_id` was out of bounds for its parent's vocabulary distribution.
    #[error("child node {child} token_id {token_id} out of bounds for vocab size {vocab_size}")]
    TokenOutOfBounds {
        child: usize,
        token_id: u32,
        vocab_size: usize,
    },
    /// Not enough uniform random draws were supplied for the verification walk.
    #[error("insufficient uniform draws: needed index {needed}, got {available}")]
    InsufficientUniforms { needed: usize, available: usize },
    /// A uniform random draw was non-finite or outside `[0.0, 1.0)`.
    #[error("invalid uniform draw at index {index}: {value} (must be finite in [0.0, 1.0))")]
    InvalidUniform { index: usize, value: f64 },
}

/// One node in a speculative token tree.
///
/// Node `0` is the already-committed anchor root (`parent: None`, `depth: 0`); all other nodes
/// are drafted continuations with `parent: Some(p)` where `p < index` and
/// `depth == nodes[p].depth + 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecTreeNode {
    /// Vocabulary token ID at this tree node.
    pub token_id: u32,
    /// Parent node index (`None` exclusively for root node `0`).
    pub parent: Option<usize>,
    /// Distance from the root (`0` for root, `parent.depth + 1` for children).
    pub depth: u8,
    /// Drafter probability assigned to `token_id` under its parent context.
    pub draft_prob: f32,
}

/// Outcome of verifying a [`SpecTree`] against target model outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    /// Accepted drafted tokens along the verified branch (excluding the root anchor and `bonus_token`).
    pub accepted_tokens: Vec<u32>,
    /// Tree node indices corresponding 1-to-1 with `accepted_tokens`.
    pub accepted_node_indices: Vec<usize>,
    /// Final token emitted from the deepest accepted node's target/residual distribution.
    pub bonus_token: u32,
}

impl TreeVerifyOutcome {
    /// Total tokens emitted by this verification step (`accepted_tokens.len() + 1`).
    #[must_use]
    pub fn emitted_len(&self) -> usize {
        self.accepted_tokens.len() + 1
    }

    /// Deepest accepted node index in the tree (`0` when no drafted child was accepted).
    #[must_use]
    pub fn last_accepted_node(&self) -> usize {
        self.accepted_node_indices.last().copied().unwrap_or(0)
    }

    /// All emitted tokens in order (`accepted_tokens` followed by `bonus_token`).
    #[must_use]
    pub fn emitted_tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.accepted_tokens.len() + 1);
        out.extend_from_slice(&self.accepted_tokens);
        out.push(self.bonus_token);
        out
    }

    /// Node indices whose KV-cache slots are retained (`[0, ...accepted_node_indices]`).
    #[must_use]
    pub fn kv_keep_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.accepted_node_indices.len() + 1);
        out.push(0);
        out.extend_from_slice(&self.accepted_node_indices);
        out
    }
}

/// Validated rooted speculative token tree (`1..=16` nodes, strictly topological, cycle-free).
#[derive(Clone, Debug, PartialEq)]
pub struct SpecTree {
    nodes: Vec<SpecTreeNode>,
    children: Vec<Vec<usize>>,
}

impl SpecTree {
    /// Construct and validate a rooted speculative token tree.
    ///
    /// # Errors
    /// Returns [`SpecTreeError`] if `nodes` is empty, has more than [`MAX_SPEC_TREE_NODES`]
    /// entries, violates single-root or topological parent ordering (`parent < index`), has
    /// inconsistent depths, or contains an invalid `draft_prob`.
    pub fn try_new(nodes: Vec<SpecTreeNode>) -> Result<Self, SpecTreeError> {
        if nodes.is_empty() {
            return Err(SpecTreeError::Empty);
        }
        if nodes.len() > MAX_SPEC_TREE_NODES {
            return Err(SpecTreeError::TooManyNodes {
                count: nodes.len(),
                max: MAX_SPEC_TREE_NODES,
            });
        }

        let mut children = vec![Vec::new(); nodes.len()];

        for (idx, node) in nodes.iter().enumerate() {
            if !node.draft_prob.is_finite() || !(0.0..=1.0).contains(&node.draft_prob) {
                return Err(SpecTreeError::InvalidDraftProb {
                    index: idx,
                    prob: node.draft_prob,
                });
            }

            if idx == 0 {
                if let Some(parent) = node.parent {
                    return Err(SpecTreeError::RootHasParent { parent });
                }
                if node.depth != 0 {
                    return Err(SpecTreeError::DepthMismatch {
                        index: 0,
                        expected: 0,
                        actual: node.depth,
                    });
                }
            } else {
                let Some(parent) = node.parent else {
                    return Err(SpecTreeError::MultipleRoots { index: idx });
                };
                if parent >= idx {
                    return Err(SpecTreeError::NonTopologicalParent { index: idx, parent });
                }
                let expected_depth =
                    nodes[parent]
                        .depth
                        .checked_add(1)
                        .ok_or(SpecTreeError::DepthMismatch {
                            index: idx,
                            expected: u8::MAX,
                            actual: node.depth,
                        })?;
                if node.depth != expected_depth {
                    return Err(SpecTreeError::DepthMismatch {
                        index: idx,
                        expected: expected_depth,
                        actual: node.depth,
                    });
                }
                children[parent].push(idx);
            }
        }

        Ok(Self { nodes, children })
    }

    /// Borrow all tree nodes in topological order (`0..self.len()`).
    #[must_use]
    pub fn nodes(&self) -> &[SpecTreeNode] {
        &self.nodes
    }

    /// Number of nodes in the tree (`1..=MAX_SPEC_TREE_NODES`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Always `false` for a valid [`SpecTree`] (included alongside [`Self::len`]).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Child node indices of `node_idx` in topological order.
    #[must_use]
    pub fn children(&self, node_idx: usize) -> &[usize] {
        self.children.get(node_idx).map_or(&[], Vec::as_slice)
    }

    /// Maximum depth across all nodes in the tree (`0` for a root-only tree).
    #[must_use]
    pub fn max_depth(&self) -> u8 {
        self.nodes.iter().map(|n| n.depth).max().unwrap_or(0)
    }

    /// Number of leaf nodes (tree width).
    #[must_use]
    pub fn width(&self) -> usize {
        self.children.iter().filter(|c| c.is_empty()).count()
    }

    /// Compute exact ancestor visibility bitmasks for single-pass tree attention.
    ///
    /// Bit `j` of `masks[i]` is `1` if and only if node `j` is an ancestor of node `i` or
    /// `j == i`. Every node attends to root (`bit 0`) and itself (`bit i`), and never attends
    /// to siblings, cousins, or descendants.
    #[must_use]
    pub fn ancestor_masks(&self) -> Vec<u16> {
        let mut masks = Vec::with_capacity(self.nodes.len());
        for (idx, node) in self.nodes.iter().enumerate() {
            let self_bit = 1u16 << idx;
            let mask = match node.parent {
                None => self_bit,
                Some(parent) => masks[parent] | self_bit,
            };
            masks.push(mask);
        }
        masks
    }

    /// Compute exact RoPE position offsets (`depth`) for every node `0..M`.
    #[must_use]
    pub fn position_offsets(&self) -> Vec<u32> {
        self.nodes.iter().map(|n| u32::from(n.depth)).collect()
    }

    /// Walk from root accepting the longest matching branch against target argmax tokens, plus
    /// the bonus token at the deepest accepted node.
    ///
    /// When multiple sibling subtrees match `target_argmax_per_node[curr]` (e.g., duplicate
    /// candidate tokens), selects the strictly deepest matching branch (breaking ties by lower
    /// child index).
    ///
    /// # Panics
    /// Panics if `target_argmax_per_node.len() < self.len()`.
    #[must_use]
    pub fn verify_greedy(&self, target_argmax_per_node: &[u32]) -> TreeVerifyOutcome {
        assert!(
            target_argmax_per_node.len() >= self.nodes.len(),
            "target_argmax_per_node length {} is smaller than tree node count {}",
            target_argmax_per_node.len(),
            self.nodes.len()
        );

        let mut best_indices = Vec::new();
        let mut current_path = Vec::new();
        self.greedy_dfs(
            0,
            target_argmax_per_node,
            &mut current_path,
            &mut best_indices,
        );

        let accepted_tokens = best_indices
            .iter()
            .map(|&idx| self.nodes[idx].token_id)
            .collect();
        let last_node = best_indices.last().copied().unwrap_or(0);
        let bonus_token = target_argmax_per_node[last_node];

        TreeVerifyOutcome {
            accepted_tokens,
            accepted_node_indices: best_indices,
            bonus_token,
        }
    }

    fn greedy_dfs(
        &self,
        curr: usize,
        target_argmax: &[u32],
        path: &mut Vec<usize>,
        best: &mut Vec<usize>,
    ) {
        if path.len() > best.len() {
            best.clear();
            best.extend_from_slice(path);
        }
        let expected = target_argmax[curr];
        for &child in &self.children[curr] {
            if self.nodes[child].token_id == expected {
                path.push(child);
                self.greedy_dfs(child, target_argmax, path, best);
                path.pop();
            }
        }
    }

    /// Exact lossless multi-branch speculative tree verification via iterative sibling residual
    /// redistribution (Leviathan et al. 2023 / SpecInfer multi-draft coupling).
    ///
    /// At each node `curr` (starting from root `0`), children of `curr` are assumed to be drawn
    /// independently from `q_probs_per_parent[curr]`. Maintaining the normalized remaining target
    /// distribution `r` (initialized to `p_probs_per_node[curr]`):
    /// 1. For each child `c` with drafted token `t = nodes[c].token_id`:
    ///    - Accept `c` with probability `alpha = min(1, r(t) / q(t))` using the next draw from
    ///      `uniforms`.
    ///    - On acceptance, advance `curr = c` and continue verifying `c`'s children.
    ///    - On rejection, update `p_rem(x) = max(0, r(x) - q(x))` and renormalize
    ///      `r(x) = p_rem(x) / sum(p_rem)` before testing the next sibling.
    /// 2. If all children of `curr` are rejected (or `curr` is a leaf), sample `bonus_token` from
    ///    the final normalized residual `r` using the next draw from `uniforms`.
    ///
    /// By induction on sibling count and depth, the emitted token sequence matches the exact
    /// target distribution `p` with zero KL divergence (`|KL| < 1e-12`).
    ///
    /// # Errors
    /// Returns [`SpecTreeError`] if probability slice lengths disagree with the tree size, any
    /// visited distribution is invalid or mismatched in vocabulary size, a drafted `token_id` is
    /// out of bounds, or `uniforms` is exhausted or contains a value outside `[0.0, 1.0)`.
    pub fn verify_stochastic_leviathan(
        &self,
        q_probs_per_parent: &[Vec<f32>],
        p_probs_per_node: &[Vec<f32>],
        uniforms: &[f64],
    ) -> Result<TreeVerifyOutcome, SpecTreeError> {
        if q_probs_per_parent.len() != self.nodes.len() {
            return Err(SpecTreeError::NodeCountMismatch {
                kind: "q_probs_per_parent",
                expected: self.nodes.len(),
                actual: q_probs_per_parent.len(),
            });
        }
        if p_probs_per_node.len() != self.nodes.len() {
            return Err(SpecTreeError::NodeCountMismatch {
                kind: "p_probs_per_node",
                expected: self.nodes.len(),
                actual: p_probs_per_node.len(),
            });
        }

        let mut accepted_tokens = Vec::new();
        let mut accepted_node_indices = Vec::new();
        let mut curr = 0usize;
        let mut uniform_cursor = 0usize;

        loop {
            let mut r = normalize_distribution(&p_probs_per_node[curr], "target p", curr)?;
            let children = &self.children[curr];

            if children.is_empty() {
                let u_bonus = next_uniform(uniforms, &mut uniform_cursor)?;
                let bonus_token = sample_categorical(&r, u_bonus);
                return Ok(TreeVerifyOutcome {
                    accepted_tokens,
                    accepted_node_indices,
                    bonus_token,
                });
            }

            let q = normalize_distribution(&q_probs_per_parent[curr], "draft q", curr)?;
            if q.len() != r.len() {
                return Err(SpecTreeError::VocabSizeMismatch {
                    node: curr,
                    p_len: r.len(),
                    q_len: q.len(),
                });
            }

            let mut accepted_child = None;
            for &child in children {
                let token_id = self.nodes[child].token_id;
                let token_idx = token_id as usize;
                if token_idx >= r.len() {
                    return Err(SpecTreeError::TokenOutOfBounds {
                        child,
                        token_id,
                        vocab_size: r.len(),
                    });
                }

                let u_accept = next_uniform(uniforms, &mut uniform_cursor)?;
                let q_t = q[token_idx];
                let r_t = r[token_idx];
                let accept_prob = if q_t > 0.0 { (r_t / q_t).min(1.0) } else { 0.0 };

                if u_accept < accept_prob {
                    accepted_child = Some((child, token_id));
                    break;
                }

                // Rejected: redistribute remaining target mass p_rem(x) = max(0, r(x) - q(x))
                // and renormalize so the next sibling sees the exact conditional residual.
                let mut sum_rem = 0.0f64;
                let mut next_r = vec![0.0f64; r.len()];
                for (dst, (&r_x, &q_x)) in next_r.iter_mut().zip(r.iter().zip(q.iter())) {
                    let rem = (r_x - q_x).max(0.0);
                    *dst = rem;
                    sum_rem += rem;
                }
                if sum_rem > RESIDUAL_MASS_EPS {
                    let inv = 1.0 / sum_rem;
                    for val in &mut next_r {
                        *val *= inv;
                    }
                    r = next_r;
                }
            }

            if let Some((child, token_id)) = accepted_child {
                accepted_tokens.push(token_id);
                accepted_node_indices.push(child);
                curr = child;
            } else {
                let u_res = next_uniform(uniforms, &mut uniform_cursor)?;
                let bonus_token = sample_categorical(&r, u_res);
                return Ok(TreeVerifyOutcome {
                    accepted_tokens,
                    accepted_node_indices,
                    bonus_token,
                });
            }
        }
    }
}

fn next_uniform(uniforms: &[f64], cursor: &mut usize) -> Result<f64, SpecTreeError> {
    let idx = *cursor;
    let Some(&u) = uniforms.get(idx) else {
        return Err(SpecTreeError::InsufficientUniforms {
            needed: idx,
            available: uniforms.len(),
        });
    };
    if !u.is_finite() || !(0.0..1.0).contains(&u) {
        return Err(SpecTreeError::InvalidUniform {
            index: idx,
            value: u,
        });
    }
    *cursor = idx + 1;
    Ok(u)
}

fn normalize_distribution(
    probs: &[f32],
    kind: &'static str,
    node: usize,
) -> Result<Vec<f64>, SpecTreeError> {
    if probs.is_empty() {
        return Err(SpecTreeError::InvalidDistribution {
            kind,
            node,
            reason: "empty vocabulary",
        });
    }
    let mut sum = 0.0f64;
    let mut out = Vec::with_capacity(probs.len());
    for &p in probs {
        if !p.is_finite() || p < 0.0 {
            return Err(SpecTreeError::InvalidDistribution {
                kind,
                node,
                reason: "contains negative or non-finite probability",
            });
        }
        let val = f64::from(p);
        sum += val;
        out.push(val);
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Err(SpecTreeError::InvalidDistribution {
            kind,
            node,
            reason: "total probability mass is zero",
        });
    }
    let inv = 1.0 / sum;
    for val in &mut out {
        *val *= inv;
    }
    Ok(out)
}

fn sample_categorical(probs: &[f64], u: f64) -> u32 {
    let mut cdf = 0.0f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx;
            cdf += p;
            if u < cdf {
                return idx as u32;
            }
        }
    }
    last_nonzero as u32
}

/// Running telemetry for `M <= 16` speculative token tree verification.
///
/// Tracks mean accepted tokens per verify step, tree width/tile utilization, and estimated
/// tokens-per-step speedup relative to linear `K = 5` speculation.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecTreeTelemetry {
    /// Number of recorded tree verification steps.
    pub steps: u64,
    /// Cumulative accepted drafted tokens across all steps (excluding bonus tokens).
    pub total_accepted_tokens: u64,
    /// Cumulative emitted tokens across all steps (`total_accepted_tokens + steps`).
    pub total_emitted_tokens: u64,
    /// Cumulative tree node counts across all steps.
    pub total_tree_nodes: u64,
    /// Cumulative tree widths (leaf counts) across all steps.
    pub total_tree_width: u64,
    /// Reference mean accepted draft tokens per step for linear `K = 5` speculation.
    pub linear_k5_baseline_accepted: f64,
}

impl Default for SpecTreeTelemetry {
    fn default() -> Self {
        Self {
            steps: 0,
            total_accepted_tokens: 0,
            total_emitted_tokens: 0,
            total_tree_nodes: 0,
            total_tree_width: 0,
            linear_k5_baseline_accepted: DEFAULT_LINEAR_K5_ACCEPTED,
        }
    }
}

impl SpecTreeTelemetry {
    /// Create a new telemetry accumulator with [`DEFAULT_LINEAR_K5_ACCEPTED`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new telemetry accumulator with a custom linear `K = 5` baseline mean accepted
    /// token count (clamped to `>= 0.0`).
    #[must_use]
    pub fn with_linear_k5_baseline(linear_k5_baseline_accepted: f64) -> Self {
        let baseline = if linear_k5_baseline_accepted.is_finite() {
            linear_k5_baseline_accepted.max(0.0)
        } else {
            DEFAULT_LINEAR_K5_ACCEPTED
        };
        Self {
            linear_k5_baseline_accepted: baseline,
            ..Self::default()
        }
    }

    /// Record one completed tree verification step.
    pub fn record_step(&mut self, tree: &SpecTree, outcome: &TreeVerifyOutcome) {
        self.steps += 1;
        let accepted = outcome.accepted_tokens.len() as u64;
        self.total_accepted_tokens += accepted;
        self.total_emitted_tokens += accepted + 1;
        self.total_tree_nodes += tree.len() as u64;
        self.total_tree_width += tree.width() as u64;
    }

    /// Mean accepted drafted tokens per verify step (`0.0` before any step is recorded).
    #[must_use]
    pub fn mean_accepted_tokens(&self) -> f64 {
        if self.steps == 0 {
            return 0.0;
        }
        self.total_accepted_tokens as f64 / self.steps as f64
    }

    /// Mean total emitted tokens per verify step (`mean_accepted_tokens() + 1.0`).
    #[must_use]
    pub fn mean_emitted_tokens(&self) -> f64 {
        if self.steps == 0 {
            return 0.0;
        }
        self.total_emitted_tokens as f64 / self.steps as f64
    }

    /// Mean fraction of the `M = 16` Tensor-Core verify tile occupied by tree nodes (`0.0..=1.0`).
    #[must_use]
    pub fn tree_width_utilization(&self) -> f64 {
        if self.steps == 0 {
            return 0.0;
        }
        self.total_tree_nodes as f64 / (self.steps as f64 * MAX_SPEC_TREE_NODES as f64)
    }

    /// Mean leaf width (number of active branches) per verify step.
    #[must_use]
    pub fn mean_tree_width(&self) -> f64 {
        if self.steps == 0 {
            return 0.0;
        }
        self.total_tree_width as f64 / self.steps as f64
    }

    /// Estimated tokens-per-step speedup relative to linear `K = 5` speculation.
    ///
    /// Both linear `K = 5` (`6` tokens) and an `M <= 16` tree share a single Blackwell
    /// Tensor-Core verify pass, so throughput scales as
    /// `(1 + mean_accepted_tree) / (1 + linear_k5_baseline_accepted)`.
    #[must_use]
    pub fn estimated_speedup_vs_linear_k5(&self) -> f64 {
        if self.steps == 0 {
            return 1.0;
        }
        (1.0 + self.mean_accepted_tokens()) / (1.0 + self.linear_k5_baseline_accepted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(token_id: u32, parent: Option<usize>, depth: u8, draft_prob: f32) -> SpecTreeNode {
        SpecTreeNode {
            token_id,
            parent,
            depth,
            draft_prob,
        }
    }

    /// Deterministic SplitMix64 PRNG for reproducible Monte-Carlo tests.
    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform float in `[0.0, 1.0)` with 53 bits of precision.
        fn next_f64(&mut self) -> f64 {
            let bits = self.next_u64() >> 11;
            (bits as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    fn build_16_node_branching_tree() -> SpecTree {
        // 16-node rooted tree (indices 0..16):
        // 0 (d=0)
        // ├── 1 (d=1)
        // │   ├── 4 (d=2)
        // │   │   ├── 9  (d=3) -> 13 (d=4)
        // │   │   └── 10 (d=3)
        // │   └── 5 (d=2)
        // ├── 2 (d=1)
        // │   ├── 6 (d=2) -> 11 (d=3) -> 14 (d=4)
        // │   └── 7 (d=2) -> 12 (d=3) -> 15 (d=4)
        // └── 3 (d=1)
        //     └── 8 (d=2)
        let nodes = vec![
            node(100, None, 0, 1.0),     // 0
            node(101, Some(0), 1, 0.5),  // 1
            node(102, Some(0), 1, 0.3),  // 2
            node(103, Some(0), 1, 0.2),  // 3
            node(104, Some(1), 2, 0.6),  // 4
            node(105, Some(1), 2, 0.4),  // 5
            node(106, Some(2), 2, 0.5),  // 6
            node(107, Some(2), 2, 0.5),  // 7
            node(108, Some(3), 2, 0.9),  // 8
            node(109, Some(4), 3, 0.7),  // 9
            node(110, Some(4), 3, 0.3),  // 10
            node(111, Some(6), 3, 0.8),  // 11
            node(112, Some(7), 3, 0.8),  // 12
            node(113, Some(9), 4, 0.9),  // 13
            node(114, Some(11), 4, 0.9), // 14
            node(115, Some(12), 4, 0.9), // 15
        ];
        SpecTree::try_new(nodes).expect("valid 16-node branching tree")
    }

    #[test]
    fn topology_validation_rejects_invalid_trees() {
        assert_eq!(SpecTree::try_new(vec![]), Err(SpecTreeError::Empty));

        // > 16 nodes
        let mut too_many = vec![node(0, None, 0, 1.0)];
        for i in 1..=MAX_SPEC_TREE_NODES {
            too_many.push(node(i as u32, Some(0), 1, 0.1));
        }
        assert_eq!(
            SpecTree::try_new(too_many),
            Err(SpecTreeError::TooManyNodes {
                count: 17,
                max: MAX_SPEC_TREE_NODES
            })
        );

        // Root with parent
        assert_eq!(
            SpecTree::try_new(vec![node(1, Some(0), 0, 1.0)]),
            Err(SpecTreeError::RootHasParent { parent: 0 })
        );

        // Multiple roots
        assert_eq!(
            SpecTree::try_new(vec![node(1, None, 0, 1.0), node(2, None, 0, 0.5)]),
            Err(SpecTreeError::MultipleRoots { index: 1 })
        );

        // Self-loop (parent == idx)
        assert_eq!(
            SpecTree::try_new(vec![node(1, None, 0, 1.0), node(2, Some(1), 1, 0.5)]),
            Err(SpecTreeError::NonTopologicalParent {
                index: 1,
                parent: 1
            })
        );

        // Forward reference (parent > idx)
        assert_eq!(
            SpecTree::try_new(vec![
                node(1, None, 0, 1.0),
                node(2, Some(2), 1, 0.5),
                node(3, Some(0), 1, 0.5),
            ]),
            Err(SpecTreeError::NonTopologicalParent {
                index: 1,
                parent: 2
            })
        );

        // Depth mismatch
        assert_eq!(
            SpecTree::try_new(vec![node(1, None, 0, 1.0), node(2, Some(0), 2, 0.5)]),
            Err(SpecTreeError::DepthMismatch {
                index: 1,
                expected: 1,
                actual: 2
            })
        );

        // Invalid draft probability
        assert!(matches!(
            SpecTree::try_new(vec![node(1, None, 0, 1.0), node(2, Some(0), 1, f32::NAN)]),
            Err(SpecTreeError::InvalidDraftProb { index: 1, .. })
        ));
        assert_eq!(
            SpecTree::try_new(vec![node(1, None, 0, 1.0), node(2, Some(0), 1, 1.2)]),
            Err(SpecTreeError::InvalidDraftProb {
                index: 1,
                prob: 1.2
            })
        );
    }

    #[test]
    fn ancestor_masks_and_position_offsets_16_node_branching_tree() {
        let tree = build_16_node_branching_tree();
        assert_eq!(tree.len(), 16);
        assert_eq!(tree.max_depth(), 4);
        assert_eq!(tree.width(), 6); // leaves: 5, 8, 10, 13, 14, 15

        let masks = tree.ancestor_masks();
        let expected_masks: [u16; 16] = [
            (1 << 0),                                               // 0
            (1 << 0) | (1 << 1),                                    // 1
            (1 << 0) | (1 << 2),                                    // 2
            (1 << 0) | (1 << 3),                                    // 3
            (1 << 0) | (1 << 1) | (1 << 4),                         // 4
            (1 << 0) | (1 << 1) | (1 << 5),                         // 5
            (1 << 0) | (1 << 2) | (1 << 6),                         // 6
            (1 << 0) | (1 << 2) | (1 << 7),                         // 7
            (1 << 0) | (1 << 3) | (1 << 8),                         // 8
            (1 << 0) | (1 << 1) | (1 << 4) | (1 << 9),              // 9
            (1 << 0) | (1 << 1) | (1 << 4) | (1 << 10),             // 10
            (1 << 0) | (1 << 2) | (1 << 6) | (1 << 11),             // 11
            (1 << 0) | (1 << 2) | (1 << 7) | (1 << 12),             // 12
            (1 << 0) | (1 << 1) | (1 << 4) | (1 << 9) | (1 << 13),  // 13
            (1 << 0) | (1 << 2) | (1 << 6) | (1 << 11) | (1 << 14), // 14
            (1 << 0) | (1 << 2) | (1 << 7) | (1 << 12) | (1 << 15), // 15
        ];
        assert_eq!(masks, expected_masks);

        // Verify no node attends to any sibling or descendant.
        for (i, &mask) in masks.iter().enumerate() {
            assert_ne!(mask & 1, 0, "node {i} must attend to root");
            assert_ne!(mask & (1u16 << i), 0, "node {i} must attend to itself");
            assert_eq!(
                mask.count_ones(),
                u32::from(tree.nodes()[i].depth) + 1,
                "node {i} ancestor count must equal depth + 1"
            );
        }

        let offsets = tree.position_offsets();
        assert_eq!(
            offsets,
            vec![0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4]
        );
    }

    #[test]
    fn greedy_tree_walk_selects_deep_matching_branch_over_shallower_sibling() {
        // Part A: distinct sibling tokens on the 16-node tree; match branch 0 -> 2 -> 7 -> 12 -> 15.
        let tree = build_16_node_branching_tree();
        let mut argmax = vec![999u32; 16];
        argmax[0] = 102; // child 2
        argmax[2] = 107; // child 7
        argmax[7] = 112; // child 12
        argmax[12] = 115; // child 15
        argmax[15] = 777; // bonus token

        let outcome = tree.verify_greedy(&argmax);
        assert_eq!(outcome.accepted_tokens, vec![102, 107, 112, 115]);
        assert_eq!(outcome.accepted_node_indices, vec![2, 7, 12, 15]);
        assert_eq!(outcome.bonus_token, 777);
        assert_eq!(outcome.kv_keep_indices(), vec![0, 2, 7, 12, 15]);

        // Part B: duplicate sibling token_id under root — child 1 is shallow (leaf), child 2 has
        // matching descendants 2 -> 3 -> 4. Greedy must select the deeper branch!
        let dup_tree = SpecTree::try_new(vec![
            node(10, None, 0, 1.0),    // 0
            node(20, Some(0), 1, 0.5), // 1 (shallow sibling with token 20)
            node(20, Some(0), 1, 0.5), // 2 (deep sibling with token 20)
            node(30, Some(2), 2, 0.8), // 3
            node(40, Some(3), 3, 0.9), // 4
        ])
        .expect("valid duplicate-sibling tree");
        let dup_argmax = vec![20, 999, 30, 40, 50];
        let dup_outcome = dup_tree.verify_greedy(&dup_argmax);
        assert_eq!(dup_outcome.accepted_tokens, vec![20, 30, 40]);
        assert_eq!(dup_outcome.accepted_node_indices, vec![2, 3, 4]);
        assert_eq!(dup_outcome.bonus_token, 50);

        // Part C: immediate mismatch at root emits 0 accepted tokens + root argmax as bonus.
        let mismatch_argmax = vec![888; 5];
        let mismatch_outcome = dup_tree.verify_greedy(&mismatch_argmax);
        assert!(mismatch_outcome.accepted_tokens.is_empty());
        assert!(mismatch_outcome.accepted_node_indices.is_empty());
        assert_eq!(mismatch_outcome.bonus_token, 888);
        assert_eq!(mismatch_outcome.last_accepted_node(), 0);
    }

    #[test]
    fn stochastic_leviathan_analytical_exact_kl_zero() {
        // Exact analytical proof over all V^k = 5^3 = 125 possible 3-sibling draft realizations
        // drawn i.i.d. from q, verifying that the marginal emitted distribution equals p with
        // |KL(p || p_emitted)| < 1e-12.
        let p = [0.42f64, 0.25, 0.18, 0.10, 0.05];
        let q = [0.15f64, 0.35, 0.30, 0.15, 0.05];
        let vocab = p.len();

        let mut analytical_emitted = [0.0f64; 5];

        for t1 in 0..vocab {
            for t2 in 0..vocab {
                for t3 in 0..vocab {
                    let tuple_prob = q[t1] * q[t2] * q[t3];
                    let drafts = [t1, t2, t3];

                    let mut r = p;
                    let mut survive_prob = 1.0f64;

                    for &t in &drafts {
                        let alpha = if q[t] > 0.0 {
                            (r[t] / q[t]).min(1.0)
                        } else {
                            0.0
                        };
                        analytical_emitted[t] += tuple_prob * survive_prob * alpha;
                        survive_prob *= 1.0 - alpha;

                        let mut sum_rem = 0.0f64;
                        let mut next_r = [0.0f64; 5];
                        for x in 0..vocab {
                            let rem = (r[x] - q[x]).max(0.0);
                            next_r[x] = rem;
                            sum_rem += rem;
                        }
                        if sum_rem > RESIDUAL_MASS_EPS {
                            for val in &mut next_r {
                                *val /= sum_rem;
                            }
                            r = next_r;
                        }
                    }

                    // Residual fallback when all 3 siblings are rejected.
                    for x in 0..vocab {
                        analytical_emitted[x] += tuple_prob * survive_prob * r[x];
                    }
                }
            }
        }

        let mut kl = 0.0f64;
        let mut max_err = 0.0f64;
        for x in 0..vocab {
            let err = (p[x] - analytical_emitted[x]).abs();
            max_err = max_err.max(err);
            kl += p[x] * (p[x] / analytical_emitted[x]).ln();
        }

        assert!(
            max_err < 1e-12,
            "analytical marginal error {max_err} exceeded 1e-12: p={p:?}, emitted={analytical_emitted:?}"
        );
        assert!(
            kl.abs() < 1e-12,
            "analytical KL divergence {kl} exceeded 1e-12"
        );
    }

    #[test]
    fn stochastic_leviathan_monte_carlo_50k_branching_tree() {
        // 50,000-trial Monte-Carlo verification on a 2-level branching tree (root + 3 children +
        // 2 grandchildren per child = 10 nodes):
        //   - marginal of 1st emitted token matches p0 within < 0.01
        //   - conditional of 2nd emitted token given depth-1 acceptance matches p1 within < 0.02
        const TRIALS: usize = 50_000;
        let p0_f32 = vec![0.42f32, 0.25, 0.18, 0.10, 0.05];
        let q0_f32 = vec![0.15f32, 0.35, 0.30, 0.15, 0.05];
        let p1_f32 = vec![0.10f32, 0.50, 0.20, 0.15, 0.05];
        let q1_f32 = vec![0.25f32, 0.25, 0.25, 0.15, 0.10];
        let p2_f32 = vec![0.20f32, 0.20, 0.20, 0.20, 0.20];

        let q0_f64: Vec<f64> = q0_f32.iter().map(|&v| f64::from(v)).collect();
        let q1_f64: Vec<f64> = q1_f32.iter().map(|&v| f64::from(v)).collect();

        let q_per_parent = vec![
            q0_f32.clone(), // 0 (root)
            q1_f32.clone(), // 1
            q1_f32.clone(), // 2
            q1_f32.clone(), // 3
            q1_f32.clone(), // 4 (leaf)
            q1_f32.clone(), // 5 (leaf)
            q1_f32.clone(), // 6 (leaf)
            q1_f32.clone(), // 7 (leaf)
            q1_f32.clone(), // 8 (leaf)
            q1_f32.clone(), // 9 (leaf)
        ];
        let p_per_node = vec![
            p0_f32.clone(), // 0
            p1_f32.clone(), // 1
            p1_f32.clone(), // 2
            p1_f32.clone(), // 3
            p2_f32.clone(), // 4
            p2_f32.clone(), // 5
            p2_f32.clone(), // 6
            p2_f32.clone(), // 7
            p2_f32.clone(), // 8
            p2_f32.clone(), // 9
        ];

        let mut rng = SplitMix64::new(0x2026_1214_cafe_babe);
        let mut counts_depth1 = [0u64; 5];
        let mut counts_depth2 = [0u64; 5];
        let mut depth2_samples = 0u64;

        for _ in 0..TRIALS {
            let c1 = sample_categorical(&q0_f64, rng.next_f64());
            let c2 = sample_categorical(&q0_f64, rng.next_f64());
            let c3 = sample_categorical(&q0_f64, rng.next_f64());

            let gc1a = sample_categorical(&q1_f64, rng.next_f64());
            let gc1b = sample_categorical(&q1_f64, rng.next_f64());
            let gc2a = sample_categorical(&q1_f64, rng.next_f64());
            let gc2b = sample_categorical(&q1_f64, rng.next_f64());
            let gc3a = sample_categorical(&q1_f64, rng.next_f64());
            let gc3b = sample_categorical(&q1_f64, rng.next_f64());

            let tree = SpecTree::try_new(vec![
                node(0, None, 0, 1.0),
                node(c1, Some(0), 1, q0_f32[c1 as usize]),
                node(c2, Some(0), 1, q0_f32[c2 as usize]),
                node(c3, Some(0), 1, q0_f32[c3 as usize]),
                node(gc1a, Some(1), 2, q1_f32[gc1a as usize]),
                node(gc1b, Some(1), 2, q1_f32[gc1b as usize]),
                node(gc2a, Some(2), 2, q1_f32[gc2a as usize]),
                node(gc2b, Some(2), 2, q1_f32[gc2b as usize]),
                node(gc3a, Some(3), 2, q1_f32[gc3a as usize]),
                node(gc3b, Some(3), 2, q1_f32[gc3b as usize]),
            ])
            .expect("valid 10-node branching tree");

            let uniforms: Vec<f64> = (0..10).map(|_| rng.next_f64()).collect();
            let outcome = tree
                .verify_stochastic_leviathan(&q_per_parent, &p_per_node, &uniforms)
                .expect("stochastic verification must succeed");

            let emitted = outcome.emitted_tokens();
            counts_depth1[emitted[0] as usize] += 1;
            if emitted.len() >= 2 {
                counts_depth2[emitted[1] as usize] += 1;
                depth2_samples += 1;
            }
        }

        let mut max_diff_d1 = 0.0f64;
        for (idx, &count) in counts_depth1.iter().enumerate() {
            let empirical = count as f64 / TRIALS as f64;
            let diff = (empirical - f64::from(p0_f32[idx])).abs();
            max_diff_d1 = max_diff_d1.max(diff);
        }
        assert!(
            max_diff_d1 < 0.01,
            "depth-1 empirical max diff {max_diff_d1} >= 0.01 (counts={counts_depth1:?})"
        );

        assert!(
            depth2_samples > 30_000,
            "expected >30k depth-2 samples from 3-branch tree, got {depth2_samples}"
        );
        let mut max_diff_d2 = 0.0f64;
        for (idx, &count) in counts_depth2.iter().enumerate() {
            let empirical = count as f64 / depth2_samples as f64;
            let diff = (empirical - f64::from(p1_f32[idx])).abs();
            max_diff_d2 = max_diff_d2.max(diff);
        }
        assert!(
            max_diff_d2 < 0.02,
            "depth-2 empirical max diff {max_diff_d2} >= 0.02 (counts={counts_depth2:?}, n={depth2_samples})"
        );
    }

    #[test]
    fn stochastic_leviathan_rejects_malformed_inputs() {
        let tree = SpecTree::try_new(vec![node(0, None, 0, 1.0), node(1, Some(0), 1, 0.5)])
            .expect("valid 2-node tree");
        let valid_p = vec![vec![0.5, 0.5], vec![0.5, 0.5]];
        let valid_q = vec![vec![0.5, 0.5], vec![0.5, 0.5]];

        // Wrong node count
        assert_eq!(
            tree.verify_stochastic_leviathan(&valid_q[..1], &valid_p, &[0.1, 0.2]),
            Err(SpecTreeError::NodeCountMismatch {
                kind: "q_probs_per_parent",
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            tree.verify_stochastic_leviathan(&valid_q, &valid_p[..1], &[0.1, 0.2]),
            Err(SpecTreeError::NodeCountMismatch {
                kind: "p_probs_per_node",
                expected: 2,
                actual: 1
            })
        );

        // Insufficient uniforms
        assert_eq!(
            tree.verify_stochastic_leviathan(&valid_q, &valid_p, &[0.1]),
            Err(SpecTreeError::InsufficientUniforms {
                needed: 1,
                available: 1
            })
        );

        // Invalid uniform (1.0 is outside [0, 1))
        assert_eq!(
            tree.verify_stochastic_leviathan(&valid_q, &valid_p, &[1.0, 0.2]),
            Err(SpecTreeError::InvalidUniform {
                index: 0,
                value: 1.0
            })
        );

        // Vocab mismatch
        let bad_q = vec![vec![0.5, 0.3, 0.2], vec![0.5, 0.5]];
        assert_eq!(
            tree.verify_stochastic_leviathan(&bad_q, &valid_p, &[0.1, 0.2]),
            Err(SpecTreeError::VocabSizeMismatch {
                node: 0,
                p_len: 2,
                q_len: 3
            })
        );

        // Negative probability
        let neg_p = vec![vec![-0.1, 1.1], vec![0.5, 0.5]];
        assert!(matches!(
            tree.verify_stochastic_leviathan(&valid_q, &neg_p, &[0.1, 0.2]),
            Err(SpecTreeError::InvalidDistribution {
                kind: "target p",
                node: 0,
                ..
            })
        ));

        // Out-of-bounds token_id
        let oob_tree = SpecTree::try_new(vec![node(0, None, 0, 1.0), node(5, Some(0), 1, 0.5)])
            .expect("valid topology");
        assert_eq!(
            oob_tree.verify_stochastic_leviathan(&valid_q, &valid_p, &[0.1, 0.2]),
            Err(SpecTreeError::TokenOutOfBounds {
                child: 1,
                token_id: 5,
                vocab_size: 2
            })
        );
    }

    #[test]
    fn stochastic_leviathan_one_hot_target_matches_greedy() {
        let tree = SpecTree::try_new(vec![
            node(0, None, 0, 1.0),
            node(1, Some(0), 1, 0.4),
            node(2, Some(0), 1, 0.6),
            node(3, Some(2), 2, 0.7),
        ])
        .expect("valid 4-node tree");

        let q_row = vec![0.1, 0.3, 0.4, 0.2];
        let q_per_parent = vec![q_row.clone(); 4];
        // One-hot target selects 0 -> 2 -> 3, then bonus token 0.
        let p_per_node = vec![
            vec![0.0, 0.0, 1.0, 0.0], // node 0 -> token 2
            vec![1.0, 0.0, 0.0, 0.0], // node 1 (unused)
            vec![0.0, 0.0, 0.0, 1.0], // node 2 -> token 3
            vec![1.0, 0.0, 0.0, 0.0], // node 3 -> bonus token 0
        ];
        let argmax = vec![2, 0, 3, 0];

        let greedy = tree.verify_greedy(&argmax);
        let stochastic = tree
            .verify_stochastic_leviathan(&q_per_parent, &p_per_node, &[0.5, 0.5, 0.5, 0.5])
            .expect("one-hot stochastic verify");

        assert_eq!(stochastic, greedy);
        assert_eq!(stochastic.accepted_tokens, vec![2, 3]);
        assert_eq!(stochastic.accepted_node_indices, vec![2, 3]);
        assert_eq!(stochastic.bonus_token, 0);
    }

    #[test]
    fn telemetry_tracks_acceptance_utilization_and_speedup() {
        let mut telemetry = SpecTreeTelemetry::with_linear_k5_baseline(2.0);
        assert_eq!(telemetry.mean_accepted_tokens(), 0.0);
        assert_eq!(telemetry.tree_width_utilization(), 0.0);
        assert_eq!(telemetry.estimated_speedup_vs_linear_k5(), 1.0);

        let full_tree = build_16_node_branching_tree(); // 16 nodes, width 6
        let half_tree = SpecTree::try_new(vec![
            node(0, None, 0, 1.0),
            node(1, Some(0), 1, 0.5),
            node(2, Some(0), 1, 0.5),
            node(3, Some(1), 2, 0.8),
            node(4, Some(1), 2, 0.2),
            node(5, Some(2), 2, 0.7),
            node(6, Some(2), 2, 0.3),
            node(7, Some(3), 3, 0.9),
        ])
        .expect("valid 8-node tree"); // 8 nodes, width 4 (leaves: 4, 5, 6, 7)

        let outcome1 = TreeVerifyOutcome {
            accepted_tokens: vec![102, 107, 112, 115],
            accepted_node_indices: vec![2, 7, 12, 15],
            bonus_token: 777,
        };
        let outcome2 = TreeVerifyOutcome {
            accepted_tokens: vec![1, 3],
            accepted_node_indices: vec![1, 3],
            bonus_token: 99,
        };

        telemetry.record_step(&full_tree, &outcome1);
        telemetry.record_step(&half_tree, &outcome2);

        assert_eq!(telemetry.steps, 2);
        assert_eq!(telemetry.total_accepted_tokens, 6);
        assert_eq!(telemetry.total_emitted_tokens, 8);
        assert!((telemetry.mean_accepted_tokens() - 3.0).abs() < 1e-12);
        assert!((telemetry.mean_emitted_tokens() - 4.0).abs() < 1e-12);
        // (16 + 8) / (2 * 16) = 24 / 32 = 0.75
        assert!((telemetry.tree_width_utilization() - 0.75).abs() < 1e-12);
        // (6 + 4) / 2 = 5.0
        assert!((telemetry.mean_tree_width() - 5.0).abs() < 1e-12);
        // (1 + 3.0) / (1 + 2.0) = 4/3
        assert!((telemetry.estimated_speedup_vs_linear_k5() - (4.0 / 3.0)).abs() < 1e-12);
    }
}
