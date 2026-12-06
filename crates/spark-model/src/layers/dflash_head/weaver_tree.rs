// SPDX-License-Identifier: AGPL-3.0-only

//! Weaver — dynamic multi-branch token-tree speculation over DFlash2 block
//! top-k candidates, sized for the GDN tree-verify kernel
//! (`GDN_MAX_TREE_SIZE = 16` drafted nodes).
//!
//! # What it does
//!
//! A DFlash2 drafter emits one block of `block_steps` rows; row `d` holds the
//! drafter's top-k candidate tokens (and log-probabilities) for the token at
//! tree depth `d + 1`. The v1.2.9 path commits to the flat top-1 chain. Weaver
//! instead *weaves* a budgeted token tree out of the same rows:
//!
//! 1. Start from the implicit root (the last committed token).
//! 2. For `rounds` rounds, pick the `expand_per_round` highest-scoring
//!    unexpanded frontier nodes and propose their `expand_width` best children
//!    from the row at the node's depth.
//! 3. Prune proposals whose cumulative (path) score falls more than
//!    `prune_sigma × σ_step` below the best path at the same depth, where
//!    `σ_step` is the row's key-score standard deviation (floored at 1 nat).
//! 4. Admit survivors in score order until `tree_budget` (`<= 16`) is spent.
//!
//! The finished tree is linearized in DFS pre-order with children visited in
//! descending score, so the primary branch occupies slots `0..depth` exactly
//! like the flat chain prefix (slot index == depth − 1 along the spine).
//!
//! # Scoring: exact Gumbel-max keys
//!
//! Every edge carries a key `logprob + T * G` where `G ~ Gumbel(0, 1)` is a
//! deterministic function of `(seed, parent path hash, token)`, and
//! `T = noise_scale` is the sampling temperature. `argmax(l + T·G) =
//! argmax(l / T + G)`, so the top child by key is an exact sample from
//! `softmax(l / T)` and the top-`m` children are an exact sample *without
//! replacement* (Gumbel-top-k). `T = 0` degenerates to greedy keys.
//!
//! # Verification
//!
//! [`extract_accepted_tree_path`] walks root → children against the target's
//! per-node verdict:
//!
//! * [`TargetVerification::Greedy`] — the target's argmax per row (`T = 0`).
//! * [`TargetVerification::GumbelMax`] — the target's own Gumbel-max sample
//!   per row, keyed by the same `(seed, path hash, token)` noise. The committed
//!   sequence is then bit-identical to seeded *sequential* target sampling, so
//!   acceptance is lossless for any tree shape (the tree only changes how many
//!   tokens one verify commits). Coupling the drafter's keys to the same seed
//!   maximizes the match rate.
//!
//! Explicit p/q rejection sampling is deliberately not offered here: pruning
//! decides whether a sibling exists from that sibling's own sampled key, which
//! biases recursive rejection; the Gumbel-max verifier has no such hazard.
//!
//! # Runtime gate
//!
//! `ATLAS_DFLASH_WEAVER_TREE=1` (alias `FLUX_DFLASH_WEAVER_TREE=1`) enables
//! multi-branch construction with `ATLAS_DFLASH_TREE_BUDGET` nodes (default
//! 16). The default `0` keeps the bit-identical v1.2.9 flat chain.

use anyhow::{Context, Result, bail, ensure};

use super::ddtree::TreePayload;

/// Hard ceiling on drafted (non-root) tree nodes accepted by GDN tree verify.
pub const GDN_MAX_TREE_SIZE: usize = 16;
/// Deepest tree Weaver will build.
pub const WEAVER_MAX_DEPTH: usize = 8;
/// Default pruning threshold, in standard deviations of the step's key score.
pub const DEFAULT_PRUNE_SIGMA: f32 = 1.5;

/// Primary env flag gating Weaver tree construction.
pub const WEAVER_TREE_ENV: &str = "ATLAS_DFLASH_WEAVER_TREE";
/// Flux-branded alias for [`WEAVER_TREE_ENV`]; the `ATLAS_` name wins when set.
pub const WEAVER_TREE_ENV_ALIAS: &str = "FLUX_DFLASH_WEAVER_TREE";
/// Drafted-node budget for Weaver trees (`1..=GDN_MAX_TREE_SIZE`).
pub const WEAVER_TREE_BUDGET_ENV: &str = "ATLAS_DFLASH_TREE_BUDGET";

/// Standard deviation of the standard Gumbel distribution, `π / √6`.
const GUMBEL_STD: f32 = 1.282_549_8;
/// Lower bound (in nats) on the pruning scale `σ_step`. Rows with few or
/// near-equal candidates have a tiny spread; without a floor a 0.01-nat
/// near-tie would be pruned. With the default sigma this keeps any branch
/// within 1.5 nats (≈4.5× likelihood) of the best path at its depth.
const SIGMA_FLOOR: f32 = 1.0;

// ── Runtime gate ────────────────────────────────────────────────────────────

/// Which draft topology the DFlash proposer should emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeaverTreeMode {
    /// Flag unset or `0`: the v1.2.9 flat chain, bit-identical.
    FlatChain,
    /// Flag `1`: Weaver multi-branch trees with this drafted-node budget.
    MultiBranch {
        /// Drafted-node budget, always in `1..=GDN_MAX_TREE_SIZE`.
        tree_budget: usize,
    },
}

impl WeaverTreeMode {
    /// Resolve the mode from raw env values without touching the process
    /// environment (unit-testable).
    ///
    /// `atlas_flag` takes precedence over `flux_flag` when both are set. Only
    /// the exact value `1` enables Weaver; anything else is the flat chain. A
    /// missing or unparsable budget falls back to [`GDN_MAX_TREE_SIZE`]; a
    /// parsed budget is clamped into `1..=GDN_MAX_TREE_SIZE`.
    pub fn resolve(
        atlas_flag: Option<&str>,
        flux_flag: Option<&str>,
        budget: Option<&str>,
    ) -> Self {
        let flag = atlas_flag.or(flux_flag).map(str::trim);
        if flag != Some("1") {
            return Self::FlatChain;
        }
        let tree_budget = budget
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .map_or(GDN_MAX_TREE_SIZE, |b| b.clamp(1, GDN_MAX_TREE_SIZE));
        Self::MultiBranch { tree_budget }
    }

    /// Process-wide mode, read once from the environment and cached.
    pub fn from_env() -> Self {
        static CACHED: std::sync::OnceLock<WeaverTreeMode> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| {
            let read = |key: &str| std::env::var(key).ok();
            let mode = Self::resolve(
                read(WEAVER_TREE_ENV).as_deref(),
                read(WEAVER_TREE_ENV_ALIAS).as_deref(),
                read(WEAVER_TREE_BUDGET_ENV).as_deref(),
            );
            if let Self::MultiBranch { tree_budget } = mode {
                tracing::info!(
                    "Weaver tree ENABLED ({WEAVER_TREE_ENV}=1): tree_budget={tree_budget} \
                     (GDN_MAX_TREE_SIZE={GDN_MAX_TREE_SIZE}, max_depth<={WEAVER_MAX_DEPTH}). \
                     Multi-branch DFlash2 trees change WHICH tokens are proposed; committed \
                     output is decided by the target's tree verification."
                );
            }
            mode
        })
    }

    /// Drafted-node budget when Weaver is enabled.
    pub fn tree_budget(self) -> Option<usize> {
        match self {
            Self::FlatChain => None,
            Self::MultiBranch { tree_budget } => Some(tree_budget),
        }
    }
}

// ── Configuration ───────────────────────────────────────────────────────────

/// Shape parameters for one Weaver tree build.
#[derive(Debug, Clone, PartialEq)]
pub struct WeaverTreeShape {
    /// Maximum drafted nodes, `1..=GDN_MAX_TREE_SIZE`.
    pub tree_budget: usize,
    /// Maximum tree depth, `1..=WEAVER_MAX_DEPTH`.
    pub max_depth: usize,
    /// Number of expansion rounds (each round deepens a frontier node by one).
    pub rounds: usize,
    /// Frontier nodes expanded per round.
    pub expand_per_round: usize,
    /// Children proposed per expanded node.
    pub expand_width: usize,
    /// Prune proposals whose path key trails the best path at the same depth
    /// by more than `sigma × σ_step` (`σ_step` = row key std, `>= 1` nat).
    /// `None` disables pruning.
    pub prune_sigma: Option<f32>,
    /// Gumbel noise scale: the sampling temperature `T` (`0.0` = greedy).
    pub noise_scale: f32,
    /// Seed for the keyed Gumbel noise (ignored when `noise_scale == 0`).
    pub seed: u64,
}

impl Default for WeaverTreeShape {
    fn default() -> Self {
        Self {
            tree_budget: GDN_MAX_TREE_SIZE,
            max_depth: WEAVER_MAX_DEPTH,
            rounds: WEAVER_MAX_DEPTH,
            expand_per_round: 2,
            expand_width: 2,
            prune_sigma: Some(DEFAULT_PRUNE_SIGMA),
            noise_scale: 0.0,
            seed: 0,
        }
    }
}

impl WeaverTreeShape {
    /// Default shape with an explicit node budget (`T = 0`, greedy keys).
    pub fn with_budget(tree_budget: usize) -> Self {
        Self {
            tree_budget,
            ..Self::default()
        }
    }

    /// Default shape for stochastic sampling at `temperature` with `seed`.
    pub fn stochastic(temperature: f32, seed: u64) -> Self {
        Self {
            noise_scale: temperature,
            seed,
            ..Self::default()
        }
    }

    /// Check every field's documented range.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=GDN_MAX_TREE_SIZE).contains(&self.tree_budget),
            "weaver tree_budget {} outside 1..={GDN_MAX_TREE_SIZE}",
            self.tree_budget
        );
        ensure!(
            (1..=WEAVER_MAX_DEPTH).contains(&self.max_depth),
            "weaver max_depth {} outside 1..={WEAVER_MAX_DEPTH}",
            self.max_depth
        );
        ensure!(self.rounds >= 1, "weaver rounds must be >= 1");
        ensure!(
            self.expand_per_round >= 1,
            "weaver expand_per_round must be >= 1"
        );
        ensure!(self.expand_width >= 1, "weaver expand_width must be >= 1");
        if let Some(sigma) = self.prune_sigma {
            ensure!(
                sigma.is_finite() && sigma >= 0.0,
                "weaver prune_sigma {sigma} must be finite and >= 0"
            );
        }
        ensure!(
            self.noise_scale.is_finite() && self.noise_scale >= 0.0,
            "weaver noise_scale {} must be finite and >= 0",
            self.noise_scale
        );
        Ok(())
    }
}

// ── Drafter candidates ──────────────────────────────────────────────────────

/// DFlash2 block top-k candidates, row-major `[block_steps, top_k]`.
///
/// Row `d` scores the token at tree depth `d + 1`. DFlash2 block rows are not
/// parent-conditioned, so every node at depth `d` draws children from row `d`.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftCandidates {
    block_steps: usize,
    top_k: usize,
    token_ids: Vec<u32>,
    logprobs: Vec<f32>,
}

impl DraftCandidates {
    /// Wrap per-step candidate log-probabilities.
    ///
    /// Scores may be `-inf` (masked candidates are skipped); `NaN` and `+inf`
    /// are rejected, as are duplicate tokens within one row.
    pub fn try_new(
        block_steps: usize,
        top_k: usize,
        token_ids: Vec<u32>,
        logprobs: Vec<f32>,
    ) -> Result<Self> {
        ensure!(block_steps >= 1, "weaver candidates need >= 1 block step");
        ensure!(top_k >= 1, "weaver candidates need top_k >= 1");
        let expected = block_steps
            .checked_mul(top_k)
            .context("weaver candidate shape overflows usize")?;
        ensure!(
            token_ids.len() == expected && logprobs.len() == expected,
            "weaver candidates expect {expected} = {block_steps}x{top_k} entries, got \
             {} tokens / {} scores",
            token_ids.len(),
            logprobs.len()
        );
        if let Some(bad) = logprobs.iter().find(|s| s.is_nan() || **s == f32::INFINITY) {
            bail!("weaver candidate score {bad} is not a valid log-probability");
        }
        for (step, row) in token_ids.chunks_exact(top_k).enumerate() {
            for (i, token) in row.iter().enumerate() {
                ensure!(
                    !row[..i].contains(token),
                    "weaver candidates row {step} repeats token {token}"
                );
            }
        }
        Ok(Self {
            block_steps,
            top_k,
            token_ids,
            logprobs,
        })
    }

    /// Wrap raw top-k logits, normalizing each row with a log-softmax over its
    /// `top_k` entries (the renormalized truncated distribution).
    pub fn from_topk_logits(
        block_steps: usize,
        top_k: usize,
        token_ids: Vec<u32>,
        logits: Vec<f32>,
    ) -> Result<Self> {
        ensure!(top_k >= 1, "weaver candidates need top_k >= 1");
        let mut logprobs = logits;
        for row in logprobs.chunks_mut(top_k) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !max.is_finite() {
                // All-masked or invalid row: leave it for `try_new` to judge.
                continue;
            }
            let lse = max + row.iter().map(|l| (l - max).exp()).sum::<f32>().ln();
            row.iter_mut().for_each(|l| *l -= lse);
        }
        Self::try_new(block_steps, top_k, token_ids, logprobs)
    }

    /// Number of block rows.
    pub fn block_steps(&self) -> usize {
        self.block_steps
    }

    /// Candidates per row.
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Token ids and log-probabilities of row `step`.
    pub fn row(&self, step: usize) -> (&[u32], &[f32]) {
        let range = step * self.top_k..(step + 1) * self.top_k;
        (&self.token_ids[range.clone()], &self.logprobs[range])
    }

    /// Standard deviation of row `step`'s finite log-probabilities.
    fn row_std(&self, step: usize) -> f32 {
        let (_, scores) = self.row(step);
        let finite: Vec<f32> = scores.iter().copied().filter(|s| s.is_finite()).collect();
        if finite.len() < 2 {
            return 0.0;
        }
        let n = finite.len() as f32;
        let mean = finite.iter().sum::<f32>() / n;
        (finite.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / n).sqrt()
    }
}

// ── Tree ────────────────────────────────────────────────────────────────────

/// One drafted node of a Weaver tree.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeSlot {
    /// Drafted token.
    pub token_id: u32,
    /// Parent slot index, or `None` when the node hangs off the root.
    pub parent_slot: Option<usize>,
    /// Depth below the root (`1` for root children).
    pub depth: u32,
    /// Cumulative drafter log-probability from the root.
    pub path_logprob: f32,
    /// Drafter log-probability of this edge.
    pub edge_logprob: f32,
    /// Cumulative Gumbel-perturbed path key used for ranking.
    pub key_score: f32,
    /// Hash of the token path from the root; keys the Gumbel noise of this
    /// node's children (draft and target alike).
    pub path_hash: u64,
}

/// A linearized Weaver token tree (DFS pre-order, `len <= GDN_MAX_TREE_SIZE`).
#[derive(Debug, Clone, PartialEq)]
pub struct WeaverTree {
    slots: Vec<TreeSlot>,
    token_ids: Vec<u32>,
    parent_indices: Vec<i32>,
    depths: Vec<u32>,
    ancestor_mask: Vec<u16>,
    root_hash: u64,
}

impl WeaverTree {
    /// Rebuild a tree from a DDTree payload (`parent_indices[i] < 0` = root
    /// child, else `< i`). Scores are zero; `path_hash` chains from
    /// `root_hash`. Fails on > 16 nodes, forward parents, or duplicate
    /// sibling tokens.
    pub fn from_payload(payload: &TreePayload, root_hash: u64) -> Result<Self> {
        let n = payload.tree_token_ids.len();
        ensure!(
            payload.parent_indices.len() == n,
            "tree payload has {n} tokens but {} parents",
            payload.parent_indices.len()
        );
        ensure!(
            n <= GDN_MAX_TREE_SIZE,
            "tree payload has {n} nodes, GDN tree verify admits <= {GDN_MAX_TREE_SIZE}"
        );
        let mut slots: Vec<TreeSlot> = Vec::with_capacity(n);
        for (i, (&token_id, &parent)) in payload
            .tree_token_ids
            .iter()
            .zip(&payload.parent_indices)
            .enumerate()
        {
            let parent_slot = if parent < 0 {
                None
            } else {
                let p = parent as usize;
                ensure!(
                    p < i,
                    "tree payload parent {p} of node {i} is not topological"
                );
                Some(p)
            };
            ensure!(
                !slots
                    .iter()
                    .any(|s| s.parent_slot == parent_slot && s.token_id == token_id),
                "tree payload node {i} duplicates sibling token {token_id}"
            );
            let (depth, parent_hash) = match parent_slot {
                None => (1, root_hash),
                Some(p) => (slots[p].depth + 1, slots[p].path_hash),
            };
            slots.push(TreeSlot {
                token_id,
                parent_slot,
                depth,
                path_logprob: 0.0,
                edge_logprob: 0.0,
                key_score: 0.0,
                path_hash: child_path_hash(parent_hash, token_id),
            });
        }
        Ok(Self::from_ordered_slots(slots, root_hash))
    }

    /// Assemble derived arrays from topologically ordered slots.
    fn from_ordered_slots(slots: Vec<TreeSlot>, root_hash: u64) -> Self {
        let token_ids = slots.iter().map(|s| s.token_id).collect();
        let parent_indices = slots
            .iter()
            .map(|s| s.parent_slot.map_or(-1, |p| p as i32))
            .collect();
        let depths = slots.iter().map(|s| s.depth).collect();
        let mut ancestor_mask: Vec<u16> = Vec::with_capacity(slots.len());
        for (i, slot) in slots.iter().enumerate() {
            let inherited = slot.parent_slot.map_or(0, |p| ancestor_mask[p]);
            ancestor_mask.push(inherited | (1u16 << i));
        }
        Self {
            slots,
            token_ids,
            parent_indices,
            depths,
            ancestor_mask,
            root_hash,
        }
    }

    /// Number of drafted nodes.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the tree has no drafted nodes.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Per-node detail.
    pub fn slots(&self) -> &[TreeSlot] {
        &self.slots
    }

    /// Linearized drafted tokens.
    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    /// Parent index per node, `-1` for root children (DDTree / GDN convention).
    pub fn parent_indices(&self) -> &[i32] {
        &self.parent_indices
    }

    /// Depth per node (`1` for root children); equals
    /// `ddtree_gdn_contract::path_lengths(parent_indices)`.
    pub fn depths(&self) -> &[u32] {
        &self.depths
    }

    /// Ancestor bitmask rows: bit `j` of row `i` is set iff node `i` may attend
    /// node `j` (`j` is `i` or an ancestor of `i`).
    pub fn ancestor_mask(&self) -> &[u16] {
        &self.ancestor_mask
    }

    /// Whether node `i` attends node `j` under tree-causal attention.
    pub fn attends(&self, i: usize, j: usize) -> bool {
        i < self.len() && j < self.len() && self.ancestor_mask[i] & (1u16 << j) != 0
    }

    /// Dense row-major `[N, N]` boolean ancestor mask.
    pub fn dense_ancestor_mask(&self) -> Vec<bool> {
        let n = self.len();
        (0..n * n)
            .map(|idx| self.attends(idx / n, idx % n))
            .collect()
    }

    /// Deepest node depth (`0` for an empty tree).
    pub fn max_depth(&self) -> u32 {
        self.depths.iter().copied().max().unwrap_or(0)
    }

    /// Hash seeding the root's children noise.
    pub fn root_hash(&self) -> u64 {
        self.root_hash
    }

    /// Children of `parent` (`None` = root), in slot order.
    pub fn children(&self, parent: Option<usize>) -> impl Iterator<Item = usize> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter(move |(_, s)| s.parent_slot == parent)
            .map(|(i, _)| i)
    }

    /// Copy into the DDTree payload the scheduler and verify path consume.
    pub fn to_payload(&self) -> TreePayload {
        TreePayload {
            tree_token_ids: self.token_ids.clone(),
            parent_indices: self.parent_indices.clone(),
        }
    }
}

// ── Builder ─────────────────────────────────────────────────────────────────

/// Expansion anchor: the implicit root or a drafted slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Anchor {
    Root,
    Slot(usize),
}

/// A proposed child awaiting pruning and budget admission.
#[derive(Debug, Clone, PartialEq)]
struct Proposal {
    parent: Anchor,
    slot: TreeSlot,
}

/// Builds [`WeaverTree`]s from DFlash2 block candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct WeaverTreeBuilder {
    shape: WeaverTreeShape,
}

impl WeaverTreeBuilder {
    /// Validate `shape` and wrap it.
    pub fn new(shape: WeaverTreeShape) -> Result<Self> {
        shape.validate()?;
        Ok(Self { shape })
    }

    /// The validated shape.
    pub fn shape(&self) -> &WeaverTreeShape {
        &self.shape
    }

    /// Build a tree from `candidates`. `root_hash` identifies the committed
    /// context (e.g. a hash of the absolute position) so Gumbel noise is fresh
    /// per decode step; reuse the same value on the target side for coupling.
    pub fn build(&self, candidates: &DraftCandidates, root_hash: u64) -> Result<WeaverTree> {
        let shape = &self.shape;
        let depth_cap = shape.max_depth.min(candidates.block_steps());
        let step_sigma: Vec<f32> = (0..depth_cap)
            .map(|d| {
                let noise = shape.noise_scale * GUMBEL_STD;
                (candidates.row_std(d).powi(2) + noise * noise)
                    .sqrt()
                    .max(SIGMA_FLOOR)
            })
            .collect();

        let mut slots: Vec<TreeSlot> = Vec::with_capacity(shape.tree_budget);
        let mut expanded: Vec<bool> = Vec::with_capacity(shape.tree_budget);
        let mut root_expanded = false;
        let mut best_key_at_depth = vec![f32::NEG_INFINITY; depth_cap + 1];

        for _round in 0..shape.rounds {
            if slots.len() >= shape.tree_budget {
                break;
            }
            // Frontier: unexpanded anchors that can still grow, best key first.
            let mut frontier: Vec<(Anchor, f32)> = Vec::new();
            if !root_expanded {
                frontier.push((Anchor::Root, 0.0));
            }
            frontier.extend(
                slots
                    .iter()
                    .enumerate()
                    .filter(|(i, s)| !expanded[*i] && (s.depth as usize) < depth_cap)
                    .map(|(i, s)| (Anchor::Slot(i), s.key_score)),
            );
            if frontier.is_empty() {
                break;
            }
            frontier.sort_by(|a, b| b.1.total_cmp(&a.1));
            frontier.truncate(shape.expand_per_round);

            let mut proposals: Vec<Proposal> = Vec::new();
            for &(anchor, _) in &frontier {
                match anchor {
                    Anchor::Root => root_expanded = true,
                    Anchor::Slot(i) => expanded[i] = true,
                }
                proposals.extend(self.propose_children(candidates, &slots, anchor, root_hash));
            }

            for p in &proposals {
                let d = p.slot.depth as usize;
                best_key_at_depth[d] = best_key_at_depth[d].max(p.slot.key_score);
            }
            if let Some(sigma) = shape.prune_sigma {
                proposals.retain(|p| {
                    let d = p.slot.depth as usize;
                    best_key_at_depth[d] - p.slot.key_score <= sigma * step_sigma[d - 1]
                });
            }
            // Stable sort keeps frontier order, then candidate rank, on ties.
            proposals.sort_by(|a, b| b.slot.key_score.total_cmp(&a.slot.key_score));
            for proposal in proposals {
                if slots.len() >= shape.tree_budget {
                    break;
                }
                let mut slot = proposal.slot;
                slot.parent_slot = match proposal.parent {
                    Anchor::Root => None,
                    Anchor::Slot(p) => Some(p),
                };
                slots.push(slot);
                expanded.push(false);
            }
        }

        Ok(WeaverTree::from_ordered_slots(
            dfs_preorder(slots),
            root_hash,
        ))
    }

    /// Up to `expand_width` best children of `anchor`, by edge key.
    fn propose_children(
        &self,
        candidates: &DraftCandidates,
        slots: &[TreeSlot],
        anchor: Anchor,
        root_hash: u64,
    ) -> Vec<Proposal> {
        let (depth, path_logprob, key_score, parent_hash) = match anchor {
            Anchor::Root => (0usize, 0.0f32, 0.0f32, root_hash),
            Anchor::Slot(i) => {
                let s = &slots[i];
                (s.depth as usize, s.path_logprob, s.key_score, s.path_hash)
            }
        };
        let (tokens, scores) = candidates.row(depth);
        let mut children: Vec<(f32, u32, f32)> = tokens
            .iter()
            .zip(scores)
            .filter(|(_, lp)| lp.is_finite())
            .map(|(&token, &lp)| (self.edge_key(lp, parent_hash, token), token, lp))
            .collect();
        children.sort_by(|a, b| b.0.total_cmp(&a.0));
        children.truncate(self.shape.expand_width);
        children
            .into_iter()
            .map(|(edge_key, token_id, edge_logprob)| Proposal {
                parent: anchor,
                slot: TreeSlot {
                    token_id,
                    parent_slot: None,
                    depth: depth as u32 + 1,
                    path_logprob: path_logprob + edge_logprob,
                    edge_logprob,
                    key_score: key_score + edge_key,
                    path_hash: child_path_hash(parent_hash, token_id),
                },
            })
            .collect()
    }

    /// `logprob + T * G(seed, parent, token)`; exactly `logprob` when `T = 0`.
    fn edge_key(&self, logprob: f32, parent_hash: u64, token: u32) -> f32 {
        if self.shape.noise_scale == 0.0 {
            logprob
        } else {
            logprob + self.shape.noise_scale * gumbel_noise(self.shape.seed, parent_hash, token)
        }
    }
}

/// Reorder topologically ordered slots into DFS pre-order, visiting children
/// in descending key (ties by insertion order), and remap parent indices.
fn dfs_preorder(slots: Vec<TreeSlot>) -> Vec<TreeSlot> {
    let n = slots.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for (i, s) in slots.iter().enumerate() {
        children[s.parent_slot.map_or(n, |p| p)].push(i);
    }
    for list in &mut children {
        list.sort_by(|&a, &b| slots[b].key_score.total_cmp(&slots[a].key_score));
    }
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut stack: Vec<usize> = children[n].iter().rev().copied().collect();
    while let Some(i) = stack.pop() {
        order.push(i);
        stack.extend(children[i].iter().rev().copied());
    }
    let mut new_index = vec![0usize; n];
    for (new, &old) in order.iter().enumerate() {
        new_index[old] = new;
    }
    order
        .into_iter()
        .map(|old| {
            let mut slot = slots[old].clone();
            slot.parent_slot = slot.parent_slot.map(|p| new_index[p]);
            slot
        })
        .collect()
}

// ── Keyed Gumbel noise ──────────────────────────────────────────────────────

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Hash of the path `parent → token`; chains from the tree's root hash.
pub fn child_path_hash(parent_hash: u64, token: u32) -> u64 {
    splitmix64(parent_hash ^ splitmix64(u64::from(token) ^ 0xD1B5_4A32_D192_ED03))
}

/// Standard Gumbel sample keyed by `(seed, parent path hash, token)`.
///
/// Deterministic, so the drafter and the target can draw identical noise for
/// the same candidate at the same tree position.
pub fn gumbel_noise(seed: u64, parent_hash: u64, token: u32) -> f32 {
    let bits = splitmix64(seed ^ child_path_hash(parent_hash, token).rotate_left(23));
    // 53 mantissa bits, centered so `u` is strictly inside (0, 1).
    let u = ((bits >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    (-(-u.ln()).ln()) as f32
}

// ── Verification ────────────────────────────────────────────────────────────

/// Target verdicts over the root row plus the `N` tree rows.
///
/// Row `0` is the target's prediction after the root (last committed token);
/// row `i + 1` is its prediction after tree node `i`.
#[derive(Debug, Clone, PartialEq)]
pub enum TargetVerification<'a> {
    /// `T = 0`: the target's argmax token per row (`N + 1` entries).
    Greedy {
        /// Argmax token per row.
        argmax_tokens: &'a [u32],
    },
    /// `T > 0`: the target samples each row by Gumbel-max over its logits
    /// with noise keyed by `(seed, row path hash, token)`.
    GumbelMax {
        /// Row-major `[N + 1, vocab_size]` target logits.
        logits: &'a [f32],
        /// Vocabulary size.
        vocab_size: usize,
        /// Sampling temperature (`0.0` reduces to argmax).
        temperature: f32,
        /// Sampling seed shared with the drafter for maximal coupling.
        seed: u64,
    },
}

impl TargetVerification<'_> {
    fn validate(&self, rows: usize) -> Result<()> {
        match self {
            Self::Greedy { argmax_tokens } => ensure!(
                argmax_tokens.len() == rows,
                "greedy tree verify expects {rows} argmax rows, got {}",
                argmax_tokens.len()
            ),
            Self::GumbelMax {
                logits,
                vocab_size,
                temperature,
                ..
            } => {
                ensure!(*vocab_size >= 1, "gumbel tree verify needs vocab_size >= 1");
                ensure!(
                    temperature.is_finite() && *temperature >= 0.0,
                    "gumbel tree verify temperature {temperature} must be finite and >= 0"
                );
                ensure!(
                    Some(logits.len()) == rows.checked_mul(*vocab_size),
                    "gumbel tree verify expects {rows}x{vocab_size} logits, got {}",
                    logits.len()
                );
            }
        }
        Ok(())
    }

    /// The target's token for `row`, whose path hash is `row_hash`.
    fn token_at(&self, row: usize, row_hash: u64) -> u32 {
        match self {
            Self::Greedy { argmax_tokens } => argmax_tokens[row],
            Self::GumbelMax {
                logits,
                vocab_size,
                temperature,
                seed,
            } => {
                let row_logits = &logits[row * vocab_size..(row + 1) * vocab_size];
                let mut best = (0u32, f32::NEG_INFINITY);
                for (v, &logit) in row_logits.iter().enumerate() {
                    let token = v as u32;
                    let key = if *temperature == 0.0 {
                        logit
                    } else {
                        logit + temperature * gumbel_noise(*seed, row_hash, token)
                    };
                    // Strict `>` keeps the lowest token id on exact ties.
                    if key > best.1 {
                        best = (token, key);
                    }
                }
                best.0
            }
        }
    }
}

/// Longest accepted root-to-node path plus the target's bonus token.
#[derive(Debug, Clone, PartialEq)]
pub struct AcceptedTreePath {
    /// Accepted drafted tokens, root-most first.
    pub accepted_tokens: Vec<u32>,
    /// Tree slot index of each accepted token (for KV / GDN state commit).
    pub accepted_nodes: Vec<usize>,
    /// The target's token after the last accepted node.
    pub bonus_token: u32,
}

impl AcceptedTreePath {
    /// Number of accepted drafted tokens.
    pub fn accept_len(&self) -> usize {
        self.accepted_tokens.len()
    }

    /// All tokens committed this step: accepted drafts then the bonus.
    pub fn committed_tokens(&self) -> Vec<u32> {
        let mut out = self.accepted_tokens.clone();
        out.push(self.bonus_token);
        out
    }

    /// Slot of the deepest accepted node, `None` if only the bonus commits.
    pub fn last_accepted_node(&self) -> Option<usize> {
        self.accepted_nodes.last().copied()
    }
}

/// Walk the tree from the root, at each step following the child whose token
/// equals the target's verdict for the current row, and stop at the first row
/// whose verdict matches no child; that verdict becomes the bonus token.
pub fn extract_accepted_tree_path(
    tree: &WeaverTree,
    target: &TargetVerification<'_>,
) -> Result<AcceptedTreePath> {
    target.validate(tree.len() + 1)?;
    let mut accepted_tokens = Vec::new();
    let mut accepted_nodes = Vec::new();
    let mut current: Option<usize> = None;
    loop {
        let (row, row_hash) = match current {
            None => (0, tree.root_hash()),
            Some(i) => (i + 1, tree.slots()[i].path_hash),
        };
        let want = target.token_at(row, row_hash);
        match tree
            .children(current)
            .find(|&c| tree.token_ids()[c] == want)
        {
            Some(child) => {
                accepted_tokens.push(want);
                accepted_nodes.push(child);
                current = Some(child);
            }
            None => {
                return Ok(AcceptedTreePath {
                    accepted_tokens,
                    accepted_nodes,
                    bonus_token: want,
                });
            }
        }
    }
}

/// Build a Weaver payload for the DFlash proposer, or `None` to keep the flat
/// chain (mode off, or no usable candidates).
///
/// `top_k_logits` / `top_k_tokens` are the drafter's raw per-row top-k
/// (`[rows, top_k]`); `max_nodes` is the verify capacity the outer budget
/// grants, intersected with the mode's `tree_budget`.
pub fn weaver_payload_for_mode(
    mode: WeaverTreeMode,
    rows: usize,
    top_k: usize,
    top_k_tokens: Vec<u32>,
    top_k_logits: Vec<f32>,
    max_nodes: usize,
    root_hash: u64,
) -> Result<Option<TreePayload>> {
    let Some(tree_budget) = mode.tree_budget() else {
        return Ok(None);
    };
    let tree_budget = tree_budget.min(max_nodes);
    if tree_budget == 0 || rows == 0 {
        return Ok(None);
    }
    let candidates = DraftCandidates::from_topk_logits(rows, top_k, top_k_tokens, top_k_logits)?;
    let tree = WeaverTreeBuilder::new(WeaverTreeShape::with_budget(tree_budget))?
        .build(&candidates, root_hash)?;
    Ok((!tree.is_empty()).then(|| tree.to_payload()))
}

#[cfg(test)]
mod tests {
    //! (a) greedy branching, (b) stochastic Gumbel keys, (c) ancestor-mask
    //! invariants, (d) pruning/budget, (e) accepted-path extraction.

    use super::*;
    use crate::layers::dflash_head::ddtree_gdn_contract::path_lengths;

    /// Row `d` of a confident block: top-1 is `base + 100*d`, far ahead of the rest.
    fn confident_row(d: usize) -> (Vec<u32>, Vec<f32>) {
        let base = 100 * d as u32 + 1000;
        (
            vec![base, base + 1, base + 2, base + 3],
            vec![-0.01, -5.0, -6.0, -7.0],
        )
    }

    /// Assemble `[rows, top_k]` candidates from per-row vectors.
    fn candidates(rows: Vec<(Vec<u32>, Vec<f32>)>) -> DraftCandidates {
        let steps = rows.len();
        let top_k = rows[0].0.len();
        let (tokens, scores): (Vec<Vec<u32>>, Vec<Vec<f32>>) = rows.into_iter().unzip();
        DraftCandidates::try_new(steps, top_k, tokens.concat(), scores.concat()).unwrap()
    }

    /// Step 0 has a near coin-flip between tokens 10 and 11; steps 1.. are confident.
    fn close_top2_block(steps: usize) -> DraftCandidates {
        let mut rows = vec![(vec![10, 11, 12, 13], vec![-0.69, -0.71, -4.0, -5.0])];
        rows.extend((1..steps).map(confident_row));
        candidates(rows)
    }

    fn greedy_builder() -> WeaverTreeBuilder {
        WeaverTreeBuilder::new(WeaverTreeShape::default()).unwrap()
    }

    /// Tokens along the DFS-first (primary) branch: slot 0, its first child, ...
    fn primary_branch(tree: &WeaverTree) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cur = None;
        while let Some(child) = tree.children(cur).next() {
            out.push(tree.token_ids()[child]);
            cur = Some(child);
        }
        out
    }

    fn assert_tree_invariants(tree: &WeaverTree) {
        let n = tree.len();
        assert!(n <= GDN_MAX_TREE_SIZE, "tree has {n} nodes");
        assert_eq!(tree.token_ids().len(), n);
        assert_eq!(tree.parent_indices().len(), n);
        assert_eq!(tree.depths().len(), n);
        assert_eq!(tree.ancestor_mask().len(), n);
        let expected_depths: Vec<u32> = path_lengths(tree.parent_indices());
        assert_eq!(tree.depths(), expected_depths.as_slice());
        let dense = tree.dense_ancestor_mask();
        assert_eq!(dense.len(), n * n);
        for i in 0..n {
            let parent = tree.parent_indices()[i];
            assert!(parent < i as i32, "parent {parent} of {i} must precede it");
            assert!(tree.depths()[i] as usize <= WEAVER_MAX_DEPTH);
            assert!(tree.attends(i, i), "node {i} must attend itself");
            // Row popcount == depth: exactly self + every ancestor.
            assert_eq!(tree.ancestor_mask()[i].count_ones(), tree.depths()[i]);
            // Ancestor chain set == mask row.
            let mut chain = vec![i];
            let mut p = parent;
            while p >= 0 {
                chain.push(p as usize);
                p = tree.parent_indices()[p as usize];
            }
            for j in 0..n {
                assert_eq!(tree.attends(i, j), chain.contains(&j), "mask[{i}][{j}]");
                assert_eq!(dense[i * n + j], tree.attends(i, j));
                if tree.attends(i, j) {
                    assert!(j <= i, "causality violated: mask[{i}][{j}]");
                    for k in 0..n {
                        if tree.attends(j, k) {
                            assert!(tree.attends(i, k), "transitivity: {i}->{j}->{k}");
                        }
                    }
                }
            }
            // Siblings carry distinct tokens.
            let parent_slot = (parent >= 0).then_some(parent as usize);
            let sibling_tokens: Vec<u32> = tree
                .children(parent_slot)
                .map(|c| tree.token_ids()[c])
                .collect();
            let mut dedup = sibling_tokens.clone();
            dedup.sort_unstable();
            dedup.dedup();
            assert_eq!(dedup.len(), sibling_tokens.len());
        }
    }

    // ── (a) greedy branching ────────────────────────────────────────────────────

    #[test]
    fn greedy_branches_on_close_top2_at_step1() {
        let tree = greedy_builder().build(&close_top2_block(8), 7).unwrap();
        assert_tree_invariants(&tree);
        let root_children: Vec<u32> = tree.children(None).map(|c| tree.token_ids()[c]).collect();
        assert_eq!(
            root_children,
            vec![10, 11],
            "close top-2 must fork at the root"
        );
        // Two parallel depth-8 chains fill the 16-node budget exactly.
        assert_eq!(tree.len(), GDN_MAX_TREE_SIZE);
        assert_eq!(tree.max_depth(), 8);
        // DFS pre-order: primary branch occupies slots 0..8 with slot == depth-1.
        let spine: Vec<u32> = std::iter::once(10)
            .chain((1..8).map(|d| confident_row(d).0[0]))
            .collect();
        assert_eq!(&tree.token_ids()[..8], spine.as_slice());
        assert_eq!(&tree.parent_indices()[..8], &[-1, 0, 1, 2, 3, 4, 5, 6]);
        // The secondary branch re-roots the same confident continuation on 11.
        assert_eq!(tree.token_ids()[8], 11);
        assert_eq!(tree.parent_indices()[8], -1);
        assert_eq!(&tree.token_ids()[9..], &spine[1..]);
    }

    #[test]
    fn greedy_confident_block_stays_a_chain() {
        let block = candidates((0..8).map(confident_row).collect());
        let tree = greedy_builder().build(&block, 0).unwrap();
        assert_tree_invariants(&tree);
        assert_eq!(tree.parent_indices(), &[-1, 0, 1, 2, 3, 4, 5, 6]);
        let flat: Vec<u32> = (0..8).map(|d| confident_row(d).0[0]).collect();
        assert_eq!(tree.token_ids(), flat.as_slice());
    }

    #[test]
    fn primary_branch_is_flat_chain_prefix() {
        // Mixed-confidence rows with distinct top-1s.
        let rows: Vec<(Vec<u32>, Vec<f32>)> = (0..12)
            .map(|d| {
                let base = 50 * d as u32;
                let gap = if d % 3 == 1 { 0.05 } else { 2.5 };
                (vec![base, base + 1, base + 2], vec![-0.3, -0.3 - gap, -6.0])
            })
            .collect();
        let flat: Vec<u32> = (0..12).map(|d| 50 * d as u32).collect();
        let block = candidates(rows);
        let tree = greedy_builder().build(&block, 3).unwrap();
        assert_tree_invariants(&tree);
        let spine = primary_branch(&tree);
        assert!(!spine.is_empty());
        assert_eq!(spine.as_slice(), &flat[..spine.len()]);
        // Primary branch is contiguous: slot index == depth - 1.
        for (slot, depth) in tree.depths()[..spine.len()].iter().enumerate() {
            assert_eq!(*depth as usize, slot + 1);
        }
    }

    // ── (b) stochastic Gumbel keys ──────────────────────────────────────────────

    #[test]
    fn stochastic_build_is_reproducible_per_seed() {
        let block = close_top2_block(8);
        let builder = WeaverTreeBuilder::new(WeaverTreeShape::stochastic(1.0, 42)).unwrap();
        let a = builder.build(&block, 99).unwrap();
        let b = builder.build(&block, 99).unwrap();
        assert_eq!(a, b, "same seed + root hash must give the identical tree");
        assert_tree_invariants(&a);
    }

    #[test]
    fn stochastic_build_is_diverse_across_seeds() {
        let flat_rows: Vec<(Vec<u32>, Vec<f32>)> = (0..6)
            .map(|d| {
                let base = 10 * d as u32;
                (
                    vec![base, base + 1, base + 2, base + 3],
                    vec![-1.2, -1.3, -1.4, -1.6],
                )
            })
            .collect();
        let block = candidates(flat_rows);
        let mut distinct: Vec<Vec<u32>> = Vec::new();
        for seed in 0..64 {
            let builder = WeaverTreeBuilder::new(WeaverTreeShape::stochastic(1.0, seed)).unwrap();
            let tree = builder.build(&block, 5).unwrap();
            assert_tree_invariants(&tree);
            if !distinct.contains(&tree.token_ids().to_vec()) {
                distinct.push(tree.token_ids().to_vec());
            }
        }
        assert!(
            distinct.len() >= 8,
            "only {} distinct trees",
            distinct.len()
        );
    }

    #[test]
    fn stochastic_top_child_is_exact_gumbel_max_sample() {
        // argmax(logprob + T*G) samples softmax(logprob / T): check T = 1 marginals.
        let probs = [0.5f32, 0.3, 0.2];
        let block =
            DraftCandidates::try_new(1, 3, vec![7, 8, 9], probs.iter().map(|p| p.ln()).collect())
                .unwrap();
        let trials = 6000;
        let mut counts = [0usize; 3];
        for seed in 0..trials {
            let shape = WeaverTreeShape {
                max_depth: 1,
                ..WeaverTreeShape::stochastic(1.0, seed)
            };
            let tree = WeaverTreeBuilder::new(shape)
                .unwrap()
                .build(&block, 11)
                .unwrap();
            counts[(tree.token_ids()[0] - 7) as usize] += 1;
        }
        for (count, p) in counts.iter().zip(probs) {
            let freq = *count as f32 / trials as f32;
            assert!((freq - p).abs() < 0.03, "freq {freq} vs p {p} ({counts:?})");
        }
    }

    #[test]
    fn zero_noise_scale_matches_greedy_keys() {
        let block = close_top2_block(8);
        let greedy = greedy_builder().build(&block, 1).unwrap();
        let zero_t = WeaverTreeBuilder::new(WeaverTreeShape::stochastic(0.0, 12345))
            .unwrap()
            .build(&block, 1)
            .unwrap();
        assert_eq!(greedy, zero_t);
    }

    // ── (c) ancestor mask invariants ────────────────────────────────────────────

    #[test]
    fn ancestor_mask_is_causal_and_transitive() {
        let blocks = [
            close_top2_block(8),
            candidates((0..8).map(confident_row).collect()),
            candidates(
                (0..8)
                    .map(|d| {
                        let b = 10 * d as u32;
                        (vec![b, b + 1, b + 2, b + 3], vec![-1.0, -1.1, -1.2, -1.3])
                    })
                    .collect(),
            ),
        ];
        for block in &blocks {
            assert_tree_invariants(&greedy_builder().build(block, 0).unwrap());
            for seed in 0..16 {
                let shape = WeaverTreeShape {
                    expand_per_round: 4,
                    expand_width: 3,
                    ..WeaverTreeShape::stochastic(0.8, seed)
                };
                let tree = WeaverTreeBuilder::new(shape)
                    .unwrap()
                    .build(block, seed)
                    .unwrap();
                assert_tree_invariants(&tree);
            }
        }
    }

    #[test]
    fn payload_round_trip_preserves_topology() {
        let tree = greedy_builder().build(&close_top2_block(8), 21).unwrap();
        let payload = tree.to_payload();
        assert_eq!(payload.len(), tree.len());
        let rebuilt = WeaverTree::from_payload(&payload, 21).unwrap();
        assert_eq!(rebuilt.token_ids(), tree.token_ids());
        assert_eq!(rebuilt.parent_indices(), tree.parent_indices());
        assert_eq!(rebuilt.depths(), tree.depths());
        assert_eq!(rebuilt.ancestor_mask(), tree.ancestor_mask());
        let hashes = |t: &WeaverTree| t.slots().iter().map(|s| s.path_hash).collect::<Vec<_>>();
        assert_eq!(hashes(&rebuilt), hashes(&tree));
    }

    #[test]
    fn from_payload_rejects_invalid_trees() {
        let bad = |tokens: Vec<u32>, parents: Vec<i32>| {
            WeaverTree::from_payload(
                &TreePayload {
                    tree_token_ids: tokens,
                    parent_indices: parents,
                },
                0,
            )
        };
        assert!(bad(vec![1, 2], vec![-1, 1]).is_err(), "self/forward parent");
        assert!(bad(vec![1, 1], vec![-1, -1]).is_err(), "duplicate sibling");
        assert!(bad(vec![1], vec![-1, 0]).is_err(), "length mismatch");
        assert!(bad((0..17).collect(), vec![-1; 17]).is_err(), "over budget");
        assert!(
            bad(vec![1, 1], vec![-1, 0]).is_ok(),
            "same token at new depth"
        );
    }

    // ── (d) pruning and budget ──────────────────────────────────────────────────

    #[test]
    fn budget_never_exceeds_gdn_max_tree_size() {
        let wide = candidates(
            (0..8)
                .map(|d| {
                    let b = 100 * d as u32;
                    ((b..b + 8).collect(), vec![-2.0; 8])
                })
                .collect(),
        );
        for budget in 1..=GDN_MAX_TREE_SIZE {
            let shape = WeaverTreeShape {
                expand_per_round: 8,
                expand_width: 8,
                prune_sigma: None,
                ..WeaverTreeShape::with_budget(budget)
            };
            let tree = WeaverTreeBuilder::new(shape)
                .unwrap()
                .build(&wide, 0)
                .unwrap();
            assert_eq!(tree.len(), budget, "uniform wide rows saturate the budget");
            assert_tree_invariants(&tree);
        }
    }

    #[test]
    fn shape_validation_rejects_out_of_range_fields() {
        let base = WeaverTreeShape::default();
        assert!(base.validate().is_ok());
        let cases = [
            WeaverTreeShape {
                tree_budget: 0,
                ..base.clone()
            },
            WeaverTreeShape {
                tree_budget: GDN_MAX_TREE_SIZE + 1,
                ..base.clone()
            },
            WeaverTreeShape {
                max_depth: 0,
                ..base.clone()
            },
            WeaverTreeShape {
                max_depth: WEAVER_MAX_DEPTH + 1,
                ..base.clone()
            },
            WeaverTreeShape {
                rounds: 0,
                ..base.clone()
            },
            WeaverTreeShape {
                expand_per_round: 0,
                ..base.clone()
            },
            WeaverTreeShape {
                expand_width: 0,
                ..base.clone()
            },
            WeaverTreeShape {
                prune_sigma: Some(-1.0),
                ..base.clone()
            },
            WeaverTreeShape {
                prune_sigma: Some(f32::NAN),
                ..base.clone()
            },
            WeaverTreeShape {
                noise_scale: -0.5,
                ..base.clone()
            },
            WeaverTreeShape {
                noise_scale: f32::INFINITY,
                ..base.clone()
            },
        ];
        for shape in cases {
            assert!(WeaverTreeBuilder::new(shape.clone()).is_err(), "{shape:?}");
        }
    }

    #[test]
    fn prune_sigma_controls_branching() {
        // Moderately confident rows: top-2 trails by 2.0 nats.
        let block = candidates(
            (0..8)
                .map(|d| {
                    let b = 10 * d as u32;
                    (vec![b, b + 1, b + 2, b + 3], vec![-0.2, -2.2, -6.0, -7.0])
                })
                .collect(),
        );
        let build = |prune_sigma| {
            let shape = WeaverTreeShape {
                prune_sigma,
                ..WeaverTreeShape::default()
            };
            WeaverTreeBuilder::new(shape)
                .unwrap()
                .build(&block, 0)
                .unwrap()
        };
        let strict = build(Some(0.0));
        let default = build(Some(DEFAULT_PRUNE_SIGMA));
        let open = build(None);
        for tree in [&strict, &default, &open] {
            assert_tree_invariants(tree);
        }
        // sigma = 0 keeps only the best path per depth: the flat chain.
        assert_eq!(strict.parent_indices(), &[-1, 0, 1, 2, 3, 4, 5, 6]);
        assert!(strict.len() <= default.len());
        assert!(default.len() <= open.len());
        assert!(open.len() > strict.len(), "no pruning must branch");
        assert_eq!(open.len(), GDN_MAX_TREE_SIZE);
    }

    #[test]
    fn masked_candidates_are_skipped() {
        let block = DraftCandidates::try_new(
            2,
            3,
            vec![1, 2, 3, 4, 5, 6],
            vec![
                -0.1,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ],
        )
        .unwrap();
        let tree = greedy_builder().build(&block, 0).unwrap();
        assert_eq!(tree.token_ids(), &[1]);
    }

    #[test]
    fn candidates_reject_malformed_input() {
        assert!(DraftCandidates::try_new(2, 2, vec![1, 2, 3], vec![0.0; 3]).is_err());
        assert!(DraftCandidates::try_new(1, 2, vec![1, 1], vec![-1.0, -2.0]).is_err());
        assert!(DraftCandidates::try_new(1, 2, vec![1, 2], vec![f32::NAN, -2.0]).is_err());
        assert!(DraftCandidates::try_new(1, 2, vec![1, 2], vec![f32::INFINITY, -2.0]).is_err());
        assert!(DraftCandidates::try_new(0, 2, vec![], vec![]).is_err());
    }

    #[test]
    fn from_topk_logits_normalizes_rows() {
        let block = DraftCandidates::from_topk_logits(
            2,
            3,
            vec![1, 2, 3, 4, 5, 6],
            vec![20.0, 18.0, 15.0, 3.0, 3.0, 1.0],
        )
        .unwrap();
        for step in 0..2 {
            let (_, lp) = block.row(step);
            let total: f32 = lp.iter().map(|l| l.exp()).sum();
            assert!((total - 1.0).abs() < 1e-5, "row {step} sums to {total}");
        }
    }

    #[test]
    fn env_mode_resolution() {
        use WeaverTreeMode::{FlatChain, MultiBranch};
        assert_eq!(WeaverTreeMode::resolve(None, None, None), FlatChain);
        assert_eq!(WeaverTreeMode::resolve(Some("0"), None, None), FlatChain);
        assert_eq!(WeaverTreeMode::resolve(Some("true"), None, None), FlatChain);
        assert_eq!(
            WeaverTreeMode::resolve(Some("1"), None, None),
            MultiBranch { tree_budget: 16 }
        );
        assert_eq!(
            WeaverTreeMode::resolve(None, Some("1"), Some("8")),
            MultiBranch { tree_budget: 8 }
        );
        // ATLAS_ wins over the FLUX_ alias.
        assert_eq!(
            WeaverTreeMode::resolve(Some("0"), Some("1"), None),
            FlatChain
        );
        assert_eq!(
            WeaverTreeMode::resolve(Some("1"), None, Some("64")),
            MultiBranch { tree_budget: 16 }
        );
        assert_eq!(
            WeaverTreeMode::resolve(Some("1"), None, Some("0")),
            MultiBranch { tree_budget: 1 }
        );
        assert_eq!(
            WeaverTreeMode::resolve(Some(" 1 "), None, Some("abc")),
            MultiBranch { tree_budget: 16 }
        );
        assert_eq!(FlatChain.tree_budget(), None);
    }

    #[test]
    fn payload_for_mode_respects_gate_and_capacity() {
        let rows = 8;
        let tokens: Vec<u32> = (0..rows as u32 * 2).collect();
        let mut logits = Vec::new();
        for _ in 0..rows {
            logits.extend([10.0f32, 9.99]);
        }
        let off = weaver_payload_for_mode(
            WeaverTreeMode::FlatChain,
            rows,
            2,
            tokens.clone(),
            logits.clone(),
            16,
            0,
        )
        .unwrap();
        assert_eq!(off, None, "flag off must keep the flat chain");
        let on = weaver_payload_for_mode(
            WeaverTreeMode::MultiBranch { tree_budget: 16 },
            rows,
            2,
            tokens,
            logits,
            10,
            0,
        )
        .unwrap()
        .expect("enabled mode builds a payload");
        assert!(on.len() <= 10, "outer capacity bounds the tree");
        assert!(on.parent_indices.iter().filter(|&&p| p < 0).count() >= 2);
    }

    // ── (e) accepted-path extraction ────────────────────────────────────────────

    #[test]
    fn extract_takes_secondary_branch_when_primary_fails_at_depth1() {
        let tree = greedy_builder().build(&close_top2_block(8), 0).unwrap();
        assert_eq!(tree.token_ids()[0], 10);
        assert_eq!(tree.token_ids()[8], 11);
        let mut argmax = vec![u32::MAX; tree.len() + 1];
        argmax[0] = 11; // target rejects primary 10, picks secondary 11
        argmax[8 + 1] = confident_row(1).0[0]; // after node 8 (11)
        argmax[9 + 1] = confident_row(2).0[0]; // after node 9
        argmax[10 + 1] = 4242; // miss -> bonus
        let path = extract_accepted_tree_path(
            &tree,
            &TargetVerification::Greedy {
                argmax_tokens: &argmax,
            },
        )
        .unwrap();
        assert_eq!(
            path.accepted_tokens,
            vec![11, confident_row(1).0[0], confident_row(2).0[0]]
        );
        assert_eq!(path.accepted_nodes, vec![8, 9, 10]);
        assert_eq!(path.bonus_token, 4242);
        assert_eq!(path.accept_len(), 3);
        assert_eq!(path.last_accepted_node(), Some(10));
        assert_eq!(path.committed_tokens().len(), 4);
        // Accepted nodes form an ancestor chain in the mask.
        for w in path.accepted_nodes.windows(2) {
            assert!(tree.attends(w[1], w[0]));
        }
    }

    #[test]
    fn extract_full_miss_and_full_accept() {
        let tree = greedy_builder()
            .build(&candidates((0..8).map(confident_row).collect()), 0)
            .unwrap();
        let mut argmax = vec![77u32; tree.len() + 1];
        let miss = extract_accepted_tree_path(
            &tree,
            &TargetVerification::Greedy {
                argmax_tokens: &argmax,
            },
        )
        .unwrap();
        assert!(miss.accepted_tokens.is_empty());
        assert_eq!(miss.bonus_token, 77);
        assert_eq!(miss.last_accepted_node(), None);

        // Accept the whole chain; the last row supplies the bonus.
        for d in 0..8 {
            argmax[d] = confident_row(d).0[0];
        }
        argmax[8] = 5;
        let full = extract_accepted_tree_path(
            &tree,
            &TargetVerification::Greedy {
                argmax_tokens: &argmax,
            },
        )
        .unwrap();
        assert_eq!(full.accepted_nodes, (0..8).collect::<Vec<_>>());
        assert_eq!(full.bonus_token, 5);
    }

    #[test]
    fn extract_rejects_wrong_row_counts() {
        let tree = greedy_builder().build(&close_top2_block(4), 0).unwrap();
        let short = vec![0u32; tree.len()];
        assert!(
            extract_accepted_tree_path(
                &tree,
                &TargetVerification::Greedy {
                    argmax_tokens: &short
                }
            )
            .is_err()
        );
        let logits = vec![0.0f32; tree.len() * 4];
        assert!(
            extract_accepted_tree_path(
                &tree,
                &TargetVerification::GumbelMax {
                    logits: &logits,
                    vocab_size: 4,
                    temperature: 1.0,
                    seed: 0,
                }
            )
            .is_err()
        );
    }

    /// Toy target over a 6-token vocab whose logits depend on the whole path.
    const TOY_VOCAB: usize = 6;

    fn toy_target_logits(path_hash: u64) -> Vec<f32> {
        (0..TOY_VOCAB)
            .map(|v| {
                let h = child_path_hash(path_hash, v as u32 + 0xABCD);
                ((h >> 40) as f32 / (1u64 << 24) as f32) * 3.0
            })
            .collect()
    }

    /// Seeded sequential target sampling: the non-speculative reference.
    fn sequential_reference(root_hash: u64, seed: u64, temperature: f32, len: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(len);
        let mut h = root_hash;
        for _ in 0..len {
            let logits = toy_target_logits(h);
            let tok = (0..TOY_VOCAB as u32)
                .map(|v| {
                    (
                        v,
                        logits[v as usize] + temperature * gumbel_noise(seed, h, v),
                    )
                })
                .fold((0u32, f32::NEG_INFINITY), |best, cur| {
                    if cur.1 > best.1 { cur } else { best }
                })
                .0;
            out.push(tok);
            h = child_path_hash(h, tok);
        }
        out
    }

    fn target_rows(tree: &WeaverTree) -> Vec<f32> {
        let mut logits = toy_target_logits(tree.root_hash());
        for slot in tree.slots() {
            logits.extend(toy_target_logits(slot.path_hash));
        }
        logits
    }

    #[test]
    fn gumbel_verify_is_lossless_vs_sequential_sampling() {
        let block = candidates(
            (0..8)
                .map(|_| {
                    (
                        (0..TOY_VOCAB as u32).collect(),
                        vec![-1.0, -1.2, -1.5, -1.9, -2.3, -2.8],
                    )
                })
                .collect(),
        );
        let temperature = 1.0;
        let mut total_accept = 0;
        for trial in 0..200u64 {
            let root_hash = splitmix64(trial);
            let target_seed = 1000 + trial;
            // Uncoupled drafter seed: the tree is arbitrary w.r.t. target noise.
            let builder = WeaverTreeBuilder::new(WeaverTreeShape {
                expand_per_round: 3,
                expand_width: 3,
                ..WeaverTreeShape::stochastic(temperature, trial)
            })
            .unwrap();
            let tree = builder.build(&block, root_hash).unwrap();
            let logits = target_rows(&tree);
            let path = extract_accepted_tree_path(
                &tree,
                &TargetVerification::GumbelMax {
                    logits: &logits,
                    vocab_size: TOY_VOCAB,
                    temperature,
                    seed: target_seed,
                },
            )
            .unwrap();
            let committed = path.committed_tokens();
            let reference =
                sequential_reference(root_hash, target_seed, temperature, committed.len());
            assert_eq!(
                committed, reference,
                "trial {trial} diverged from sequential sampling"
            );
            total_accept += path.accept_len();
        }
        assert!(
            total_accept > 0,
            "a 16-node tree over a 6-token vocab must accept sometimes"
        );
    }

    #[test]
    fn coupled_gumbel_draft_always_accepts_first_token() {
        // Target logits depend only on depth; the drafter sees the same rows and
        // shares the seed, so its top root child IS the target's sample.
        let depth_logits: Vec<Vec<f32>> = (0..8)
            .map(|d| {
                (0..TOY_VOCAB)
                    .map(|v| ((v * 7 + d * 3) % 5) as f32 * 0.6)
                    .collect()
            })
            .collect();
        let block = DraftCandidates::from_topk_logits(
            8,
            TOY_VOCAB,
            (0..8).flat_map(|_| 0..TOY_VOCAB as u32).collect(),
            depth_logits.concat(),
        )
        .unwrap();
        let temperature = 0.9;
        for seed in 0..100u64 {
            let root_hash = splitmix64(seed ^ 0x55);
            let tree = WeaverTreeBuilder::new(WeaverTreeShape::stochastic(temperature, seed))
                .unwrap()
                .build(&block, root_hash)
                .unwrap();
            let mut logits = depth_logits[0].clone();
            for slot in tree.slots() {
                let d = (slot.depth as usize).min(7);
                logits.extend(&depth_logits[d]);
            }
            let path = extract_accepted_tree_path(
                &tree,
                &TargetVerification::GumbelMax {
                    logits: &logits,
                    vocab_size: TOY_VOCAB,
                    temperature,
                    seed,
                },
            )
            .unwrap();
            assert!(
                path.accept_len() >= 1,
                "seed {seed}: coupled draft must accept"
            );
            assert_eq!(
                path.accepted_nodes[0], 0,
                "coupled sample is the primary branch"
            );
        }
    }

    #[test]
    fn gumbel_verify_at_zero_temperature_is_greedy() {
        let tree = greedy_builder().build(&close_top2_block(4), 9).unwrap();
        let logits = target_rows(&tree);
        let argmax: Vec<u32> = logits
            .chunks_exact(TOY_VOCAB)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |b, (i, &l)| {
                        if l > b.1 { (i, l) } else { b }
                    })
                    .0 as u32
            })
            .collect();
        let greedy = extract_accepted_tree_path(
            &tree,
            &TargetVerification::Greedy {
                argmax_tokens: &argmax,
            },
        )
        .unwrap();
        let gumbel = extract_accepted_tree_path(
            &tree,
            &TargetVerification::GumbelMax {
                logits: &logits,
                vocab_size: TOY_VOCAB,
                temperature: 0.0,
                seed: 777,
            },
        )
        .unwrap();
        assert_eq!(greedy, gumbel);
    }

    #[test]
    fn gumbel_noise_is_deterministic_and_standard() {
        assert_eq!(gumbel_noise(1, 2, 3), gumbel_noise(1, 2, 3));
        assert_ne!(gumbel_noise(1, 2, 3), gumbel_noise(1, 2, 4));
        assert_ne!(gumbel_noise(1, 2, 3), gumbel_noise(9, 2, 3));
        let n = 20_000;
        let samples: Vec<f32> = (0..n).map(|i| gumbel_noise(17, 0, i)).collect();
        let mean = samples.iter().sum::<f32>() / n as f32;
        // Standard Gumbel mean is the Euler–Mascheroni constant.
        assert!((mean - 0.577_215_7).abs() < 0.03, "mean {mean}");
        assert!(samples.iter().all(|s| s.is_finite()));
    }
}
