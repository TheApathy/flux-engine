// SPDX-License-Identifier: AGPL-3.0-only

//! Phase 9 — non-last chunk: save SSM snapshot at chunked-prefill block
//! boundaries (Marconi intermediate checkpoint). On future partial
//! prefix hits, restoring from the deepest intermediate checkpoint
//! avoids recomputing SSM for the entire prefix.

#![allow(unused_imports, dead_code, clippy::too_many_arguments)]

use anyhow::Result;
use spark_runtime::kv_cache::PagedKvCache;

use super::super::super::types::TransformerModel;
use crate::traits::SequenceState;

#[path = "ckpt_interval.rs"]
mod ckpt_interval;

/// True when a non-last prefill chunk ending at `end_token` of a `total_tokens`
/// prompt should save a Marconi SSM checkpoint.
///
/// Fires on two block-aligned boundaries:
/// 1. The prompt's tail complete-page boundary (`end_token == (total_tokens / bs) * bs`
///    with `1..bs` trailing tokens left), so single-pass and multi-chunk prompts
///    that end partway through a KV page still anchor a reusable leaf-aligned
///    SSM checkpoint even when `interval_blocks == 0` (leaf-only mode) or
///    `end_token < interval_blocks * bs`.
/// 2. Any non-last chunk that crosses a configured `interval_blocks` boundary.
pub(super) fn should_save_checkpoint(
    chunk_start: usize,
    end_token: usize,
    total_tokens: usize,
    block_size: usize,
    interval_blocks: usize,
) -> bool {
    if block_size == 0 || end_token == 0 || !end_token.is_multiple_of(block_size) {
        return false;
    }
    let is_tail_page_boundary = end_token < total_tokens && total_tokens - end_token < block_size;
    if is_tail_page_boundary {
        return true;
    }
    interval_blocks > 0
        && ckpt_interval::crosses_interval(chunk_start, end_token, block_size, interval_blocks)
}

/// Cap a final prefill chunk `[chunk_start .. chunk_start + chunk_len)` to the
/// last complete KV page boundary `(total_tokens / block_size) * block_size`
/// when `total_tokens` ends partway through a page (`total_tokens % block_size != 0`),
/// so the caller saves an exact Marconi SSM checkpoint at the last complete page
/// before running the remaining `1..block_size-1` tail tokens.
#[must_use]
pub(in crate::model) fn marconi_tail_checkpoint_cap(
    chunk_start: usize,
    chunk_len: usize,
    total_tokens: usize,
    block_size: usize,
    fast_widths: &[usize],
) -> usize {
    if chunk_len == 0
        || block_size == 0
        || total_tokens <= block_size
        || total_tokens.is_multiple_of(block_size)
        || chunk_start.saturating_add(chunk_len) < total_tokens
    {
        return chunk_len;
    }
    let last_aligned = (total_tokens / block_size) * block_size;
    if last_aligned <= chunk_start {
        return chunk_len;
    }
    let stepped_len = last_aligned - chunk_start;
    if !fast_widths.is_empty() && !fast_widths.contains(&stepped_len) {
        return chunk_len;
    }
    stepped_len
}

impl TransformerModel {
    pub(in crate::model) fn prefill_b_save_checkpoint(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        kv_cache: &mut PagedKvCache,
        chunk_start: usize,
        chunk_len: usize,
        stream: u64,
    ) -> Result<()> {
        if !self.prefix_cache.is_active() || !self.ssm_snapshots.is_enabled() {
            return Ok(());
        }
        let _salt = spark_runtime::prefix_cache::ScopedCacheSalt::enter(seq.cache_salt);
        let bs = kv_cache.block_size();
        let end_token = chunk_start + chunk_len;
        let end_block = end_token / bs;
        // `--ssm-checkpoint-interval` filters intermediate chunk ends (a chunk
        // fires when it crosses an interval boundary), while the prompt's tail
        // complete-page boundary always saves a leaf-aligned checkpoint so
        // prompts ending partway through a KV page remain reusable on the next turn.
        if !should_save_checkpoint(
            chunk_start,
            end_token,
            tokens.len(),
            bs,
            self.ssm_checkpoint_interval,
        ) {
            return Ok(());
        }
        let is_tail_page_boundary = end_token < tokens.len() && tokens.len() - end_token < bs;

        // Check HSS sliding-window and vision-pad skip conditions BEFORE
        // saving an SSM snapshot so we never evict live cached prefixes or run
        // GPU D2D copies only to immediately discard the snapshot.
        let boundary_tokens = &tokens[..end_token];
        let noncausal_spans = seq.rotary_positions.noncausal_spans();
        let skip_boundary_insert = seq.hss_window_start() > 0
            || end_block > seq.block_table.len()
            || spark_runtime::prefix_cache::is_interior_of_noncausal_span(
                end_token,
                &noncausal_spans,
            );
        if skip_boundary_insert || self.vision_prefix_cache_bypass(boundary_tokens, seq) {
            return Ok(());
        }

        let snap_result = match self.ssm_snapshots.save(
            seq.slot_idx,
            seq.session_hash,
            Self::seq_h_is_f16(seq),
            &self.ssm_pool,
            self.gpu.as_ref(),
            stream,
        ) {
            Ok(Some(id)) => Some(id),
            Ok(None) => {
                // Pool exhausted — try to reclaim from cache
                if self
                    .ssm_snapshots
                    .reclaim_from_cache(self.prefix_cache.as_ref(), kv_cache)
                {
                    self.ssm_snapshots
                        .save(
                            seq.slot_idx,
                            seq.session_hash,
                            Self::seq_h_is_f16(seq),
                            &self.ssm_pool,
                            self.gpu.as_ref(),
                            stream,
                        )
                        .ok()
                        .flatten()
                } else {
                    tracing::warn!(
                        "SSM snapshot pool exhausted and no evictable cached entries — \
                         dropping checkpoint for this chunk. Long-context prefix-cache \
                         hits will recompute SSM state. Consider raising \
                         --ssm-cache-slots."
                    );
                    None
                }
            }
            Err(e) => {
                tracing::warn!("SSM snapshot save error: {e}");
                None
            }
        };
        let Some(snap_id) = snap_result else {
            return Ok(());
        };
        self.leaf_logits_cache.invalidate(snap_id);

        let boundary_blocks = &seq.block_table[..end_block];
        let boundary_disk = if seq.disk_block_ids.len() >= end_block {
            &seq.disk_block_ids[..end_block]
        } else {
            &[][..]
        };
        // Intermediate checkpoint inserts tree nodes as a placeholder for
        // the snapshot boundary — the final chunk's insert will bump
        // ref_counts for seq-ownership over the full tokens range. Passing
        // matched_tokens = end_token here makes is_seq_owned=false for every
        // block in this checkpoint, avoiding a double-bump that would leak
        // the cache's baseline ref by +1 per checkpointed block after the
        // eventual release().
        let acquired = self.prefix_cache.insert_with_noncausal_spans(
            boundary_tokens,
            boundary_blocks,
            boundary_disk,
            bs,
            end_token,
            &noncausal_spans,
        );
        super::super::super::block_mgmt::cache_acquires_disk_refs(&acquired);
        super::super::super::block_mgmt::cache_acquires_kv_refs(
            self.prefix_cache.as_ref(),
            kv_cache,
        );
        if let Some(old) = self
            .prefix_cache
            .insert_intermediate_snapshot_with_noncausal_spans(
                boundary_tokens,
                boundary_blocks,
                boundary_disk,
                bs,
                snap_id,
                seq.session_hash,
                end_token,
                &noncausal_spans,
            )
        {
            self.leaf_logits_cache.invalidate(old);
            self.ssm_snapshots.free(old);
        }
        if self.config.is_qwen4_exp() && self.config.qwen4_qsa && seq.qwen4_qsa_required {
            self.prefix_cache
                .mark_blocks_qsa_populated(boundary_tokens, boundary_blocks, bs);
        }
        let kind = if is_tail_page_boundary {
            "Tail-page"
        } else {
            "Intermediate"
        };
        tracing::info!(
            kind,
            end_token,
            snap_id,
            end_block,
            "{kind} SSM checkpoint saved at token {end_token} (snapshot_id {snap_id}, block {end_block})",
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{marconi_tail_checkpoint_cap, should_save_checkpoint};

    const BS: usize = 16;

    #[test]
    fn single_pass_partial_page_splits_and_saves_tail_checkpoint() {
        // Issue #28 repro: 2,633-token prompt ends 9 tokens into page 164.
        let total = 2_633;
        let capped = marconi_tail_checkpoint_cap(0, total, total, BS, &[]);
        assert_eq!(capped, 2_624);

        // Tail complete-page boundary saves even in leaf-only mode (interval=0)
        // or when below the configured interval (256 blocks = 4096 tokens).
        assert!(should_save_checkpoint(0, 2_624, total, BS, 0));
        assert!(should_save_checkpoint(0, 2_624, total, BS, 256));

        // The remaining 9-token tail [2624..2633) is NOT split again.
        assert_eq!(marconi_tail_checkpoint_cap(2_624, 9, total, BS, &[]), 9);
    }

    #[test]
    fn aligned_short_and_non_final_chunks_are_not_split() {
        // Exact page boundary: finalize_last handles the leaf snapshot directly.
        assert_eq!(marconi_tail_checkpoint_cap(0, 2_624, 2_624, BS, &[]), 2_624);
        assert!(!should_save_checkpoint(0, 2_624, 2_624, BS, 0));

        // Shorter than one full page: no reusable KV page exists.
        assert_eq!(marconi_tail_checkpoint_cap(0, 12, 12, BS, &[]), 12);

        // Non-final chunk of a longer prompt: keep full chunk width.
        assert_eq!(
            marconi_tail_checkpoint_cap(0, 8_192, 18_009, BS, &[]),
            8_192
        );

        // Final unaligned chunk of a multi-chunk prompt splits at 18,000.
        assert_eq!(
            marconi_tail_checkpoint_cap(16_384, 1_625, 18_009, BS, &[]),
            1_616
        );
        assert!(should_save_checkpoint(16_384, 18_000, 18_009, BS, 0));
    }

    #[test]
    fn non_tail_chunks_honor_interval_and_fast_widths() {
        // Non-tail intermediate chunk respects interval=0 (off) and interval>0.
        assert!(!should_save_checkpoint(0, 8_192, 18_009, BS, 0));
        assert!(should_save_checkpoint(0, 8_192, 18_009, BS, 256));
        // Unaligned end_token never saves.
        assert!(!should_save_checkpoint(0, 2_625, 2_633, BS, 0));

        // Strict fast-prefill prepared widths prevent incompatible splits.
        assert_eq!(
            marconi_tail_checkpoint_cap(0, 2_633, 2_633, BS, &[512, 1024, 2048, 8192]),
            2_633
        );
        assert_eq!(
            marconi_tail_checkpoint_cap(0, 2_057, 2_057, BS, &[512, 1024, 2048, 8192]),
            2_048
        );
    }
}
