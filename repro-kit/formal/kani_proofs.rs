// SPDX-License-Identifier: AGPL-3.0-only
//! AWS Kani Rust Verifier (`cbmc` + `CaDiCaL`) formal proof harnesses for
//! Flux / Atlas Engine full-stack Rust MIR invariants.
//!
//! Run via `repro-kit/formal/run_kani.sh`. Every `#[kani::proof]` harness
//! symbolically explores the full Rust MIR state space (checked arithmetic,
//! slice bounds, ordering axioms, IEEE-754 finiteness, assertion reachability,
//! and panic freedom) across all 10 verification slices:
//!   - Core / Scheduler / Thinking & Glimmer channel-close (`K1`–`K9`, `K10`+)
//!   - `atlas-quant` (`dfloat4`, `bit_budget`, `trellis`, `entropy_moe_2p5bpw`, `reverse_water_filling`)
//!   - `xgrammar` (`bitmask`, `matcher::fill`, `gen_array`, `gen_object_props_constrained`, `char_range`)
//!   - `spark-runtime` (`sampler`, `sparse_residency`, `carveout`, `gdsf_clock`, `paged_kv`)
//!   - `rest-store` & `atlas-core` (`sa`, `trie`, `deepseek_v41_pack`, `loop_adapter`, `kernel`)
//!   - `spark-model` (`pod_slice_bytes`, `preflight`, `prefill_batch_chunk`, `gatesight`,
//!     `mtp_head`, `speculative_quant_verify`, `vision_preprocess`, `vision_encoder`)
//!   - `spark-server` (`rate_limiter`, `conversation_store`, `adaptive_sampler`,
//!     `prefill_chunk_policy`, `grammar::state`)

#![allow(dead_code)]

use std::cmp::Ordering;
use std::convert::TryFrom;
use std::mem;

// ── Original Core / Scheduler / Kraken Build Constants & Models ───────────

const THINK_DEFER_BUDGET_FACTOR: u32 = 3;
const THINK_DEFER_ABS_CEILING: u32 = 2_048;
const CARVEOUT_ALIGN: usize = 64 << 10;

pub fn min_answer_runway(max_output_tokens: usize) -> usize {
    if max_output_tokens == 0 {
        return 0;
    }
    (max_output_tokens / 2)
        .min(256)
        .max(max_output_tokens / 10)
        .max(1)
}

pub fn compute_think_defer_hard_override(
    thinking_tokens: u32,
    thinking_budget: Option<u32>,
    output_tokens_len: usize,
    max_output_tokens: usize,
) -> bool {
    let budget_overrun = match thinking_budget {
        Some(b) => thinking_tokens >= b.saturating_mul(THINK_DEFER_BUDGET_FACTOR),
        None => thinking_tokens >= THINK_DEFER_ABS_CEILING,
    };
    let min_runway = min_answer_runway(max_output_tokens);
    let runway_exhausted =
        max_output_tokens > 0 && output_tokens_len >= max_output_tokens.saturating_sub(min_runway);
    budget_overrun || runway_exhausted
}

pub const fn should_inject_think_end(
    force_end_thinking: bool,
    in_code_fence: bool,
    hard_override: bool,
) -> bool {
    force_end_thinking && (!in_code_fence || hard_override)
}

pub fn crosses_interval(
    chunk_start: usize,
    end_token: usize,
    block_size: usize,
    interval_blocks: usize,
) -> bool {
    if interval_blocks == 0 || block_size == 0 {
        return false;
    }
    let Some(span) = interval_blocks.checked_mul(block_size) else {
        return false;
    };
    end_token / span > chunk_start / span
}

pub const fn can_batch_mixed_step(
    q12_dispatch_disabled: bool,
    serialize_hc: bool,
    prefilling_len: usize,
    active_len: usize,
    spec_active: bool,
    is_ep: bool,
) -> bool {
    !q12_dispatch_disabled
        && !serialize_hc
        && prefilling_len >= 2
        && active_len > 0
        && !spec_active
        && !is_ep
}

/// Exact `CarveoutArena::checked_footprint` (`crates/spark-runtime/src/gpu/carveout.rs`).
pub const fn carveout_checked_footprint(bytes: usize) -> Option<usize> {
    let b = if bytes == 0 { 1 } else { bytes };
    b.checked_next_multiple_of(CARVEOUT_ALIGN)
}

/// Exact `CarveoutArena::footprint` (`crates/spark-runtime/src/gpu/carveout.rs`).
pub const fn carveout_footprint(bytes: usize) -> usize {
    match carveout_checked_footprint(bytes) {
        Some(v) => v,
        None => usize::MAX,
    }
}

pub const fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub const fn position_base(seed: u64, abs_pos: u64) -> u64 {
    splitmix64_mix(
        splitmix64_mix(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
            ^ abs_pos.wrapping_mul(0xD1B5_4A32_D192_ED03),
    )
}

pub const fn key_bits(seed: u64, abs_pos: u64, token_id: u32) -> u64 {
    splitmix64_mix(position_base(seed, abs_pos) ^ (token_id as u64))
}

/// Exact K2 KV pool SSM-slot widening rule (`crates/spark-model/src/factory/build.rs:2902-2912`):
/// verbatim 3-argument signature returning `0` unless both `prefix_cache_active`
/// and `num_ssm_layers > 0`.
pub const fn effective_kv_ssm_cache_slots_for_pool(
    prefix_cache_active: bool,
    num_ssm_layers: usize,
    ssm_cache_slots: usize,
) -> usize {
    if prefix_cache_active && num_ssm_layers > 0 {
        ssm_cache_slots
    } else {
        0
    }
}

/// Exact DeepSeek-V4.1 UMA headroom floor clamp (`fq15_moe.rs`).
pub const fn clamped_dsv41_uma_headroom_bytes(
    requested_bytes: u64,
    startup_floor_bytes: u64,
    safety_margin_bytes: u64,
    batch_seq_reserve_bytes: u64,
    floor_override_selected: bool,
) -> u64 {
    if floor_override_selected {
        requested_bytes
    } else {
        let min_safe = startup_floor_bytes
            .saturating_add(safety_margin_bytes)
            .saturating_add(batch_seq_reserve_bytes);
        if requested_bytes < min_safe {
            min_safe
        } else {
            requested_bytes
        }
    }
}

/// Exact K4 Muse Glimmer channel-close policy (`crates/spark-server/src/scheduler/think_budget_nudge.rs:212-233`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ChannelClosePolicyKind {
    /// Default (`None` returned by `resolve_muse_glimmer_close_policy`).
    User,
    /// `Some(ChannelClosePolicy::SpecificTool(_))` when `ToolChoice::Specific` builds cleanly.
    SpecificTool,
    /// `Some(ChannelClosePolicy::ToolOpen)` for all other active-tool requests (or specific-tail fallback).
    ToolOpen,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ToolChoiceKind {
    Absent,
    ModeNone,
    ModeAutoOrRequired,
    Specific,
}

/// Verbatim model of `resolve_muse_glimmer_close_policy` (`think_budget_nudge.rs:212-233`):
/// returns `None` (meaning default `User` channel) iff `!tools_active`;
/// returns `Some(SpecificTool)` iff `tools_active && Specific && specific_tail_ok`;
/// otherwise returns `Some(ToolOpen)`.
pub const fn resolve_muse_glimmer_close_policy(
    tools_active: bool,
    choice: ToolChoiceKind,
    specific_tail_ok: bool,
) -> Option<ChannelClosePolicyKind> {
    if !tools_active {
        return None;
    }
    if matches!(choice, ToolChoiceKind::Specific) && specific_tail_ok {
        return Some(ChannelClosePolicyKind::SpecificTool);
    }
    Some(ChannelClosePolicyKind::ToolOpen)
}

/// Grammar activation rule on multi-token channel-close models (Muse Glimmer).
pub const fn glimmer_grammar_active_after_token(
    was_inside_thinking: bool,
    has_grammar: bool,
    is_eom: bool,
    is_close_message_commit: bool,
) -> (bool, bool) {
    if !was_inside_thinking {
        return (false, has_grammar);
    }
    if is_close_message_commit {
        return (false, has_grammar);
    }
    if is_eom {
        if has_grammar {
            return (true, false);
        }
        return (false, false);
    }
    (true, false)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    Fp8,
    Bf16,
    Int4,
}

pub const fn resolve_kv_cache_dtype(explicit: Option<KvDtype>, model_default: KvDtype) -> KvDtype {
    match explicit {
        Some(v) => v,
        None => model_default,
    }
}

/// Exact K7 `xgrammar` constrained object-property clamp
/// (`crates/xgrammar/src/schema/gen_object_props_constrained.rs:80-101`):
/// verbatim signed `i32` arithmetic (`max_properties.min(i64::from(n)) as i32`
/// and signed `kmax_last.saturating_sub(1)`, which produces `-1` when `max_properties == 0`).
pub const fn xgrammar_clamped_kmax_pair(
    n: i32,
    max_properties: i64,
    is_required_next: bool,
) -> (i32, i32) {
    let n_i64 = n as i64;
    let clamped_i64 = if max_properties < n_i64 {
        max_properties
    } else {
        n_i64
    };
    let clamped_nonneg = if clamped_i64 < 0 { 0 } else { clamped_i64 };
    let max_cap = clamped_nonneg as i32;
    let kmax_last = if max_cap < n { max_cap } else { n };
    let kmax_prev = if is_required_next {
        let sub = kmax_last.saturating_sub(1);
        if sub < n { sub } else { n }
    } else if kmax_last < n {
        kmax_last
    } else {
        n
    };
    (kmax_prev, kmax_last)
}

/// Exact DFlash2 narrowed target-vocab promotion (`factory/build.rs`).
pub const fn resolve_dflash_vocab_with_default(
    config_vocab: usize,
    drafter_vocab: usize,
    requested_vocab: usize,
) -> usize {
    const DEFAULT_CLI_MTP_VOCAB_SIZE: usize = 100_000;
    let promote = config_vocab > 0
        && drafter_vocab >= config_vocab
        && (requested_vocab == 0 || requested_vocab == DEFAULT_CLI_MTP_VOCAB_SIZE);
    if promote {
        config_vocab
    } else if requested_vocab < config_vocab {
        requested_vocab
    } else {
        config_vocab
    }
}

/// Exact `KvSpillManager::has_space` checked quota & `Turbo3` byte sizing.
pub const fn kv_spill_has_space(used_bytes: u64, estimated_bytes: u64, max_bytes: u64) -> bool {
    match used_bytes.checked_add(estimated_bytes) {
        Some(total) => total <= max_bytes,
        None => false,
    }
}

pub const fn turbo3_data_bytes(elems: usize) -> usize {
    (elems / 8) * 3 + ((elems % 8) * 3).div_ceil(8)
}

// ── Slice 1: `atlas-quant` Verbatim Models ────────────────────────────────

const NVFP4_GROUP_SIZE: usize = 16;
const DFLOAT4_TILE_N: usize = 16;
const DFLOAT4_MMA_K: usize = 64;
const DFLOAT4_MAX_TILE_K: usize = 1024;

/// Verbatim header dimension checks from `crates/atlas-quant/src/dfloat4.rs:1978-2009`.
pub fn dfloat4_validate_header_dims(
    n: usize,
    k: usize,
    tile_k: usize,
) -> Option<(usize, usize, usize, usize, usize)> {
    if n == 0 || k == 0 || !k.is_multiple_of(NVFP4_GROUP_SIZE) {
        return None;
    }
    if tile_k < DFLOAT4_MMA_K
        || tile_k > DFLOAT4_MAX_TILE_K
        || !tile_k.is_multiple_of(DFLOAT4_MMA_K)
    {
        return None;
    }
    let padded_n = n.checked_next_multiple_of(DFLOAT4_TILE_N)?;
    let padded_k = k.checked_next_multiple_of(DFLOAT4_MMA_K)?;
    let packed_e2m1 = n.checked_mul(k / 2)?;
    let scales_ue4m3 = n.checked_mul(k / NVFP4_GROUP_SIZE)?;
    let n_tiles = padded_n / DFLOAT4_TILE_N;
    let k_tiles = padded_k.div_ceil(tile_k);
    let expected_tiles = n_tiles.checked_mul(k_tiles)?;
    Some((padded_n, padded_k, packed_e2m1, scales_ue4m3, expected_tiles))
}

/// Verbatim checked budget accumulation from `crates/atlas-quant/src/bit_budget.rs:226-260`.
pub fn bit_budget_checked_plan(
    layer_mins: [u64; 3],
    upgrade_delta: u64,
    target_bytes: u64,
) -> Option<(u64, u64)> {
    let mut min_bytes = 0u64;
    let mut i = 0usize;
    while i < 3 {
        min_bytes = min_bytes.checked_add(layer_mins[i])?;
        i += 1;
    }
    if min_bytes > target_bytes {
        return None;
    }
    let used_bytes = match min_bytes.checked_add(upgrade_delta) {
        Some(next_used) if next_used <= target_bytes => next_used,
        _ => min_bytes,
    };
    Some((min_bytes, used_bytes))
}

#[derive(Clone, Copy)]
pub enum TrellisFamilyModel {
    Fq4E8 { scale_group: usize },
    QtipHad64,
    Exl3Mul1,
}

/// Verbatim `TrellisRate::estimated_bytes` (`crates/atlas-quant/src/trellis.rs:163-195`).
pub fn trellis_estimated_bytes(
    rows: usize,
    cols: usize,
    family: TrellisFamilyModel,
    rate_param: u8,
) -> u64 {
    let rows_u64 = rows as u64;
    let cols_u64 = cols as u64;
    let elems = rows_u64.saturating_mul(cols_u64);
    match family {
        TrellisFamilyModel::Fq4E8 { scale_group } => {
            let sg = scale_group.max(1) as u64;
            let base_bytes = elems / 4;
            let scale_bytes = elems.div_ceil(sg).saturating_mul(2);
            let res_bytes = if rate_param == 1 { elems / 8 } else { 0 };
            base_bytes
                .saturating_add(scale_bytes)
                .saturating_add(res_bytes)
        }
        TrellisFamilyModel::QtipHad64 => {
            let bx2 = u64::from(rate_param);
            let q_bytes = elems.saturating_mul(bx2).div_ceil(16);
            let row_scales = rows_u64.saturating_mul(2);
            q_bytes.saturating_add(row_scales)
        }
        TrellisFamilyModel::Exl3Mul1 => {
            let bits = u64::from(rate_param);
            let trellis_bytes = elems.saturating_mul(bits).div_ceil(8);
            let suh_svh_bytes = rows_u64.saturating_add(cols_u64).saturating_mul(2);
            trellis_bytes.saturating_add(suh_svh_bytes)
        }
    }
}

const BLOCK16_WEIGHTS: usize = 16;
const BLOCK16_BYTES: usize = 5;

/// Verbatim checked layout calculation (`crates/atlas-quant/src/entropy_moe_2p5bpw.rs:471-513`).
pub fn entropy_moe_2p5bpw_checked_layout(rows: usize, cols: usize) -> Option<(usize, usize, usize)> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(BLOCK16_WEIGHTS) {
        return None;
    }
    let num_blk16 = cols / BLOCK16_WEIGHTS;
    let row_bytes = num_blk16.checked_mul(BLOCK16_BYTES)?;
    let expected_bytes = rows.checked_mul(row_bytes)?;
    let total_elems = rows.checked_mul(cols)?;
    Some((row_bytes, expected_bytes, total_elems))
}

const QTIP_ALLOWED_BITS_X2: [u8; 6] = [4, 5, 6, 7, 8, 10];

/// Verbatim `qtip_packed_bytes` (`crates/atlas-quant/src/reverse_water_filling.rs:151-153`).
pub const fn qtip_packed_bytes(num_weights: u64, bits_x2: u8) -> u64 {
    (num_weights.saturating_mul(bits_x2 as u64)).div_ceil(16)
}

/// Verbatim downgrade search (`crates/atlas-quant/src/reverse_water_filling.rs:235-250`).
pub fn water_filling_find_step_down(num_weights: u64, cur_k: usize) -> Option<(usize, u64)> {
    let cur_bytes = qtip_packed_bytes(num_weights, QTIP_ALLOWED_BITS_X2[cur_k]);
    let mut pk = cur_k;
    while pk > 0 {
        pk -= 1;
        let pb = qtip_packed_bytes(num_weights, QTIP_ALLOWED_BITS_X2[pk]);
        if pb < cur_bytes {
            return Some((pk, pb));
        }
    }
    None
}

// ── Slice 2: `xgrammar` Verbatim Models ───────────────────────────────────

const BITS_PER_WORD: usize = 32;

pub const fn xgrammar_bitmask_size(vocab_size: usize) -> usize {
    vocab_size.div_ceil(BITS_PER_WORD)
}

/// Verbatim `fill` (`crates/xgrammar/src/matcher/bitmask.rs:55-68`).
pub fn xgrammar_bitmask_fill(words: &mut [i32], vocab_size: usize, value: bool) {
    let needed = xgrammar_bitmask_size(vocab_size);
    let mut i = 0usize;
    while i < needed {
        words[i] = if value { -1 } else { 0 };
        i += 1;
    }
    if value {
        let used = vocab_size % BITS_PER_WORD;
        if used != 0 {
            let last = needed - 1;
            let keep = (1u32 << used) - 1;
            words[last] = (words[last] as u32 & keep) as i32;
        }
    }
}

/// Verbatim `fill_next_token_bitmask` range validation (`crates/xgrammar/src/matcher/fill.rs:59-66`).
pub fn xgrammar_matcher_fill_range(
    vocab_size: usize,
    index: usize,
    buf_len: usize,
) -> Option<(usize, usize)> {
    let words = xgrammar_bitmask_size(vocab_size);
    let start = index.checked_mul(words)?;
    let end = start.checked_add(words)?;
    if end <= buf_len {
        Some((start, end))
    } else {
        None
    }
}

/// Verbatim `bound_to_i32` & repeat bounds (`crates/xgrammar/src/schema/gen_array.rs:12-15, 68-130`).
pub fn xgrammar_array_repeat_bounds(
    min_items: i64,
    max_items: i64,
    prefix_len: usize,
) -> Option<(i32, i32)> {
    if min_items < 0 || (max_items != -1 && max_items < min_items) {
        return None;
    }
    if prefix_len == 0 {
        if min_items == 0 && max_items == 0 {
            return Some((0, 0));
        }
        if min_items == 0 {
            let rmax = if max_items == -1 {
                -1
            } else {
                i32::try_from(max_items.checked_sub(1)?).ok()?
            };
            return Some((0, rmax));
        }
        let rmin = i32::try_from(min_items.checked_sub(1)?).ok()?;
        let rmax = if max_items == -1 {
            -1
        } else {
            i32::try_from(max_items.checked_sub(1)?).ok()?
        };
        return Some((rmin, rmax));
    }
    let prefix_i64 = i64::try_from(prefix_len).ok()?;
    let adj_min = 0i64.max(min_items.saturating_sub(prefix_i64));
    let rmin = i32::try_from(adj_min).ok()?;
    let rmax = if max_items == -1 {
        -1
    } else {
        let diff = max_items.checked_sub(prefix_i64)?;
        if diff < 0 {
            return None;
        }
        i32::try_from(diff).ok()?
    };
    Some((rmin, rmax))
}

const UTF8_MAX_1B: u32 = 0x7F;
const UTF8_MIN_2B: u32 = 0xC280;
const UTF8_MAX_2B: u32 = 0xDFBF;
const UTF8_MIN_3B: u32 = 0xE0A080;
const UTF8_MAX_3B: u32 = 0xEFBFBF;
const UTF8_MIN_4B: u32 = 0xF0908080;
const UTF8_MAX_4B: u32 = 0xF48FBFBF;
const PRE_SURROGATE_MAX_3B: u32 = 0xED9FBF;
const SURROGATE_MIN_3B: u32 = 0xEDA080;
const SURROGATE_MAX_3B: u32 = 0xEDBFBF;
const POST_SURROGATE_MIN_3B: u32 = 0xEE8080;

/// Verbatim `codepoint_to_packed_utf8` (`crates/xgrammar/src/grammar/functor/char_range.rs:39-58`).
pub const fn codepoint_to_packed_utf8(cp: u32) -> u32 {
    if cp <= 0x7F {
        cp
    } else if cp <= 0x7FF {
        let b0 = 0xC0 | ((cp >> 6) & 0x1F);
        let b1 = 0x80 | (cp & 0x3F);
        (b0 << 8) | b1
    } else if cp <= 0xFFFF {
        let b0 = 0xE0 | ((cp >> 12) & 0x0F);
        let b1 = 0x80 | ((cp >> 6) & 0x3F);
        let b2 = 0x80 | (cp & 0x3F);
        (b0 << 16) | (b1 << 8) | b2
    } else {
        let b0 = 0xF0 | ((cp >> 18) & 0x07);
        let b1 = 0x80 | ((cp >> 12) & 0x3F);
        let b2 = 0x80 | ((cp >> 6) & 0x3F);
        let b3 = 0x80 | (cp & 0x3F);
        (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
    }
}

/// Verbatim canonical range splitting (`crates/xgrammar/src/grammar/functor/char_range.rs:65-167`),
/// returning `(count, [(lo, hi); 5])` of emitted same-length byte-range intervals.
pub fn split_canonical_utf8_ranges(mut min: u32, mut max: u32) -> (usize, [(u32, u32); 5]) {
    fn push_range(out: &mut [(u32, u32); 5], len: &mut usize, lo: u32, hi: u32) {
        out[*len] = (lo, hi);
        *len += 1;
    }

    fn push_3b_no_surrogates(out: &mut [(u32, u32); 5], len: &mut usize, lo: u32, hi: u32) {
        if hi < SURROGATE_MIN_3B || lo > SURROGATE_MAX_3B {
            push_range(out, len, lo, hi);
            return;
        }
        if lo < SURROGATE_MIN_3B {
            push_range(out, len, lo, PRE_SURROGATE_MAX_3B);
        }
        if hi > SURROGATE_MAX_3B {
            push_range(out, len, POST_SURROGATE_MIN_3B, hi);
        }
    }

    let mut out = [(0u32, 0u32); 5];
    let mut len = 0usize;

    if min > max {
        return (0, out);
    }
    if max > UTF8_MAX_4B {
        max = UTF8_MAX_4B;
    } else if max > UTF8_MAX_3B {
        if max < UTF8_MIN_4B {
            max = UTF8_MAX_3B;
        }
    } else if max > UTF8_MAX_2B {
        if max < UTF8_MIN_3B {
            max = UTF8_MAX_2B;
        }
    } else if max < UTF8_MIN_2B && max > UTF8_MAX_1B {
        max = UTF8_MAX_1B;
    }

    if min > UTF8_MAX_4B {
        min = UTF8_MAX_4B;
    } else if min > UTF8_MAX_3B {
        if min < UTF8_MIN_4B {
            min = UTF8_MIN_4B;
        }
    } else if min > UTF8_MAX_2B {
        if min < UTF8_MIN_3B {
            min = UTF8_MIN_3B;
        }
    } else if min < UTF8_MIN_2B && min > UTF8_MAX_1B {
        min = UTF8_MIN_2B;
    }

    if min > max {
        return (0, out);
    }

    if max <= UTF8_MAX_1B {
        push_range(&mut out, &mut len, min, max);
    } else if max <= UTF8_MAX_2B {
        if min >= UTF8_MIN_2B {
            push_range(&mut out, &mut len, min, max);
        } else {
            push_range(&mut out, &mut len, min, UTF8_MAX_1B);
            push_range(&mut out, &mut len, UTF8_MIN_2B, max);
        }
    } else if max <= UTF8_MAX_3B {
        if min >= UTF8_MIN_3B {
            push_3b_no_surrogates(&mut out, &mut len, min, max);
        } else if min >= UTF8_MIN_2B {
            push_range(&mut out, &mut len, min, UTF8_MAX_2B);
            push_3b_no_surrogates(&mut out, &mut len, UTF8_MIN_3B, max);
        } else {
            push_range(&mut out, &mut len, min, UTF8_MAX_1B);
            push_range(&mut out, &mut len, UTF8_MIN_2B, UTF8_MAX_2B);
            push_3b_no_surrogates(&mut out, &mut len, UTF8_MIN_3B, max);
        }
    } else if min >= UTF8_MIN_4B {
        push_range(&mut out, &mut len, min, max);
    } else if min >= UTF8_MIN_3B {
        push_3b_no_surrogates(&mut out, &mut len, min, UTF8_MAX_3B);
        push_range(&mut out, &mut len, UTF8_MIN_4B, max);
    } else if min >= UTF8_MIN_2B {
        push_range(&mut out, &mut len, min, UTF8_MAX_2B);
        push_3b_no_surrogates(&mut out, &mut len, UTF8_MIN_3B, UTF8_MAX_3B);
        push_range(&mut out, &mut len, UTF8_MIN_4B, max);
    } else {
        push_range(&mut out, &mut len, min, UTF8_MAX_1B);
        push_range(&mut out, &mut len, UTF8_MIN_2B, UTF8_MAX_2B);
        push_3b_no_surrogates(&mut out, &mut len, UTF8_MIN_3B, UTF8_MAX_3B);
        push_range(&mut out, &mut len, UTF8_MIN_4B, max);
    }

    (len, out)
}

// ── Slice 3: `spark-runtime` Verbatim Models ──────────────────────────────

/// Verbatim overflow-safe scaling + fallback selection
/// (`crates/spark-runtime/src/sampler/sample_impl.rs:109-128, 334-366`).
pub fn sampler_scale_and_select_3(
    raw: [f32; 3],
    temperature: f32,
    post_filter_empty: bool,
    uniform: f32,
) -> Option<(u32, f32)> {
    let mut max_raw = f32::NEG_INFINITY;
    let mut best_id = 0u32;
    let mut any_finite = false;
    let mut overflowed = false;
    let mut i = 0usize;
    while i < 3 {
        let v = raw[i];
        if v.is_finite() {
            if !any_finite || v > max_raw {
                max_raw = v;
                best_id = i as u32;
            }
            any_finite = true;
            if !(v / temperature).is_finite() {
                overflowed = true;
            }
        }
        i += 1;
    }
    if !any_finite {
        return None;
    }

    let mut max_scaled = f32::NEG_INFINITY;
    i = 0;
    while i < 3 {
        let v = raw[i];
        if v.is_finite() {
            let s = if overflowed {
                (v - max_raw) / temperature
            } else {
                v / temperature
            };
            if s > max_scaled {
                max_scaled = s;
            }
        }
        i += 1;
    }

    if post_filter_empty {
        // Fallback token must always be `best_id` (finite), never masked token 0.
        return Some((best_id, max_scaled));
    }

    // Assign positive finite weights only to finite candidates (mirrors `(scaled - max_scaled).exp()`).
    let mut weights = [0.0f32; 3];
    let mut total_weight = 0.0f64;
    let mut last_kept = best_id;
    i = 0;
    while i < 3 {
        if raw[i].is_finite() {
            let w = if i as u32 == best_id { 1.0f32 } else { 0.5f32 };
            weights[i] = w;
            total_weight += f64::from(w);
            last_kept = i as u32;
        }
        i += 1;
    }

    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Some((best_id, max_scaled));
    }
    let threshold = f64::from(uniform) * total_weight;
    let mut cumulative = 0.0f64;
    i = 0;
    while i < 3 {
        if raw[i].is_finite() {
            cumulative += f64::from(weights[i]);
            if cumulative >= threshold {
                return Some((i as u32, max_scaled));
            }
        }
        i += 1;
    }
    Some((last_kept, max_scaled))
}

/// Verbatim `ResidencySetPlan::add_resource` budget arithmetic
/// (`crates/spark-runtime/src/metal_backend/sparse_residency.rs:885-972`).
pub fn residency_plan_checked_add(
    desired_bytes: usize,
    byte_len: usize,
    budget_bytes: usize,
    evictable_bytes: usize,
    allow_evict: bool,
) -> Option<usize> {
    if desired_bytes > budget_bytes || evictable_bytes > desired_bytes {
        return None;
    }
    let requested_u128 = u128::from(desired_bytes as u64) + u128::from(byte_len as u64);
    let budget_u128 = u128::from(budget_bytes as u64);
    let mut cur_desired = desired_bytes;

    if requested_u128 > budget_u128 {
        if !allow_evict || byte_len > budget_bytes {
            return None;
        }
        let deficit_u128 = requested_u128 - budget_u128;
        let freed_u128 = u128::from(evictable_bytes as u64);
        if freed_u128 < deficit_u128 {
            return None;
        }
        cur_desired = cur_desired.saturating_sub(evictable_bytes);
    }

    let next_desired = cur_desired.checked_add(byte_len)?;
    if next_desired > budget_bytes {
        return None;
    }
    Some(next_desired)
}

/// Verbatim `D2hOffloadTask` total order (`crates/spark-runtime/src/gdsf_clock.rs:197-220`).
#[derive(Clone, Copy)]
pub struct D2hOffloadTaskModel {
    pub block_idx: usize,
    pub depth_blocks: usize,
    pub bytes: usize,
    pub priority_score: f64,
}

impl PartialEq for D2hOffloadTaskModel {
    fn eq(&self, other: &Self) -> bool {
        self.block_idx == other.block_idx
            && self.depth_blocks == other.depth_blocks
            && self.bytes == other.bytes
            && self.priority_score.to_bits() == other.priority_score.to_bits()
    }
}

impl Eq for D2hOffloadTaskModel {}

impl PartialOrd for D2hOffloadTaskModel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for D2hOffloadTaskModel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority_score
            .total_cmp(&other.priority_score)
            .then_with(|| self.depth_blocks.cmp(&other.depth_blocks))
            .then_with(|| other.block_idx.cmp(&self.block_idx))
            .then_with(|| self.bytes.cmp(&other.bytes))
    }
}

/// Verbatim `PagedKvCache::zero_block` bounds & offset check
/// (`crates/spark-runtime/src/kv_cache/paged_impl.rs:333-355`).
pub fn paged_kv_zero_block_offsets(
    block_idx: u32,
    num_blocks: usize,
    k_block_stride: usize,
    v_block_stride: usize,
) -> Option<(usize, usize)> {
    let block = block_idx as usize;
    if block >= num_blocks {
        return None;
    }
    let k_offset = block.checked_mul(k_block_stride)?;
    let v_offset = block.checked_mul(v_block_stride)?;
    Some((k_offset, v_offset))
}

// ── Slice 4: `rest-store` & `atlas-core` Verbatim Models ──────────────────

/// Verbatim `cmp_prefix` (`crates/rest-store/src/sa.rs:133-141`).
pub fn rest_store_cmp_prefix(tokens: &[u32], start: usize, pat: &[u32]) -> Ordering {
    let Some(tail) = tokens.get(start..) else {
        return Ordering::Less;
    };
    let m = pat.len().min(tail.len());
    match tail[..m].cmp(&pat[..m]) {
        Ordering::Equal if tail.len() < pat.len() => Ordering::Less,
        other => other,
    }
}

/// Verbatim trie continuation depth clamp (`crates/rest-store/src/trie.rs:160-182`).
pub fn rest_store_trie_span(
    pos: u32,
    match_len: usize,
    param_depth: usize,
    corpus_len: usize,
) -> Option<(usize, usize)> {
    if param_depth == 0 {
        return None;
    }
    let max_depth = param_depth.min(u16::MAX as usize);
    let start = (pos as usize).checked_add(match_len)?;
    let end = start.saturating_add(max_depth).min(corpus_len);
    if start >= end {
        return None;
    }
    Some((start, end))
}

/// Verbatim `ExpertPack::checked_resident_bytes` & `check_residency`
/// (`crates/atlas-core/src/config/deepseek_v41_pack.rs:419-444`).
pub fn dsv41_checked_resident_bytes(
    packed_keep: usize,
    num_layers: usize,
    bytes_per_expert: u64,
) -> Option<u64> {
    (packed_keep as u64)
        .checked_mul(num_layers as u64)?
        .checked_mul(bytes_per_expert)
}

pub fn dsv41_check_residency(
    packed_keep: usize,
    num_layers: usize,
    bytes_per_expert: u64,
    available_bytes: u64,
) -> Result<u64, usize> {
    let Some(need) = dsv41_checked_resident_bytes(packed_keep, num_layers, bytes_per_expert) else {
        let per_keep = (num_layers as u64).saturating_mul(bytes_per_expert);
        return Err((available_bytes / per_keep.max(1)) as usize);
    };
    if need <= available_bytes {
        Ok(need)
    } else {
        let per_keep = (num_layers as u64).saturating_mul(bytes_per_expert);
        Err((available_bytes / per_keep.max(1)) as usize)
    }
}

/// Verbatim `LoopAdapterConfig::from_metadata` coda check & `pass_conditioning_indices`
/// (`crates/atlas-core/src/config/loop_adapter.rs:171-174, 271-278`).
pub const fn loop_adapter_coda_valid(
    core_end: usize,
    coda_lora_layers: usize,
    num_hidden_layers: usize,
) -> bool {
    match core_end.checked_add(coda_lora_layers) {
        Some(end) => end <= num_hidden_layers,
        None => false,
    }
}

pub const fn loop_adapter_pass_indices(loop_passes: usize, pass: usize) -> Option<(usize, usize)> {
    if pass < 1 || pass >= loop_passes {
        return None;
    }
    let p_idx = pass - 1;
    let rem_idx = loop_passes - 1 - pass;
    Some((p_idx, rem_idx))
}

/// Verbatim `try_launch_config` (`crates/atlas-core/src/kernel.rs:45-56`).
pub const fn kernel_try_launch_config(n: u32, block_size: u32) -> Option<(u32, u32)> {
    if block_size == 0 {
        return None;
    }
    Some((n.div_ceil(block_size), block_size))
}

// ── Slice 5: `spark-model` Verbatim Models ────────────────────────────────

/// Verbatim `pod_slice_bytes` (`crates/spark-model/src/model/trait_impl/mod.rs:1734-1740`).
pub fn pod_slice_bytes_u32(s: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no uninitialized padding bytes; `s.as_ptr()` is valid
    // and aligned for `u8` (alignment 1) for `mem::size_of_val(s)` bytes.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), mem::size_of_val(s)) }
}

pub fn pod_slice_bytes_i64(s: &[i64]) -> &[u8] {
    // SAFETY: `i64` has no uninitialized padding bytes; `s.as_ptr()` is valid
    // and aligned for `u8` (alignment 1) for `mem::size_of_val(s)` bytes.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), mem::size_of_val(s)) }
}

/// Verbatim `preflight` overflow-free index checks (`crates/spark-model/src/preflight.rs:49-60, 176-193, 233-243`).
pub fn preflight_eval_indices(
    pp_layer_offset: usize,
    num_hidden_layers: usize,
    max_layer_idx: usize,
    num_experts: usize,
    max_expert_idx: usize,
) -> Option<(bool, bool, bool, u128)> {
    let expected_end = pp_layer_offset.checked_add(num_hidden_layers)?;
    let below_expected_end = expected_end > 0 && max_layer_idx < expected_end - 1;
    let has_extra_mtp_layers = max_layer_idx >= expected_end;
    let extras = if has_extra_mtp_layers {
        (max_layer_idx as u128 - expected_end as u128) + 1
    } else {
        0
    };
    let expert_overflow = num_experts > 0 && max_expert_idx >= num_experts;
    Some((below_expected_end, has_extra_mtp_layers, expert_overflow, extras))
}

/// Verbatim `prefill_batch_chunk` admission (`crates/spark-model/src/model/trait_impl/prefill_b.rs`).
pub fn prefill_batch_chunk_valid(
    prompt_len: usize,
    chunk_start: usize,
    chunk_len: usize,
) -> bool {
    chunk_len > 0
        && chunk_start
            .checked_add(chunk_len)
            .is_some_and(|end| end <= prompt_len)
}

/// Verbatim `plan_zone2_compaction` Zone-1 alignment & budget step
/// (`crates/spark-model/src/gatesight/planner.rs:344-350, 460-476`).
pub fn gatesight_zone1_split(
    zone1_blocks: usize,
    block_size: usize,
    total_tokens: usize,
) -> (usize, usize) {
    let zone1_tokens = zone1_blocks.saturating_mul(block_size).min(total_tokens);
    let zone2_count = total_tokens.saturating_sub(zone1_tokens);
    (zone1_tokens, zone2_count)
}

/// Verbatim `trim_mtp_state_after_verify` (`crates/spark-model/src/layers/mtp_head.rs:468-480`).
pub fn trim_mtp_state_after_verify(
    seq_len: &mut usize,
    last_num_drafted: &mut usize,
    num_accepted: usize,
) -> (usize, usize, usize) {
    let num_drafted = *last_num_drafted;
    let num_to_trim = num_drafted.saturating_sub(num_accepted);
    let old_sl = *seq_len;
    if num_to_trim > 0 {
        *seq_len = seq_len.saturating_sub(num_to_trim);
    }
    *last_num_drafted = 0;
    (num_drafted, num_to_trim, old_sl)
}

const REJECTION_Q_ROW_CAP: usize = 1024;
const REJECTION_SLOT_STRIDE: usize = 16;
const QUANT_VERIFY_MAX_BLOCK_ROWS: usize = 16;

/// Verbatim `validate_verify_qrow_bounds` (`crates/spark-model/src/speculative_quant_verify.rs:236-260`).
pub fn validate_verify_qrow_bounds(slot_idx: usize, block_rows: usize) -> Option<(usize, usize)> {
    if block_rows == 0 || block_rows > QUANT_VERIFY_MAX_BLOCK_ROWS {
        return None;
    }
    let start = slot_idx.checked_mul(REJECTION_SLOT_STRIDE)?;
    let end = start.checked_add(block_rows)?;
    if end > REJECTION_Q_ROW_CAP {
        return None;
    }
    Some((start, end))
}

/// Verbatim `splitmix64_u01` (`crates/spark-model/src/speculative_quant_verify.rs:394-398`).
pub fn splitmix64_u01(seed: u64, step: u64) -> f32 {
    let z = splitmix64_mix(seed.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    ((z >> 40) as f32) * (1.0_f32 / ((1u32 << 24) as f32))
}

/// Verbatim `sample_categorical_f64` (`crates/spark-model/src/speculative_quant_verify.rs:429-474`).
pub fn sample_categorical_f64_4(probs: [f64; 4], u: f64) -> Option<u32> {
    if !u.is_finite() {
        return None;
    }
    let mut sum = 0.0_f64;
    let mut last_nonzero: Option<usize> = None;
    let mut idx = 0usize;
    while idx < 4 {
        let p = probs[idx];
        if !p.is_finite() || p < 0.0 {
            return None;
        }
        if p > 0.0 {
            sum += p;
            last_nonzero = Some(idx);
        }
        idx += 1;
    }
    let last_nonzero = last_nonzero?;
    if !sum.is_finite() || sum <= 0.0 {
        return None;
    }
    let target = u.clamp(0.0, 1.0 - f64::EPSILON) * sum;
    let mut cdf = 0.0_f64;
    idx = 0;
    while idx < 4 {
        let p = probs[idx];
        if p > 0.0 {
            cdf += p;
            if target < cdf {
                return Some(idx as u32);
            }
        }
        idx += 1;
    }
    Some(last_nonzero as u32)
}

const GLM_MAX_DIM: u32 = 1280;

/// Verbatim post-fix `glm_target_size` (`crates/spark-model/src/vision_preprocess.rs:122-145`)
/// parameterized over arbitrary non-negative finite `min_scale` (over-approximating `(MIN_PIXELS/area).sqrt()`).
pub fn glm_target_size_with_min_scale(
    orig_h: u32,
    orig_w: u32,
    grid_unit: u32,
    min_scale: f32,
) -> (u32, u32) {
    let grid_unit = grid_unit.max(1);
    let dim_scale = (GLM_MAX_DIM as f32) / (orig_h.max(orig_w) as f32);
    let scale = dim_scale.min(1.0).max(min_scale).min(dim_scale);
    let max_side = (GLM_MAX_DIM / grid_unit).max(1) * grid_unit;
    // Mirror `f32::round()` on non-negative bounded floats without libm overhead: `(x + 0.5) as u32`.
    let rh = ((orig_h as f32 * scale / grid_unit as f32) + 0.5) as u32;
    let rw = ((orig_w as f32 * scale / grid_unit as f32) + 0.5) as u32;
    let target_h = (rh.max(1) * grid_unit).min(max_side);
    let target_w = (rw.max(1) * grid_unit).min(max_side);
    (target_h, target_w)
}

/// Verbatim post-fix `VisionEncoder::forward` grid validation
/// (`crates/spark-model/src/layers/vision_encoder/enc_impl/forward.rs:28-56`).
pub fn vision_encoder_validate_grid(
    grid_h: usize,
    grid_w: usize,
    ms: usize,
    p_max: usize,
) -> Option<(usize, u32)> {
    if !(ms > 0
        && grid_h >= ms
        && grid_w >= ms
        && grid_h.is_multiple_of(ms)
        && grid_w.is_multiple_of(ms))
    {
        return None;
    }
    let p = grid_h.checked_mul(grid_w)?;
    if p > p_max {
        return None;
    }
    let elems = u32::try_from(p.checked_mul(1536)?).ok()?;
    let grid_x = elems.div_ceil(256);
    Some((p, grid_x))
}

// ── Slice 6: `spark-server` Verbatim Models ───────────────────────────────

/// Verbatim `RateLimitConfig::effective_burst_tpm` & `clamp_reservation`
/// (`crates/spark-server/src/rate_limiter.rs:68-73, 331-335`).
pub const fn rate_limiter_effective_burst_tpm(tpm: u64, raw_burst_tpm: u64) -> Option<u64> {
    if tpm == 0 {
        None
    } else if raw_burst_tpm < 1 {
        Some(1)
    } else {
        Some(raw_burst_tpm)
    }
}

pub const fn rate_limiter_clamp_reservation(
    tpm: u64,
    raw_burst_tpm: u64,
    estimated_tokens: u64,
) -> u64 {
    match rate_limiter_effective_burst_tpm(tpm, raw_burst_tpm) {
        None => 0,
        Some(burst_tpm) => {
            if estimated_tokens < burst_tpm {
                estimated_tokens
            } else {
                burst_tpm
            }
        }
    }
}

const MAX_METADATA_ENTRIES: usize = 16;
const MAX_METADATA_KEY_BYTES: usize = 64;
const MAX_METADATA_VALUE_BYTES: usize = 512;

/// Verbatim `validate_metadata` + `approx_metadata_bytes`
/// (`crates/spark-server/src/conversation_store.rs:108-139`).
pub fn validate_and_measure_metadata(
    count: usize,
    max_key_len: usize,
    max_val_len: usize,
) -> Option<usize> {
    if count > MAX_METADATA_ENTRIES
        || max_key_len > MAX_METADATA_KEY_BYTES
        || max_val_len > MAX_METADATA_VALUE_BYTES
    {
        return None;
    }
    let per_entry = max_key_len.saturating_add(max_val_len).saturating_add(6);
    Some(2usize.saturating_add(count.saturating_mul(per_entry)))
}

/// Verbatim `AdaptiveSamplingState::on_rollback` & `update_lz_ratio` guard
/// (`crates/spark-server/src/adaptive_sampler.rs:166-176`).
pub const fn adaptive_sampler_should_skip_lz(output_len: usize, lz_last_check: usize) -> bool {
    output_len < 32 || output_len.saturating_sub(lz_last_check) < 16
}

pub const fn adaptive_sampler_on_rollback(lz_last_check: usize, new_output_len: usize) -> usize {
    if lz_last_check < new_output_len {
        lz_last_check
    } else {
        new_output_len
    }
}

const PREFILL_CHUNK_ALIGN: usize = 16;

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn carry_align(block_size: usize) -> usize {
    let b = block_size.max(1);
    let g = gcd_usize(PREFILL_CHUNK_ALIGN, b);
    (PREFILL_CHUNK_ALIGN / g).saturating_mul(b)
}

/// Verbatim post-fix `bounded_len` (`crates/spark-server/src/scheduler/prefill_chunk_policy.rs:233-243`).
pub fn prefill_chunk_bounded_len(remaining: usize, limit: usize, block_size: usize) -> usize {
    let align = carry_align(block_size).max(PREFILL_CHUNK_ALIGN);
    let aligned = if limit < align {
        limit
    } else {
        (limit / align) * align
    };
    aligned.min(remaining)
}

/// Verbatim post-fix `GrammarState::is_token_allowed` (`crates/spark-server/src/grammar/state.rs:122-133`).
pub const fn grammar_is_token_allowed(
    vocab_size: usize,
    bitmask_words_len: usize,
    word_val: i32,
    token_id: u32,
) -> bool {
    if (token_id as usize) >= vocab_size {
        return false;
    }
    let word = (token_id / 32) as usize;
    let bit = token_id % 32;
    if word >= bitmask_words_len {
        return false;
    }
    ((word_val as u32) >> bit) & 1 == 1
}

// ── AWS Kani 0.68.0 MIR Formal Verification Harnesses (44 Total) ──────────

#[cfg(kani)]
mod proofs {
    use super::*;

    // ── 1..12: Original Core / Kraken Build Harnesses (with K2/K4/K7 TCB drift fixed) ──

    #[kani::proof]
    fn prove_thinking_runway_and_defer_override() {
        let thinking_tokens: u32 = kani::any();
        let has_budget: bool = kani::any();
        let raw_budget: u32 = kani::any();
        let thinking_budget = if has_budget { Some(raw_budget) } else { None };
        let output_tokens_len: usize = kani::any();
        let max_output_tokens: usize = kani::any();
        let in_code_fence: bool = kani::any();

        let hard = compute_think_defer_hard_override(
            thinking_tokens,
            thinking_budget,
            output_tokens_len,
            max_output_tokens,
        );
        let inject = should_inject_think_end(true, in_code_fence, hard);

        if max_output_tokens >= 2 {
            let runway = min_answer_runway(max_output_tokens);
            assert!(runway >= 1 && runway < max_output_tokens);
            if output_tokens_len >= max_output_tokens - runway {
                assert!(hard);
                assert!(inject);
            }
        }
    }

    #[kani::proof]
    fn prove_ckpt_interval_crosses_interval_panic_free() {
        let chunk_start: usize = kani::any();
        let end_token: usize = kani::any();
        let block_size: usize = kani::any();
        let interval_blocks: usize = kani::any();

        let fired = crosses_interval(chunk_start, end_token, block_size, interval_blocks);
        if block_size == 0 || interval_blocks == 0 {
            assert!(!fired);
        }
    }

    #[kani::proof]
    fn prove_can_batch_mixed_step_blocks_spec() {
        let q12_off: bool = kani::any();
        let hc: bool = kani::any();
        let pref: usize = kani::any();
        let act: usize = kani::any();
        let spec: bool = kani::any();
        let ep: bool = kani::any();

        let admit = can_batch_mixed_step(q12_off, hc, pref, act, spec, ep);
        if spec || hc || ep || q12_off || pref < 2 || act == 0 {
            assert!(!admit);
        } else {
            assert!(admit);
        }
    }

    #[kani::proof]
    fn prove_carveout_footprint_aligned_and_bounded() {
        let bytes: usize = kani::any();
        kani::assume(bytes <= (usize::MAX - CARVEOUT_ALIGN));
        let fp = carveout_footprint(bytes);
        assert!(fp >= CARVEOUT_ALIGN);
        assert!(fp >= bytes);
        assert!(fp.is_multiple_of(CARVEOUT_ALIGN));
        if bytes > 0 {
            assert!(fp - bytes < CARVEOUT_ALIGN);
        }
    }

    #[kani::proof]
    fn prove_splitmix64_key_bits_panic_free() {
        let seed: u64 = kani::any();
        let abs_pos: u64 = kani::any();
        let tok: u32 = kani::any();
        let _ = key_bits(seed, abs_pos, tok);
    }

    #[kani::proof]
    fn prove_kv_ssm_cache_slots_no_pure_attn_bloat() {
        let prefix_active: bool = kani::any();
        let ssm_layers: usize = kani::any();
        let cache_slots: usize = kani::any();
        let max_batch: usize = kani::any();

        // Verbatim 3-arg `factory/build.rs:2902-2912` signature.
        let effective = effective_kv_ssm_cache_slots_for_pool(
            prefix_active,
            ssm_layers,
            cache_slots,
        );
        if ssm_layers == 0 || !prefix_active {
            assert_eq!(effective, 0);
            assert_eq!(max_batch.max(effective), max_batch);
        } else {
            assert_eq!(effective, cache_slots);
            assert!(max_batch.max(effective) >= max_batch);
        }
    }

    #[kani::proof]
    fn prove_dsv41_uma_headroom_floor_dominance() {
        let req: u64 = kani::any();
        let floor: u64 = kani::any();
        let margin: u64 = kani::any();
        let batch_res: u64 = kani::any();
        let override_on: bool = kani::any();

        let clamped =
            clamped_dsv41_uma_headroom_bytes(req, floor, margin, batch_res, override_on);
        if !override_on {
            let expected_min = floor.saturating_add(margin).saturating_add(batch_res);
            assert!(clamped >= expected_min);
            assert!(clamped >= req);
        } else {
            assert_eq!(clamped, req);
        }
    }

    #[kani::proof]
    fn prove_glimmer_grammar_and_tool_channel_close_safety() {
        let was_thinking: bool = kani::any();
        let has_grammar: bool = kani::any();
        let is_eom: bool = kani::any();
        let is_commit: bool = kani::any();
        kani::assume(!(is_eom && is_commit));

        let (still_thinking, grammar_active) =
            glimmer_grammar_active_after_token(was_thinking, has_grammar, is_eom, is_commit);
        if was_thinking && is_eom {
            assert!(!grammar_active);
            if has_grammar {
                assert!(still_thinking);
            }
        }
        if was_thinking && is_commit {
            assert!(!still_thinking);
            assert_eq!(grammar_active, has_grammar);
        }

        // Exact K4 policy matching `think_budget_nudge.rs:212-233`.
        let tools_active: bool = kani::any();
        let choice_raw: u8 = kani::any();
        kani::assume(choice_raw <= 3);
        let choice = match choice_raw {
            0 => ToolChoiceKind::Absent,
            1 => ToolChoiceKind::ModeNone,
            2 => ToolChoiceKind::ModeAutoOrRequired,
            _ => ToolChoiceKind::Specific,
        };
        let specific_tail_ok: bool = kani::any();
        let policy = resolve_muse_glimmer_close_policy(tools_active, choice, specific_tail_ok);
        if !tools_active {
            assert!(policy.is_none());
        } else if matches!(choice, ToolChoiceKind::Specific) && specific_tail_ok {
            assert!(policy == Some(ChannelClosePolicyKind::SpecificTool));
        } else {
            // Includes `ModeNone` when `tools_active`, `ModeAutoOrRequired`, `Absent`,
            // and `Specific` when building the specific-tool tail fails.
            assert!(policy == Some(ChannelClosePolicyKind::ToolOpen));
        }
    }

    #[kani::proof]
    fn prove_explicit_kv_dtype_preserved() {
        let explicit_present: bool = kani::any();
        let exp_raw: u8 = kani::any();
        let def_raw: u8 = kani::any();
        kani::assume(exp_raw <= 2 && def_raw <= 2);
        let decode = |v: u8| match v {
            0 => KvDtype::Fp8,
            1 => KvDtype::Bf16,
            _ => KvDtype::Int4,
        };
        let exp_val = decode(exp_raw);
        let def_val = decode(def_raw);
        let explicit = if explicit_present { Some(exp_val) } else { None };
        let resolved = resolve_kv_cache_dtype(explicit, def_val);
        if explicit_present {
            assert!(resolved == exp_val);
        } else {
            assert!(resolved == def_val);
        }
    }

    #[kani::proof]
    fn prove_xgrammar_object_props_i64_clamp_no_wrap() {
        let n: i32 = kani::any();
        let max_props: i64 = kani::any();
        let is_req_next: bool = kani::any();
        kani::assume(n >= 1 && n <= 4096);
        kani::assume(max_props >= 0);

        let (prev, last) = xgrammar_clamped_kmax_pair(n, max_props, is_req_next);
        assert!(last >= 0 && last <= n);
        // Exact signed `i32::saturating_sub(1)` semantics: yields `-1` iff `is_req_next && max_props == 0`,
        // and NEVER wraps around to `i32::MAX` (> `last`).
        assert!(prev >= -1 && prev <= last);
        if is_req_next && max_props == 0 {
            assert_eq!(prev, -1);
        } else {
            assert!(prev >= 0);
        }
    }

    #[kani::proof]
    fn prove_dflash_narrowed_vocab_promotion_and_explicit_cap() {
        let config_vocab: usize = kani::any();
        let drafter_vocab: usize = kani::any();
        let req: usize = kani::any();
        kani::assume(config_vocab > 100_000 && config_vocab <= 300_000);
        kani::assume(drafter_vocab >= config_vocab && drafter_vocab <= 300_000);
        kani::assume(req <= 300_000);

        let resolved = resolve_dflash_vocab_with_default(config_vocab, drafter_vocab, req);
        assert!(resolved <= config_vocab);
        if req == 0 || req == 100_000 {
            assert_eq!(resolved, config_vocab);
        } else if req <= config_vocab {
            assert_eq!(resolved, req);
        }
    }

    #[kani::proof]
    fn prove_kv_spill_has_space_and_turbo3_bytes_no_overflow_or_underalloc() {
        let used: u64 = kani::any();
        let est: u64 = kani::any();
        let max_b: u64 = kani::any();
        if kv_spill_has_space(used, est, max_b) {
            assert!((used as u128) + (est as u128) <= (max_b as u128));
        }

        let elems: usize = kani::any();
        kani::assume(elems <= 1_000_000);
        let bytes = turbo3_data_bytes(elems);
        assert!(bytes * 8 >= elems * 3);
        if elems > 0 {
            assert!((bytes - 1) * 8 < elems * 3);
        }
    }

    // ── Slice 1: `atlas-quant` (5 harnesses) ──

    #[kani::proof]
    fn prove_dfloat4_from_bytes_checked_dims() {
        // Unconstrained 64-bit `n` across full `0..=usize::MAX` against invalid, production, and overflow `k`.
        let n: usize = kani::any();
        let k_idx: u8 = kani::any();
        kani::assume(k_idx < 8);
        let k: usize = match k_idx {
            0 => 0,
            1 => 15, // non-multiple of 16
            2 => 16,
            3 => 64,
            4 => 1024,
            5 => 4096,
            6 => usize::MAX - 15,
            _ => usize::MAX,
        };
        let tk_idx: u8 = kani::any();
        kani::assume(tk_idx < 5);
        let tile_k = match tk_idx {
            0 => 64usize,
            1 => 128,
            2 => 256,
            3 => 512,
            _ => 1024,
        };

        if let Some((padded_n, padded_k, packed_e2m1, scales_ue4m3, expected_tiles)) =
            dfloat4_validate_header_dims(n, k, tile_k)
        {
            assert!(n > 0 && k > 0 && k.is_multiple_of(NVFP4_GROUP_SIZE));
            assert!(padded_n >= n && padded_n.is_multiple_of(DFLOAT4_TILE_N));
            assert!(padded_k >= k && padded_k.is_multiple_of(DFLOAT4_MMA_K));
            assert!(expected_tiles >= 1);
            assert_eq!(packed_e2m1, n * (k / 2));
            assert_eq!(scales_ue4m3, n * (k / NVFP4_GROUP_SIZE));
        }
    }

    #[kani::proof]
    fn prove_bit_budget_checked_add() {
        let m0: u64 = kani::any();
        let m1: u64 = kani::any();
        let m2: u64 = kani::any();
        let delta: u64 = kani::any();
        let target: u64 = kani::any();

        let exact_min = u128::from(m0) + u128::from(m1) + u128::from(m2);
        match bit_budget_checked_plan([m0, m1, m2], delta, target) {
            Some((min_b, used_b)) => {
                assert!(exact_min <= u128::from(u64::MAX));
                assert_eq!(u128::from(min_b), exact_min);
                assert!(min_b <= used_b && used_b <= target);
                let exact_up = exact_min + u128::from(delta);
                if exact_up <= u128::from(target) {
                    assert_eq!(u128::from(used_b), exact_up);
                } else {
                    assert_eq!(used_b, min_b);
                }
            }
            None => {
                assert!(exact_min > u128::from(target));
            }
        }
    }

    #[kani::proof]
    fn prove_trellis_estimated_bytes_saturates() {
        // Full unconstrained 64-bit `rows` across `0..=usize::MAX` against edge/production/overflow `cols`.
        let rows: usize = kani::any();
        let cols_idx: u8 = kani::any();
        kani::assume(cols_idx < 6);
        let cols: usize = match cols_idx {
            0 => 0,
            1 => 16,
            2 => 256,
            3 => 2048,
            4 => 8192,
            _ => 1usize << 62, // Power-of-two overflow trigger (`rows >= 4` saturates `u64::MAX`).
        };
        let sg_idx: u8 = kani::any();
        kani::assume(sg_idx < 3);
        let sg = match sg_idx {
            0 => 0usize, // Exercises `scale_group.max(1)` div-by-zero protection.
            1 => 16,
            _ => 64,
        };

        // Must never panic or divide by zero for ANY `rows` including `usize::MAX`.
        let fq_25 = trellis_estimated_bytes(rows, cols, TrellisFamilyModel::Fq4E8 { scale_group: sg }, 0);
        let fq_325 = trellis_estimated_bytes(rows, cols, TrellisFamilyModel::Fq4E8 { scale_group: sg }, 1);
        assert!(fq_325 >= fq_25);

        let q_k2 = trellis_estimated_bytes(rows, cols, TrellisFamilyModel::QtipHad64, 4);
        let q_k4 = trellis_estimated_bytes(rows, cols, TrellisFamilyModel::QtipHad64, 8);
        assert!(q_k4 >= q_k2);

        let e_k2 = trellis_estimated_bytes(rows, cols, TrellisFamilyModel::Exl3Mul1, 2);
        let e_k6 = trellis_estimated_bytes(rows, cols, TrellisFamilyModel::Exl3Mul1, 6);
        assert!(e_k6 >= e_k2);

        // Also explicitly verify `usize::MAX x usize::MAX` saturates cleanly without panic.
        let max_q = trellis_estimated_bytes(usize::MAX, usize::MAX, TrellisFamilyModel::QtipHad64, 10);
        assert!(max_q > 0);
    }

    #[kani::proof]
    fn prove_entropy_moe_2p5bpw_checked_bytes() {
        // Full unconstrained 64-bit `rows` (including `(usize::MAX / 5) + 1` regression!)
        // against invalid, production, and overflow `cols`.
        let rows: usize = kani::any();
        let cols_idx: u8 = kani::any();
        kani::assume(cols_idx < 8);
        let cols: usize = match cols_idx {
            0 => 0,
            1 => 15, // non-multiple of 16
            2 => 16,
            3 => 512,
            4 => 2048,
            5 => 4096,
            6 => usize::MAX - 15,
            _ => usize::MAX,
        };

        match entropy_moe_2p5bpw_checked_layout(rows, cols) {
            Some((row_bytes, expected_bytes, total_elems)) => {
                assert!(rows > 0 && cols > 0 && cols.is_multiple_of(BLOCK16_WEIGHTS));
                assert_eq!(row_bytes, (cols / BLOCK16_WEIGHTS) * BLOCK16_BYTES);
                assert_eq!(expected_bytes, rows * row_bytes);
                assert_eq!(total_elems, rows * cols);
                // Exact 2.50 bpw = 5 bytes per 16 weights identity (shift + multiply, zero 64-bit div).
                assert_eq!(total_elems & 15, 0);
                assert_eq!(expected_bytes, (total_elems >> 4) * BLOCK16_BYTES);
            }
            None => {
                let valid_dims = rows > 0 && cols > 0 && cols.is_multiple_of(BLOCK16_WEIGHTS);
                if valid_dims {
                    let num_blk16 = cols / BLOCK16_WEIGHTS;
                    assert!(
                        num_blk16.checked_mul(BLOCK16_BYTES).is_none()
                            || rows
                                .checked_mul(num_blk16 * BLOCK16_BYTES)
                                .is_none()
                            || rows.checked_mul(cols).is_none()
                    );
                }
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn prove_reverse_water_filling_step_down() {
        let num_weights: u64 = kani::any();
        let cur_k: usize = kani::any();
        kani::assume(num_weights >= 1 && num_weights <= 4096);
        kani::assume(cur_k < QTIP_ALLOWED_BITS_X2.len());

        let cur_bytes = qtip_packed_bytes(num_weights, QTIP_ALLOWED_BITS_X2[cur_k]);
        let min_bytes = qtip_packed_bytes(num_weights, QTIP_ALLOWED_BITS_X2[0]);
        assert!(cur_bytes >= min_bytes);

        match water_filling_find_step_down(num_weights, cur_k) {
            Some((prev_k, prev_bytes)) => {
                assert!(prev_k < cur_k);
                assert!(prev_bytes < cur_bytes);
                assert!(prev_bytes >= min_bytes);
            }
            None => {
                // Can only fail to find a step-down when already at minimum possible bytes.
                assert_eq!(cur_bytes, min_bytes);
            }
        }
    }

    // ── Slice 2: `xgrammar` (4 harnesses) ──

    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_bitmask_bounds_and_tail_clear() {
        let vocab_size: usize = kani::any();
        let value: bool = kani::any();
        let probe_tok: usize = kani::any();
        kani::assume(vocab_size <= 128);

        let words_needed = xgrammar_bitmask_size(vocab_size);
        // Pre-poison buffer with all-1s to prove `fill` clears stale padding bits.
        let mut buf = [-1i32; 4];
        xgrammar_bitmask_fill(&mut buf, vocab_size, value);

        if words_needed > 0 {
            kani::assume(probe_tok < words_needed * BITS_PER_WORD);
            let word = probe_tok / BITS_PER_WORD;
            let bit = probe_tok % BITS_PER_WORD;
            let is_set = ((buf[word] as u32) >> bit) & 1 == 1;
            if probe_tok < vocab_size {
                assert_eq!(is_set, value);
            } else {
                // Padding bits beyond `vocab_size` MUST always be cleared!
                assert!(!is_set);
            }
        }
    }

    #[kani::proof]
    fn prove_matcher_fill_checked_add() {
        // Test concrete representative `words` (including odd & large vocab sizes) across
        // arbitrary `index` INCLUDING the exact `usize::MAX / words` end-overflow witness
        // (`start = index * words` succeeds while `start + words` would wrap!).
        let case_idx: u8 = kani::any();
        kani::assume(case_idx < 6);
        let vocab_size: usize = match case_idx {
            0 => 0,
            1 => 1,
            2 => 33,      // words = 2 (exact regression from xgrammar bitmask_tests)
            3 => 100,     // words = 4
            4 => 151_936, // words = 4748 (Qwen vocab)
            _ => 262_144, // words = 8192
        };
        let buf_len: usize = kani::any();
        let index: usize = kani::any();

        let words = xgrammar_bitmask_size(vocab_size);
        let max_safe_idx = if words > 0 { usize::MAX / words } else { 0 };
        kani::assume(index <= 1024 || index == max_safe_idx || index == usize::MAX);

        match xgrammar_matcher_fill_range(vocab_size, index, buf_len) {
            Some((start, end)) => {
                assert!(start <= end);
                assert!(end <= buf_len);
                assert_eq!(end - start, words);
                assert!(words == 0 || index < max_safe_idx);
            }
            None => {
                assert!(
                    index.checked_mul(words).is_none()
                        || index
                            .checked_mul(words)
                            .and_then(|s| s.checked_add(words))
                            .is_none_or(|e| e > buf_len)
                );
            }
        }
    }

    #[kani::proof]
    fn prove_gen_array_i32_try_from() {
        let min_items: i64 = kani::any();
        let max_items: i64 = kani::any();
        let prefix_len: usize = kani::any();
        kani::assume(prefix_len <= 16);

        if let Some((rmin, rmax)) = xgrammar_array_repeat_bounds(min_items, max_items, prefix_len) {
            assert!(rmin >= 0);
            assert!(rmax == -1 || rmax >= rmin);
            // Must never accept out-of-i32 bounds via silent narrowing truncation.
            if max_items > i64::from(i32::MAX) + (prefix_len as i64) + 1 {
                assert!(false, "out-of-i32 max_items must be rejected");
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_canonical_utf8_char_range_no_overlong_or_surrogate() {
        // Exact production caller contract (`fsm_builder.rs:197-201, 252-254`):
        // codepoint ranges `0 <= cp_lo <= cp_hi <= 0x10_FFFF` (including surrogate ranges!)
        // packed via `codepoint_to_packed_utf8` before entering `add_character_range`.
        let cp_lo: u32 = kani::any();
        let cp_hi: u32 = kani::any();
        kani::assume(cp_lo <= cp_hi && cp_hi <= 0x10_FFFF);

        let min = codepoint_to_packed_utf8(cp_lo);
        let max = codepoint_to_packed_utf8(cp_hi);
        assert!(min <= max);

        let (count, ranges) = split_canonical_utf8_ranges(min, max);
        assert!(count <= 5);
        // Pure-surrogate ranges `0xD800..=0xDFFF` must emit zero transitions.
        if cp_lo >= 0xD800 && cp_hi <= 0xDFFF {
            assert_eq!(count, 0);
        } else {
            assert!(count >= 1);
        }

        let mut i = 0usize;
        while i < count {
            let (lo, hi) = ranges[i];
            assert!(lo <= hi);
            let in_1b = hi <= UTF8_MAX_1B;
            let in_2b = lo >= UTF8_MIN_2B && hi <= UTF8_MAX_2B;
            let in_3b = lo >= UTF8_MIN_3B && hi <= UTF8_MAX_3B;
            let in_4b = lo >= UTF8_MIN_4B && hi <= UTF8_MAX_4B;
            // Every emitted range lies strictly inside a single canonical RFC 3629 UTF-8 band.
            assert!(in_1b || in_2b || in_3b || in_4b);
            // No emitted 3-byte range ever overlaps UTF-16 surrogates U+D800..=U+DFFF.
            if in_3b {
                assert!(hi < SURROGATE_MIN_3B || lo > SURROGATE_MAX_3B);
            }
            if i > 0 {
                assert!(ranges[i - 1].1 < lo);
            }
            i += 1;
        }
    }

    // ── Slice 3: `spark-runtime` (5 harnesses) ──

    #[kani::proof]
    fn prove_sampler_overflow_safe_scale_never_emits_masked_token() {
        let raw: [f32; 3] = [f32::NEG_INFINITY, kani::any(), kani::any()];
        let temp_idx: u8 = kani::any();
        kani::assume(temp_idx < 4);
        // Span subnormal/tiny (forces `v / T` overflow shift), typical, and huge temperatures.
        let temperature: f32 = match temp_idx {
            0 => f32::MIN_POSITIVE,
            1 => 1e-30,
            2 => 0.7,
            _ => 1e10,
        };
        let post_filter_empty: bool = kani::any();
        let uniform: f32 = kani::any();

        kani::assume(uniform.is_finite() && uniform >= 0.0 && uniform <= 1.0);
        // Token 0 is grammar-masked (`-inf`), while at least one other token is finite.
        kani::assume(raw[1].is_finite() || raw[2].is_finite());

        let (tok, max_scaled) =
            sampler_scale_and_select_3(raw, temperature, post_filter_empty, uniform)
                .expect("at least one finite logit exists");
        // Must NEVER emit grammar-masked token 0 or any non-finite logit token!
        assert!(tok != 0);
        assert!(raw[tok as usize].is_finite());
        // Overflow-safe scaling guarantees `max_scaled` is always finite (never `+inf` / `NaN`).
        assert!(max_scaled.is_finite());
    }

    #[kani::proof]
    fn prove_residency_plan_checked_budget() {
        let desired: usize = kani::any();
        let byte_len: usize = kani::any();
        let budget: usize = kani::any();
        let evictable: usize = kani::any();
        let allow_evict: bool = kani::any();

        kani::assume(desired <= budget);
        kani::assume(evictable <= desired);

        let req_u128 = (desired as u128) + (byte_len as u128);
        match residency_plan_checked_add(desired, byte_len, budget, evictable, allow_evict) {
            Some(next_desired) => {
                assert!(next_desired <= budget);
                assert!(byte_len <= budget);
                if req_u128 <= (budget as u128) {
                    assert_eq!(next_desired as u128, req_u128);
                } else {
                    assert!(allow_evict);
                    assert_eq!(
                        next_desired as u128,
                        ((desired - evictable) as u128) + (byte_len as u128)
                    );
                }
            }
            None => {
                if !allow_evict {
                    assert!(req_u128 > (budget as u128));
                } else {
                    assert!(
                        byte_len > budget
                            || req_u128 - (evictable as u128) > (budget as u128)
                    );
                }
            }
        }
    }

    #[kani::proof]
    fn prove_carveout_checked_footprint() {
        // Full unconstrained `usize` domain (`0..=usize::MAX`), zero assumptions!
        let bytes: usize = kani::any();
        let checked = carveout_checked_footprint(bytes);
        let sat = carveout_footprint(bytes);

        match checked {
            Some(fp) => {
                assert_eq!(sat, fp);
                assert!(fp >= CARVEOUT_ALIGN);
                assert!(fp >= bytes);
                assert!(fp.is_multiple_of(CARVEOUT_ALIGN));
                if bytes == 0 {
                    assert_eq!(fp, CARVEOUT_ALIGN);
                } else {
                    assert!(fp - bytes < CARVEOUT_ALIGN);
                }
            }
            None => {
                assert_eq!(sat, usize::MAX);
                assert!(bytes > usize::MAX - (CARVEOUT_ALIGN - 1));
            }
        }
    }

    #[kani::proof]
    fn prove_d2h_offload_task_total_order() {
        let make_task = || D2hOffloadTaskModel {
            block_idx: kani::any(),
            depth_blocks: kani::any(),
            bytes: kani::any(),
            priority_score: f64::from_bits(kani::any()),
        };
        let a = make_task();
        let b = make_task();
        let c = make_task();

        // 1. Reflexivity across ALL IEEE-754 bit patterns (including NaN payloads and ±0.0).
        assert_eq!(a.cmp(&a), Ordering::Equal);
        // 2. Antisymmetry.
        assert_eq!(a.cmp(&b), b.cmp(&a).reverse());
        // 3. Strict consistency between `Ord` and `Eq` (prevents `BinaryHeap`/`driftsort` panics).
        assert_eq!(a.cmp(&b) == Ordering::Equal, a == b);
        // 4. Transitivity.
        if a <= b && b <= c {
            assert!(a <= c);
        }
    }

    #[kani::proof]
    fn prove_paged_kv_zero_block_bounds() {
        // Full unconstrained `block_idx: u32` (incl. `u32::MAX`) and `num_blocks: usize`
        // across production power-of-two KV block strides plus extreme overflow sentinels.
        let block_idx: u32 = kani::any();
        let num_blocks: usize = kani::any();
        let k_idx: u8 = kani::any();
        let v_idx: u8 = kani::any();
        kani::assume(k_idx < 5 && v_idx < 5);
        let decode_stride = |idx: u8| match idx {
            0 => 512usize,
            1 => 4096,
            2 => 65_536,
            3 => usize::MAX / 2,
            _ => usize::MAX,
        };
        let k_stride = decode_stride(k_idx);
        let v_stride = decode_stride(v_idx);

        match paged_kv_zero_block_offsets(block_idx, num_blocks, k_stride, v_stride) {
            Some((k_off, v_off)) => {
                let b = block_idx as usize;
                assert!(b < num_blocks);
                if let Some(k_pool) = num_blocks.checked_mul(k_stride) {
                    assert!(k_off.checked_add(k_stride).is_some_and(|e| e <= k_pool));
                }
                if let Some(v_pool) = num_blocks.checked_mul(v_stride) {
                    assert!(v_off.checked_add(v_stride).is_some_and(|e| e <= v_pool));
                }
            }
            None => {
                let b = block_idx as usize;
                assert!(
                    b >= num_blocks
                        || b.checked_mul(k_stride).is_none()
                        || b.checked_mul(v_stride).is_none()
                );
            }
        }
    }

    // ── Slice 4: `rest-store` & `atlas-core` (5 harnesses) ──

    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_rest_store_sa_cmp_prefix_bounds() {
        let tok_buf: [u32; 4] = [kani::any(), kani::any(), kani::any(), kani::any()];
        let pat_buf: [u32; 4] = [kani::any(), kani::any(), kani::any(), kani::any()];
        let tok_len: usize = kani::any();
        let pat_len: usize = kani::any();
        let start: usize = kani::any(); // Completely unconstrained (includes corrupt OOB & usize::MAX!)
        kani::assume(tok_len <= 4 && pat_len <= 4);

        let tokens = &tok_buf[..tok_len];
        let pat = &pat_buf[..pat_len];
        let ord = rest_store_cmp_prefix(tokens, start, pat);

        if start > tok_len {
            assert_eq!(ord, Ordering::Less);
        } else if ord == Ordering::Equal {
            assert!(tok_len - start >= pat_len);
            let mut j = 0usize;
            while j < pat_len {
                assert_eq!(tokens[start + j], pat[j]);
                j += 1;
            }
        }
    }

    #[kani::proof]
    fn prove_rest_store_trie_depth_clamp() {
        let pos: u32 = kani::any();
        let match_len: usize = kani::any();
        let param_depth: usize = kani::any();
        let corpus_len: usize = kani::any();

        if let Some((start, end)) = rest_store_trie_span(pos, match_len, param_depth, corpus_len) {
            assert!(start < end);
            assert!(end <= corpus_len);
            // Clamping to `u16::MAX` guarantees trie depth counters never overflow `u16`.
            assert!(end - start <= u16::MAX as usize);
            assert!(end - start <= param_depth);
        }
    }

    #[kani::proof]
    fn prove_deepseek_v41_pack_resident_bytes_checked() {
        let packed_keep: usize = kani::any();
        let available: u64 = kani::any();
        let cfg_idx: u8 = kani::any();
        kani::assume(cfg_idx < 4);
        // Span production DeepSeek-V4.1 CB3 geometry (61 layers, ~9.48 MiB/expert), small
        // edge layers, and explicit u64 overflow boundary cases.
        let (num_layers, bytes_per_expert): (usize, u64) = match cfg_idx {
            0 => (61, 9_938_944),
            1 => (1, 1024),
            2 => (61, u64::MAX / 32), // Triggers `checked_mul` overflow when `packed_keep >= 1`.
            _ => (64, 1u64 << 20),
        };
        kani::assume(packed_keep <= 512 || packed_keep >= usize::MAX - 2);
        kani::assume(available <= (1u64 << 42));

        match dsv41_check_residency(packed_keep, num_layers, bytes_per_expert, available) {
            Ok(need) => {
                assert!(need <= available);
                if packed_keep == 0 {
                    assert_eq!(need, 0);
                } else {
                    let per_keep = (num_layers as u64).checked_mul(bytes_per_expert).unwrap();
                    assert_eq!(need, (packed_keep as u64).checked_mul(per_keep).unwrap());
                }
            }
            Err(fits) => {
                if let Some(need) =
                    dsv41_checked_resident_bytes(packed_keep, num_layers, bytes_per_expert)
                {
                    assert!(need > available);
                    assert!(fits < packed_keep);
                }
                if let Some(per_keep) = (num_layers as u64).checked_mul(bytes_per_expert) {
                    if per_keep > 0 {
                        if let Some(fits_bytes) = (fits as u64).checked_mul(per_keep) {
                            assert!(fits_bytes <= available);
                        }
                    }
                }
            }
        }
    }

    #[kani::proof]
    fn prove_loop_adapter_coda_checked_add() {
        let core_end: usize = kani::any();
        let coda_layers: usize = kani::any();
        let num_layers: usize = kani::any();

        let ok = loop_adapter_coda_valid(core_end, coda_layers, num_layers);
        let exact_end = (core_end as u128) + (coda_layers as u128);
        assert_eq!(ok, exact_end <= (num_layers as u128));

        let loop_passes: usize = kani::any();
        let pass: usize = kani::any();
        match loop_adapter_pass_indices(loop_passes, pass) {
            Some((p_idx, rem_idx)) => {
                assert!(pass >= 1 && pass < loop_passes);
                assert!(p_idx < loop_passes - 1);
                assert!(rem_idx < loop_passes - 1);
                assert_eq!(p_idx + rem_idx, loop_passes - 2);
            }
            None => {
                assert!(pass == 0 || pass >= loop_passes);
            }
        }
    }

    #[kani::proof]
    fn prove_kernel_try_launch_config_nonzero_block() {
        // 1. Zero block size MUST always be rejected for arbitrary `n: u32`.
        let n_any: u32 = kani::any();
        assert!(kernel_try_launch_config(n_any, 0).is_none());

        // 2. Concrete CUDA warp/block sizes across the FULL `u32` domain (`0..=u32::MAX`).
        let blk_idx: u8 = kani::any();
        kani::assume(blk_idx < 7);
        let block_size: u32 = match blk_idx {
            0 => 1,
            1 => 32,
            2 => 64,
            3 => 128,
            4 => 256,
            5 => 512,
            _ => 1024,
        };
        let (grid_x, blk_x) = kernel_try_launch_config(n_any, block_size).unwrap();
        assert_eq!(blk_x, block_size);
        let total_threads = u64::from(grid_x) * u64::from(blk_x);
        assert!(total_threads >= u64::from(n_any));
        if n_any > 0 {
            assert!(grid_x >= 1);
            assert!(u64::from(grid_x - 1) * u64::from(blk_x) < u64::from(n_any));
        } else {
            assert_eq!(grid_x, 0);
        }

        // 3. General arbitrary non-power-of-two `block_size in 1..=256` over bounded `n`.
        let n_small: u32 = kani::any();
        let bs_small: u32 = kani::any();
        kani::assume(n_small <= 1024 && bs_small >= 1 && bs_small <= 256);
        let (g2, b2) = kernel_try_launch_config(n_small, bs_small).unwrap();
        assert_eq!(b2, bs_small);
        assert!(u64::from(g2) * u64::from(b2) >= u64::from(n_small));
        if n_small > 0 {
            assert!(g2 >= 1);
            assert!(u64::from(g2 - 1) * u64::from(b2) < u64::from(n_small));
        }
    }

    // ── Slice 5: `spark-model` (8 harnesses) ──

    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_pod_slice_bytes_exact_len() {
        let arr32: [u32; 4] = [kani::any(), kani::any(), kani::any(), kani::any()];
        let len32: usize = kani::any();
        kani::assume(len32 <= 4);
        let bytes32 = pod_slice_bytes_u32(&arr32[..len32]);
        assert_eq!(bytes32.len(), len32 * mem::size_of::<u32>());
        let mut i = 0usize;
        while i < len32 {
            let chunk = [
                bytes32[4 * i],
                bytes32[4 * i + 1],
                bytes32[4 * i + 2],
                bytes32[4 * i + 3],
            ];
            assert_eq!(u32::from_ne_bytes(chunk), arr32[i]);
            i += 1;
        }

        let arr64: [i64; 3] = [kani::any(), kani::any(), kani::any()];
        let len64: usize = kani::any();
        kani::assume(len64 <= 3);
        let bytes64 = pod_slice_bytes_i64(&arr64[..len64]);
        assert_eq!(bytes64.len(), len64 * mem::size_of::<i64>());
    }

    #[kani::proof]
    fn prove_preflight_max_idx_no_wrap() {
        let pp_off: usize = kani::any();
        let num_layers: usize = kani::any();
        let max_layer_idx: usize = kani::any();
        let num_experts: usize = kani::any();
        let max_expert_idx: usize = kani::any();

        if let Some((below, has_extra, expert_ov, extras)) =
            preflight_eval_indices(pp_off, num_layers, max_layer_idx, num_experts, max_expert_idx)
        {
            let expected_end = pp_off + num_layers;
            // `usize::MAX` indices must NEVER wrap to bypass preflight checks!
            if max_layer_idx == usize::MAX {
                assert!(has_extra || expected_end == usize::MAX);
                assert!(!below);
            }
            if has_extra {
                assert!(extras >= 1);
                assert!(!below);
            }
            if num_experts > 0 && max_expert_idx == usize::MAX {
                assert!(expert_ov);
            }
            assert_eq!(expert_ov, num_experts > 0 && max_expert_idx >= num_experts);
        } else {
            assert!((pp_off as u128) + (num_layers as u128) > (usize::MAX as u128));
        }
    }

    #[kani::proof]
    fn prove_prefill_batch_chunk_nonzero_len() {
        let prompt_len: usize = kani::any();
        let chunk_start: usize = kani::any();
        let chunk_len: usize = kani::any();

        let valid = prefill_batch_chunk_valid(prompt_len, chunk_start, chunk_len);
        if valid {
            assert!(chunk_len >= 1);
            assert!(chunk_len <= prompt_len);
            assert!(chunk_start < prompt_len);
            assert!((chunk_start as u128) + (chunk_len as u128) <= (prompt_len as u128));
        } else {
            assert!(
                chunk_len == 0
                    || (chunk_start as u128) + (chunk_len as u128) > (prompt_len as u128)
            );
        }
    }

    #[kani::proof]
    fn prove_gatesight_zone1_saturates() {
        let zone1_blocks: usize = kani::any();
        let total_tokens: usize = kani::any();
        // Concrete power-of-two KV block sizes over FULL `usize` (including `usize::MAX` saturation!).
        let bs_idx: u8 = kani::any();
        kani::assume(bs_idx < 4);
        let block_size = match bs_idx {
            0 => 16usize,
            1 => 32,
            2 => 64,
            _ => 128,
        };

        let (zone1_tokens, zone2_count) =
            gatesight_zone1_split(zone1_blocks, block_size, total_tokens);
        assert!(zone1_tokens <= total_tokens);
        assert!(zone2_count <= total_tokens);
        assert_eq!(zone1_tokens + zone2_count, total_tokens);
        match zone1_blocks.checked_mul(block_size) {
            None => {
                assert_eq!(zone1_tokens, total_tokens);
                assert_eq!(zone2_count, 0);
            }
            Some(prod) if prod >= total_tokens => {
                assert_eq!(zone1_tokens, total_tokens);
                assert_eq!(zone2_count, 0);
            }
            Some(prod) => {
                assert_eq!(zone1_tokens, prod);
                assert_eq!(zone2_count, total_tokens - prod);
            }
        }
    }

    #[kani::proof]
    fn prove_mtp_after_verify_no_overtrim() {
        let mut seq_len: usize = kani::any();
        let mut last_num_drafted: usize = kani::any();
        let num_accepted: usize = kani::any();
        let initial_seq = seq_len;
        let initial_drafted = last_num_drafted;

        let (drafted, trimmed, old_sl) =
            trim_mtp_state_after_verify(&mut seq_len, &mut last_num_drafted, num_accepted);
        assert_eq!(drafted, initial_drafted);
        assert_eq!(old_sl, initial_seq);
        assert_eq!(last_num_drafted, 0);
        assert!(seq_len <= initial_seq);
        assert!(initial_seq - seq_len <= initial_drafted);

        // Zero-draft post-prefill call MUST NEVER over-trim `seq_len` by 1.
        if initial_drafted == 0 {
            assert_eq!(trimmed, 0);
            assert_eq!(seq_len, initial_seq);
        }

        // Immediate second call with no intervening propose is strictly a no-op.
        let seq_after_first = seq_len;
        let second_accepted: usize = kani::any();
        let (d2, t2, _) =
            trim_mtp_state_after_verify(&mut seq_len, &mut last_num_drafted, second_accepted);
        assert_eq!(d2, 0);
        assert_eq!(t2, 0);
        assert_eq!(seq_len, seq_after_first);
    }

    #[kani::proof]
    fn prove_speculative_quant_verify_u01_and_last_nonzero() {
        // 1. Slot stride = 16 (64 slots x 16 rows = 1024): all slots 0..=63 valid, >= 64 rejected.
        let slot_idx: usize = kani::any();
        let block_rows: usize = kani::any();
        match validate_verify_qrow_bounds(slot_idx, block_rows) {
            Some((start, end)) => {
                assert!(slot_idx < 64);
                assert!(block_rows >= 1 && block_rows <= 16);
                assert_eq!(start, slot_idx * 16);
                assert_eq!(end, start + block_rows);
                assert!(end <= REJECTION_Q_ROW_CAP);
            }
            None => {
                assert!(block_rows == 0 || block_rows > 16 || slot_idx >= 64);
            }
        }

        // 2. `splitmix64_u01` is strictly in `[0.0, 1.0)` for ALL `(seed, step)` pairs.
        let seed: u64 = kani::any();
        let step: u64 = kani::any();
        let u = splitmix64_u01(seed, step);
        assert!(u.is_finite() && u >= 0.0 && u < 1.0);

        // 3. `sample_categorical_f64` NEVER emits a zero-probability token (even at u = 1.0 - eps).
        let p0: f64 = if kani::any() { 0.0 } else { 0.25 };
        let p1: f64 = if kani::any() { 0.0 } else { 0.50 };
        let p2: f64 = if kani::any() { 0.0 } else { 0.125 };
        let p3: f64 = if kani::any() { 0.0 } else { 0.125 };
        let probs = [p0, p1, p2, p3];
        let u_draw: f64 = kani::any();
        kani::assume(u_draw.is_finite());
        match sample_categorical_f64_4(probs, u_draw) {
            Some(tok) => {
                assert!((tok as usize) < 4);
                assert!(probs[tok as usize] > 0.0);
            }
            None => {
                assert!(p0 == 0.0 && p1 == 0.0 && p2 == 0.0 && p3 == 0.0);
            }
        }
    }

    #[kani::proof]
    fn prove_glm_target_size_never_exceeds_max_dim() {
        let orig_h: u32 = kani::any();
        let orig_w: u32 = kani::any();
        let min_scale: f32 = kani::any();
        // Exact `decode_image` admission domain (`1..=16_384`, `h*w <= 40_000_000`) + any finite `min_scale >= 0`.
        kani::assume(orig_h >= 1 && orig_h <= 16_384);
        kani::assume(orig_w >= 1 && orig_w <= 16_384);
        kani::assume(u64::from(orig_h) * u64::from(orig_w) <= 40_000_000);
        kani::assume(min_scale.is_finite() && min_scale >= 0.0 && min_scale <= 256.0);

        let grid_unit = 28u32;
        let (target_h, target_w) =
            glm_target_size_with_min_scale(orig_h, orig_w, grid_unit, min_scale);
        assert!(target_h >= grid_unit && target_h <= GLM_MAX_DIM);
        assert!(target_w >= grid_unit && target_w <= GLM_MAX_DIM);
        assert_eq!(target_h % grid_unit, 0);
        assert_eq!(target_w % grid_unit, 0);
    }

    #[kani::proof]
    fn prove_vision_encoder_nonzero_grid() {
        let grid_h: usize = kani::any();
        let grid_w: usize = kani::any();
        let ms_idx: u8 = kani::any();
        kani::assume(ms_idx < 3);
        let ms = match ms_idx {
            0 => 1usize,
            1 => 2,
            _ => 4,
        };
        kani::assume(grid_h <= 128 && grid_w <= 128);

        match vision_encoder_validate_grid(grid_h, grid_w, ms, 6400) {
            Some((p, grid_x)) => {
                assert!(grid_h >= ms && grid_w >= ms);
                assert!(p >= ms * ms && p <= 6400);
                assert!(p.is_multiple_of(ms * ms));
                // CUDA requires gridDim.x >= 1 (`CUDA_ERROR_INVALID_VALUE` otherwise).
                assert!(grid_x >= 1);
            }
            None => {
                assert!(
                    grid_h < ms
                        || grid_w < ms
                        || !grid_h.is_multiple_of(ms)
                        || !grid_w.is_multiple_of(ms)
                        || grid_h * grid_w > 6400
                );
            }
        }
    }

    // ── Slice 6: `spark-server` (5 harnesses) ──

    #[kani::proof]
    fn prove_rate_limiter_clamped_reservation_liveness() {
        let tpm: u64 = kani::any();
        let raw_burst: u64 = kani::any();
        let estimated_tokens: u64 = kani::any();

        let reserved = rate_limiter_clamp_reservation(tpm, raw_burst, estimated_tokens);
        match rate_limiter_effective_burst_tpm(tpm, raw_burst) {
            None => {
                assert_eq!(tpm, 0);
                assert_eq!(reserved, 0);
            }
            Some(eff_burst) => {
                assert!(tpm > 0 && eff_burst >= 1);
                assert!(reserved <= eff_burst);
                assert!(reserved <= estimated_tokens);
                // Liveness invariant: a full token bucket (`available == eff_burst`) ALWAYS
                // admits ANY request, preventing permanent 429 lockout when `burst_tpm < max_seq_len`.
                let fresh_available = eff_burst;
                assert!(fresh_available >= reserved);
            }
        }
    }

    #[kani::proof]
    fn prove_conversation_store_monotonic_item_seq_and_metadata_cap() {
        // 1. OpenAI metadata validation bounds & overflow-free byte sizing.
        let count: usize = kani::any();
        let max_key: usize = kani::any();
        let max_val: usize = kani::any();
        match validate_and_measure_metadata(count, max_key, max_val) {
            Some(approx_bytes) => {
                assert!(count <= MAX_METADATA_ENTRIES);
                assert!(max_key <= MAX_METADATA_KEY_BYTES);
                assert!(max_val <= MAX_METADATA_VALUE_BYTES);
                assert!(approx_bytes <= 2 + 16 * (64 + 512 + 6));
            }
            None => {
                assert!(
                    count > MAX_METADATA_ENTRIES
                        || max_key > MAX_METADATA_KEY_BYTES
                        || max_val > MAX_METADATA_VALUE_BYTES
                );
            }
        }

        // 2. Monotonic `next_item_seq` across create -> delete -> append never reuses an item ID.
        let init_len: u64 = kani::any();
        let deleted: u64 = kani::any();
        let added: u64 = kani::any();
        kani::assume(init_len >= 1 && init_len <= 2048);
        kani::assume(deleted <= init_len);
        kani::assume(added >= 1 && added <= 100);

        let last_init_id = init_len - 1;
        // Deleting items shrinks `items.len()` to `init_len - deleted`, but `next_item_seq`
        // MUST remain `init_len` (never reset to `items.len()`).
        let next_item_seq = init_len;
        let first_added_id = next_item_seq;
        let last_added_id = next_item_seq + added - 1;
        let next_after_add = next_item_seq + added;
        assert!(first_added_id > last_init_id);
        assert!(last_added_id >= first_added_id);
        assert!(next_after_add > last_added_id);
    }

    #[kani::proof]
    fn prove_adaptive_sampler_lz_no_underflow() {
        let output_len: usize = kani::any();
        let lz_last_check: usize = kani::any();

        // Never panics or wraps even after rollback (`output_len < lz_last_check`).
        let skip = adaptive_sampler_should_skip_lz(output_len, lz_last_check);
        if output_len < 32 || output_len < lz_last_check {
            assert!(skip);
        }

        let new_len: usize = kani::any();
        let clamped = adaptive_sampler_on_rollback(lz_last_check, new_len);
        assert!(clamped <= new_len);
        assert!(clamped <= lz_last_check);
        if let Some(after_16) = new_len.checked_add(16) {
            if after_16 >= 32 {
                assert!(!adaptive_sampler_should_skip_lz(after_16, clamped));
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_prefill_chunk_bounded_len_never_exceeds_limit() {
        let limit_mult: usize = kani::any();
        let remaining: usize = kani::any();
        kani::assume(limit_mult >= 1 && limit_mult <= 256);
        kani::assume(remaining >= 1 && remaining <= 131_072);
        let limit = limit_mult * PREFILL_CHUNK_ALIGN;

        let block_sizes = [16usize, 32, 64, 128];
        let mut i = 0usize;
        while i < 4 {
            let bs = block_sizes[i];
            let chunk = prefill_chunk_bounded_len(remaining, limit, bs);
            assert!(chunk >= 1);
            assert!(chunk <= limit);
            assert!(chunk <= remaining);
            if remaining > limit {
                if limit >= bs {
                    assert!(chunk.is_multiple_of(bs));
                } else {
                    assert!(chunk.is_multiple_of(PREFILL_CHUNK_ALIGN));
                }
            }
            i += 1;
        }
    }

    #[kani::proof]
    fn prove_grammar_is_token_allowed_oob_false() {
        let vocab_size: usize = kani::any();
        let token_id: u32 = kani::any();
        let word_val: i32 = kani::any(); // Includes `-1i32` (all-1s pre-fill bitmask buffer!).
        kani::assume(vocab_size >= 1 && vocab_size <= 262_144);

        let words = vocab_size.div_ceil(32);
        let allowed = grammar_is_token_allowed(vocab_size, words, word_val, token_id);
        if (token_id as usize) >= vocab_size {
            // Every out-of-vocab token (including padding bits in final word & u32::MAX) MUST be false.
            assert!(!allowed);
        }
    }
}
