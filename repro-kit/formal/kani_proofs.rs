// SPDX-License-Identifier: AGPL-3.0-only
//! AWS Kani Rust Verifier (`cbmc` + `kissat`) formal proof harnesses for
//! Flux / Atlas `v0.9.16` critical Rust invariants.
//!
//! Run via `repro-kit/formal/run_kani.sh`. Every `#[kani::proof]` harness
//! symbolically explores the full Rust MIR state space (checked arithmetic,
//! slice bounds, assertion reachability, panic freedom).

#![allow(dead_code)]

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

pub const fn carveout_footprint(bytes: usize) -> usize {
    let b = if bytes == 0 { 1 } else { bytes };
    b.next_multiple_of(CARVEOUT_ALIGN)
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

/// Exact KV pool slot widening rule (`crates/spark-model/src/factory/build.rs`):
/// pure-attention models (`num_ssm_layers == 0`) or inactive prefix caches must
/// never widen KV cache slots to `ssm_cache_slots`.
pub const fn effective_kv_ssm_cache_slots_for_pool(
    num_ssm_layers: usize,
    prefix_cache_active: bool,
    max_batch_size: usize,
    ssm_cache_slots: usize,
) -> usize {
    if prefix_cache_active && num_ssm_layers > 0 && ssm_cache_slots > max_batch_size {
        ssm_cache_slots
    } else {
        max_batch_size
    }
}

/// Exact DeepSeek-V4.1 UMA headroom floor clamp (`fq15_moe.rs`):
/// unless `ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE=1` is selected, UMA headroom must
/// stay at or above `startup_ledger_floor + safety_margin + batch_seq_reserve`.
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GlimmerCloseMode {
    UserChannel,
    SpecificToolChannel,
    OpenAssistantNoSelf,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ToolChoiceKind {
    NoneOrInactive,
    AutoOrRequired,
    Specific,
}

pub const fn select_glimmer_close_mode(
    tools_active: bool,
    choice: ToolChoiceKind,
) -> GlimmerCloseMode {
    if !tools_active {
        return GlimmerCloseMode::UserChannel;
    }
    match choice {
        ToolChoiceKind::NoneOrInactive => GlimmerCloseMode::UserChannel,
        ToolChoiceKind::Specific => GlimmerCloseMode::SpecificToolChannel,
        ToolChoiceKind::AutoOrRequired => GlimmerCloseMode::OpenAssistantNoSelf,
    }
}

/// Grammar activation rule on multi-token channel-close models (Muse Glimmer):
/// when `has_grammar` is true, natural `<|eom|>` MUST keep `inside_thinking = true`
/// until `<|message|>` commits on the open `to=user` tail so XGrammar never masks
/// `<|start|>assistant to=user<|message|>`.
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
            // Keep thinking=true (grammar dormant) while forcing `<|start|>assistant to=user<|message|>`.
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

/// Exact `xgrammar` constrained object-property clamp (`gen_object_props_constrained.rs`).
pub const fn xgrammar_clamped_kmax_pair(n: u32, max_properties: i64) -> (i32, i32) {
    let n_i64 = n as i64;
    let clamped = if max_properties < 0 {
        0
    } else if max_properties < n_i64 {
        max_properties
    } else {
        n_i64
    };
    let last = clamped as i32;
    let prev = last.saturating_sub(1);
    (prev, last)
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

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn prove_thinking_runway_and_defer_override() {
        let thinking_tokens: u32 = kani::any();
        let has_budget: bool = kani::any();
        let raw_budget: u32 = kani::any();
        let thinking_budget = if has_budget { Some(raw_budget) } else { None };
        let output_tokens_len: usize = kani::any();
        let max_output_tokens: usize = kani::any();
        let in_code_fence: bool = kani::any();

        // Must never panic or overflow for ANY u32 / usize combination.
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

        // Panic-freedom over the entire usize^4 domain (including 0 and usize::MAX).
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
        let ssm_layers: usize = kani::any();
        let prefix_active: bool = kani::any();
        let max_batch: usize = kani::any();
        let cache_slots: usize = kani::any();

        let effective = effective_kv_ssm_cache_slots_for_pool(
            ssm_layers,
            prefix_active,
            max_batch,
            cache_slots,
        );
        assert!(effective >= max_batch);
        if ssm_layers == 0 || !prefix_active {
            assert_eq!(effective, max_batch);
        }
        if prefix_active && ssm_layers > 0 && cache_slots > max_batch {
            assert_eq!(effective, cache_slots);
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
        // XGrammar MUST NEVER activate on bare `<|eom|>` while closing thinking.
        if was_thinking && is_eom {
            assert!(!grammar_active);
            if has_grammar {
                assert!(still_thinking);
            }
        }
        // Once `<|message|>` commits on the close tail, thinking exits and grammar activates.
        if was_thinking && is_commit {
            assert!(!still_thinking);
            assert_eq!(grammar_active, has_grammar);
        }

        // Request-aware tool channel close must never force `UserChannel` when tools are active.
        let tools_active: bool = kani::any();
        let choice_raw: u8 = kani::any();
        kani::assume(choice_raw <= 2);
        let choice = match choice_raw {
            0 => ToolChoiceKind::NoneOrInactive,
            1 => ToolChoiceKind::AutoOrRequired,
            _ => ToolChoiceKind::Specific,
        };
        let mode = select_glimmer_close_mode(tools_active, choice);
        if tools_active && !matches!(choice, ToolChoiceKind::NoneOrInactive) {
            assert!(mode != GlimmerCloseMode::UserChannel);
        }
        if tools_active && matches!(choice, ToolChoiceKind::Specific) {
            assert!(mode == GlimmerCloseMode::SpecificToolChannel);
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
        let n: u32 = kani::any();
        let max_props: i64 = kani::any();
        kani::assume(n >= 1 && n <= 4096);
        kani::assume(max_props >= 0);

        let (prev, last) = xgrammar_clamped_kmax_pair(n, max_props);
        assert!(last >= 0 && last <= (n as i32));
        // Signed `saturating_sub(1)` can produce `-1` when `max_props == 0` (empty range),
        // but must NEVER wrap around to `i32::MAX` (> `last`).
        assert!(prev >= -1 && prev <= last);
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
}
