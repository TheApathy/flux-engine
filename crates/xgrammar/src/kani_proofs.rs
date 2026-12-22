// SPDX-License-Identifier: AGPL-3.0-only

//! Workspace-native AWS Kani real-MIR formal verification harnesses for `xgrammar`.
//!
//! Preserves `#![forbid(unsafe_code)]` (from `Cargo.toml`) 100% intact and calls
//! verbatim production functions in `crate::*`:
//! - `crate::matcher::{bitmask_size, TokenBitmask, BitmaskSlice}` & `crate::get_bitmask_shape`
//! - `crate::support::encoding::{char_to_utf8, parse_next_utf8, byte_to_latin1, latin1_to_bytes, hex_char_to_int}`
//! - `crate::support::int_set::{intset_union, intset_intersection}`
//! - `crate::grammar::functor::char_range::{codepoint_to_packed_utf8, add_character_range}`
//! - `crate::schema::generate_range_regex`

use crate::fsm::FsmWithStartEnd;
use crate::get_bitmask_shape;
use crate::grammar::functor::char_range::{
    MAX_1B, MAX_2B, MAX_3B, MAX_4B, MIN_2B, MIN_3B, MIN_4B, add_character_range,
    codepoint_to_packed_utf8,
};
use crate::matcher::{BITS_PER_WORD, BitmaskSlice, TokenBitmask, bitmask_size};
use crate::schema::generate_range_regex;
use crate::support::encoding::{
    TCodepoint, byte_to_latin1, char_handling_error, char_to_utf8, hex_char_to_int,
    latin1_to_bytes, parse_next_utf8,
};
use crate::support::int_set::{intset_intersection, intset_union};

/// Proves that `bitmask_size` and `get_bitmask_shape` never overflow on any `usize`
/// vocab/batch size and compute the exact ceiling word count `ceil(vocab_size / 32)`.
#[kani::proof]
fn prove_bitmask_size_and_shape_no_overflow() {
    let any_batch: usize = kani::any();
    let any_vocab: usize = kani::any();
    let (b, w) = get_bitmask_shape(any_batch, any_vocab);
    assert_eq!(b, any_batch);
    assert_eq!(w, bitmask_size(any_vocab));
    let cap_bits = u128::from(w as u64) * u128::from(BITS_PER_WORD as u64);
    assert!(cap_bits >= u128::from(any_vocab as u64));
    if any_vocab == 0 {
        assert_eq!(w, 0);
    } else {
        let prev_bits = u128::from((w - 1) as u64) * u128::from(BITS_PER_WORD as u64);
        assert!(prev_bits < u128::from(any_vocab as u64));
    }
}

/// Proves that `BitmaskSlice` and `TokenBitmask` uphold exact bit-level indexing,
/// zero shift UB, exact tail padding bit clearing on `fill_all`, and bit isolation
/// on `set` for ALL `vocab_size in 0..=128` (0..=4 words, every tail remainder `0..32`).
#[kani::proof]
#[kani::unwind(6)]
fn prove_bitmask_bounds_and_tail_clearing() {
    let vocab_size: usize = kani::any();
    kani::assume(vocab_size <= 128);

    // 1. Stack-backed `BitmaskSlice`: validates capacity gating, tail clearing, and isolation.
    let mut backing = [0i32; 4];
    let slice_len: usize = kani::any();
    kani::assume(slice_len <= 4);
    let maybe_view = BitmaskSlice::new(&mut backing[..slice_len], vocab_size);
    if slice_len < bitmask_size(vocab_size) {
        assert!(maybe_view.is_none());
    } else {
        let mut view = maybe_view.expect("sufficient slice must construct BitmaskSlice");
        assert_eq!(view.words().len(), bitmask_size(vocab_size));

        view.fill_all();
        let used = vocab_size % BITS_PER_WORD;
        if used != 0 {
            let last = *view.words().last().expect("non-empty vocab has final word") as u32;
            assert_eq!(last >> used, 0);
            assert_eq!(last, (1u32 << used) - 1);
        }

        if vocab_size > 0 {
            // Universally quantified symbolic token check: `forall tok < vocab_size`.
            let tok: usize = kani::any();
            kani::assume(tok < vocab_size);
            assert!(view.is_set(tok));

            view.set(tok, false);
            assert!(!view.is_set(tok));
            if vocab_size > 1 {
                let other: usize = kani::any();
                kani::assume(other < vocab_size && other != tok);
                assert!(view.is_set(other));
            }
            view.set(tok, true);
            assert!(view.is_set(tok));
        }

        view.clear();
        for &w in view.words() {
            assert_eq!(w, 0);
        }
    }

    // 2. Owned `TokenBitmask` on fixed 2-word vocabulary (covering tail clearing + `set`/`clear`).
    let mut bm = TokenBitmask::new(37);
    assert_eq!(bm.as_words().len(), 2);
    bm.fill_all();
    assert_eq!(bm.as_words()[0], -1);
    assert_eq!(bm.as_words()[1] as u32, (1u32 << 5) - 1);
    let t: usize = kani::any();
    kani::assume(t < 37);
    assert!(bm.is_set(t));
    bm.set(t, false);
    assert!(!bm.is_set(t));
    bm.clear();
    assert!(!bm.is_set(t));
}

/// Proves that `char_to_utf8` and `parse_next_utf8` form an exact canonical UTF-8
/// round-trip over ALL 1,112,064 valid Unicode scalar values (`0..=0x10FFFF` excluding
/// UTF-16 surrogates `0xD800..=0xDFFF`), and that `parse_next_utf8` never panics on
/// any arbitrary byte slice of length `0..=4`.
#[kani::proof]
#[kani::unwind(6)]
fn prove_support_encoding_utf8_roundtrip() {
    let cp: TCodepoint = kani::any();
    kani::assume((0..=0x10_FFFF).contains(&cp));
    kani::assume(!(0xD800..=0xDFFF).contains(&cp));

    let bytes = char_to_utf8(cp);
    let expected_len = if cp <= 0x7F {
        1
    } else if cp <= 0x7FF {
        2
    } else if cp <= 0xFFFF {
        3
    } else {
        4
    };
    assert_eq!(bytes.len(), expected_len);
    assert!(std::str::from_utf8(&bytes).is_ok());

    let (decoded, consumed) = parse_next_utf8(&bytes);
    assert_eq!(decoded, cp);
    assert_eq!(consumed as usize, bytes.len());

    // Arbitrary byte slice panic-freedom & consumed-length bound.
    let raw: [u8; 4] = kani::any();
    let len: usize = kani::any();
    kani::assume(len <= 4);
    let (out_cp, out_n) = parse_next_utf8(&raw[..len]);
    if out_cp == char_handling_error::INVALID_UTF8 {
        assert_eq!(out_n, 0);
    } else {
        assert!(out_n >= 1 && (out_n as usize) <= len);
    }
}

/// Proves that `byte_to_latin1` / `latin1_to_bytes` round-trip all NUL-free bytes,
/// that `latin1_to_bytes` never panics on arbitrary 2-byte inputs, and that
/// `hex_char_to_int` matches ASCII hex classification on all 256 byte values.
#[kani::proof]
#[kani::unwind(4)]
fn prove_support_encoding_latin1_and_hex() {
    let raw: [u8; 2] = kani::any();
    let _ = latin1_to_bytes(&raw);

    let b: u8 = kani::any();
    if b != 0 {
        let encoded = byte_to_latin1(&[b]);
        let decoded = latin1_to_bytes(&encoded).expect("encoded latin1 byte must decode");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0], b);
    }

    let c: u8 = kani::any();
    let hex = hex_char_to_int(c);
    if c.is_ascii_hexdigit() {
        assert!((0..=15).contains(&hex));
    } else {
        assert_eq!(hex, -1);
    }
}

/// Proves that `intset_union` preserves strict ascending order, exact set-union
/// membership for any symbolic probe `x: i32`, and exact element preservation for
/// every strictly ordered `(a0, b0)` pair (`a0 < b0`).
#[kani::proof]
#[kani::solver(minisat)]
#[kani::unwind(2)]
fn prove_support_int_set_union_algebra() {
    let a0: i32 = kani::any();
    let b0: i32 = kani::any();
    kani::assume(a0 < b0);
    let probe: i32 = kani::any();

    let mut union = vec![a0];
    intset_union(&mut union, &[b0]);
    let found = union[0] == probe || union[1] == probe;
    assert!(
        union.len() == 2
            && union[0] == a0
            && union[1] == b0
            && union[0] < union[1]
            && found == (probe == a0 || probe == b0)
    );
}

/// Proves that `intset_union` collapses duplicate elements (`{x} U {x} == {x}`)
/// for ALL `2^32` arbitrary symbolic `x: i32`.
#[kani::proof]
#[kani::solver(minisat)]
#[kani::unwind(2)]
fn prove_support_int_set_union_dedup() {
    let x: i32 = kani::any();
    let mut union = vec![x];
    intset_union(&mut union, &[x]);
    assert!(union.len() == 1 && union[0] == x);
}

/// Proves that `intset_intersection` preserves strict ascending order and exact
/// set-intersection membership on strictly sorted non-sentinel inputs, and honors the
/// `[-1]` universal-set sentinel.
#[kani::proof]
#[kani::unwind(6)]
fn prove_support_int_set_intersection_algebra() {
    let a0: i32 = kani::any();
    let a1: i32 = kani::any();
    let a2: i32 = kani::any();
    kani::assume(a0 < a1 && a1 < a2);

    let b0: i32 = kani::any();
    let b1: i32 = kani::any();
    kani::assume(b0 < b1);

    let probe: i32 = kani::any();

    let mut inter = vec![a0, a1, a2];
    intset_intersection(&mut inter, &[b0, b1]);
    for i in 0..inter.len().saturating_sub(1) {
        assert!(inter[i] < inter[i + 1]);
    }
    let in_lhs = probe == a0 || probe == a1 || probe == a2;
    let in_rhs = probe == b0 || probe == b1;
    assert_eq!(inter.contains(&probe), in_lhs && in_rhs);

    // Universal-set sentinel `[-1]` yields `rhs` verbatim.
    let mut univ = vec![-1];
    intset_intersection(&mut univ, &[b0, b1]);
    assert_eq!(univ.len(), 2);
    assert_eq!(univ[0], b0);
    assert_eq!(univ[1], b1);
}

/// Proves that `codepoint_to_packed_utf8` is strictly monotonic and maps every valid
/// Unicode scalar value (`0..=0x10FFFF` excluding UTF-16 surrogates) into canonical
/// non-surrogate RFC 3629 packed UTF-8 intervals.
#[kani::proof]
fn prove_char_range_codepoint_packing_canonical() {
    let cp1: u32 = kani::any();
    let cp2: u32 = kani::any();
    kani::assume(cp1 <= 0x10_FFFF && !(0xD800..=0xDFFF).contains(&cp1));
    kani::assume(cp2 <= 0x10_FFFF && !(0xD800..=0xDFFF).contains(&cp2));

    let p1 = codepoint_to_packed_utf8(cp1);
    let p2 = codepoint_to_packed_utf8(cp2);
    if cp1 < cp2 {
        assert!(p1 < p2);
    }
    if cp1 <= 0x7F {
        assert!(p1 <= MAX_1B);
    } else if cp1 <= 0x7FF {
        assert!((MIN_2B..=MAX_2B).contains(&p1));
    } else if cp1 <= 0xFFFF {
        assert!((MIN_3B..=MAX_3B).contains(&p1));
        assert!(!(0xED_A080..=0xED_BFBF).contains(&p1));
    } else {
        assert!((MIN_4B..=MAX_4B).contains(&p1));
    }
}

/// Proves that the real 1B+2B FSM built by `add_character_range(0, MAX_2B)` accepts
/// a 1-byte `[b0]` or 2-byte `[b0, b1]` sequence **if and only if** it is canonical
/// RFC 3629 UTF-8 (strictly rejecting all overlong 2-byte sequences `0xC0..=0xC1`).
#[kani::proof]
#[kani::solver(z3)]
#[kani::unwind(6)]
fn prove_char_range_canonical_utf8_1b_2b() {
    let mut edges = Vec::with_capacity(4);
    edges.push(Vec::with_capacity(4));
    edges.push(Vec::new());
    let mut ends = Vec::with_capacity(4);
    ends.push(false);
    ends.push(true);
    let mut fsm = FsmWithStartEnd::new(
        crate::fsm::Fsm::from_edges(edges, Vec::new()),
        0,
        ends,
        false,
    );
    add_character_range(&mut fsm, 0, 1, 0, MAX_2B);

    // Concrete state count: start(0), end(1), and intermediate 2B state(2).
    assert_eq!(fsm.num_states(), 3);
    assert_eq!(fsm.fsm().edges(0).len(), 2);
    assert!(fsm.fsm().edges(1).is_empty());
    assert_eq!(fsm.fsm().edges(2).len(), 1);

    let e_1b = fsm.fsm().edges(0)[0];
    let e_2b_lead = fsm.fsm().edges(0)[1];
    let e_2b_cont = fsm.fsm().edges(2)[0];
    assert_eq!(e_1b.target as usize, 1);
    assert_eq!(e_2b_lead.target as usize, 2);
    assert_eq!(e_2b_cont.target as usize, 1);

    let b0: u8 = kani::any();
    let b1: u8 = kani::any();
    let acc_1b =
        e_1b.is_char_range() && i32::from(e_1b.min) <= i32::from(b0) && i32::from(b0) <= e_1b.max;
    let acc_2b = e_2b_lead.is_char_range()
        && i32::from(e_2b_lead.min) <= i32::from(b0)
        && i32::from(b0) <= e_2b_lead.max
        && e_2b_cont.is_char_range()
        && i32::from(e_2b_cont.min) <= i32::from(b1)
        && i32::from(b1) <= e_2b_cont.max;

    assert_eq!(acc_1b, b0 <= 0x7F);
    assert_eq!(
        acc_2b,
        (0xC2..=0xDF).contains(&b0) && (0x80..=0xBF).contains(&b1)
    );
}

/// Proves that the real 3-byte surrogate-boundary FSM built by
/// `add_character_range(0xED_9F80, 0xED_BFBF)` (covering `U+D7C0..=U+DFFF`, crossing
/// the `U+D7FF -> U+D800` UTF-16 surrogate cliff) strictly rejects EVERY UTF-16
/// surrogate (`0xED 0xA0..=0xBF 0x80..=0xBF`) and accepts `[b0, b1, b2]` iff it is
/// a valid scalar in `U+D7C0..=U+D7FF`.
#[kani::proof]
#[kani::solver(z3)]
#[kani::unwind(6)]
fn prove_char_range_canonical_utf8_3b_lower_surrogate() {
    let mut edges = Vec::with_capacity(6);
    edges.push(Vec::with_capacity(2));
    edges.push(Vec::new());
    let mut ends = Vec::with_capacity(6);
    ends.push(false);
    ends.push(true);
    let mut fsm = FsmWithStartEnd::new(
        crate::fsm::Fsm::from_edges(edges, Vec::new()),
        0,
        ends,
        false,
    );
    // U+D7C0 = 0xED9F80 ..= U+DFFF = 0xEDBFBF (ends across entire surrogate hole).
    add_character_range(&mut fsm, 0, 1, 0xED_9F80, 0xED_BFBF);

    let b0: u8 = kani::any();
    let b1: u8 = kani::any();
    let b2: u8 = kani::any();

    let e0 = fsm.fsm().edges(0)[0];
    let e1 = fsm.fsm().edges(2)[0];
    let e2 = fsm.fsm().edges(3)[0];
    let accepted = e0.is_char_range()
        && i32::from(e0.min) <= i32::from(b0)
        && i32::from(b0) <= e0.max
        && e1.is_char_range()
        && i32::from(e1.min) <= i32::from(b1)
        && i32::from(b1) <= e1.max
        && e2.is_char_range()
        && i32::from(e2.min) <= i32::from(b2)
        && i32::from(b2) <= e2.max
        && e2.target as usize == 1;

    let expected = b0 == 0xED && b1 == 0x9F && (0x80..=0xBF).contains(&b2);
    let surrogate = b0 == 0xED && (0xA0..=0xBF).contains(&b1);
    assert!(
        fsm.num_states() == 4
            && fsm.fsm().edges(0).len() == 1
            && e0.target == 2
            && e1.target == 3
            && accepted == expected
            && (!surrogate || !accepted)
    );
}

/// Proves that the real 3-byte surrogate-boundary FSM built by
/// `add_character_range(0xED_A080, 0xEE_80BF)` (covering `U+D800..=U+E03F`, crossing
/// the `U+DFFF -> U+E000` UTF-16 surrogate cliff) strictly rejects EVERY UTF-16
/// surrogate (`0xED 0xA0..=0xBF 0x80..=0xBF`) and accepts `[b0, b1, b2]` iff it is
/// a valid scalar in `U+E000..=U+E03F`.
#[kani::proof]
#[kani::solver(z3)]
#[kani::unwind(6)]
fn prove_char_range_canonical_utf8_3b_upper_surrogate() {
    let mut edges = Vec::with_capacity(6);
    edges.push(Vec::with_capacity(2));
    edges.push(Vec::new());
    let mut ends = Vec::with_capacity(6);
    ends.push(false);
    ends.push(true);
    let mut fsm = FsmWithStartEnd::new(
        crate::fsm::Fsm::from_edges(edges, Vec::new()),
        0,
        ends,
        false,
    );
    // U+D800 = 0xEDA080 ..= U+E03F = 0xEE80BF (starts across entire surrogate hole).
    add_character_range(&mut fsm, 0, 1, 0xED_A080, 0xEE_80BF);

    let b0: u8 = kani::any();
    let b1: u8 = kani::any();
    let b2: u8 = kani::any();

    let e0 = fsm.fsm().edges(0)[0];
    let e1 = fsm.fsm().edges(2)[0];
    let e2 = fsm.fsm().edges(3)[0];
    let accepted = e0.is_char_range()
        && i32::from(e0.min) <= i32::from(b0)
        && i32::from(b0) <= e0.max
        && e1.is_char_range()
        && i32::from(e1.min) <= i32::from(b1)
        && i32::from(b1) <= e1.max
        && e2.is_char_range()
        && i32::from(e2.min) <= i32::from(b2)
        && i32::from(b2) <= e2.max
        && e2.target as usize == 1;

    let expected = b0 == 0xEE && b1 == 0x80 && (0x80..=0xBF).contains(&b2);
    let surrogate = b0 == 0xED && (0xA0..=0xBF).contains(&b1);
    assert!(
        fsm.num_states() == 4
            && fsm.fsm().edges(0).len() == 1
            && e0.target == 2
            && e1.target == 3
            && accepted == expected
            && (!surrogate || !accepted)
    );
}

/// Proves that `crate::schema::generate_range_regex` is panic-free and overflow-free
/// on extreme `i64::MIN` / `i64::MAX` inverted boundaries and unbounded `(None, None)`.
#[kani::proof]
#[kani::unwind(9)]
fn prove_range_regex_i64_extremes_panic_free() {
    let r_unbounded = generate_range_regex(None, None);
    let r_inv_ext = generate_range_regex(Some(i64::MAX), Some(i64::MIN));
    let r_inv_min = generate_range_regex(Some(i64::MIN + 1), Some(i64::MIN));
    let r_inv_max = generate_range_regex(Some(i64::MAX), Some(i64::MAX - 1));
    let r_inv_zero_min = generate_range_regex(Some(0), Some(i64::MIN));
    let r_inv_max_zero = generate_range_regex(Some(i64::MAX), Some(0));

    assert!(r_unbounded.as_bytes() == b"^-?\\d+$");
    assert!(r_inv_ext.as_bytes() == b"^()$");
    assert!(r_inv_min.as_bytes() == b"^()$");
    assert!(r_inv_max.as_bytes() == b"^()$");
    assert!(r_inv_zero_min.as_bytes() == b"^()$");
    assert!(r_inv_max_zero.as_bytes() == b"^()$");
}
