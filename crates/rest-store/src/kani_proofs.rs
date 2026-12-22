// SPDX-License-Identifier: AGPL-3.0-only

//! Workspace-native AWS Kani real-MIR formal verification harnesses for `rest-store`.
//!
//! Every `#[kani::proof]` harness directly invokes the verbatim compiled production
//! functions in `crate::*` (zero shadow-model duplication):
//! - `crate::format::{StoreHeader, align_up_checked}` checked mmap layout & wire encoding
//! - `crate::sa::prefix_range` (covering internal `cmp_prefix` on unvalidated starts)
//! - `crate::trie::DraftTree::longest_accepted_path`
//! - `crate::sam::SuffixAutomaton` exact substring-match equivalence against brute force

use crate::format::{
    ALIGN, CACHE_FORMAT_VERSION, HEADER_BYTES, MAGIC, StoreHeader, align_up_checked,
};
use crate::sa::prefix_range;
use crate::sam::SuffixAutomaton;
use crate::trie::{DraftNode, DraftTree};

/// Proves that `align_up_checked` and `StoreHeader`'s checked offset/size calculations
/// (`sa_offset_checked`, `docs_offset_checked`, `total_bytes_checked`) never panic or
/// overflow for any symbolic `u64` token/doc counts, and whenever `total_bytes_checked`
/// returns `Some(total)`, all sections are `ALIGN`-aligned, strictly non-overlapping,
/// and fit within `isize::MAX`.
#[kani::proof]
fn prove_format_header_checked_offsets() {
    let n: usize = kani::any();
    if let Some(aligned) = align_up_checked(n) {
        assert!(aligned >= n);
        assert_eq!(aligned % ALIGN, 0);
        assert!(aligned - n < ALIGN);
    } else {
        assert!(n > usize::MAX - (ALIGN - 1));
    }

    let hdr = StoreHeader {
        format_version: CACHE_FORMAT_VERSION,
        tokenizer_fp: kani::any(),
        n_tokens: kani::any(),
        n_docs: kani::any(),
        sep_token: kani::any(),
        built_unix: kani::any(),
    };

    let sa_opt = hdr.sa_offset_checked();
    let docs_opt = hdr.docs_offset_checked();
    let total_opt = hdr.total_bytes_checked();

    if let Some(total) = total_opt {
        let sa_off = sa_opt.expect("total_bytes_checked implies sa_offset_checked");
        let docs_off = docs_opt.expect("total_bytes_checked implies docs_offset_checked");

        assert_eq!(hdr.tokens_offset(), HEADER_BYTES);
        assert_eq!(hdr.tokens_offset() % ALIGN, 0);
        assert_eq!(sa_off % ALIGN, 0);
        assert_eq!(docs_off % ALIGN, 0);
        assert_eq!(total % ALIGN, 0);

        let n_tokens = hdr.n_tokens as usize;
        let n_docs = hdr.n_docs as usize;
        let tokens_bytes = n_tokens.checked_mul(4).expect("tokens bytes fit usize");
        let docs_bytes = n_docs
            .checked_add(1)
            .and_then(|d| d.checked_mul(8))
            .expect("docs bytes fit usize");

        assert!(hdr.tokens_offset() + tokens_bytes <= sa_off);
        assert!(sa_off + tokens_bytes <= docs_off);
        assert!(docs_off + docs_bytes <= total);
        assert!(total <= isize::MAX as usize);
    }
}

/// Proves that `StoreHeader::encode` emits exact little-endian header fields, zero
/// reserved flags, and consistent derived offsets for every valid header (`n_tokens <= u32::MAX`
/// and non-overflowing `total_bytes_checked`).
#[kani::proof]
#[kani::unwind(10)]
fn prove_format_header_encode_wire_invariants() {
    let hdr = StoreHeader {
        format_version: CACHE_FORMAT_VERSION,
        tokenizer_fp: kani::any(),
        n_tokens: kani::any(),
        n_docs: kani::any(),
        sep_token: kani::any(),
        built_unix: kani::any(),
    };
    kani::assume(hdr.n_tokens <= u64::from(u32::MAX));
    kani::assume(hdr.total_bytes_checked().is_some());

    let buf = hdr.encode();
    assert_eq!(buf.len(), HEADER_BYTES);
    assert_eq!(&buf[0..8], &MAGIC);
    assert_eq!(
        u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        CACHE_FORMAT_VERSION
    );
    assert_eq!(u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]), 0);
    assert_eq!(
        u64::from_le_bytes([
            buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23]
        ]),
        hdr.tokenizer_fp
    );
    assert_eq!(
        u64::from_le_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31]
        ]),
        hdr.n_tokens
    );
    assert_eq!(
        u64::from_le_bytes([
            buf[32], buf[33], buf[34], buf[35], buf[36], buf[37], buf[38], buf[39]
        ]),
        hdr.n_docs
    );
    assert_eq!(
        u64::from_le_bytes([
            buf[48], buf[49], buf[50], buf[51], buf[52], buf[53], buf[54], buf[55]
        ]),
        hdr.tokens_offset() as u64
    );
    assert_eq!(
        u64::from_le_bytes([
            buf[56], buf[57], buf[58], buf[59], buf[60], buf[61], buf[62], buf[63]
        ]),
        hdr.sa_offset() as u64
    );
    assert_eq!(
        u64::from_le_bytes([
            buf[64], buf[65], buf[66], buf[67], buf[68], buf[69], buf[70], buf[71]
        ]),
        hdr.docs_offset() as u64
    );
}

/// Proves that `crate::sa::prefix_range` (which directly executes internal `cmp_prefix`)
/// is 100% panic-free and bounds-safe even when given completely unvalidated / corrupt
/// suffix-array start positions (including `start > tokens.len()` and `u32::MAX`),
/// always returning a valid sub-range `0..=sa.len()`.
#[kani::proof]
#[kani::unwind(5)]
fn prove_sa_cmp_prefix_unvalidated_start_panic_free() {
    let tok_arr: [u32; 2] = kani::any();
    let tok_len: usize = kani::any();
    kani::assume(tok_len <= 2);

    let sa_arr: [u32; 3] = kani::any();
    let sa_len: usize = kani::any();
    kani::assume(sa_len <= 3);

    let pat_arr: [u32; 2] = kani::any();
    let pat_len: usize = kani::any();
    kani::assume(pat_len <= 2);

    let tokens = &tok_arr[..tok_len];
    let sa = &sa_arr[..sa_len];
    let pat = &pat_arr[..pat_len];

    let range = prefix_range(tokens, sa, pat);
    assert!(range.start <= range.end);
    assert!(range.end <= sa.len());
    if tokens.is_empty() || pat.is_empty() || sa.is_empty() {
        assert!(range.is_empty());
    }
}

/// Proves that `DraftTree::longest_accepted_path` never panics, underflows (`d - 1`),
/// or reads out of bounds on any symbolic `DraftTree` — including adversarial nodes with
/// `depth == 0`, `depth == u16::MAX`, `parent == i32::MIN`, or out-of-bounds positive
/// `parent` — and always returns a length `<= actual.len()`.
#[kani::proof]
#[kani::unwind(6)]
fn prove_trie_longest_accepted_path_depth_safe() {
    let n0 = DraftNode {
        token: kani::any(),
        parent: kani::any(),
        count: kani::any(),
        depth: kani::any(),
    };
    let n1 = DraftNode {
        token: kani::any(),
        parent: kani::any(),
        count: kani::any(),
        depth: kani::any(),
    };
    let n2 = DraftNode {
        token: kani::any(),
        parent: kani::any(),
        count: kani::any(),
        depth: kani::any(),
    };
    let all_zero_depth = n0.depth == 0 && n1.depth == 0 && n2.depth == 0;

    let actual_arr: [u32; 3] = kani::any();
    let actual_len: usize = kani::any();
    kani::assume(actual_len <= 3);
    let actual = &actual_arr[..actual_len];

    let tree = DraftTree {
        nodes: vec![n0, n1, n2],
        match_len: kani::any(),
        occurrences: kani::any(),
    };

    let accepted = tree.longest_accepted_path(actual);
    assert!(accepted <= actual.len());
    if all_zero_depth {
        assert_eq!(accepted, 0);
    }
}

/// Sound bounded-shift equivalent of `Vec::<T, A>::insert` used only under Kani to
/// avoid `ptr::copy` (`memmove`) triggering CBMC 6.11's SMT2 `map::at` / `boolbvt`
/// dynamic-array blowup on nested `Vec<State>` (`State::next: Vec<(u32, u32)>`).
/// Preserves exact `Vec::insert` semantics (asserting `idx <= len`, never `assume!`).
#[allow(dead_code)]
fn kani_vec_insert<T, A: std::alloc::Allocator>(v: &mut Vec<T, A>, idx: usize, elem: T) {
    let n = v.len();
    assert!(idx <= n, "insertion index out of bounds");
    v.push(elem);
    let mut k = n;
    while k > idx {
        v.swap(k - 1, k);
        k -= 1;
    }
}

/// Proves that verbatim `SuffixAutomaton` (`new`, `push`, `peek`, `match_len`, `match_end`)
/// matches brute-force longest-earlier-suffix search across ALL `2^64` arbitrary symbolic
/// `(t0, probe)` token pairs (`u32 x u32`), preserving the anti-self-match ordering invariant
/// and non-mutating `peek`.
#[kani::proof]
#[kani::solver(minisat)]
#[kani::stub(std::vec::Vec::insert, kani_vec_insert)]
#[kani::unwind(1)]
fn prove_sam_matches_bruteforce_bounded() {
    let t0: u32 = kani::any();
    let probe: u32 = kani::any();

    let mut sam = SuffixAutomaton::new();
    assert!(sam.is_empty() && sam.match_len() == 0 && sam.match_end().is_none());

    // Step 1: single token can never match itself (`push` advances before `extend`).
    sam.push(t0);
    assert!(sam.len() == 1 && sam.match_len() == 0 && sam.match_end().is_none());

    // Step 2: universally quantified non-mutating `peek(probe)` over all `2^32` tokens.
    let before_len = sam.len();
    let before_mlen = sam.match_len();
    let before_mend = sam.match_end();
    let (peek_len, peek_end) = sam.peek(probe);
    assert!(
        sam.len() == before_len && sam.match_len() == before_mlen && sam.match_end() == before_mend
    );

    let want = usize::from(probe == t0);
    assert!(peek_len == want && peek_end == want);
    std::mem::forget(sam);
}

/// Proves `SuffixAutomaton::new()` / `extend_from_slice(&[])` / `peek(probe)` invariants
/// over all `2^32` symbolic probe tokens.
#[kani::proof]
#[kani::unwind(3)]
fn prove_sam_empty_peek_and_heap_invariants() {
    let probe: u32 = kani::any();
    let mut sam = SuffixAutomaton::new();
    assert!(sam.is_empty() && sam.len() == 0);
    assert!(sam.match_len() == 0 && sam.match_end().is_none());
    sam.extend_from_slice(&[]);
    assert!(sam.is_empty());
    let (peek_len, peek_end) = sam.peek(probe);
    assert!(peek_len == 0 && peek_end == 0);
    assert!(sam.heap_bytes() > 0);
}
