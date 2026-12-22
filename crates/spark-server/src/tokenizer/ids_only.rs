// SPDX-License-Identifier: AGPL-3.0-only

//! IDs-only and multi-core parallel tokenizer encoding.
//!
//! `Tokenizer::encode(text, false)` builds the full `Encoding`: token IDs plus
//! a `String` and char-offset span per output token. Server callers only read
//! `encoding.get_ids()`, so `Tokenizer::encode_fast(text, false)` computes the
//! exact same token IDs while skipping the per-token UTF-8 string and offset
//! allocations (~605 MiB peak host RSS saved on multi-megabyte prompts).
//!
//! For `>= 16 KiB` inputs on ByteLevel BPE tokenizers whose normalizer,
//! pre-tokenizer, and added-token table are provably concatenation-invariant at
//! ASCII `[A-Za-z]` + `' '` + `[A-Za-z]` boundaries (such as Qwen2.5/3/3.5/3.8,
//! Llama-3, GPT-2/4/4o, and DeepSeek), [`encode_ids`] splits the input at those
//! exact boundaries and encodes slices in parallel via `rayon`, eliminating
//! ~800 ms of single-core Oniguruma/BPE TTFT overhead at 128K context with
//! zero token-ID difference.

use std::sync::OnceLock;

use rayon::prelude::*;
use serde_json::Value;
use tokenizers::{Encoding, Tokenizer};

/// Default on: server encode paths only consume `Encoding::get_ids()`.
pub(super) const DEFAULT_IDS_ONLY: bool = true;

/// Env opt-out (`0` / `false` / `off`) for multi-core parallel chunked encoding.
const PARALLEL_ENCODE_ENV: &str = "ATLAS_TOKENIZER_PARALLEL_ENCODE";

/// Minimum input byte length (`16 KiB`, ~2.6K tokens) before parallel chunking engages.
const PARALLEL_MIN_BYTES: usize = 16 * 1024;

/// Target minimum slice size (`8 KiB`) when partitioning a large prompt across Rayon workers.
const PARALLEL_TARGET_CHUNK_BYTES: usize = 8 * 1024;

/// Upper bound on parallel slices per prompt (matches 20-core Grace CPU concurrency).
const PARALLEL_MAX_CHUNKS: usize = 20;

fn parallel_encode_env_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(PARALLEL_ENCODE_ENV).ok().is_none_or(|raw| {
            !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
    })
}

/// Cached startup proof that a [`Tokenizer`] is concatenation-invariant at
/// `[A-Za-z]` + `|` + `' '` + `[A-Za-z]` split points under `encode_fast(_, false)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ParallelEncode {
    supported: bool,
}

impl ParallelEncode {
    /// Inspect normalizer, pre-tokenizer, added-token flags, and live boundary
    /// canaries once at tokenizer load time. Any unsupported structure or canary
    /// mismatch cleanly disables parallel splitting.
    #[must_use]
    pub(super) fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let supported =
            check_structural_invariance(tokenizer) && check_canary_invariance(tokenizer);
        Self { supported }
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_supported(self) -> bool {
        self.supported
    }
}

#[inline]
fn is_alpha_space_alpha_at(bytes: &[u8], i: usize) -> bool {
    i >= 1
        && i + 1 < bytes.len()
        && bytes[i - 1].is_ascii_alphabetic()
        && bytes[i] == b' '
        && bytes[i + 1].is_ascii_alphabetic()
}

fn contains_alpha_space_alpha(bytes: &[u8]) -> bool {
    (1..bytes.len().saturating_sub(1)).any(|i| is_alpha_space_alpha_at(bytes, i))
}

/// True if an added token could span or alter matching at a `[A-Za-z] | ' ' [A-Za-z]`
/// parallel-encode split boundary:
/// - contains `[A-Za-z] [A-Za-z]` internally,
/// - ends with `[A-Za-z] ` (split falls between the trailing letter and space), or
/// - starts with ` [A-Za-z]` (boundary sits immediately before the leading space).
fn added_token_crosses_alpha_space_boundary(bytes: &[u8]) -> bool {
    if contains_alpha_space_alpha(bytes) {
        return true;
    }
    if bytes.len() >= 2
        && bytes[bytes.len() - 1] == b' '
        && bytes[bytes.len() - 2].is_ascii_alphabetic()
    {
        return true;
    }
    if bytes.len() >= 2 && bytes[0] == b' ' && bytes[1].is_ascii_alphabetic() {
        return true;
    }
    false
}

fn normalizer_is_split_invariant(norm: &Value) -> bool {
    match norm {
        Value::Null => true,
        Value::Object(map) => match map.get("type").and_then(Value::as_str) {
            // ASCII [A-Za-z] and ' ' (U+0020) have CCC=0 and zero canonical or
            // compatibility compositions across the boundary under NFC/NFKC.
            Some("NFC" | "NFKC") => true,
            Some("Sequence") => map
                .get("normalizers")
                .and_then(Value::as_array)
                .is_some_and(|items| items.iter().all(normalizer_is_split_invariant)),
            _ => false,
        },
        _ => false,
    }
}

fn byte_level_without_prefix_space(pt: &Value) -> bool {
    let Some(map) = pt.as_object() else {
        return false;
    };
    map.get("type").and_then(Value::as_str) == Some("ByteLevel")
        && map.get("add_prefix_space").and_then(Value::as_bool) == Some(false)
}

fn split_step_isolates_words(pt: &Value) -> bool {
    let Some(map) = pt.as_object() else {
        return false;
    };
    if map.get("type").and_then(Value::as_str) != Some("Split") {
        return false;
    }
    if map.get("invert").and_then(Value::as_bool) != Some(false) {
        return false;
    }
    if map.get("behavior").and_then(Value::as_str) != Some("Isolated") {
        return false;
    }
    let Some(regex) = map
        .get("pattern")
        .and_then(Value::as_object)
        .and_then(|p| p.get("Regex"))
        .and_then(Value::as_str)
    else {
        return false;
    };
    // Reject regexes containing lookbehind assertions; forward lookaheads such as
    // `\s+(?!\S)` are verified both structurally (left slice ends in ASCII `\S`,
    // right slice begins with `' '` + ASCII `\S`) and via live boundary canaries.
    !regex.contains("(?<=") && !regex.contains("(?<!")
}

fn pre_tokenizer_is_split_invariant(pt: &Value) -> bool {
    let Some(map) = pt.as_object() else {
        return false;
    };
    match map.get("type").and_then(Value::as_str) {
        Some("ByteLevel") => {
            byte_level_without_prefix_space(pt)
                && map.get("use_regex").and_then(Value::as_bool) == Some(true)
        }
        Some("Sequence") => {
            let Some(steps) = map.get("pretokenizers").and_then(Value::as_array) else {
                return false;
            };
            steps.len() == 2
                && split_step_isolates_words(&steps[0])
                && byte_level_without_prefix_space(&steps[1])
        }
        _ => false,
    }
}

fn check_structural_invariance(tokenizer: &Tokenizer) -> bool {
    for token in tokenizer.get_added_tokens_decoder().values() {
        if token.lstrip || token.rstrip || token.single_word {
            return false;
        }
        if added_token_crosses_alpha_space_boundary(token.content.as_bytes()) {
            return false;
        }
    }
    let Ok(norm_val) = serde_json::to_value(tokenizer.get_normalizer()) else {
        return false;
    };
    if !normalizer_is_split_invariant(&norm_val) {
        return false;
    }
    let Some(pre_tok) = tokenizer.get_pre_tokenizer() else {
        return false;
    };
    let Ok(pt_val) = serde_json::to_value(pre_tok) else {
        return false;
    };
    pre_tokenizer_is_split_invariant(&pt_val)
}

fn check_canary_invariance(tokenizer: &Tokenizer) -> bool {
    const CANARIES: &[(&str, &str)] = &[
        ("Hello world", " foo bar"),
        ("don't won't I'll", " we're they've it's"),
        ("café naïve 12345 resume", " alpha beta\ngamma\r\ndelta"),
        ("fn main() { let val = 42; return val", " andMore(1, 2); }"),
        ("<think>\nreasoning step one", " step two</think>\nanswer"),
        ("trailing   spaces\tand   words", " NextWordCAPS camelCase"),
        (
            "<|im_start|>user\nfirst segment",
            " second segment<|im_end|>\n",
        ),
    ];
    for &(left, right) in CANARIES {
        debug_assert!(
            left.as_bytes().last().is_some_and(u8::is_ascii_alphabetic)
                && right.as_bytes().first() == Some(&b' ')
                && right.as_bytes().get(1).is_some_and(u8::is_ascii_alphabetic),
            "canary boundary must satisfy [A-Za-z] | ' ' [A-Za-z]"
        );
        let joined = format!("{left}{right}");
        let (Ok(full), Ok(lhs), Ok(rhs)) = (
            tokenizer.encode_fast(joined.as_str(), false),
            tokenizer.encode_fast(left, false),
            tokenizer.encode_fast(right, false),
        ) else {
            return false;
        };
        if full.get_ids().len() != lhs.get_ids().len() + rhs.get_ids().len() {
            return false;
        }
        let lhs_len = lhs.get_ids().len();
        if &full.get_ids()[..lhs_len] != lhs.get_ids()
            || &full.get_ids()[lhs_len..] != rhs.get_ids()
        {
            return false;
        }
    }
    true
}

/// Partition `text` into at most `max_chunks` non-empty slices split strictly at
/// `[A-Za-z]` + `|` + `' '` + `[A-Za-z]` byte indices.
fn split_at_invariant_boundaries(text: &str, max_chunks: usize) -> Vec<&str> {
    let len = text.len();
    if max_chunks <= 1 || len < 4 {
        return vec![text];
    }
    let bytes = text.as_bytes();
    let mut chunks = Vec::with_capacity(max_chunks);
    let mut prev = 0usize;
    for chunk_idx in 1..max_chunks {
        let ideal = (len * chunk_idx) / max_chunks;
        let search_start = ideal.max(prev + 2);
        let search_limit = ((len * (chunk_idx + 1)) / max_chunks).min(len.saturating_sub(1));
        if search_start >= search_limit {
            continue;
        }
        if let Some(split_pos) =
            (search_start..search_limit).find(|&i| is_alpha_space_alpha_at(bytes, i))
        {
            chunks.push(&text[prev..split_pos]);
            prev = split_pos;
        }
    }
    chunks.push(&text[prev..]);
    chunks
}

#[cfg(test)]
pub(super) fn encode(
    tokenizer: &Tokenizer,
    text: &str,
    ids_only: bool,
) -> tokenizers::Result<Encoding> {
    if ids_only {
        tokenizer.encode_fast(text, false)
    } else {
        tokenizer.encode(text, false)
    }
}

/// Encode `text` into token IDs, using multi-core parallel slice encoding when
/// `ids_only`, `parallel.is_supported()`, and `text.len() >= PARALLEL_MIN_BYTES`.
pub(super) fn encode_ids(
    tokenizer: &Tokenizer,
    text: &str,
    ids_only: bool,
    parallel: ParallelEncode,
) -> tokenizers::Result<Vec<u32>> {
    if !ids_only {
        return Ok(tokenizer.encode(text, false)?.get_ids().to_vec());
    }
    if !parallel.is_supported() || text.len() < PARALLEL_MIN_BYTES || !parallel_encode_env_enabled()
    {
        return Ok(tokenizer.encode_fast(text, false)?.get_ids().to_vec());
    }
    let target_chunks = (text.len() / PARALLEL_TARGET_CHUNK_BYTES).clamp(2, PARALLEL_MAX_CHUNKS);
    let chunks = split_at_invariant_boundaries(text, target_chunks);
    if chunks.len() <= 1 {
        return Ok(tokenizer.encode_fast(text, false)?.get_ids().to_vec());
    }
    let encodings: Vec<Encoding> = chunks
        .par_iter()
        .map(|chunk| tokenizer.encode_fast(*chunk, false))
        .collect::<tokenizers::Result<Vec<_>>>()?;
    let total_ids: usize = encodings.iter().map(|enc| enc.get_ids().len()).sum();
    let mut ids = Vec::with_capacity(total_ids);
    for enc in &encodings {
        ids.extend_from_slice(enc.get_ids());
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tokenizers::AddedToken;
    use tokenizers::models::bpe::BPE;
    use tokenizers::normalizers::prepend::Prepend;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    fn byte_level_tokenizer(use_regex: bool) -> Tokenizer {
        let vocab: tokenizers::models::bpe::Vocab = ByteLevel::alphabet()
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id as u32))
            .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, use_regex)));
        tokenizer.with_decoder(Some(ByteLevel::default()));
        tokenizer
            .add_special_tokens([
                AddedToken::from("<|im_start|>", true),
                AddedToken::from("<|im_end|>", true),
            ])
            .unwrap();
        tokenizer
            .add_tokens([AddedToken::from("<think>", false)])
            .unwrap();
        tokenizer
    }

    #[test]
    fn ids_only_matches_full_encode_across_ascii_unicode_and_specials() {
        let tok = byte_level_tokenizer(false);
        let samples = [
            "",
            " ",
            "\n\n\t",
            "hello world 12345 !@#$%^&*()",
            "café — €100 — naïve résumé åäö",
            "日本語と한국어とالعربية🙂🚀🎉",
            "<|im_start|>user\nhello <think>\ncafé € 🙂<|im_end|>\n<|im_start|>assistant\n",
            &"long-prompt-segment-with-unicode-€-🙂-<think>-".repeat(512),
        ];

        for text in samples {
            let fast = encode(&tok, text, true).unwrap();
            let full = encode(&tok, text, false).unwrap();
            assert_eq!(fast.get_ids(), full.get_ids(), "mismatch on {text:?}");
            if !text.is_empty() {
                assert!(
                    fast.get_tokens().iter().all(String::is_empty),
                    "encode_fast must omit non-empty token strings"
                );
                assert!(
                    fast.get_offsets().iter().all(|&off| off == (0, 0)),
                    "encode_fast must omit char offsets"
                );
                assert!(
                    full.get_tokens().iter().any(|s| !s.is_empty()),
                    "full encode populates token strings"
                );
            }
        }
    }

    #[test]
    fn parallel_encode_matches_single_encode_and_rejects_unsafe_normalizers_or_tokens() {
        let tok = byte_level_tokenizer(true);
        let plan = ParallelEncode::from_tokenizer(&tok);
        assert!(
            plan.is_supported(),
            "ByteLevel(use_regex=true) must support parallel encode"
        );

        let body = concat!(
            "The quick brown fox jumps over 12,345 lazy dogs! ",
            "Contractions don't, we're, I'll, they've, it's, and camelCase NextWordCAPS. ",
            "Trailing spaces    before words\tand\r\nnewlines\n\ncafé naïve €100 🙂🚀 ",
            "<think>\nstep one and step two\n</think>\n"
        )
        .repeat(320);
        let prompt = format!("<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n");
        assert!(prompt.len() > 4 * PARALLEL_MIN_BYTES);

        let parallel_ids = encode_ids(&tok, &prompt, true, plan).unwrap();
        let single_ids = tok.encode_fast(prompt.as_str(), false).unwrap();
        assert_eq!(parallel_ids, single_ids.get_ids());

        // A Prepend normalizer alters chunk starts and must be rejected automatically.
        let mut prepend_tok = tok.clone();
        prepend_tok
            .with_normalizer(Some(Prepend::new(" ".to_string())))
            .expect("valid normalizer");
        let prepend_plan = ParallelEncode::from_tokenizer(&prepend_tok);
        assert!(!prepend_plan.is_supported());
        assert_eq!(
            encode_ids(&prepend_tok, &prompt, true, prepend_plan).unwrap(),
            prepend_tok
                .encode_fast(prompt.as_str(), false)
                .unwrap()
                .get_ids()
        );

        // An added token containing `[A-Za-z] [A-Za-z]` must also be rejected automatically.
        let mut multiword_tok = tok.clone();
        multiword_tok
            .add_tokens([AddedToken::from("alpha beta", false)])
            .unwrap();
        assert!(!ParallelEncode::from_tokenizer(&multiword_tok).is_supported());

        // An added token ending in `[A-Za-z] ` or starting with ` [A-Za-z]` must also
        // disable parallel splitting so added tokens cannot be sliced across boundaries.
        let mut trailing_space_tok = tok.clone();
        trailing_space_tok
            .add_tokens([AddedToken::from("alpha ", false)])
            .unwrap();
        assert!(!ParallelEncode::from_tokenizer(&trailing_space_tok).is_supported());

        let mut leading_space_tok = tok;
        leading_space_tok
            .add_tokens([AddedToken::from(" beta", false)])
            .unwrap();
        assert!(!ParallelEncode::from_tokenizer(&leading_space_tok).is_supported());
    }

    #[test]
    fn qwen38_checkpoint_parallel_encode_is_bit_exact_when_present() {
        let Some(raw_path) = std::env::var_os("FLUX_TEST_TOKENIZER_JSON") else {
            return;
        };
        let path = Path::new(&raw_path);
        if !path.exists() {
            return;
        }
        let tok = Tokenizer::from_file(path).unwrap();
        let plan = ParallelEncode::from_tokenizer(&tok);
        assert!(
            plan.is_supported(),
            "Qwen3.8 tokenizer must enable ParallelEncode"
        );

        let unit = concat!(
            "Section 42: On Grace Blackwell GB10, L2 cache residency across 24 MiB ",
            "requires pairing evict_last producers with evict_first consumers. ",
            "Don't let trailing   spaces\tor\r\ncode `fn run(x: usize) -> Result<Vec<u32>>` ",
            "or Unicode café résumé 日本語 🙂 drift by even a single token! "
        );
        let large = format!(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            unit.repeat(600)
        );
        assert!(large.len() > 120 * 1024);

        let single = tok.encode_fast(large.as_str(), false).unwrap();
        let parallel = encode_ids(&tok, &large, true, plan).unwrap();
        assert_eq!(
            parallel,
            single.get_ids(),
            "Qwen3.8 parallel encode must be 0-token-diff"
        );
    }
}
