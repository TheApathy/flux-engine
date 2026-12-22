// SPDX-License-Identifier: AGPL-3.0-only
//
// Tests for the regex converter — ported from xgrammar's
// `tests/python/test_regex_converter.py` plus extra Rust-side
// coverage of error paths.

use super::*;

/// Convenience: convert and unwrap the `root ::= …\n` form.
fn ebnf(regex: &str) -> String {
    regex_to_ebnf(regex, true).expect("regex should convert")
}

/// Convenience: the rule-body-only form.
fn body(regex: &str) -> String {
    regex_to_ebnf(regex, false).expect("regex should convert")
}

// ---- basic literals --------------------------------------------------

#[test]
fn basic_literal() {
    assert_eq!(ebnf("123"), "root ::= \"1\" \"2\" \"3\"\n");
}

#[test]
fn body_without_rule_name() {
    assert_eq!(body("123"), "\"1\" \"2\" \"3\"");
}

#[test]
fn unicode_literals() {
    // ww我😁  ->  "w" "w" "我" "\U0001f601"
    assert_eq!(
        ebnf("ww我😁"),
        "root ::= \"w\" \"w\" \"\\u6211\" \"\\U0001f601\"\n"
    );
}

// ---- escapes ---------------------------------------------------------

#[test]
fn escape_special_chars() {
    let regex = r"\^\$\.\*\+\?\\\(\)\[\]\{\}\|\/";
    let expected = "root ::= \"^\" \"$\" \".\" \"*\" \"+\" \"\\?\" \"\\\\\" \"(\" \")\" \"[\" \"]\" \
         \"{\" \"}\" \"|\" \"/\"\n";
    assert_eq!(ebnf(regex), expected);
}

#[test]
fn escape_c_style() {
    // \"\'\a\f\n\r\t\v\0\e
    let regex = "\\\"\\'\\a\\f\\n\\r\\t\\v\\0\\e";
    let expected = "root ::= \"\\\"\" \"\\'\" \"\\a\" \"\\f\" \"\\n\" \"\\r\" \"\\t\" \"\\v\" \"\\0\" \"\\e\"\n";
    assert_eq!(ebnf(regex), expected);
}

#[test]
fn escape_unicode_hex_control() {
    // \u{20BB7}̀\x1F\cJ
    let regex = r"\u{20BB7}̀\x1F\cJ";
    let expected = "root ::= \"\\U00020bb7\" \"\\u0300\" \"\\x1f\" \"\\n\"\n";
    assert_eq!(ebnf(regex), expected);
}

#[test]
fn escape_char_class_with_escapes() {
    // [\r\n\$\u0010-\u006F\]\--]+
    let regex = r"[\r\n\$\u0010-\u006F\]\--]+";
    let expected = "root ::= [\\r\\n$\\x10-o\\]\\--]+\n";
    assert_eq!(ebnf(regex), expected);
}

// ---- escaped character classes ---------------------------------------

#[test]
fn escaped_char_classes() {
    // \w\w\W\d\D\s\S
    let regex = r"\w\w\W\d\D\s\S";
    let expected = "root ::= [a-zA-Z0-9_] [a-zA-Z0-9_] [^a-zA-Z0-9_] [0-9] [^0-9] \
         [\\f\\n\\r\\t\\v\\u0020\\u00a0] [^\\f\\n\\r\\t\\v\\u0020\\u00a0]\n";
    assert_eq!(ebnf(regex), expected);
}

#[test]
fn escaped_caret_in_char_class_stays_literal() {
    // [\^a] must escape `^` so EBNF does not negate the character class.
    assert_eq!(ebnf(r"[\^a]"), "root ::= [\\^a]\n");
}

#[test]
fn unrecognized_non_ascii_escape_preserves_codepoint() {
    let out = RegexConverter::new(r"\é").unwrap().convert().unwrap();
    assert_eq!(out.ebnf, "\"\\xe9\"");
    assert_eq!(out.warnings.len(), 1);
}

#[test]
fn embedded_nul_in_regex_is_not_truncated() {
    assert_eq!(ebnf("a\0b"), "root ::= \"a\" \"\\0\" \"b\"\n");
}

// ---- character class -------------------------------------------------

#[test]
fn char_class_with_ranges_and_dash() {
    let regex = r"[-a-zA-Z+--]+";
    assert_eq!(ebnf(regex), "root ::= [-a-zA-Z+--]+\n");
}

#[test]
fn empty_char_class_is_error() {
    let e = regex_to_ebnf("[]", true).unwrap_err();
    assert!(e.message.contains("Empty character class is not allowed"));
}

#[test]
fn unclosed_char_class_is_error() {
    let e = regex_to_ebnf("[abc", true).unwrap_err();
    assert!(e.message.contains("Unclosed '['"));
}

// ---- anchors ---------------------------------------------------------

#[test]
fn anchors_are_stripped() {
    assert_eq!(ebnf("^abc$"), "root ::= \"a\" \"b\" \"c\"\n");
}

#[test]
fn stray_anchor_warns_but_succeeds() {
    let out = RegexConverter::new("a^b").unwrap().convert().unwrap();
    assert_eq!(out.ebnf, "\"a\" \"b\"");
    assert_eq!(out.warnings.len(), 1);
    assert!(out.warnings[0].contains("'^' should be at the start"));
}

#[test]
fn stray_dollar_warns() {
    let out = RegexConverter::new("a$b").unwrap().convert().unwrap();
    assert_eq!(out.warnings.len(), 1);
    assert!(out.warnings[0].contains("'$' should be at the end"));
}

// ---- alternation -----------------------------------------------------

#[test]
fn disjunction_with_group() {
    let regex = r"abc|de(f|g)";
    assert_eq!(
        ebnf(regex),
        "root ::= \"a\" \"b\" \"c\" | \"d\" \"e\" ( \"f\" | \"g\" )\n"
    );
}

#[test]
fn spaces_are_literal() {
    let regex = r" abc | df | g ";
    let expected =
        "root ::= \" \" \"a\" \"b\" \"c\" \" \" | \" \" \"d\" \"f\" \" \" | \" \" \"g\" \" \"\n";
    assert_eq!(ebnf(regex), expected);
}

// ---- quantifiers -----------------------------------------------------

#[test]
fn quantifiers_basic() {
    let regex = r"(a|b)?[a-z]+(abc)*";
    let expected = "root ::= ( \"a\" | \"b\" )? [a-z]+ ( \"a\" \"b\" \"c\" )*\n";
    assert_eq!(ebnf(regex), expected);
}

#[test]
fn repetition_range_exact() {
    assert_eq!(ebnf("a{3}"), "root ::= \"a\"{3}\n");
}

#[test]
fn repetition_range_open() {
    assert_eq!(ebnf("a{2,}"), "root ::= \"a\"{2,}\n");
}

#[test]
fn repetition_range_closed() {
    assert_eq!(ebnf("a{1,3}"), "root ::= \"a\"{1,3}\n");
}

#[test]
fn non_greedy_modifiers_dropped() {
    // a{1,3}? -> "a"{1,3}
    assert_eq!(ebnf("a{1,3}?"), "root ::= \"a\"{1,3}\n");
    assert_eq!(ebnf("a+?"), "root ::= \"a\"+\n");
    assert_eq!(ebnf("a*?"), "root ::= \"a\"*\n");
    assert_eq!(ebnf("a??"), "root ::= \"a\"?\n");
}

#[test]
fn consecutive_quantifiers_rejected() {
    for regex in ["a{1,3}?{1,3}", "a???", "a++", "a+?{1,3}", "a*+"] {
        let e = regex_to_ebnf(regex, true).unwrap_err();
        assert!(
            e.message
                .contains("Two consecutive repetition modifiers are not allowed"),
            "regex {regex:?} should be rejected"
        );
    }
}

#[test]
fn invalid_repetition_count() {
    for regex in ["a{}", "a{,3}", "a{1,", "a{1,x}", "a{1x}"] {
        let e = regex_to_ebnf(regex, true).unwrap_err();
        assert!(
            e.message.contains("Invalid repetition count") || e.message.contains("repetition"),
            "regex {regex:?} should be rejected, got {e}"
        );
    }
}

// ---- the dot ---------------------------------------------------------

#[test]
fn dot_matches_anything() {
    let regex = r".+a.+";
    let expected = "root ::= [\\u0000-\\U0010FFFF]+ \"a\" [\\u0000-\\U0010FFFF]+\n";
    assert_eq!(ebnf(regex), expected);
}

#[test]
fn hex_escape_consumes_strictly_two_digits() {
    // `\x41a` is ASCII 'A' followed by literal 'a', never Cyrillic U+041A.
    assert_eq!(ebnf(r"^\x41a$"), "root ::= \"A\" \"a\"\n");
    // `[\x20a-z]` is space plus a-z, never inverted range `[\u020a-z]`.
    assert!(regex_to_grammar(r"[\x20a-z]").is_ok());
    assert!(regex_to_ebnf(r"\xzz", true).is_err());
}

#[test]
fn brace_unicode_rejects_out_of_range_and_surrogates() {
    assert!(regex_to_ebnf(r"\u{110000}", true).is_err());
    assert!(regex_to_ebnf(r"\u{FFFFFF}", true).is_err());
    assert!(regex_to_ebnf(r"\u{D800}", true).is_err());
    assert!(regex_to_ebnf(r"\u{DFFF}", true).is_err());
    assert!(regex_to_ebnf(r"\u{10FFFF}", true).is_ok());
}

#[test]
fn escape_heavy_regex_scales_linearly() {
    let pat = r"\a".repeat(20_000);
    let t0 = std::time::Instant::now();
    let out = regex_to_ebnf(&pat, false).expect("escape-heavy regex converts");
    assert!(!out.is_empty());
    assert!(
        t0.elapsed().as_secs_f64() < 2.0,
        "escape conversion took {:?} (expected linear time)",
        t0.elapsed()
    );
}
