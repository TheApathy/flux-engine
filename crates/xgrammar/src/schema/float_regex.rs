// SPDX-License-Identifier: AGPL-3.0-only
//
// Float range -> regex generation — port of
// `JSONSchemaConverter::{FormatFloat,GenerateFloatRangeRegex}` from
// `cpp/json_schema_converter.cc`.

use std::cmp::Ordering;

use super::range_regex::{generate_pos_ge_regex_str, generate_sub_range_regex_str};

/// Maximum integer-part digit width supported for float range bounds
/// (up to `9.99e29`, comfortably covering `> u64::MAX` bounds such as `1e20`).
const MAX_INT_DIGITS: usize = 30;
/// Maximum fractional precision supported for float range bounds (`1e-18`).
const MAX_FRAC_PRECISION: i32 = 18;

/// Format a double to at most `precision` fractional digits, trimming
/// trailing zeros. Port of `FormatFloat`.
#[cfg(test)]
fn format_float(value: f64, precision: i32) -> String {
    if value.is_finite()
        && value >= i64::MIN as f64
        && value < i64::MAX as f64
        && value == value.trunc()
    {
        return (value as i64).to_string();
    }
    let mut result = format!("{value:.*}", precision as usize);
    if let Some(dot) = result.find('.') {
        let trimmed_len = result.trim_end_matches('0').len();
        if trimmed_len > dot {
            result.truncate(trimmed_len);
        } else if trimmed_len == dot {
            result.truncate(dot);
        }
    }
    if result == "-0" {
        return "0".to_string();
    }
    result
}

/// Compare two canonical non-empty unsigned decimal strings (no leading zeros except `"0"`).
fn cmp_uint(a: &str, b: &str) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| a.cmp(b))
}

/// Add 1 to a canonical unsigned decimal string.
fn inc_uint(s: &str) -> String {
    let mut bytes = s.as_bytes().to_vec();
    for b in bytes.iter_mut().rev() {
        if *b < b'9' {
            *b += 1;
            return String::from_utf8(bytes).expect("ascii digits");
        }
        *b = b'0';
    }
    let mut out = String::with_capacity(bytes.len() + 1);
    out.push('1');
    out.push_str(std::str::from_utf8(&bytes).expect("ascii digits"));
    out
}

/// Subtract 1 from a canonical positive unsigned decimal string (`s != "0"`).
fn dec_uint(s: &str) -> String {
    debug_assert_ne!(s, "0");
    let mut bytes = s.as_bytes().to_vec();
    for b in bytes.iter_mut().rev() {
        if *b > b'0' {
            *b -= 1;
            break;
        }
        *b = b'9';
    }
    let trimmed = std::str::from_utf8(&bytes)
        .expect("ascii digits")
        .trim_start_matches('0');
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Non-negative decimal magnitude `int_part + 0.<frac>` with canonical
/// `int_part` (no leading zeros except `"0"`) and trailing zeros stripped from `frac`.
#[derive(Debug, Clone)]
struct MagBound {
    int_part: String,
    frac: Vec<char>,
}

impl MagBound {
    fn cmp_mag(&self, other: &Self) -> Ordering {
        cmp_uint(&self.int_part, &other.int_part).then_with(|| self.frac.cmp(&other.frac))
    }
}

/// Exact signed decimal bound parsed from Rust's exact `f64::Display`
/// representation so large bounds (`> u64::MAX`) are never clamped and tiny
/// sub-`1e-6` bounds never underflow to `0`.
#[derive(Debug, Clone)]
struct DecimalBound {
    is_neg: bool,
    mag: MagBound,
}

impl DecimalBound {
    fn from_f64_exact(value: f64) -> Result<Self, String> {
        if !value.is_finite() {
            return Err("float range bound must be finite".to_string());
        }
        let formatted = format!("{value}");
        let is_neg = formatted.starts_with('-');
        let unsigned = formatted.strip_prefix('-').unwrap_or(&formatted);
        let (raw_int, raw_frac) = match unsigned.find('.') {
            Some(dot) => (&unsigned[..dot], &unsigned[dot + 1..]),
            None => (unsigned, ""),
        };
        let int_trimmed = raw_int.trim_start_matches('0');
        let int_part = if int_trimmed.is_empty() {
            "0".to_string()
        } else {
            int_trimmed.to_string()
        };
        let frac: Vec<char> = raw_frac.trim_end_matches('0').chars().collect();
        if int_part.len() > MAX_INT_DIGITS {
            return Err(format!(
                "float range bound magnitude exceeds {MAX_INT_DIGITS} integer digits"
            ));
        }
        if frac.len() > MAX_FRAC_PRECISION as usize {
            return Err(format!(
                "float range bound requires {} fractional digits (max {MAX_FRAC_PRECISION})",
                frac.len()
            ));
        }
        let is_zero = int_part == "0" && frac.is_empty();
        Ok(DecimalBound {
            is_neg: is_neg && !is_zero,
            mag: MagBound { int_part, frac },
        })
    }

    fn cmp_signed(&self, other: &Self) -> Ordering {
        match (self.is_neg, other.is_neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.mag.cmp_mag(&other.mag),
            (true, true) => other.mag.cmp_mag(&self.mag),
        }
    }

    /// Shift `self` by `+10^-precision` (if `up`) or `-10^-precision` (if `!up`),
    /// turning strict exclusive bounds (`>` / `<`) into exact inclusive bounds
    /// over decimals with at most `precision` fractional digits.
    fn step(&self, precision: i32, up: bool) -> Result<Self, String> {
        let p = precision as usize;
        debug_assert!(self.mag.frac.len() <= p);
        let mut scaled = String::with_capacity(self.mag.int_part.len() + p);
        scaled.push_str(&self.mag.int_part);
        for &c in &self.mag.frac {
            scaled.push(c);
        }
        for _ in self.mag.frac.len()..p {
            scaled.push('0');
        }
        let trimmed = scaled.trim_start_matches('0');
        let digits = if trimmed.is_empty() { "0" } else { trimmed };

        let (new_neg, new_digits) = if up {
            if !self.is_neg {
                (false, inc_uint(digits))
            } else {
                let d = dec_uint(digits);
                (d != "0", d)
            }
        } else if self.is_neg {
            (true, inc_uint(digits))
        } else if digits == "0" {
            (true, "1".to_string())
        } else {
            (false, dec_uint(digits))
        };

        let padded = if new_digits.len() <= p {
            format!("{}{new_digits}", "0".repeat(p + 1 - new_digits.len()))
        } else {
            new_digits
        };
        let split = padded.len() - p;
        let int_trimmed = padded[..split].trim_start_matches('0');
        let int_part = if int_trimmed.is_empty() {
            "0".to_string()
        } else {
            int_trimmed.to_string()
        };
        if int_part.len() > MAX_INT_DIGITS {
            return Err(format!(
                "shifted float bound exceeds {MAX_INT_DIGITS} integer digits"
            ));
        }
        let frac: Vec<char> = padded[split..].trim_end_matches('0').chars().collect();
        let is_zero = int_part == "0" && frac.is_empty();
        Ok(DecimalBound {
            is_neg: new_neg && !is_zero,
            mag: MagBound { int_part, frac },
        })
    }
}

fn digit_range_pattern(lo: char, hi: char) -> String {
    if lo == hi {
        lo.to_string()
    } else {
        format!("[{lo}-{hi}]")
    }
}

fn next_char(c: char) -> char {
    char::from(c as u8 + 1)
}

fn prev_char(c: char) -> char {
    char::from(c as u8 - 1)
}

fn trailing_digits(max_digits: i32) -> String {
    if max_digits <= 0 {
        String::new()
    } else {
        format!("\\d{{0,{max_digits}}}")
    }
}

fn trailing_zeros(max_zeros: i32) -> String {
    if max_zeros <= 0 {
        String::new()
    } else {
        format!("0{{0,{max_zeros}}}")
    }
}

/// Emit patterns matching `{base}<f>` for all 1..=`max_len` digit strings
/// `<f>` containing at least one non-zero digit.
fn emit_nonzero_suffix(parts: &mut Vec<String>, base: &str, max_len: i32) {
    for zeros in 0..max_len {
        let lead = "0".repeat(zeros as usize);
        let tail = trailing_digits(max_len - zeros - 1);
        parts.push(format!("{base}{lead}[1-9]{tail}"));
    }
}

/// Emit patterns matching `{base}<f>` (1..=`max_len` digits) with
/// `0.<f> >= 0.<lo>`. `lo` must be non-empty and trimmed of trailing `'0'`.
fn emit_frac_suffix_ge(parts: &mut Vec<String>, base: &str, lo: &[char], max_len: i32) {
    let lo_str: String = lo.iter().collect();
    let exact_tail = trailing_digits(max_len - lo.len() as i32);
    parts.push(format!("{base}{lo_str}{exact_tail}"));

    for (i, &lc) in lo.iter().enumerate() {
        if lc < '9' {
            let pref: String = lo[..i].iter().collect();
            let dr = digit_range_pattern(next_char(lc), '9');
            let tail = trailing_digits(max_len - i as i32 - 1);
            parts.push(format!("{base}{pref}{dr}{tail}"));
        }
    }
}

/// Emit patterns matching `{base}<f>` (1..=`max_len` digits) with
/// `0.<f> <= 0.<hi>` (and `0.<f> > 0` when `!allow_zero`).
/// `hi` must be non-empty and trimmed of trailing `'0'`.
fn emit_frac_suffix_le(
    parts: &mut Vec<String>,
    base: &str,
    hi: &[char],
    max_len: i32,
    allow_zero: bool,
) {
    let hi_str: String = hi.iter().collect();
    let exact_tail = trailing_zeros(max_len - hi.len() as i32);
    parts.push(format!("{base}{hi_str}{exact_tail}"));

    // Every proper prefix of `hi` is strictly smaller than `0.<hi>`
    // because `hi` ends in a non-zero digit.
    for i in 1..hi.len() {
        let pref = &hi[..i];
        if allow_zero || pref.iter().any(|&c| c != '0') {
            let pref_str: String = pref.iter().collect();
            parts.push(format!("{base}{pref_str}"));
        }
    }

    for (i, &hc) in hi.iter().enumerate() {
        if hc > '0' {
            let pref = &hi[..i];
            let pref_str: String = pref.iter().collect();
            let rem = max_len - i as i32 - 1;
            if allow_zero || pref.iter().any(|&c| c != '0') {
                let dr = digit_range_pattern('0', prev_char(hc));
                let tail = trailing_digits(rem);
                parts.push(format!("{base}{pref_str}{dr}{tail}"));
            } else {
                if hc > '1' {
                    let dr = digit_range_pattern('1', prev_char(hc));
                    let tail = trailing_digits(rem);
                    parts.push(format!("{base}{pref_str}{dr}{tail}"));
                }
                if rem > 0 {
                    let zero_base = format!("{base}{pref_str}0");
                    emit_nonzero_suffix(parts, &zero_base, rem);
                }
            }
        }
    }
}

/// Emit patterns matching `{base}<f>` (1..=`max_len` digits) with
/// `0.<lo> <= 0.<f> <= 0.<hi>`. Both `lo` and `hi` must be non-empty,
/// trimmed of trailing `'0'`, and satisfy `0.<lo> <= 0.<hi>`.
fn emit_frac_suffix_between(
    parts: &mut Vec<String>,
    base: &str,
    lo: &[char],
    hi: &[char],
    max_len: i32,
) {
    let m = lo.len().max(hi.len());
    let mut d = 0usize;
    while d < m {
        let lc = lo.get(d).copied().unwrap_or('0');
        let hc = hi.get(d).copied().unwrap_or('0');
        if lc != hc {
            break;
        }
        d += 1;
    }

    if d == m {
        let s: String = lo.iter().collect();
        let tail = trailing_zeros(max_len - lo.len() as i32);
        parts.push(format!("{base}{s}{tail}"));
        return;
    }

    let mut common = String::with_capacity(d);
    for i in 0..d {
        common.push(lo.get(i).copied().unwrap_or('0'));
    }

    // If `lo` ends at or before `d`, every prefix `common[..j]` for
    // `lo.len() <= j <= d` equals `0.<lo>` exactly.
    if lo.len() <= d {
        for j in lo.len()..=d {
            parts.push(format!("{base}{}", &common[..j]));
        }
    }

    let lc = lo.get(d).copied().unwrap_or('0');
    let hc = hi.get(d).copied().unwrap_or('0');
    debug_assert!(lc < hc);
    let rem = max_len - d as i32 - 1;

    // Lower-boundary digit `lc`.
    let lo_ends_at_d = lo.len() <= d + 1;
    if !lo_ends_at_d {
        let sub_base = format!("{base}{common}{lc}");
        emit_frac_suffix_ge(parts, &sub_base, &lo[d + 1..], rem);
    }

    // Middle digits strictly below `hc`.
    let mid_lo = if lo_ends_at_d { lc } else { next_char(lc) };
    let mid_hi = prev_char(hc);
    if mid_lo <= mid_hi {
        let dr = digit_range_pattern(mid_lo, mid_hi);
        let tail = trailing_digits(rem);
        parts.push(format!("{base}{common}{dr}{tail}"));
    }

    // Upper-boundary digit `hc`.
    if hi.len() <= d + 1 {
        let tail = trailing_zeros(rem);
        parts.push(format!("{base}{common}{hc}{tail}"));
    } else {
        parts.push(format!("{base}{common}{hc}"));
        let sub_base = format!("{base}{common}{hc}");
        emit_frac_suffix_le(parts, &sub_base, &hi[d + 1..], rem, true);
    }
}

/// Emit patterns for one sign half (`sign` is `""` for non-negative or
/// `"-"` for strictly negative) covering magnitudes in `[lo, hi]`.
/// When `lo` is `None`, matches strictly positive magnitudes `> 0`.
fn emit_magnitude_range(
    parts: &mut Vec<String>,
    sign: &str,
    lo: Option<&MagBound>,
    hi: Option<&MagBound>,
    p: i32,
) {
    match (lo, hi) {
        (None, None) => {
            emit_nonzero_suffix(parts, &format!("{sign}0\\."), p);
            parts.push(format!("{sign}[1-9]\\d*(\\.\\d{{1,{p}}})?"));
        }
        (Some(lo), None) => {
            if lo.frac.is_empty() {
                if lo.int_part == "0" {
                    parts.push(format!("{sign}0(\\.\\d{{1,{p}}})?"));
                    parts.push(format!("{sign}[1-9]\\d*(\\.\\d{{1,{p}}})?"));
                } else {
                    let ir = generate_pos_ge_regex_str(&lo.int_part);
                    parts.push(format!("{sign}{ir}(\\.\\d{{1,{p}}})?"));
                }
            } else {
                let lo_base = format!("{sign}{}\\.", lo.int_part);
                emit_frac_suffix_ge(parts, &lo_base, &lo.frac, p);
                let next_int = inc_uint(&lo.int_part);
                let ir = generate_pos_ge_regex_str(&next_int);
                parts.push(format!("{sign}{ir}(\\.\\d{{1,{p}}})?"));
            }
        }
        (None, Some(hi)) => {
            if hi.int_part == "0" {
                if !hi.frac.is_empty() {
                    emit_frac_suffix_le(parts, &format!("{sign}0\\."), &hi.frac, p, false);
                }
            } else {
                emit_nonzero_suffix(parts, &format!("{sign}0\\."), p);
                if cmp_uint(&hi.int_part, "2") != Ordering::Less {
                    let prev_int = dec_uint(&hi.int_part);
                    let ir = generate_sub_range_regex_str("1", &prev_int);
                    parts.push(format!("{sign}{ir}(\\.\\d{{1,{p}}})?"));
                }
                let hi_prefix = format!("{sign}{}", hi.int_part);
                if hi.frac.is_empty() {
                    parts.push(format!("{hi_prefix}(\\.0{{1,{p}}})?"));
                } else {
                    parts.push(hi_prefix.clone());
                    emit_frac_suffix_le(parts, &format!("{hi_prefix}\\."), &hi.frac, p, true);
                }
            }
        }
        (Some(lo), Some(hi)) => match cmp_uint(&lo.int_part, &hi.int_part) {
            Ordering::Equal => {
                let prefix = format!("{sign}{}", lo.int_part);
                match (lo.frac.is_empty(), hi.frac.is_empty()) {
                    (true, true) => {
                        parts.push(format!("{prefix}(\\.0{{1,{p}}})?"));
                    }
                    (true, false) => {
                        parts.push(prefix.clone());
                        emit_frac_suffix_le(parts, &format!("{prefix}\\."), &hi.frac, p, true);
                    }
                    (false, false) => {
                        emit_frac_suffix_between(
                            parts,
                            &format!("{prefix}\\."),
                            &lo.frac,
                            &hi.frac,
                            p,
                        );
                    }
                    (false, true) => {
                        // Unreachable when `lo <= hi`.
                    }
                }
            }
            Ordering::Less => {
                if !lo.frac.is_empty() {
                    let lo_base = format!("{sign}{}\\.", lo.int_part);
                    emit_frac_suffix_ge(parts, &lo_base, &lo.frac, p);
                }

                let mid_lo = if lo.frac.is_empty() {
                    lo.int_part.clone()
                } else {
                    inc_uint(&lo.int_part)
                };
                let mid_hi = dec_uint(&hi.int_part);
                if cmp_uint(&mid_lo, &mid_hi) != Ordering::Greater {
                    if mid_lo == "0" {
                        parts.push(format!("{sign}0(\\.\\d{{1,{p}}})?"));
                        if mid_hi != "0" {
                            let ir = generate_sub_range_regex_str("1", &mid_hi);
                            parts.push(format!("{sign}{ir}(\\.\\d{{1,{p}}})?"));
                        }
                    } else {
                        let ir = generate_sub_range_regex_str(&mid_lo, &mid_hi);
                        parts.push(format!("{sign}{ir}(\\.\\d{{1,{p}}})?"));
                    }
                }

                let hi_prefix = format!("{sign}{}", hi.int_part);
                if hi.frac.is_empty() {
                    parts.push(format!("{hi_prefix}(\\.0{{1,{p}}})?"));
                } else {
                    parts.push(hi_prefix.clone());
                    emit_frac_suffix_le(parts, &format!("{hi_prefix}\\."), &hi.frac, p, true);
                }
            }
            Ordering::Greater => {}
        },
    }
}

/// Fallible float range regex generator honoring `exclusiveMinimum` /
/// `exclusiveMaximum`, exact arbitrary-width decimal integer parts up to
/// [`MAX_INT_DIGITS`], and dynamic fractional precision up to
/// [`MAX_FRAC_PRECISION`]. Returns `Err` instead of `"^()$"` on invalid or
/// unsatisfiable ranges.
pub(super) fn try_generate_float_range_regex(
    start: Option<f64>,
    end: Option<f64>,
    start_exclusive: bool,
    end_exclusive: bool,
    min_precision: i32,
) -> Result<String, String> {
    if start.is_some_and(|v| !v.is_finite()) || end.is_some_and(|v| !v.is_finite()) {
        return Err("float range bounds must be finite".to_string());
    }
    if let (Some(s), Some(e)) = (start, end)
        && (s > e || (s == e && (start_exclusive || end_exclusive)))
    {
        return Err("invalid float range: lower bound exceeds upper bound".to_string());
    }
    let min_p = min_precision.clamp(1, MAX_FRAC_PRECISION);
    if start.is_none() && end.is_none() {
        return Ok(format!("^-?\\d+(\\.\\d{{1,{min_p}}})?$"));
    }

    let sb_raw = start.map(DecimalBound::from_f64_exact).transpose()?;
    let eb_raw = end.map(DecimalBound::from_f64_exact).transpose()?;
    let mut p = min_p;
    if let Some(ref b) = sb_raw {
        p = p.max(b.mag.frac.len() as i32);
    }
    if let Some(ref b) = eb_raw {
        p = p.max(b.mag.frac.len() as i32);
    }

    let zero = MagBound {
        int_part: "0".to_string(),
        frac: Vec::new(),
    };

    while p <= MAX_FRAC_PRECISION {
        let sb = match (&sb_raw, start_exclusive) {
            (Some(b), true) => Some(b.step(p, true)?),
            (Some(b), false) => Some(b.clone()),
            (None, _) => None,
        };
        let eb = match (&eb_raw, end_exclusive) {
            (Some(b), true) => Some(b.step(p, false)?),
            (Some(b), false) => Some(b.clone()),
            (None, _) => None,
        };
        if let (Some(s), Some(e)) = (&sb, &eb)
            && s.cmp_signed(e) == Ordering::Greater
        {
            p += 1;
            continue;
        }

        let mut parts: Vec<String> = Vec::new();
        // Negative half `(-inf, 0)`: active if lower bound is unbounded or negative.
        let has_neg = sb.as_ref().is_none_or(|b| b.is_neg);
        if has_neg {
            let neg_lo = eb.as_ref().filter(|b| b.is_neg).map(|b| &b.mag);
            let neg_hi = sb.as_ref().filter(|b| b.is_neg).map(|b| &b.mag);
            emit_magnitude_range(&mut parts, "-", neg_lo, neg_hi, p);
        }

        // Non-negative half `[0, +inf)`: active if upper bound is unbounded or >= 0.
        let has_nonneg = eb.as_ref().is_none_or(|b| !b.is_neg);
        if has_nonneg {
            let pos_lo = match &sb {
                Some(b) if !b.is_neg => &b.mag,
                _ => &zero,
            };
            let pos_hi = eb.as_ref().filter(|b| !b.is_neg).map(|b| &b.mag);
            emit_magnitude_range(&mut parts, "", Some(pos_lo), pos_hi, p);
        }

        if parts.is_empty() {
            return Err("float range is unsatisfiable".to_string());
        }
        return Ok(format!("^({})$", parts.join("|")));
    }

    Err(format!(
        "float range requires fractional precision beyond max {MAX_FRAC_PRECISION} digits"
    ))
}

/// Generate a regex matching floats in `[start, end]` inclusive, each
/// bound `None` meaning unbounded, with at most `precision`
/// fractional digits. Port of `GenerateFloatRangeRegex`.
pub fn generate_float_range_regex(start: Option<f64>, end: Option<f64>, precision: i32) -> String {
    if start.is_some_and(f64::is_nan) || end.is_some_and(f64::is_nan) {
        return "^()$".to_string();
    }
    if start == Some(f64::INFINITY) || end == Some(f64::NEG_INFINITY) {
        return "^()$".to_string();
    }
    let start = start.filter(|v| *v != f64::NEG_INFINITY);
    let end = end.filter(|v| *v != f64::INFINITY);
    try_generate_float_range_regex(start, end, false, false, precision)
        .unwrap_or_else(|_| "^()$".to_string())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::earley::EarleyParser;
    use crate::grammar::functor::{GrammarNormalizer, GrammarOptimizer};
    use crate::regex::regex_to_grammar;

    fn regex_accepts(regex: &str, input: &str) -> bool {
        let g = regex_to_grammar(regex).expect("generated float regex must parse");
        let opt = Arc::new(GrammarOptimizer::apply(GrammarNormalizer::apply(g)));
        let mut p = EarleyParser::from_grammar(opt);
        for b in input.bytes() {
            if !p.advance(b) {
                return false;
            }
        }
        p.is_completed()
    }

    #[test]
    fn unbounded_float() {
        assert_eq!(
            generate_float_range_regex(None, None, 6),
            r"^-?\d+(\.\d{1,6})?$"
        );
    }

    #[test]
    fn inverted_range_is_empty() {
        assert_eq!(generate_float_range_regex(Some(5.0), Some(1.0), 6), "^()$");
    }

    #[test]
    fn whole_number_format() {
        assert_eq!(format_float(3.0, 6), "3");
        assert_eq!(format_float(3.5, 6), "3.5");
        assert_eq!(format_float(3.120000, 6), "3.12");
    }

    #[test]
    fn bounded_produces_anchored_regex() {
        let r = generate_float_range_regex(Some(1.0), Some(10.0), 6);
        assert!(r.starts_with("^(") && r.ends_with(")$"));
    }

    #[test]
    fn float_boundary_dot_is_escaped_not_wildcard() {
        // Regression for upstream c4cf39f (#642): the decimal point of a
        // float boundary must be a literal `\.`, never an unescaped `.`
        // wildcard that would accept `0,5` etc.
        let r = generate_float_range_regex(Some(0.5), None, 6);
        assert!(r.contains(r"0\.5"), "expected escaped boundary in {r}");
        // No bare `.` may appear except as part of an escaped `\.`.
        let bytes: Vec<char> = r.chars().collect();
        for (i, &c) in bytes.iter().enumerate() {
            if c == '.' {
                assert!(i > 0 && bytes[i - 1] == '\\', "unescaped dot in {r}");
            }
        }
    }

    #[test]
    fn float_boundary_dot_escaped_both_bounds() {
        let r = generate_float_range_regex(Some(0.25), Some(0.75), 6);
        assert!(r.contains(r"0\.25"), "expected escaped start in {r}");
        assert!(r.contains(r"0\.75"), "expected escaped end in {r}");
    }

    #[test]
    fn same_integer_part_accepts_interior_floats() {
        let r = generate_float_range_regex(Some(0.25), Some(0.75), 6);
        for ok in [
            "0.25", "0.250", "0.251", "0.3", "0.5", "0.7", "0.749999", "0.75", "0.750",
        ] {
            assert!(regex_accepts(&r, ok), "{r} should accept {ok}");
        }
        for bad in ["0", "0.2", "0.249999", "0.750001", "0.8", "1", "-0.5"] {
            assert!(!regex_accepts(&r, bad), "{r} should reject {bad}");
        }

        let r_neg = generate_float_range_regex(Some(-0.75), Some(-0.25), 6);
        for ok in ["-0.75", "-0.7", "-0.5", "-0.3", "-0.25"] {
            assert!(regex_accepts(&r_neg, ok), "{r_neg} should accept {ok}");
        }
        for bad in ["-0.750001", "-0.249999", "0", "0.5"] {
            assert!(!regex_accepts(&r_neg, bad), "{r_neg} should reject {bad}");
        }
    }

    #[test]
    fn exact_integer_endpoints_do_not_overflow() {
        let r_pos = generate_float_range_regex(Some(1.0), Some(5.0), 6);
        for ok in ["1", "1.0", "1.5", "4.999999", "5", "5.0"] {
            assert!(regex_accepts(&r_pos, ok), "{r_pos} should accept {ok}");
        }
        for bad in ["0.999999", "5.000001", "5.5", "5.999999", "-1"] {
            assert!(!regex_accepts(&r_pos, bad), "{r_pos} should reject {bad}");
        }

        let r_neg = generate_float_range_regex(Some(-5.0), Some(-1.0), 6);
        for ok in ["-5", "-5.0", "-4.999999", "-2.5", "-1.0", "-1"] {
            assert!(regex_accepts(&r_neg, ok), "{r_neg} should accept {ok}");
        }
        for bad in ["-5.999999", "-5.000001", "-0.999999", "0", "1"] {
            assert!(!regex_accepts(&r_neg, bad), "{r_neg} should reject {bad}");
        }
    }

    #[test]
    fn negative_fractional_bounds_and_zero_crossing() {
        let r_ge = generate_float_range_regex(Some(-1.5), None, 6);
        for ok in [
            "-1.5",
            "-1.499999",
            "-1",
            "-1.0",
            "-0.5",
            "-0.000001",
            "0",
            "0.5",
            "10",
        ] {
            assert!(regex_accepts(&r_ge, ok), "{r_ge} should accept {ok}");
        }
        for bad in ["-1.500001", "-1.6", "-1.999999", "-2"] {
            assert!(!regex_accepts(&r_ge, bad), "{r_ge} should reject {bad}");
        }

        let r_le = generate_float_range_regex(None, Some(-1.5), 6);
        for ok in ["-1.5", "-1.500001", "-1.6", "-2", "-2.5", "-100"] {
            assert!(regex_accepts(&r_le, ok), "{r_le} should accept {ok}");
        }
        for bad in ["-1.499999", "-1", "-0.5", "0", "1.5"] {
            assert!(!regex_accepts(&r_le, bad), "{r_le} should reject {bad}");
        }

        let r_zero = generate_float_range_regex(Some(-0.5), Some(0.5), 6);
        for ok in ["-0.5", "-0.25", "-0.000001", "0", "0.0", "0.25", "0.5"] {
            assert!(regex_accepts(&r_zero, ok), "{r_zero} should accept {ok}");
        }
        for bad in ["-0.500001", "-1", "0.500001", "1"] {
            assert!(!regex_accepts(&r_zero, bad), "{r_zero} should reject {bad}");
        }
    }

    #[test]
    fn large_bounds_above_u64_max_are_not_clamped() {
        let r = try_generate_float_range_regex(Some(1e20), Some(2e20), false, false, 6).unwrap();
        assert!(regex_accepts(&r, "100000000000000000000"));
        assert!(regex_accepts(&r, "150000000000000000000.5"));
        assert!(regex_accepts(&r, "200000000000000000000"));
        assert!(!regex_accepts(&r, "18446744073709551615"));
        assert!(!regex_accepts(&r, "200000000000000000001"));
    }

    #[test]
    fn sub_1e6_negative_bounds_do_not_round_to_zero() {
        let r = try_generate_float_range_regex(Some(-0.0000002), Some(-0.0000001), false, false, 6)
            .unwrap();
        assert!(regex_accepts(&r, "-0.0000002"));
        assert!(regex_accepts(&r, "-0.0000001"));
        assert!(!regex_accepts(&r, "0"));
        assert!(!regex_accepts(&r, "0.0"));
        assert!(!regex_accepts(&r, "-0.0000003"));
    }

    #[test]
    fn exclusive_bounds_reject_endpoints() {
        let r = try_generate_float_range_regex(Some(5.0), Some(10.0), true, true, 6).unwrap();
        assert!(!regex_accepts(&r, "5"));
        assert!(!regex_accepts(&r, "5.0"));
        assert!(!regex_accepts(&r, "10"));
        assert!(!regex_accepts(&r, "10.0"));
        assert!(regex_accepts(&r, "5.000001"));
        assert!(regex_accepts(&r, "7.5"));
        assert!(regex_accepts(&r, "9.999999"));

        // Tight exclusive range bumps precision automatically.
        let tight =
            try_generate_float_range_regex(Some(5.0), Some(5.000001), true, true, 6).unwrap();
        assert!(!regex_accepts(&tight, "5"));
        assert!(!regex_accepts(&tight, "5.000001"));
        assert!(regex_accepts(&tight, "5.0000005"));
    }

    #[test]
    fn non_finite_and_excessive_bounds_return_err() {
        assert!(
            try_generate_float_range_regex(Some(f64::INFINITY), None, false, false, 6).is_err()
        );
        assert!(try_generate_float_range_regex(Some(f64::NAN), None, false, false, 6).is_err());
        assert!(try_generate_float_range_regex(Some(1e40), Some(2e40), false, false, 6).is_err());
        assert!(
            try_generate_float_range_regex(Some(-1e-25), Some(-5e-26), false, false, 6).is_err()
        );
    }
}
