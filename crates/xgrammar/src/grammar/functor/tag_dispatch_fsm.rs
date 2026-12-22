// SPDX-License-Identifier: AGPL-3.0-only
//
// TagDispatch FSM construction — port of
// `GrammarFSMBuilderImpl::TagDispatch` / `BuildTagDispatchWithEOSStop` /
// `BuildTagDispatchWithStopString` from `cpp/grammar_functor.cc`.
//
// A tag dispatch FSM matches arbitrary text, and on encountering a tag
// follows a rule-ref edge into the tag's rule. With `stop_eos` any state
// outside a tag prefix is accepting; with explicit stop strings only the
// stop-string terminals accept.

use crate::fsm::{Fsm, FsmWithStartEnd, TrieFsmBuilder};
use crate::grammar::builder::TagDispatchSpec;
use crate::grammar::data::TagDispatch;

/// Validate that a [`TagDispatchSpec`] can build a prefix-free Aho-Corasick
/// trie without overlapping or empty triggers, stop strings, or excludes.
pub fn validate_tag_dispatch_spec(spec: &TagDispatchSpec) -> Result<(), String> {
    if !spec.stop_eos && spec.stop_str.is_empty() {
        return Err("TagDispatch must have stop_eos=true or a non-empty stop_str list".to_string());
    }
    let active_stops: &[String] = if spec.stop_eos { &[] } else { &spec.stop_str };
    let mut all: Vec<(&[u8], &str)> = Vec::with_capacity(
        spec.tag_rule_pairs.len() + active_stops.len() + spec.excluded_str.len(),
    );
    for (tag, _) in &spec.tag_rule_pairs {
        if tag.is_empty() {
            return Err("TagDispatch trigger must not be empty".to_string());
        }
        all.push((tag.as_bytes(), "trigger"));
    }
    for stop in active_stops {
        if stop.is_empty() {
            return Err("TagDispatch stop_str must not be empty".to_string());
        }
        all.push((stop.as_bytes(), "stop_str"));
    }
    for excl in &spec.excluded_str {
        if excl.is_empty() {
            return Err("TagDispatch exclude string must not be empty".to_string());
        }
        all.push((excl.as_bytes(), "exclude"));
    }
    // In lexicographical order, if string `a` is a prefix of string `b`
    // (including `a == b`), `a` is immediately followed by a string with
    // prefix `a`.
    all.sort_unstable_by(|a, b| a.0.cmp(b.0));
    for pair in all.windows(2) {
        if pair[1].0.starts_with(pair[0].0) {
            let s0 = String::from_utf8_lossy(pair[0].0);
            let s1 = String::from_utf8_lossy(pair[1].0);
            return Err(format!(
                "TagDispatch {} \"{s0}\" overlaps with prefix of {} \"{s1}\"",
                pair[0].1, pair[1].1
            ));
        }
    }
    Ok(())
}

/// Build the FSM for a tag dispatch, or `None` if the trie cannot be
/// built (e.g. overlapping tags).
pub fn build_tag_dispatch_fsm(td: &TagDispatch) -> Option<FsmWithStartEnd> {
    if td.stop_eos {
        build_with_eos_stop(td)
    } else {
        build_with_stop_string(td)
    }
}

/// EOS-stop variant: every non-tag-prefix state accepts.
fn build_with_eos_stop(td: &TagDispatch) -> Option<FsmWithStartEnd> {
    let tag_names: Vec<&[u8]> = td
        .tag_rule_pairs
        .iter()
        .map(|(t, _)| t.as_bytes())
        .collect();
    let excluded: Vec<&[u8]> = td.excluded_str.iter().map(|s| s.as_bytes()).collect();
    let trie = TrieFsmBuilder::build(&tag_names, &excluded, false, true)?;
    let mut fsm: Fsm = trie.fsm.fsm().clone();
    let start = trie.fsm.start();
    let end_states = trie.end_states.clone();

    // The old trie terminals are the *non*-accepting states here.
    let old_ends: Vec<bool> = (0..trie.fsm.num_states())
        .map(|s| trie.fsm.is_end_state(s))
        .collect();
    let mut ends: Vec<bool> = (0..fsm.num_states()).map(|s| !old_ends[s]).collect();

    for (i, (_, rule_id)) in td.tag_rule_pairs.iter().enumerate() {
        let next = if td.loop_after_dispatch {
            start
        } else {
            let s = fsm.add_state();
            ends.push(true);
            s
        };
        fsm.add_rule_edge(end_states[i] as usize, next, *rule_id);
    }
    Some(FsmWithStartEnd::new(fsm, start, ends, false))
}

/// Stop-string variant: only the stop-string terminals accept.
fn build_with_stop_string(td: &TagDispatch) -> Option<FsmWithStartEnd> {
    if td.stop_str.is_empty() {
        return None;
    }
    // Trie over tags ++ stop strings.
    let mut all_names: Vec<&[u8]> = td
        .tag_rule_pairs
        .iter()
        .map(|(t, _)| t.as_bytes())
        .collect();
    for s in &td.stop_str {
        all_names.push(s.as_bytes());
    }
    let excluded: Vec<&[u8]> = td.excluded_str.iter().map(|s| s.as_bytes()).collect();
    let trie = TrieFsmBuilder::build(&all_names, &excluded, false, true)?;
    let mut fsm: Fsm = trie.fsm.fsm().clone();
    let start = trie.fsm.start();
    let end_states = trie.end_states.clone();
    let num_tags = td.tag_rule_pairs.len();

    let mut ends: Vec<bool> = vec![false; fsm.num_states()];
    // The accepting states are the terminals of the stop strings.
    for &es in &end_states[num_tags..] {
        ends[es as usize] = true;
    }

    if td.loop_after_dispatch {
        for (i, (_, rule_id)) in td.tag_rule_pairs.iter().enumerate() {
            fsm.add_rule_edge(end_states[i] as usize, start, *rule_id);
        }
    } else {
        // Build a separate trie holding only the stop strings; splice it
        // in and route each tag's rule edge to its start.
        let stop_names: Vec<&[u8]> = td.stop_str.iter().map(|s| s.as_bytes()).collect();
        let stop_trie = TrieFsmBuilder::build(&stop_names, &excluded, false, false)?;
        let stop_fsm = stop_trie.fsm.fsm().clone();
        let stop_start = stop_trie.fsm.start();
        let stop_ends: Vec<usize> = (0..stop_trie.fsm.num_states())
            .filter(|&s| stop_trie.fsm.is_end_state(s))
            .collect();

        let mapping = fsm.add_fsm(&stop_fsm);
        ends.resize(fsm.num_states(), false);
        let start_of_stop = mapping[stop_start];
        for s in stop_ends {
            ends[mapping[s]] = true;
        }
        for (i, (_, rule_id)) in td.tag_rule_pairs.iter().enumerate() {
            fsm.add_rule_edge(end_states[i] as usize, start_of_stop, *rule_id);
        }
    }
    Some(FsmWithStartEnd::new(fsm, start, ends, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn td_eos(pairs: &[(&str, i32)]) -> TagDispatch {
        TagDispatch {
            tag_rule_pairs: pairs.iter().map(|(t, r)| (t.to_string(), *r)).collect(),
            stop_eos: true,
            stop_str: Vec::new(),
            loop_after_dispatch: false,
            excluded_str: Vec::new(),
        }
    }

    #[test]
    fn eos_stop_builds_fsm() {
        let td = td_eos(&[("<call>", 1)]);
        let fsm = build_tag_dispatch_fsm(&td).expect("fsm");
        // Plain text with no tag prefix is accepted.
        assert!(fsm.accept_string(b"abc"));
    }

    #[test]
    fn eos_stop_loop_variant() {
        let mut td = td_eos(&[("<t>", 2)]);
        td.loop_after_dispatch = true;
        let fsm = build_tag_dispatch_fsm(&td);
        assert!(fsm.is_some());
    }

    #[test]
    fn stop_string_variant() {
        let td = TagDispatch {
            tag_rule_pairs: vec![("<x>".to_string(), 1)],
            stop_eos: false,
            stop_str: vec!["END".to_string()],
            loop_after_dispatch: false,
            excluded_str: Vec::new(),
        };
        let fsm = build_tag_dispatch_fsm(&td).expect("fsm");
        assert!(fsm.accept_string(b"END"));
    }
}
