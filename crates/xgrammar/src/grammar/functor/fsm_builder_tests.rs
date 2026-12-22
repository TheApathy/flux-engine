// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use crate::grammar::functor::normalizer::GrammarNormalizer;
use crate::grammar::parse_ebnf_default;

fn built(ebnf: &str) -> GrammarData {
    let mut g = GrammarNormalizer::apply(parse_ebnf_default(ebnf).expect("parse"));
    GrammarFsmBuilder::apply(&mut g);
    g
}

#[test]
fn builds_fsm_for_byte_string() {
    let g = built("root ::= \"hello\"\n");
    let fsm = g.per_rule_fsms[g.root_rule_id() as usize].as_ref().unwrap();
    assert!(fsm.accept_string(b"hello"));
    assert!(!fsm.accept_string(b"world"));
}

#[test]
fn builds_fsm_for_choices() {
    let g = built("root ::= \"ab\" | \"cd\"\n");
    let fsm = g.per_rule_fsms[g.root_rule_id() as usize].as_ref().unwrap();
    assert!(fsm.accept_string(b"ab"));
    assert!(fsm.accept_string(b"cd"));
    assert!(!fsm.accept_string(b"ac"));
}

#[test]
fn builds_fsm_for_char_class() {
    let g = built("root ::= [a-z]\n");
    let fsm = g.per_rule_fsms[g.root_rule_id() as usize].as_ref().unwrap();
    assert!(fsm.accept_string(b"q"));
    assert!(!fsm.accept_string(b"Q"));
}

#[test]
fn builds_fsm_for_star_class() {
    let g = built("root ::= [0-9]*\n");
    let fsm = g.per_rule_fsms[g.root_rule_id() as usize].as_ref().unwrap();
    assert!(fsm.accept_string(b""));
    assert!(fsm.accept_string(b"12345"));
}

#[test]
fn negative_char_class() {
    let g = built("root ::= [^0-9]\n");
    let fsm = g.per_rule_fsms[g.root_rule_id() as usize].as_ref().unwrap();
    assert!(fsm.accept_string(b"a"));
    assert!(!fsm.accept_string(b"5"));
}

#[test]
fn negative_char_class_excludes_non_ascii_codepoints() {
    let g = built("root ::= [^\u{ff5c}]\n");
    let fsm = g.per_rule_fsms[g.root_rule_id() as usize].as_ref().unwrap();
    assert!(!fsm.accept_string("\u{ff5c}".as_bytes()));
    assert!(fsm.accept_string("\u{ff5b}".as_bytes()));
    assert!(fsm.accept_string("\u{ff5d}".as_bytes()));
    assert!(fsm.accept_string("a".as_bytes()));
    assert!(fsm.accept_string("😀".as_bytes()));
}

#[test]
fn per_rule_fsms_share_complete_fsm_allocation() {
    let g = built("root ::= a b\na ::= \"x\"\nb ::= \"y\"\n");
    for fsm in g.per_rule_fsms.iter().flatten() {
        assert!(std::sync::Arc::ptr_eq(&g.complete_fsm, &fsm.fsm));
    }
}

#[test]
fn complete_fsm_has_states() {
    let g = built("root ::= \"x\"\n");
    assert!(g.complete_fsm.num_states() > 0);
    assert_eq!(g.per_rule_fsms.len(), g.num_rules() as usize);
}

#[test]
fn empty_string_rule_fsm() {
    let g = built("root ::= \"\"\n");
    let fsm = g.per_rule_fsms[g.root_rule_id() as usize].as_ref().unwrap();
    assert!(fsm.accept_string(b""));
}

#[test]
fn rules_above_i16_max_do_not_truncate_or_panic() {
    use crate::earley::EarleyParser;
    use crate::grammar::functor::GrammarOptimizer;

    // Deterministic binary tree of 32,770 rules: every internal rule starts
    // with a byte literal ("0" / "1") so RuleInliner keeps all 32,770 rules
    // while EarleyParser only expands one active path at a time.
    let n = 32_770usize;
    let mut ebnf = String::with_capacity(n * 32);
    ebnf.push_str("root ::= r0\n");
    for i in 0..n {
        let left = 2 * i + 1;
        let right = 2 * i + 2;
        if right < n {
            ebnf.push_str(&format!("r{i} ::= \"0\" r{left} | \"1\" r{right}\n"));
        } else if left < n {
            ebnf.push_str(&format!("r{i} ::= \"0\" r{left} | \"x\"\n"));
        } else {
            ebnf.push_str(&format!("r{i} ::= \"x\"\n"));
        }
    }
    let g = parse_ebnf_default(&ebnf).unwrap();
    let opt = Arc::new(GrammarOptimizer::try_apply(GrammarNormalizer::apply(g)).unwrap());
    assert!(opt.num_rules() > i16::MAX as i32);
    let mut max_rule_ref = -1i32;
    for s in 0..opt.complete_fsm.num_states() {
        for e in opt.complete_fsm.edges(s) {
            if e.is_rule_ref() {
                assert!(e.ref_rule_id() >= 0, "rule_id truncated negative: {e:?}");
                max_rule_ref = max_rule_ref.max(e.ref_rule_id());
            }
        }
    }
    assert!(max_rule_ref > i16::MAX as i32);
    // Compute the exact '0'/'1' path from r0 to the highest-indexed leaf (n - 1).
    let mut path = Vec::new();
    let mut cur = n - 1;
    while cur > 0 {
        if cur % 2 == 1 {
            path.push(b'0');
            cur = (cur - 1) / 2;
        } else {
            path.push(b'1');
            cur = (cur - 2) / 2;
        }
    }
    path.reverse();
    path.push(b'x');

    let mut p = EarleyParser::from_grammar(opt);
    for &b in &path {
        assert!(p.advance(b), "failed advancing byte {}", b as char);
    }
    assert!(p.is_completed());
}

#[test]
fn repeat_aux_above_i16_max_do_not_truncate_or_panic() {
    use crate::earley::EarleyParser;
    use crate::grammar::GrammarBuilder;
    use crate::grammar::functor::GrammarOptimizer;

    let n = 10_930usize;
    let mut b = GrammarBuilder::new();
    let root_id = b.add_empty_rule("root").unwrap();
    let unit_id = b.add_empty_rule("unit").unwrap();
    let x = b.add_byte_string("a");
    let x_seq = b.add_sequence(&[x]);
    let eps = b.add_empty_str();
    let unit_body = b.add_choices(&[x_seq, eps]);
    b.update_rule_body(unit_id, unit_body).unwrap();

    let mut rids = Vec::with_capacity(n);
    for i in 0..n {
        rids.push(b.add_empty_rule(format!("r{i}")).unwrap());
    }
    for i in 0..n {
        let left = 2 * i + 1;
        let right = 2 * i + 2;
        let rep = b.add_repeat(unit_id, 1, 2);
        let rep_seq = b.add_sequence(&[rep]);
        let mut choices = vec![rep_seq];
        if left < n {
            let rl = b.add_rule_ref(rids[left]);
            choices.push(b.add_sequence(&[rl]));
        }
        if right < n {
            let rr = b.add_rule_ref(rids[right]);
            choices.push(b.add_sequence(&[rr]));
        }
        let body = b.add_choices(&choices);
        b.update_rule_body(rids[i], body).unwrap();
    }
    let r0_ref = b.add_rule_ref(rids[0]);
    let r0_seq = b.add_sequence(&[r0_ref]);
    let root_body = b.add_choices(&[r0_seq]);
    b.update_rule_body(root_id, root_body).unwrap();

    let g = b.get_by_id(root_id).unwrap();
    let opt = Arc::new(GrammarOptimizer::try_apply(GrammarNormalizer::apply(g)).unwrap());
    assert!(opt.complete_fsm.edge_aux_data().len() > i16::MAX as usize);
    for s in 0..opt.complete_fsm.num_states() {
        for e in opt.complete_fsm.edges(s) {
            if e.is_repeat_ref() {
                assert!(e.aux_index() >= 0, "aux_index truncated negative: {e:?}");
            }
        }
    }
    let mut p = EarleyParser::from_grammar(opt);
    assert!(p.advance(b'a'));
    assert!(p.is_completed());
}
