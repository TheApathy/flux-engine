// SPDX-License-Identifier: AGPL-3.0-only

//! Which rows go to which routed expert: the host half of [`super::native_moe`].

use anyhow::{Result, bail};

use super::moe_decode::MAX_DECODE_T;
use super::moe_forward::{ROUTER_EXPERTS, TOP_K};

/// Ints per GEMV group, `GV_GI` of the kernels: `{expert, rows, pick index x 8}`.
pub const GROUP_INTS: usize = 2 + MAX_DECODE_T;

/// An expert's rows in the expert-major row order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    /// `layer * 384 + expert`, as in the arena.
    pub id: usize,
    pub begin: usize,
    pub rows: usize,
}

/// Rows of a pass, expert-major: experts ascending, each expert's rows in token order. Fills
/// `src_tok` (row -> token), `row_w` (row -> route weight) and `tok2row` (`[t, 6]`, ascending).
pub fn plan_rows(
    layer: usize,
    picks: &[i32],
    weights: &[f32],
    src_tok: &mut [i32],
    row_w: &mut [f32],
    tok2row: &mut [i32],
) -> Result<Vec<Rows>> {
    let mut count = [0usize; ROUTER_EXPERTS];
    for &p in picks {
        let Some(c) = usize::try_from(p).ok().and_then(|p| count.get_mut(p)) else {
            bail!("layer {layer}: the router picked expert {p}");
        };
        *c += 1;
    }
    let mut next = [0usize; ROUTER_EXPERTS];
    let (mut plan, mut begin) = (Vec::new(), 0);
    for (e, &rows) in count.iter().enumerate() {
        next[e] = begin;
        if rows > 0 {
            plan.push(Rows {
                id: layer * ROUTER_EXPERTS + e,
                begin,
                rows,
            });
        }
        begin += rows;
    }
    for (t, (picks, weights)) in picks
        .chunks_exact(TOP_K)
        .zip(weights.chunks_exact(TOP_K))
        .enumerate()
    {
        let mut of_token = [0i32; TOP_K];
        for ((&e, &w), at) in picks.iter().zip(weights).zip(&mut of_token) {
            let row = &mut next[e as usize];
            src_tok[*row] = t as i32;
            row_w[*row] = w;
            *at = *row as i32;
            *row += 1;
        }
        of_token.sort_unstable();
        tok2row[t * TOP_K..][..TOP_K].copy_from_slice(&of_token);
    }
    Ok(plan)
}

/// Write the GEMV groups of `experts`, one for every eight rows of each, and return how many there
/// are and the most rows any has. `first` is the arena id of the layer's expert 0.
pub fn write_groups(
    out: &mut [i32],
    picks: &[i32],
    experts: &[i32],
    first: usize,
) -> (usize, usize) {
    let (mut groups, mut most) = (0, 0);
    let mut out = out.chunks_exact_mut(GROUP_INTS);
    for &e in experts {
        let mut rows = (0..picks.len()).filter(|&p| picks[p] == e).peekable();
        while rows.peek().is_some() {
            let Some(g) = out.next() else {
                return (groups, most);
            };
            let mut n = 0;
            for (at, p) in g[2..].iter_mut().zip(rows.by_ref().take(MAX_DECODE_T)) {
                *at = p as i32;
                n += 1;
            }
            g[0] = first as i32 + e;
            g[1] = n as i32;
            groups += 1;
            most = most.max(n);
        }
    }
    (groups, most)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_grouped_by_expert_and_summed_in_a_fixed_order() {
        #[rustfmt::skip]
        let picks = [
            9, 3, 383, 0, 7, 5,
            3, 9, 1, 2, 4, 6,
        ];
        let weights: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let (mut src, mut w, mut t2r) = ([-1; 12], [-1.0; 12], [-1; 12]);
        let plan = plan_rows(2, &picks, &weights, &mut src, &mut w, &mut t2r).unwrap();
        assert_eq!(plan.iter().map(|r| r.rows).sum::<usize>(), 12);
        assert!(
            plan.windows(2)
                .all(|p| p[0].id < p[1].id && p[0].begin + p[0].rows == p[1].begin)
        );
        let of = |e: usize| *plan.iter().find(|r| r.id == 768 + e).unwrap();
        let three = of(3);
        assert_eq!(three.rows, 2);
        assert_eq!(src[three.begin..][..2], [0, 1]);
        assert_eq!(w[three.begin..][..2], [1.0, 6.0]);
        for t in 0..2 {
            let rows = &t2r[t * TOP_K..][..TOP_K];
            assert!(rows.is_sorted(), "picks are summed by ascending expert");
            assert!(rows.iter().all(|&r| src[r as usize] == t as i32));
        }
        assert!(plan_rows(0, &[384; 6], &[0.0; 6], &mut src, &mut w, &mut t2r).is_err());
        assert!(plan_rows(0, &[-1; 6], &[0.0; 6], &mut src, &mut w, &mut t2r).is_err());
    }

    #[test]
    fn decode_groups_list_every_row_of_their_expert() {
        let picks = [5, 1, 5, 2, 2, 5];
        let mut g = [0; 3 * GROUP_INTS];
        assert_eq!(write_groups(&mut g, &picks, &[5, 1, 2], 384), (3, 3));
        assert_eq!(g[..5], [389, 3, 0, 2, 5]);
        assert_eq!(g[GROUP_INTS..][..3], [385, 1, 1]);
        assert_eq!(g[2 * GROUP_INTS..][..4], [386, 2, 3, 4]);
    }

    #[test]
    fn an_expert_with_more_rows_than_a_group_holds_gets_several() {
        let mut picks = [7; 20];
        picks[3] = 1;
        let mut g = [0; 4 * GROUP_INTS];
        assert_eq!(write_groups(&mut g, &picks, &[7, 1], 0), (4, 8));
        let groups: Vec<_> = g.chunks(GROUP_INTS).collect();
        assert_eq!(groups[2][..5], [7, 3, 17, 18, 19]);
        assert_eq!(groups[3][..3], [1, 1, 3]);
        let mut rows: Vec<i32> = (0..3)
            .flat_map(|i| groups[i][2..][..groups[i][1] as usize].to_vec())
            .collect();
        rows.push(3);
        rows.sort_unstable();
        assert_eq!(rows, (0..20).collect::<Vec<_>>());
    }
}
