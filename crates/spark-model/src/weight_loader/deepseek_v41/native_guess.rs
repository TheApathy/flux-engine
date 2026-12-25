// SPDX-License-Identifier: AGPL-3.0-only

//! Reading the next layer's experts before that layer is reached.
//!
//! A layer changes its input little, so the next layer's router, applied to this layer's input,
//! already names most of the experts it will pick. Reads for the likeliest of them that are missing
//! start behind this layer's own and run while the GPU computes, which it would otherwise spend
//! waiting for them. When the real picks are known, wrong guesses that have not been read are
//! dropped.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::moe_forward::ROUTER_EXPERTS;
use super::native_arena::Want;
use super::native_moe::{NativeRoutedMoe, State};

/// How often the router's n-th choice, one layer early, is among the picks of that row (measured
/// over decode passes on prose, code and mathematics). Further choices are wrong too often to be
/// worth the drive's time.
const RIGHT: [f32; 5] = [0.96, 0.91, 0.82, 0.70, 0.56];
pub(super) const GUESSES: usize = RIGHT.len();
/// Most experts read ahead at once; they have to fit in the cache's window with a prefill's groups.
const MOST: usize = 48;

/// The experts guessed for `rows` rows, likeliest to be used first.
fn rank(guesses: &[i32]) -> Vec<usize> {
    let mut expected = [0f32; ROUTER_EXPERTS];
    for row in guesses.chunks_exact(GUESSES) {
        for (&e, p) in row.iter().zip(RIGHT) {
            if let Some(x) = usize::try_from(e).ok().and_then(|e| expected.get_mut(e)) {
                *x += p;
            }
        }
    }
    let mut ids: Vec<usize> = (0..ROUTER_EXPERTS).filter(|&e| expected[e] > 0.0).collect();
    ids.sort_by(|&a, &b| expected[b].total_cmp(&expected[a]).then(a.cmp(&b)));
    ids
}

impl NativeRoutedMoe {
    /// Launch `layer`'s router on the input `y` of the layer before it.
    pub(super) fn guess(
        &self,
        st: &State,
        layer: usize,
        y: DevicePtr,
        t: usize,
        stream: u64,
    ) -> Result<()> {
        if layer >= self.routers.len() {
            return Ok(());
        }
        let (picks, weights) = (st.s.guesses.dev(), st.s.guess_w);
        self.route(&st.s, layer, y, t, GUESSES, picks, weights, stream)
    }

    /// The picks of `layer` are known: give up what was read ahead for another layer or is not
    /// among them, and move the rest of what is still being read to the front.
    pub(super) fn settle_guesses(st: &mut State, layer: usize, picked: impl Fn(usize) -> bool) {
        let (ahead_layer, ahead) = std::mem::take(&mut st.ahead);
        for id in ahead {
            if ahead_layer == layer && picked(id - layer * ROUTER_EXPERTS) {
                st.arena.guessed_right();
            } else {
                st.arena.drop_read_ahead(id);
            }
        }
        st.arena.read_ahead_is_due();
    }

    /// Start reading the missing experts [`Self::guess`] named for `layer`. Its kernels must have
    /// finished, and this layer's own experts be held.
    pub(super) fn read_guesses(st: &mut State, layer: usize, t: usize) -> Result<()> {
        if layer >= st.arena.layers() {
            return Ok(());
        }
        let mut held = Vec::new();
        for e in rank(&st.s.guesses.slice()[..t * GUESSES]) {
            let id = layer * ROUTER_EXPERTS + e;
            if st.arena.arrived(id).is_some() {
                continue;
            }
            // Out of free slots: what is held is enough.
            if held.len() == MOST || !st.arena.hold(id, Want::Ahead)? {
                break;
            }
            held.push(id);
        }
        st.ahead = (layer, held);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guesses_are_read_likeliest_first() {
        // Expert 7 is the last choice of three rows, 1 the first of one, 9 the second of one.
        let g = [[1, 9, 2, 3, 7], [4, 5, 6, 8, 7], [4, 5, 10, 11, 7]].concat();
        let order = rank(&g);
        assert_eq!(order[..5], [4, 5, 7, 1, 9]);
        assert_eq!(order.len(), 11);
        assert!(rank(&[-1, 384, 400, -5, i32::MAX]).is_empty());
    }
}
