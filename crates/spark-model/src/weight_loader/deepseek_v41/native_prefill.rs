// SPDX-License-Identifier: AGPL-3.0-only

//! Prefill over [`super::native_moe`]'s experts: a layer's experts are
//! computed in groups, each with all of its rows, the ones in memory first.

use std::collections::VecDeque;

use anyhow::{Result, ensure};
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kernel_args::KernelLaunch;

use super::forward::ENCODER_LAST;
use super::moe_forward::{ROUTER_EXPERTS, TOP_K};
use super::native_moe::{NativeRoutedMoe, State};
use super::native_plan::{Rows, plan_rows};
use super::native_scratch::{HIDDEN, INTER, TILE_M, h_rows};

/// Output columns per GEMM tile, and rows of the small tile.
const TILE_N: usize = 64;
const SMALL_M: usize = 32;
/// Shared memory of `{gate_up, down}` for the large and the small tile.
const SMEM: [[u32; 2]; 2] = [[32768, 24576], [20480, 12288]];
/// Missing experts read and computed together, and how many such groups are in flight.
const GROUP: usize = 16;
const GROUPS_IN_FLIGHT: usize = 3;

impl NativeRoutedMoe {
    /// Gate, up and down for all rows of `experts`, whose weights have arrived. `tile` counts the
    /// tiles this pass has written: kernels already launched still read those before it.
    fn gemm(
        &self,
        st: &mut State,
        y: DevicePtr,
        experts: &[Rows],
        tile: &mut usize,
        stream: u64,
    ) -> Result<()> {
        let h_rows = h_rows(st.s.max_t);
        let mut rest = experts;
        while !rest.is_empty() {
            // As many experts as h has rows for; the next launch reuses h after this one.
            let mut h_at = 0;
            let n = rest
                .iter()
                .take_while(|r| {
                    let fits = h_at + r.rows <= h_rows;
                    h_at += if fits { r.rows } else { 0 };
                    fits
                })
                .count();
            ensure!(
                n > 0,
                "an expert has {} rows, more than {h_rows}",
                rest[0].rows
            );
            let (batch, after) = rest.split_at(n);
            rest = after;
            for (size, small) in [(TILE_M, false), (SMALL_M, true)] {
                let (first, mut h_begin) = (*tile, 0);
                for r in batch {
                    if (r.rows <= SMALL_M) == small {
                        for at in (0..r.rows).step_by(size) {
                            st.s.tiles.slice()[*tile] = [
                                (r.begin + at) as i32,
                                (r.rows - at).min(size) as i32,
                                r.id as i32,
                                (h_begin + at) as i32,
                            ];
                            *tile += 1;
                        }
                    }
                    h_begin += r.rows;
                }
                if *tile == first {
                    continue;
                }
                let (s, table) = (&st.s, st.arena.table());
                let [gate_up, down] = self.k.gemm[usize::from(small)];
                let [gate_up_smem, down_smem] = SMEM[usize::from(small)];
                let launch = |k, cols: usize, smem| {
                    KernelLaunch::new(self.gpu.as_ref(), k)
                        .grid([(cols / TILE_N) as u32, (*tile - first) as u32, 1])
                        .block([256, 1, 1])
                        .shared_mem(smem)
                };
                launch(gate_up, INTER, gate_up_smem)
                    .arg_ptr(y)
                    .arg_ptr(s.src_tok.dev())
                    .arg_ptr(s.tiles.at(first))
                    .arg_ptr(table)
                    .arg_ptr(s.row_w.dev())
                    .arg_ptr(s.h)
                    .arg_f32(self.swiglu_limit)
                    .launch(stream)?;
                launch(down, HIDDEN, down_smem)
                    .arg_ptr(s.h)
                    .arg_ptr(s.tiles.at(first))
                    .arg_ptr(table)
                    .arg_ptr(s.down)
                    .launch(stream)?;
            }
        }
        st.arena.launched(experts.iter().map(|r| r.id));
        Ok(())
    }

    pub(super) fn forward_wide(
        &self,
        st: &mut State,
        layer: usize,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            t <= st.s.max_t,
            "a pass of {t} rows; scratch holds {}",
            st.s.max_t
        );
        ensure!(
            st.pass_rows == t,
            "a pass of {t} rows was announced with {} token ids",
            st.pass_rows
        );
        let gpu = self.gpu.as_ref();
        let (picks, weights) = (st.s.picks.dev(), st.s.pick_w.dev());
        self.route(&st.s, layer, y, t, TOP_K, picks, weights, stream)?;
        // Everything launched for earlier layers is done too: the host may refill the row plan.
        // The encoder chunk ends at ENCODER_LAST, and the next pass's rows are not known.
        let next = if layer == ENCODER_LAST {
            usize::MAX
        } else {
            layer + 1
        };
        self.guess(st, next, y, t, stream)?;
        gpu.synchronize(stream)?;
        st.arena.synced();
        let n = t * TOP_K;
        let s = &mut st.s;
        let plan = plan_rows(
            layer,
            &s.picks.slice()[..n],
            &s.pick_w.slice()[..n],
            s.src_tok.slice(),
            s.row_w.slice(),
            s.tok2row.slice(),
        )?;

        let first = layer * ROUTER_EXPERTS;
        let mut used = [0u32; ROUTER_EXPERTS];
        plan.iter().for_each(|r| used[r.id - first] = r.rows as u32);
        st.arena.cache().used_by_prompt(first, &used, t);
        Self::settle_guesses(st, layer, |e| used[e] > 0);

        let (mut here, mut coming, mut missing) = (Vec::new(), Vec::new(), Vec::new());
        for r in plan {
            match st.arena.arrived(r.id) {
                Some(true) => here.push(r),
                Some(false) => coming.push(r),
                None => missing.push(r),
            }
        }
        let ids = |rows: &[Rows]| rows.iter().map(|r| r.id).collect::<Vec<_>>();
        // Held before anything is placed, so no read evicts an expert this layer still needs.
        self.hold(&mut st.arena, &ids(&here), stream)?;
        self.hold(&mut st.arena, &ids(&coming), stream)?;
        let mut tile = 0;
        self.gemm(st, y, &here, &mut tile, stream)?;
        let mut flight: VecDeque<Vec<Rows>> = coming.chunks(GROUP).map(<[Rows]>::to_vec).collect();
        let mut missing = missing.chunks(GROUP);
        let mut read_ahead = true;
        loop {
            while flight.len() < GROUPS_IN_FLIGHT {
                let Some(group) = missing.next() else {
                    if std::mem::take(&mut read_ahead) {
                        Self::read_guesses(st, next, t)?;
                    }
                    break;
                };
                self.hold(&mut st.arena, &ids(group), stream)?;
                flight.push_back(group.to_vec());
            }
            let Some(group) = flight.pop_front() else {
                break;
            };
            for r in &group {
                st.arena.wait(r.id)?;
            }
            self.gemm(st, y, &group, &mut tile, stream)?;
        }
        KernelLaunch::new(gpu, self.k.sum)
            .grid([t as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(st.s.down)
            .arg_ptr(out)
            .arg_ptr(st.s.tok2row.dev())
            .arg_u32(HIDDEN as u32)
            .arg_u32(t as u32)
            .arg_u32(TOP_K as u32)
            .launch(stream)
    }
}
