// SPDX-License-Identifier: AGPL-3.0-only

//! Decode, DSpark verify and prompt replay over [`super::native_moe`]'s experts: a GEMV launch for the experts that
//! are in memory, then one for each few that had to be read.

use anyhow::{Result, bail, ensure};
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kernel_args::KernelLaunch;

use super::moe_forward::{ROUTER_EXPERTS, TOP_K};
use super::native_moe::{NativeRoutedMoe, State};
use super::native_plan::{GROUP_INTS, write_groups};
use super::native_scratch::{GEMV_WARPS, HIDDEN, INTER, MAX_GEMV_ROWS};

/// Missing experts computed together, as they arrive.
const ARRIVALS: usize = 16;

impl NativeRoutedMoe {
    fn gemv(
        &self,
        st: &State,
        y: DevicePtr,
        first: usize,
        n: usize,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        let [gate_up, down] = self.k.gemv[rows.next_power_of_two().ilog2() as usize];
        let (s, table) = (&st.s, st.arena.table());
        let groups = s.groups.at(first * GROUP_INTS);
        let launch = |k, cols: usize| {
            KernelLaunch::new(self.gpu.as_ref(), k)
                .grid([cols.div_ceil(GEMV_WARPS) as u32, n as u32, 1])
                .block([32 * GEMV_WARPS as u32, 1, 1])
                .arg_ptr(table)
        };
        launch(gate_up, INTER)
            .arg_ptr(y)
            .arg_ptr(groups)
            .arg_ptr(s.pick_w.dev())
            .arg_ptr(s.h)
            .arg_f32(self.swiglu_limit)
            .launch(stream)?;
        launch(down, HIDDEN)
            .arg_ptr(s.h)
            .arg_ptr(groups)
            .arg_ptr(s.down)
            .launch(stream)
    }

    pub(super) fn forward_few(
        &self,
        st: &mut State,
        layer: usize,
        y: DevicePtr,
        out: DevicePtr,
        t: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            t <= MAX_GEMV_ROWS.min(st.s.max_t),
            "a pass of {t} rows; {MAX_GEMV_ROWS} are the most here"
        );
        let gpu = self.gpu.as_ref();
        let (picks, weights) = (st.s.picks.dev(), st.s.pick_w.dev());
        self.route(&st.s, layer, y, t, TOP_K, picks, weights, stream)?;
        self.guess(st, layer + 1, y, t, stream)?;
        gpu.synchronize(stream)?;
        st.arena.synced();

        let picks = st.s.picks.slice()[..t * TOP_K].to_vec();
        let mut rows = [0u32; ROUTER_EXPERTS];
        let mut experts = Vec::with_capacity(picks.len());
        for &e in &picks {
            let Some(rows) = usize::try_from(e).ok().and_then(|e| rows.get_mut(e)) else {
                bail!("layer {layer}: the router picked expert {e}");
            };
            if *rows == 0 {
                experts.push(e);
            }
            *rows += 1;
        }
        let first = layer * ROUTER_EXPERTS;
        let id = |e: i32| first + e as usize;
        Self::settle_guesses(st, layer, |e| rows[e] > 0);
        if super::ops::decode_pass() {
            for &e in &experts {
                st.arena.cache().used(id(e), rows[e as usize]);
            }
        } else {
            st.arena.cache().used_by_prompt(first, &rows, t);
        }
        // Asked once: a read may finish at any time. Those in memory come first, so holding them keeps
        // the others from evicting them.
        let (resident, missing): (Vec<i32>, Vec<i32>) = experts
            .iter()
            .partition(|&&e| st.arena.arrived(id(e)) == Some(true));
        let ids: Vec<usize> = resident.iter().chain(&missing).map(|&e| id(e)).collect();
        self.hold(&mut st.arena, &ids, stream)?;
        Self::read_guesses(st, layer + 1, t)?;
        let mut at = 0;
        for part in std::iter::once(&resident[..]).chain(missing.chunks(ARRIVALS)) {
            for &e in part {
                st.arena.wait(id(e))?;
            }
            let groups = &mut st.s.groups.slice()[at * GROUP_INTS..];
            let (n, most) = write_groups(groups, &picks, part, first);
            if n > 0 {
                self.gemv(st, y, at, n, most, stream)?;
            }
            at += n;
        }
        st.arena.launched(ids);
        KernelLaunch::new(gpu, self.k.sum_decode)
            .grid([(HIDDEN / 256) as u32, t as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(st.s.down)
            .arg_ptr(out)
            .launch(stream)
    }
}
