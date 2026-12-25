// SPDX-License-Identifier: AGPL-3.0-only

//! The published routed experts, all 384 of every layer, served from one Spark's memory plus its
//! NVMe.
//!
//! The 40 layers hold 289 GB of routed experts; a GB10 has 128 GB. The arena keeps as many as fit
//! in page-locked memory and reads the others from the checkpoint when they are routed to. A read
//! goes from the drive straight into the memory the kernels read (`O_DIRECT` into the slot, no
//! staging copy, no upload), so a miss costs its 18.8 MB of I/O and nothing else.
//!
//! The device only ever sees the pointer table: `u64 [layers * 384][6]`, an expert's
//! `{w1, s1, w3, s3, w2, s2}`. A slot is not reused while a launched kernel may still read it
//! ([`NativeExpertArena::launched`] / [`NativeExpertArena::synced`]).

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, PinnedHostBuffer};
use spark_runtime::startup_ledger::{
    floor_override_selected, mem_available_bytes, memavailable_floor_bytes,
};

use super::cb3_arena::ARENA_BUDGET_GB_ENV;
use super::device_allocs::SharedGpu;
use super::fq4_arena::{effective_fq4_uma_headroom_bytes, resolve_fq4_watch_floor_bytes};
use super::native_cache::ExpertCache;
use super::native_index::{EXPERTS, NativeExpertIndex, SCALE_BYTES, WEIGHT_BYTES};
use super::native_io::{PAGE, ReadPool, Span, Ticket};

/// A slot holds the pages covering an expert's weights, then those covering its scales: up to one
/// more page than the bytes themselves, wherever the run starts in its first page.
const SCALES_AT: usize = (WEIGHT_BYTES.div_ceil(PAGE) + 1) * PAGE;
/// Bytes of one resident expert.
pub const SLOT_BYTES: usize = SCALES_AT + (SCALE_BYTES.div_ceil(PAGE) + 1) * PAGE;
/// Slots per page-locked allocation (0.6 GB): memory is re-checked between allocations.
const SLOTS_PER_ALLOC: usize = 32;
/// Slots a prompt streams through (see [`super::native_cache`]).
const WINDOW: usize = 128;
/// Fewest slots worth serving with: every pick of the largest decode pass, plus the window.
const MIN_SLOTS: usize = 4 * WINDOW;
/// Free memory to leave for what is allocated after the arena, with the margin that
/// [`effective_fq4_uma_headroom_bytes`] adds: the vision tower (0.9 GB, loaded with the first
/// image), what a 60,000-token prompt takes meanwhile (1.5 GB), and the 5 GiB of free memory below
/// which the server refuses requests.
const HEADROOM_BYTES: u64 = 5_900_000_000;
/// And for the state of each sequence.
const SEQUENCE_BYTES: u64 = 400_000_000;
const PTRS: usize = 6;

#[derive(Clone, Default)]
struct SlotState {
    base: usize,
    /// A pass still has to launch the kernels that read this slot.
    pinned: bool,
    /// The last launch that reads this slot.
    launch: u64,
    /// Reads filling this slot.
    ticket: Option<Arc<Ticket>>,
}

impl SlotState {
    fn is_free(&self, completed: u64) -> bool {
        !self.pinned && self.launch <= completed && self.is_free_of_reads()
    }

    fn is_free_of_reads(&self) -> bool {
        self.ticket.as_ref().is_none_or(|t| t.is_done())
    }
}

/// How an expert is wanted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// By the current layer.
    Now,
    /// Probably by the next layer: after everything wanted now, and only through the window.
    Ahead,
}

/// Counters since the last [`NativeExpertArena::take_stats`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ArenaStats {
    pub hits: u64,
    pub misses: u64,
    /// Read-aheads started, and how many the next layer then picked.
    pub ahead: u64,
    pub ahead_used: u64,
    pub waited: Duration,
}

pub struct NativeExpertArena {
    // Declared before the memory it writes: fields drop in order, and dropping it joins the readers.
    io: ReadPool,
    index: NativeExpertIndex,
    cache: ExpertCache,
    slots: Vec<SlotState>,
    table: PinnedHostBuffer,
    _memory: Vec<PinnedHostBuffer>,
    launches: u64,
    completed: u64,
    stats: ArenaStats,
}

fn page_floor(at: u64) -> u64 {
    at - at % PAGE as u64
}

/// The pages covering `[at, at + bytes)`, into `dst`; the run then starts at `dst + at % PAGE`.
fn pages(at: u64, bytes: usize, dst: usize) -> Span {
    let from = page_floor(at);
    let need = (at - from) as usize + bytes;
    Span {
        at: from,
        dst: dst as *mut u8,
        len: need.next_multiple_of(PAGE),
        need,
    }
}

/// Bytes the arena may take now.
fn budget(gpu: &dyn GpuBackend, sequences: usize) -> Result<(u64, u64)> {
    ensure!(
        gpu.is_unified_memory(),
        "serving the published DeepSeek-V4.1 experts needs unified memory (DGX Spark): the kernels \
         read them from page-locked host memory"
    );
    let over = floor_override_selected();
    let floor = if over {
        0
    } else {
        memavailable_floor_bytes()? as u64
    };
    let headroom = effective_fq4_uma_headroom_bytes(
        HEADROOM_BYTES + sequences as u64 * SEQUENCE_BYTES,
        resolve_fq4_watch_floor_bytes(|k| std::env::var(k).ok()),
        floor,
        over,
        None,
    );
    let available = match mem_available_bytes() {
        Some(b) => b as u64,
        None => gpu.free_memory().context("querying free memory")? as u64,
    };
    let fits = available.saturating_sub(headroom);
    let bytes = match std::env::var(ARENA_BUDGET_GB_ENV) {
        Ok(raw) => {
            let gb: f64 = raw
                .trim()
                .parse()
                .with_context(|| format!("{ARENA_BUDGET_GB_ENV}={raw:?}: not a number"))?;
            ensure!(gb > 0.0, "{ARENA_BUDGET_GB_ENV}={raw:?} must be positive");
            (gb * 1e9) as u64
        }
        Err(_) => fits,
    };
    Ok((bytes, headroom))
}

impl NativeExpertArena {
    /// Index the checkpoint's routed experts and page-lock memory for as many as fit beside the
    /// state of `sequences` sequences.
    pub fn load(
        model_dir: &Path,
        layers: usize,
        sequences: usize,
        shared: &SharedGpu,
    ) -> Result<Self> {
        // The arena page-locks most of the machine's memory and the kernel can move none of it. With
        // little memory free, each huge page a fresh buffer asks for makes it search all of that
        // for 2 MB to vacate: prompts of 8,000 tokens then took up to a minute instead of 16 s.
        if let Err(e) = spark_runtime::huge_pages::disable() {
            tracing::warn!("could not turn huge pages off ({e}): long prompts may stall");
        }
        let (bytes, headroom) = budget(shared.as_ref(), sequences)?;
        let slots = ((bytes / SLOT_BYTES as u64) as usize).min(layers * EXPERTS);
        ensure!(
            slots >= MIN_SLOTS,
            "{:.1} GB is too little memory for the routed-expert cache (minimum {:.1} GB, after \
             keeping {:.1} GB free): lower --max-seq-len or --max-batch-size, or stop what else is \
             using this machine's memory",
            bytes as f64 / 1e9,
            (MIN_SLOTS * SLOT_BYTES) as f64 / 1e9,
            headroom as f64 / 1e9
        );
        Self::with_slots(model_dir, layers, shared.as_ref(), slots, headroom as usize)
    }

    /// As [`Self::load`] with an explicit slot count, stopping early if free memory would fall
    /// below `floor` bytes.
    pub fn with_slots(
        model_dir: &Path,
        layers: usize,
        gpu: &dyn GpuBackend,
        want: usize,
        floor: usize,
    ) -> Result<Self> {
        Self::with_index(
            NativeExpertIndex::open(model_dir, layers)?,
            gpu,
            want,
            floor,
        )
    }

    fn with_index(
        index: NativeExpertIndex,
        gpu: &dyn GpuBackend,
        want: usize,
        floor: usize,
    ) -> Result<Self> {
        let started = Instant::now();
        let io = ReadPool::open(&index.files)?;
        let mut memory = Vec::new();
        let mut slots = Vec::with_capacity(want);
        while slots.len() < want {
            let n = (want - slots.len()).min(SLOTS_PER_ALLOC);
            // One spare page: only page-locked memory from the CUDA driver starts on one.
            let bytes = n * SLOT_BYTES + PAGE;
            if mem_available_bytes().is_some_and(|free| free < floor + bytes) {
                break;
            }
            let buf = gpu
                .alloc_host_pinned(bytes)
                .with_context(|| format!("page-locking expert slots {}..", slots.len()))?;
            let base = (buf.as_ptr() as usize).next_multiple_of(PAGE);
            slots.extend((0..n).map(|i| SlotState {
                base: base + i * SLOT_BYTES,
                ..SlotState::default()
            }));
            memory.push(buf);
        }
        ensure!(
            slots.len() >= want.min(MIN_SLOTS),
            "only {} routed-expert slots fit in memory (minimum {MIN_SLOTS})",
            slots.len()
        );
        let table = gpu.alloc_host_pinned(index.len() * PTRS * 8)?;
        let window = WINDOW.min(slots.len() / 4);
        tracing::info!(
            "NATIVE_EXPERTS_ENGAGED: DeepSeek-V4.1 published FP4 experts, {}/{} in memory \
             ({:.1} GB, {:.0}%), the rest read from the checkpoint ({} reads); ready in {:.1} s",
            slots.len(),
            index.len(),
            (slots.len() * SLOT_BYTES) as f64 / 1e9,
            100.0 * slots.len() as f64 / index.len() as f64,
            if io.is_direct() { "direct" } else { "buffered" },
            started.elapsed().as_secs_f64()
        );
        Ok(Self {
            cache: ExpertCache::new(index.len(), slots.len(), window),
            io,
            index,
            slots,
            table,
            _memory: memory,
            launches: 0,
            completed: 0,
            stats: ArenaStats::default(),
        })
    }

    /// The pointer table, as the kernels see it.
    pub fn table(&self) -> DevicePtr {
        DevicePtr(self.table.as_ptr() as u64)
    }

    pub fn layers(&self) -> usize {
        self.index.len() / EXPERTS
    }

    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// The replacement policy, to report use to.
    pub fn cache(&mut self) -> &mut ExpertCache {
        &mut self.cache
    }

    pub fn take_stats(&mut self) -> ArenaStats {
        std::mem::take(&mut self.stats)
    }

    /// `None` when `id` is not in memory; otherwise whether its bytes have arrived. A failed read
    /// has not: [`Self::wait`] reports it.
    pub fn arrived(&self, id: usize) -> Option<bool> {
        let slot = &self.slots[self.cache.slot_of(id)? as usize];
        Some(slot.ticket.as_ref().is_none_or(|t| t.landed()))
    }

    /// Hold expert `id` in memory until [`Self::launched`], starting its read
    /// if it is not there. `false` when every slot is held or still read by the GPU: synchronize,
    /// call [`Self::synced`], and ask again.
    pub fn hold(&mut self, id: usize, want: Want) -> Result<bool> {
        let (slots, done) = (&self.slots, self.completed);
        let free = |s: u32| slots[s as usize].is_free(done);
        if let Some(slot) = self.cache.slot_of(id) {
            if want == Want::Now {
                self.stats.hits += 1;
                self.cache.promote(id, free);
            }
            self.slots[slot as usize].pinned = true;
            return Ok(true);
        }
        let Some(slot) = self.cache.place(id, want == Want::Ahead, free) else {
            return Ok(false);
        };
        match want {
            Want::Now => self.stats.misses += 1,
            Want::Ahead => self.stats.ahead += 1,
        }
        let x = *self.index.extent(id)?;
        let base = self.slots[slot as usize].base;
        let (w, s) = (
            pages(x.weights, WEIGHT_BYTES, base),
            pages(x.scales, SCALE_BYTES, base + SCALES_AT),
        );
        let (w0, s0) = (
            base as u64 + x.weights % PAGE as u64,
            (base + SCALES_AT) as u64 + x.scales % PAGE as u64,
        );
        for i in 0..3 {
            for (part, at) in [
                (2 * i, w0 + u64::from(x.weight_at[i])),
                (2 * i + 1, s0 + u64::from(x.scale_at[i])),
            ] {
                let o = (id * PTRS + part) * 8;
                self.table.as_mut_slice()[o..o + 8].copy_from_slice(&at.to_ne_bytes());
            }
        }
        // SAFETY: both spans lie inside this slot (`SLOT_BYTES` covers the pages of each run), which
        // `_memory` keeps allocated until after `io` has joined its readers. `place` only returned
        // it because no launched kernel and no earlier read uses it, and `is_free` keeps it from
        // being handed out again until this ticket completes.
        let ticket = match unsafe { self.io.read(x.file, &[w, s], want == Want::Ahead) } {
            Ok(t) => t,
            Err(e) => {
                self.cache.discard(id);
                return Err(e);
            }
        };
        let state = &mut self.slots[slot as usize];
        state.pinned = true;
        state.ticket = Some(ticket);
        Ok(true)
    }

    /// Block until the bytes of a held expert have arrived.
    pub fn wait(&mut self, id: usize) -> Result<()> {
        let Some(slot) = self.cache.slot_of(id) else {
            bail!("routed expert {id} is not held");
        };
        let state = &mut self.slots[slot as usize];
        let Some(ticket) = state.ticket.clone() else {
            return Ok(());
        };
        if !ticket.is_done() {
            let t = Instant::now();
            let _ = ticket.wait();
            self.stats.waited += t.elapsed();
        }
        state.ticket = None;
        ticket.wait().inspect_err(|_| {
            state.pinned = false;
            self.cache.discard(id);
        })
    }

    /// Kernels reading the held experts `ids` were launched: they may be evicted after the next
    /// [`Self::synced`].
    pub fn launched(&mut self, ids: impl IntoIterator<Item = usize>) {
        self.launches += 1;
        for id in ids {
            if let Some(slot) = self.cache.slot_of(id) {
                let state = &mut self.slots[slot as usize];
                state.pinned = false;
                state.launch = self.launches;
            }
        }
    }

    /// Give up everything held, after a pass that failed half-way.
    pub fn release_all(&mut self) {
        for s in &mut self.slots {
            s.pinned = false;
        }
    }

    /// The GPU has finished everything launched so far.
    pub fn synced(&mut self) {
        self.completed = self.launches;
    }

    /// A held read-ahead turned out to be wanted.
    pub fn guessed_right(&mut self) {
        self.stats.ahead_used += 1;
    }

    /// Give up a held read-ahead that is not wanted. If its bytes have arrived it stays in memory
    /// until its slot is needed; if not, what has not been read yet is not read.
    pub fn drop_read_ahead(&mut self, id: usize) {
        let Some(slot) = self.cache.slot_of(id) else {
            return;
        };
        let state = &mut self.slots[slot as usize];
        state.pinned = false;
        if let Some(t) = state.ticket.as_ref().filter(|t| !t.is_done()) {
            t.drop_reads();
            self.cache.discard(id);
        }
    }

    /// The layer the read-aheads were for has started.
    pub fn read_ahead_is_due(&self) {
        self.io.promote_read_ahead();
    }
}

#[cfg(test)]
#[path = "native_arena_tests.rs"]
mod tests;
