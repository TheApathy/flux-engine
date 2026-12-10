// SPDX-License-Identifier: AGPL-3.0-only

//! Bounded model-owned position-free graph lifecycle. All device I/O is supplied.
use std::ffi::OsStr;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

/// Failed enqueues poison the enclosing model even if its caller restores a
/// speculative snapshot or catches a panic. No ordinary decode may slip past.
pub fn with_failure_owner<T, E>(
    operation: impl FnOnce() -> Result<T, E>,
    poison: impl FnOnce(),
) -> Result<T, E> {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => {
            poison();
            Err(error)
        }
        Err(payload) => {
            poison();
            resume_unwind(payload)
        }
    }
}

#[derive(Clone, Copy)]
pub struct Setting(bool);
impl Setting {
    pub fn parse(value: Option<&OsStr>) -> Result<Self, String> {
        match value {
            None => Ok(Self(false)),
            Some(v) if v == "0" => Ok(Self(false)),
            Some(v) if v == "1" => Ok(Self(true)),
            _ => Err("ATLAS_GLM53_FFN_GRAPHS must be absent or exactly 0 or 1".into()),
        }
    }
    pub fn enabled(self) -> bool {
        self.0
    }
}

/// Verification keys occupy `0..294` (rows 2..=8 x MoE layers 3..=44). The
/// scalar decode walk (rows = 1) has its own 42-entry band at `294..336`, so a
/// one-row graph can never be confused with a verification graph and the
/// verification key space stays exactly what it was.
pub const VERIFY_ENTRIES: usize = 294;
pub const SCALAR_ENTRIES: usize = 42;
pub const ENTRIES: usize = VERIFY_ENTRIES + SCALAR_ENTRIES;
/// `row_counts` index of the scalar band.
pub const SCALAR_ROW_SLOT: usize = 7;

/// Auxiliary position-free verification slots per row count (`rows in 2..=8`):
/// prologue (`ExpandMhc + PreAttention(0)`) plus dense FFN layers `0..=2`
/// (`PostAttention(L) + Ffn(Dense, L) + PostFfn(L) + PreAttention(L+1)`).
pub const VERIFY_AUX_SLOTS_PER_ROW: usize = 4;
pub const VERIFY_AUX_ENTRIES: usize = 7 * VERIFY_AUX_SLOTS_PER_ROW;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyAuxStage {
    /// `ExpandMhc` + `PreAttention { layer: 0 }`.
    Prologue,
    /// `PostAttention { layer }` + `Ffn { layer, Dense }` + `PostFfn { layer }` + `PreAttention { layer: layer + 1 }`.
    Dense(u32),
}

/// Map a verification row count (`2..=8`) and auxiliary stage into `0..VERIFY_AUX_ENTRIES`.
pub fn verify_aux_slot(rows: u32, stage: VerifyAuxStage) -> Result<usize, String> {
    if !(2..=8).contains(&rows) {
        return Err("auxiliary verify graph requires verification rows 2..=8".into());
    }
    let stage_offset = match stage {
        VerifyAuxStage::Prologue => 0,
        VerifyAuxStage::Dense(layer) if layer <= 2 => 1 + layer as usize,
        VerifyAuxStage::Dense(_) => {
            return Err("auxiliary dense verify graph requires layer 0..=2".into());
        }
    };
    Ok((rows - 2) as usize * VERIFY_AUX_SLOTS_PER_ROW + stage_offset)
}

#[derive(Clone, Copy)]
pub struct Key(usize);
impl Key {
    pub fn new(rows: u32, layer: u32) -> Result<Self, String> {
        if !(2..=8).contains(&rows) || !(3..=44).contains(&layer) {
            return Err("FFN graph requires verification rows2..8 and MoE layer3..44".into());
        }
        Ok(Self(((rows - 2) * 42 + layer - 3) as usize))
    }

    /// One-row decode walk key (`ATLAS_GLM53_FFN_GRAPHS_SCALAR=1`).
    pub fn new_scalar(layer: u32) -> Result<Self, String> {
        if !(3..=44).contains(&layer) {
            return Err("scalar FFN graph requires MoE layer3..44".into());
        }
        Ok(Self(VERIFY_ENTRIES + (layer - 3) as usize))
    }

    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub stream: u64,
    /// Model-owned workspace, scratch and pointer-table allocation identities.
    pub owners: [u64; 3],
}

pub trait GraphIo {
    fn dispatch(&mut self) -> Result<(), String>;
    fn begin(&mut self, stream: u64) -> Result<(), String>;
    fn end(&mut self, stream: u64) -> Result<u64, String>;
    fn launch(&mut self, graph: u64, stream: u64) -> Result<(), String>;
    fn synchronize(&mut self, stream: u64) -> Result<(), String>;
    fn destroy(&mut self, graph: u64) -> Result<(), String>;
}

#[derive(Clone, Copy)]
enum Entry {
    Cold,
    Warm,
    Ready(u64),
}

/// Execute one entry through the fail-closed Cold -> Warm -> Ready state machine.
/// Returns the counter index (`0` = cold warm-up, `1` = capture+launch, `2` = replay).
fn execute_entry(
    entry: &mut Entry,
    unreclaimable: &mut bool,
    stream: u64,
    io: &mut impl GraphIo,
) -> Result<usize, String> {
    match *entry {
        Entry::Cold => {
            io.dispatch()?;
            *entry = Entry::Warm;
            Ok(0)
        }
        Entry::Warm => {
            *unreclaimable = true;
            let begin = io.begin(stream);
            *unreclaimable = false;
            begin?;
            let body = catch_unwind(AssertUnwindSafe(|| io.dispatch()));
            // A successful begin requires exactly one end even when the
            // body fails or panics. Partial captured graphs are never run.
            *unreclaimable = true;
            let end = catch_unwind(AssertUnwindSafe(|| io.end(stream)));
            if matches!(&end, Ok(Ok(_))) {
                *unreclaimable = false;
            }
            if !matches!(&body, Ok(Ok(()))) {
                let cleanup = match end {
                    Ok(Ok(graph)) if graph != 0 => {
                        *entry = Entry::Ready(graph);
                        *unreclaimable = true;
                        match catch_unwind(AssertUnwindSafe(|| io.destroy(graph))) {
                            Ok(Ok(())) => {
                                *unreclaimable = false;
                                *entry = Entry::Warm;
                                Ok(())
                            }
                            Ok(Err(error)) => {
                                *unreclaimable = false;
                                Err(error)
                            }
                            Err(_) => Err("graph cleanup panicked; owner retained".into()),
                        }
                    }
                    Ok(Ok(_)) => Err("capture returned null graph".into()),
                    Ok(Err(error)) => Err(error),
                    Err(_) => Err("end capture panicked".into()),
                };
                match body {
                    Err(payload) => resume_unwind(payload),
                    Ok(Err(error)) => {
                        return Err(format!("capture body: {error}; cleanup: {cleanup:?}"));
                    }
                    Ok(Ok(())) => unreachable!(),
                }
            }
            let graph = match end {
                Ok(result) => result?,
                Err(payload) => resume_unwind(payload),
            };
            if graph == 0 {
                return Err("capture returned null executable graph".into());
            }
            // Retain ownership before the fallible launch. A failed launch
            // requires draining before any buffers or graph can be freed.
            *entry = Entry::Ready(graph);
            io.launch(graph, stream)?;
            Ok(1)
        }
        Entry::Ready(graph) => {
            io.launch(graph, stream)?;
            Ok(2)
        }
    }
}

fn destroy_ready_entries(
    entries: &mut [Entry],
    unreclaimable: &mut bool,
    io: &mut impl GraphIo,
) -> Result<(), String> {
    for entry in entries {
        if let Entry::Ready(graph) = *entry {
            *unreclaimable = true;
            let destroyed = io.destroy(graph);
            *unreclaimable = false;
            destroyed?;
            *entry = Entry::Cold;
        }
    }
    Ok(())
}

pub struct GraphCache {
    entries: [Entry; ENTRIES],
    verify_binding: Option<Binding>,
    scalar_binding: Option<Binding>,
    poisoned: bool,
    unreclaimable: bool,
    counts: [u64; 3],
    row_counts: [[u64; 3]; 8],
}
impl GraphCache {
    pub fn new() -> Self {
        Self {
            entries: [Entry::Cold; ENTRIES],
            verify_binding: None,
            scalar_binding: None,
            poisoned: false,
            unreclaimable: false,
            counts: [0; 3],
            row_counts: [[0; 3]; 8],
        }
    }

    pub fn counts(&self) -> [u64; 3] {
        self.counts
    }

    pub fn row_counts(&self) -> [[u64; 3]; 8] {
        self.row_counts
    }

    pub fn execute(
        &mut self,
        key: Key,
        binding: Binding,
        io: &mut impl GraphIo,
    ) -> Result<(), String> {
        if self.poisoned {
            return Err("FFN graph owner is poisoned".into());
        }
        if binding.stream == 0 || binding.owners.contains(&0) {
            return Err("FFN graph needs a nonzero stream and live model owners".into());
        }
        let binding_slot = if key.0 >= VERIFY_ENTRIES {
            &mut self.scalar_binding
        } else {
            &mut self.verify_binding
        };
        if binding_slot.is_some_and(|previous| previous != binding) {
            return Err("FFN graph model/stream binding changed".into());
        }
        *binding_slot = Some(binding);
        // Any I/O error or panic leaves the entire owner unusable, including
        // failed warm-up. Never retry an invocation that may have queued work.
        self.poisoned = true;
        let phase = execute_entry(
            &mut self.entries[key.0],
            &mut self.unreclaimable,
            binding.stream,
            io,
        )?;
        self.counts[phase] += 1;
        self.row_counts[key.0 / 42][phase] += 1;
        self.poisoned = false;
        Ok(())
    }

    /// Successful graph destruction precedes all model-buffer teardown. On
    /// fence/destroy failure the failed handle and remaining owners are kept.
    pub fn drain(&mut self, io: &mut impl GraphIo) -> Result<(), String> {
        self.poisoned = true;
        if self.unreclaimable {
            return Err(
                "FFN graph ownership indeterminate; retain model until process teardown".into(),
            );
        }
        let mut synced_stream: Option<u64> = None;
        for binding in [self.verify_binding, self.scalar_binding]
            .into_iter()
            .flatten()
        {
            if synced_stream != Some(binding.stream) {
                io.synchronize(binding.stream)?;
                synced_stream = Some(binding.stream);
            }
        }
        if synced_stream.is_some() {
            destroy_ready_entries(&mut self.entries, &mut self.unreclaimable, io)?;
        }
        Ok(())
    }
}

/// Bounded, position-free graph cache for `N` static execution slots.
///
/// Shares the same fail-closed, unwind-safe Cold -> Warm -> Ready -> Drain
/// lifecycle as [`GraphCache`].
pub struct FixedGraphCache<const N: usize> {
    entries: [Entry; N],
    binding: Option<Binding>,
    poisoned: bool,
    unreclaimable: bool,
    counts: [u64; 3],
}

impl<const N: usize> FixedGraphCache<N> {
    pub fn new() -> Self {
        Self {
            entries: [Entry::Cold; N],
            binding: None,
            poisoned: false,
            unreclaimable: false,
            counts: [0; 3],
        }
    }

    pub fn counts(&self) -> [u64; 3] {
        self.counts
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Returns true if `binding` is valid and either matches the already-pinned
    /// binding or this cache has not yet been claimed.
    pub fn matches_or_unclaimed(&self, binding: Binding) -> bool {
        binding.stream != 0
            && !binding.owners.contains(&0)
            && self.binding.is_none_or(|previous| previous == binding)
    }

    pub fn execute(
        &mut self,
        slot: usize,
        binding: Binding,
        io: &mut impl GraphIo,
    ) -> Result<(), String> {
        if self.poisoned {
            return Err("static graph owner is poisoned".into());
        }
        if slot >= N {
            return Err(format!("static graph slot {slot} out of range (max {N})"));
        }
        if binding.stream == 0 || binding.owners.contains(&0) {
            return Err("static graph needs a nonzero stream and live model owners".into());
        }
        if self.binding.is_some_and(|previous| previous != binding) {
            return Err("static graph model/stream binding changed".into());
        }
        self.binding = Some(binding);
        self.poisoned = true;
        let phase = execute_entry(
            &mut self.entries[slot],
            &mut self.unreclaimable,
            binding.stream,
            io,
        )?;
        self.counts[phase] += 1;
        self.poisoned = false;
        Ok(())
    }

    /// Terminal drain: synchronize the bound stream and destroy every Ready graph.
    pub fn drain(&mut self, io: &mut impl GraphIo) -> Result<(), String> {
        self.poisoned = true;
        if self.unreclaimable {
            return Err(
                "static graph ownership indeterminate; retain model until process teardown".into(),
            );
        }
        if let Some(binding) = self.binding {
            io.synchronize(binding.stream)?;
            destroy_ready_entries(&mut self.entries, &mut self.unreclaimable, io)?;
        }
        Ok(())
    }

    /// Drain all graphs and, if teardown succeeds cleanly, unbind and clear poison
    /// so a reset request sequence may re-arm cleanly.
    pub fn drain_and_reset(&mut self, io: &mut impl GraphIo) -> Result<(), String> {
        self.drain(io)?;
        self.entries = [Entry::Cold; N];
        self.binding = None;
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(test)]
mod fixed_graph_tests {
    use super::*;

    #[derive(Default)]
    struct MockIo {
        calls: Vec<&'static str>,
        fail: Option<&'static str>,
        panic_body: bool,
        next_handle: u64,
    }

    impl MockIo {
        fn record(&mut self, name: &'static str) -> Result<(), String> {
            self.calls.push(name);
            if self.fail == Some(name) {
                Err(name.into())
            } else {
                Ok(())
            }
        }
    }

    impl GraphIo for MockIo {
        fn dispatch(&mut self) -> Result<(), String> {
            self.record("body")?;
            assert!(!self.panic_body, "injected panic");
            Ok(())
        }
        fn begin(&mut self, _: u64) -> Result<(), String> {
            self.record("begin")
        }
        fn end(&mut self, _: u64) -> Result<u64, String> {
            self.record("end")?;
            self.next_handle += 1;
            Ok(100 + self.next_handle)
        }
        fn launch(&mut self, graph: u64, _: u64) -> Result<(), String> {
            assert!(graph > 100);
            self.record("launch")
        }
        fn synchronize(&mut self, _: u64) -> Result<(), String> {
            self.record("fence")
        }
        fn destroy(&mut self, graph: u64) -> Result<(), String> {
            assert!(graph > 100);
            self.record("destroy")
        }
    }

    fn test_binding(stream: u64) -> Binding {
        Binding {
            stream,
            owners: [11, 22, 33],
        }
    }

    #[test]
    fn verify_aux_slot_covers_all_28_entries_uniquely_and_rejects_invalid() {
        let mut seen = [false; VERIFY_AUX_ENTRIES];
        for rows in 2..=8 {
            for stage in [
                VerifyAuxStage::Prologue,
                VerifyAuxStage::Dense(0),
                VerifyAuxStage::Dense(1),
                VerifyAuxStage::Dense(2),
            ] {
                let slot = verify_aux_slot(rows, stage).unwrap();
                assert!(!seen[slot], "duplicate aux slot {slot}");
                seen[slot] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
        for (rows, stage) in [
            (0, VerifyAuxStage::Prologue),
            (1, VerifyAuxStage::Prologue),
            (9, VerifyAuxStage::Prologue),
            (4, VerifyAuxStage::Dense(3)),
            (4, VerifyAuxStage::Dense(44)),
        ] {
            assert!(verify_aux_slot(rows, stage).is_err());
        }
    }

    #[test]
    fn fixed_cache_lifecycle_binding_guard_and_reset_work() {
        let mut cache = FixedGraphCache::<6>::new();
        let mut io = MockIo::default();
        let b1 = test_binding(7);
        let b2 = test_binding(8);
        assert!(cache.matches_or_unclaimed(b1));
        assert!(!cache.matches_or_unclaimed(Binding { stream: 0, ..b1 }));

        // Cold -> Warm -> Ready
        cache.execute(0, b1, &mut io).unwrap();
        assert_eq!(io.calls, ["body"]);
        assert!(cache.matches_or_unclaimed(b1));
        assert!(!cache.matches_or_unclaimed(b2));
        assert!(cache.execute(0, b2, &mut io).is_err());
        assert!(cache.execute(6, b1, &mut io).is_err());

        io.calls.clear();
        cache.execute(0, b1, &mut io).unwrap();
        assert_eq!(io.calls, ["begin", "body", "end", "launch"]);

        io.calls.clear();
        cache.execute(0, b1, &mut io).unwrap();
        assert_eq!(io.calls, ["launch"]);
        assert_eq!(cache.counts(), [1, 1, 1]);

        // Poison on failure, then recover cleanly via drain_and_reset
        io.calls.clear();
        io.fail = Some("body");
        assert!(cache.execute(1, b1, &mut io).is_err());
        assert!(cache.is_poisoned());

        io.calls.clear();
        io.fail = None;
        cache.drain_and_reset(&mut io).unwrap();
        assert_eq!(io.calls, ["fence", "destroy"]);
        assert!(!cache.is_poisoned());
        assert!(cache.matches_or_unclaimed(b2));

        // Can re-arm on a new stream after reset
        io.calls.clear();
        cache.execute(0, b2, &mut io).unwrap();
        assert_eq!(io.calls, ["body"]);

        // Terminal drain keeps cache poisoned
        io.calls.clear();
        cache.drain(&mut io).unwrap();
        assert!(cache.is_poisoned());
        assert!(cache.execute(0, b2, &mut io).is_err());
    }
}
