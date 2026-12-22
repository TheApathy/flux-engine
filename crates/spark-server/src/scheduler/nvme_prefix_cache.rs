// SPDX-License-Identifier: AGPL-3.0-only

//! Automatic L2 NVMe persistent prefix & hybrid recurrent snapshot tier
//! (`FLUX_PREFIX_CACHE_DIR` / `--prefix-cache-dir`) behind L1 RAM `PrefixCache`.
//!
//! Coordinates:
//! 1. Zero-I/O manifest probes (`contains_bytes`) before prefill begins,
//!    faulting in KV pages + QSA side-caches + GDN `h_state`/`conv_state` +
//!    Qwen4 PLE `conv_state` on hit and promoting into L1 `RadixTree`.
//! 2. Exact grid-aligned prefill boundary stepping so recurrent GDN/PLE state
//!    is captured at exact `grid_tokens` positions without retroactive replay.
//! 3. Best-effort write-behind at prefill grid boundaries and sequence completion
//!    that logs `WARN`/`DEBUG` on I/O or endurance-cap refusals and never fails
//!    a user request.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::{Mutex, RwLock};
use spark_model::traits::{Model, SequenceState};
use spark_storage::{
    PrefixSnapshotKey, PrefixSnapshotStore, PrefixSnapshotStoreConfig, StorePutOutcome,
};

use crate::api::kv_prefetch::KvPrefetcher;

/// Per-instance telemetry snapshot for [`NvmePrefixCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NvmePrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub hit_tokens: u64,
    pub saves: u64,
    pub errors: u64,
}

/// Shared persistent L2 NVMe prefix snapshot coordinator.
pub(crate) struct NvmePrefixCache {
    store: Arc<Mutex<PrefixSnapshotStore>>,
    prefetcher: Option<Arc<KvPrefetcher>>,
    hits: AtomicU64,
    misses: AtomicU64,
    hit_tokens: AtomicU64,
    saves: AtomicU64,
    errors: AtomicU64,
}

static GLOBAL_NVME_PREFIX_CACHE: OnceLock<RwLock<Option<Arc<NvmePrefixCache>>>> = OnceLock::new();
static REGISTERED_MODEL_DIGEST: OnceLock<RwLock<Option<String>>> = OnceLock::new();

thread_local! {
    static THREAD_LOCAL_NVME_CACHE: RefCell<Option<Option<Arc<NvmePrefixCache>>>> =
        const { RefCell::new(None) };
}

fn global_cell() -> &'static RwLock<Option<Arc<NvmePrefixCache>>> {
    GLOBAL_NVME_PREFIX_CACHE.get_or_init(|| RwLock::new(None))
}

fn digest_cell() -> &'static RwLock<Option<String>> {
    REGISTERED_MODEL_DIGEST.get_or_init(|| RwLock::new(None))
}

/// RAII thread-local override isolating [`NvmePrefixCache`] across concurrent unit tests.
pub(crate) struct ScopedNvmePrefixCacheGuard {
    prev: Option<Option<Arc<NvmePrefixCache>>>,
}

impl ScopedNvmePrefixCacheGuard {
    #[allow(dead_code)]
    pub(crate) fn install(cache: Option<Arc<NvmePrefixCache>>) -> Self {
        let prev = THREAD_LOCAL_NVME_CACHE.with(|slot| slot.borrow_mut().replace(cache));
        Self { prev }
    }
}

impl Drop for ScopedNvmePrefixCacheGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        THREAD_LOCAL_NVME_CACHE.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

impl NvmePrefixCache {
    /// Wrap a shared [`PrefixSnapshotStore`] and optional [`KvPrefetcher`].
    #[must_use]
    pub(crate) fn new(
        store: Arc<Mutex<PrefixSnapshotStore>>,
        prefetcher: Option<Arc<KvPrefetcher>>,
    ) -> Self {
        Self {
            store,
            prefetcher,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            hit_tokens: AtomicU64::new(0),
            saves: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        }
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn stats(&self) -> NvmePrefixCacheStats {
        NvmePrefixCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            hit_tokens: self.hit_tokens.load(Ordering::Relaxed),
            saves: self.saves.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
        }
    }

    fn record_hit(&self, restored_tokens: usize) {
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.hit_tokens
            .fetch_add(restored_tokens as u64, Ordering::Relaxed);
        crate::metrics::NVME_PREFIX_CACHE_HITS_TOTAL.inc();
        crate::metrics::NVME_PREFIX_CACHE_HIT_TOKENS_TOTAL.inc_by(restored_tokens as u64);
        spark_runtime::prefix_cache::record_cache_hit(restored_tokens);
    }

    fn record_miss(&self) {
        self.misses.fetch_add(1, Ordering::Relaxed);
        crate::metrics::NVME_PREFIX_CACHE_MISSES_TOTAL.inc();
    }

    fn record_save(&self) {
        self.saves.fetch_add(1, Ordering::Relaxed);
        crate::metrics::NVME_PREFIX_CACHE_SAVES_TOTAL.inc();
    }

    fn record_error(&self) {
        self.errors.fetch_add(1, Ordering::Relaxed);
        crate::metrics::NVME_PREFIX_CACHE_ERRORS_TOTAL.inc();
    }

    /// Build from an initialized [`KvPrefetcher`] if its underlying store is enabled.
    #[must_use]
    pub(crate) fn from_prefetcher(prefetcher: &Arc<KvPrefetcher>) -> Option<Arc<Self>> {
        let store = prefetcher.shared_store()?;
        Some(Arc::new(Self::new(store, Some(Arc::clone(prefetcher)))))
    }

    /// Underlying store handle.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn store(&self) -> &Arc<Mutex<PrefixSnapshotStore>> {
        &self.store
    }

    /// Effective snapshot grid rounded up to a positive multiple of `block_size`.
    #[must_use]
    pub(crate) fn effective_grid(&self, block_size: usize) -> Option<usize> {
        if block_size == 0 {
            return None;
        }
        let raw = self.store.lock().config().grid_tokens;
        if raw == 0 {
            return None;
        }
        if raw.is_multiple_of(block_size) {
            Some(raw)
        } else {
            raw.div_ceil(block_size).checked_mul(block_size)
        }
    }
}

/// Install or clear the process-global [`NvmePrefixCache`].
pub(crate) fn install_global(cache: Option<Arc<NvmePrefixCache>>) {
    *global_cell().write() = cache;
}

/// Lazily initialize the process-global [`NvmePrefixCache`] from `FLUX_PREFIX_CACHE_DIR`
/// if no store has been installed yet (e.g. standalone `scheduler::run` callers).
pub(crate) fn ensure_from_env() {
    if active().is_some() {
        return;
    }
    let Ok(Some(cfg)) = PrefixSnapshotStoreConfig::from_env_or_path(None) else {
        return;
    };
    match PrefixSnapshotStore::open(cfg) {
        Ok(store) => {
            tracing::info!(
                dir = %store.config().dir.display(),
                entries = store.len(),
                grid_tokens = store.config().grid_tokens,
                "Scheduler initialized persistent L2 NVMe PrefixSnapshotStore from env"
            );
            install_global(Some(Arc::new(NvmePrefixCache::new(
                Arc::new(Mutex::new(store)),
                None,
            ))));
        }
        Err(err) => {
            tracing::warn!(
                "Scheduler failed to open FLUX_PREFIX_CACHE_DIR (NVMe L2 disabled): {err:#}"
            );
        }
    }
}

/// Currently active [`NvmePrefixCache`] (thread-local test override first, else global).
#[must_use]
pub(crate) fn active() -> Option<Arc<NvmePrefixCache>> {
    let tls = THREAD_LOCAL_NVME_CACHE.with(|slot| slot.borrow().clone());
    match tls {
        Some(override_opt) => override_opt,
        None => global_cell().read().clone(),
    }
}

/// Record the active model's deterministic snapshot digest so `/v1/kv_cache/prefetch`
/// defaults to the exact same key namespace when callers omit `model_digest`.
pub(crate) fn register_model_meta(model: &dyn Model) {
    if let Some((digest, _, _)) = model.prefix_snapshot_key_meta() {
        *digest_cell().write() = Some(digest);
    }
}

/// Return the currently registered model snapshot digest, if any.
#[must_use]
pub(crate) fn registered_model_digest() -> Option<String> {
    digest_cell().read().clone()
}

fn salted_model_digest(model_digest: String, cache_salt: u64) -> String {
    if cache_salt == 0 {
        model_digest
    } else {
        format!("{model_digest}#salt={cache_salt:016x}")
    }
}

/// Outcome of probing L2 NVMe prefix cache before prefill begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NvmeRestoreOutcome {
    /// Normal hit or miss without reallocating the sequence slot.
    Unchanged(usize),
    /// An aborted import was rolled back cleanly (`free_sequence` + fresh
    /// `alloc_sequence_on`); callers must start cold from token 0 and refresh
    /// slot-scoped metadata (`reset_proof`, `qwen4_batch_route`).
    ResetAfterAbort,
}

/// Fatal failure while resetting dirty GPU state after an aborted NVMe import.
#[derive(Debug)]
pub(crate) enum NvmeRestoreError {
    /// `free_sequence` succeeded and released the slot, then `alloc_sequence_on`
    /// failed. Callers must abort the request without reusing or re-freeing `seq`.
    AllocFailedAfterFree(anyhow::Error),
    /// `free_sequence` failed; `seq` still owns dirty GPU state with its
    /// `block_table` intact and must be quarantined rather than reused or cleared.
    FreeFailed(anyhow::Error),
}

impl std::fmt::Display for NvmeRestoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AllocFailedAfterFree(e) => {
                write!(
                    f,
                    "NVMe L2 rollback alloc_sequence failed after free: {e:#}"
                )
            }
            Self::FreeFailed(e) => {
                write!(
                    f,
                    "NVMe L2 rollback free_sequence failed (quarantining): {e:#}"
                )
            }
        }
    }
}

impl std::error::Error for NvmeRestoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::AllocFailedAfterFree(e) | Self::FreeFailed(e) => Some(e.as_ref()),
        }
    }
}

/// Probe L2 NVMe before prefill begins on `prompt_tokens`.
///
/// Leaves at least 1 trailing prompt token uncached so prefill always computes
/// exact final-token logits. Manifest misses execute strictly in RAM (`BTreeMap`
/// lookup, zero disk reads). Recoverable import failures drain `prefill_stream`,
/// release dirty sequence state, claim a fresh zeroed slot, and return
/// [`NvmeRestoreOutcome::ResetAfterAbort`]. Unrecoverable rollback failures return
/// `Err` so callers fail closed without UAF or silent KV-block leaks.
pub(crate) fn try_restore_before_prefill(
    model: &dyn Model,
    seq: &mut SequenceState,
    prompt_tokens: &[u32],
    prefill_stream: u64,
) -> std::result::Result<NvmeRestoreOutcome, NvmeRestoreError> {
    if seq.collect_prompt_logprobs {
        return Ok(NvmeRestoreOutcome::Unchanged(0));
    }
    let Some(cache) = active() else {
        return Ok(NvmeRestoreOutcome::Unchanged(0));
    };
    let Some((raw_model_digest, kv_dtype, block_size_u32)) = model.prefix_snapshot_key_meta()
    else {
        return Ok(NvmeRestoreOutcome::Unchanged(0));
    };
    let model_digest = salted_model_digest(raw_model_digest, seq.cache_salt);
    let bs = block_size_u32 as usize;
    let Some(grid) = cache.effective_grid(bs) else {
        return Ok(NvmeRestoreOutcome::Unchanged(0));
    };
    if prompt_tokens.len() <= grid {
        return Ok(NvmeRestoreOutcome::Unchanged(0));
    }
    if !seq.block_table.is_empty()
        || seq.seq_len != 0
        || !seq.tokens.is_empty()
        || !model.can_use_nvme_prefix_snapshot(seq, prompt_tokens)
    {
        return Ok(NvmeRestoreOutcome::Unchanged(0));
    }

    let max_grid = ((prompt_tokens.len() - 1) / grid) * grid;
    if max_grid == 0 {
        return Ok(NvmeRestoreOutcome::Unchanged(0));
    }
    let l1_tokens = model.probe_l1_prefix_tokens(seq, prompt_tokens);
    if l1_tokens >= max_grid {
        return Ok(NvmeRestoreOutcome::Unchanged(0));
    }

    let mut probed_any = false;
    let mut candidate = max_grid;
    while candidate >= grid && candidate > l1_tokens {
        probed_any = true;
        let Ok(key) = PrefixSnapshotKey::from_tokens(
            model_digest.clone(),
            kv_dtype,
            block_size_u32,
            &prompt_tokens[..candidate],
        ) else {
            break;
        };

        let staged_payload = cache
            .prefetcher
            .as_ref()
            .and_then(|p| p.take_staged_payload(&key.content_id()));

        let has_manifest_entry = cache.store.lock().contains_bytes(&key).is_some();
        let loaded_payload = if let Some(hot) = staged_payload {
            Some(hot)
        } else if has_manifest_entry {
            let load_res = cache.store.lock().get(&key);
            match load_res {
                Ok(Some(payload)) => Some(payload),
                Ok(None) => None,
                Err(err) => {
                    tracing::warn!(
                        content_id = %key.content_id(),
                        candidate_tokens = candidate,
                        "NVMe L2 prefix snapshot failed integrity/IO check; pruning entry and falling back: {err:#}"
                    );
                    cache.record_error();
                    let _ = cache.store.lock().remove(&key);
                    None
                }
            }
        } else {
            None
        };

        if let Some(payload) = loaded_payload {
            match model.import_prefix_snapshot(seq, &payload) {
                Ok(restored) if restored == candidate && restored < prompt_tokens.len() => {
                    seq.tokens.clear();
                    seq.tokens.extend_from_slice(&prompt_tokens[..restored]);
                    seq.prompt_len = prompt_tokens.len();
                    seq.seq_len = restored;
                    seq.cached_prefix_tokens = restored;
                    if let Err(err) = model.promote_imported_prefix_to_l1(
                        seq,
                        &prompt_tokens[..restored],
                        &payload,
                    ) {
                        tracing::warn!(
                            restored_tokens = restored,
                            "NVMe L2 -> L1 radix promotion warning: {err:#}"
                        );
                    }
                    cache.record_hit(restored);
                    tracing::info!(
                        restored_tokens = restored,
                        prompt_tokens = prompt_tokens.len(),
                        content_id = %key.content_id(),
                        "NVMe L2 prefix snapshot hit"
                    );
                    return Ok(NvmeRestoreOutcome::Unchanged(restored));
                }
                Ok(unexpected) => {
                    tracing::warn!(
                        expected = candidate,
                        unexpected,
                        content_id = %key.content_id(),
                        "NVMe L2 prefix snapshot restored unexpected token count; pruning entry, releasing dirty sequence state, and falling back to cold prefill"
                    );
                    cache.record_error();
                    let _ = cache.store.lock().remove(&key);
                    reset_dirty_sequence_after_aborted_import(model, seq, prefill_stream)?;
                    return Ok(NvmeRestoreOutcome::ResetAfterAbort);
                }
                Err(err) => {
                    tracing::warn!(
                        content_id = %key.content_id(),
                        candidate_tokens = candidate,
                        "NVMe L2 prefix snapshot import refused by model; releasing dirty sequence state and falling back to normal prefill: {err:#}"
                    );
                    cache.record_error();
                    reset_dirty_sequence_after_aborted_import(model, seq, prefill_stream)?;
                    return Ok(NvmeRestoreOutcome::ResetAfterAbort);
                }
            }
        }

        if candidate <= grid {
            break;
        }
        candidate -= grid;
    }

    if probed_any {
        cache.record_miss();
    }
    Ok(NvmeRestoreOutcome::Unchanged(0))
}

/// Drain `prefill_stream`, release any KV blocks allocated by an aborted
/// `import_prefix_snapshot`, and re-claim a freshly zeroed SSM/PLE slot while
/// preserving request-level metadata attached to `seq` before prefill.
///
/// Fails closed on both `free_sequence` error (leaving `seq.block_table` intact
/// for quarantine) and `alloc_sequence_on` error (never touching the freed `seq`).
fn reset_dirty_sequence_after_aborted_import(
    model: &dyn Model,
    seq: &mut SequenceState,
    prefill_stream: u64,
) -> std::result::Result<(), NvmeRestoreError> {
    super::prefill_stream_barrier::drain_before_prefill_cleanup(
        model,
        prefill_stream,
        "NVMe L2 aborted import rollback",
    );
    let saved_session_hash = seq.session_hash;
    let saved_cache_salt = seq.cache_salt;
    let saved_vision_salt = seq.vision_cache_salt_applied;
    let saved_prompt_logprobs = seq.collect_prompt_logprobs;
    let saved_prompt_top_logprobs = seq.collect_prompt_top_logprobs;
    let saved_qwen4_qsa_required = seq.qwen4_qsa_required;

    let clear_cpu_state = |s: &mut SequenceState| {
        s.block_table.clear();
        s.tokens.clear();
        s.seq_len = 0;
        s.cached_prefix_tokens = 0;
        s.marconi_skip_to = 0;
        s.kv_valid_tokens = 0;
        s.prompt_len = 0;
    };

    match model.free_sequence(seq) {
        Ok(()) => match model.alloc_sequence_on(prefill_stream) {
            Ok(mut fresh) => {
                clear_cpu_state(&mut fresh);
                fresh.session_hash = saved_session_hash;
                fresh.cache_salt = saved_cache_salt;
                fresh.vision_cache_salt_applied = saved_vision_salt;
                fresh.collect_prompt_logprobs = saved_prompt_logprobs;
                fresh.collect_prompt_top_logprobs = saved_prompt_top_logprobs;
                fresh.qwen4_qsa_required = saved_qwen4_qsa_required;
                *seq = fresh;
                Ok(())
            }
            Err(alloc_err) => {
                tracing::error!(
                    "NVMe L2 rollback: alloc_sequence failed after free_sequence: {alloc_err:#}"
                );
                Err(NvmeRestoreError::AllocFailedAfterFree(alloc_err))
            }
        },
        Err(free_err) => {
            tracing::error!("NVMe L2 rollback: free_sequence failed: {free_err:#}");
            Err(NvmeRestoreError::FreeFailed(free_err))
        }
    }
}

/// When `prompt_tokens` has an unsaved longest grid prefix `target_grid < prompt_tokens.len()`
/// and `[chunk_start .. chunk_start + chunk_len]` would step past `target_grid`, cap
/// `chunk_len` to `target_grid - chunk_start` (whenever legal for the model's chunk
/// geometry) so `write_behind_at_prefill_boundary` can snapshot exact recurrent state
/// at `seq.seq_len == target_grid`.
#[must_use]
pub(crate) fn cap_chunk_len_to_unsaved_grid(
    model: &dyn Model,
    seq: &SequenceState,
    prompt_tokens: &[u32],
    chunk_start: usize,
    chunk_len: usize,
) -> usize {
    if chunk_len == 0 || model.is_mla() {
        return chunk_len;
    }
    let Some(cache) = active() else {
        return chunk_len;
    };
    let Some((raw_model_digest, kv_dtype, block_size_u32)) = model.prefix_snapshot_key_meta()
    else {
        return chunk_len;
    };
    let model_digest = salted_model_digest(raw_model_digest, seq.cache_salt);
    let bs = block_size_u32 as usize;
    let Some(grid) = cache.effective_grid(bs) else {
        return chunk_len;
    };
    let total = prompt_tokens.len();
    if total <= grid {
        return chunk_len;
    }
    let target_grid = ((total - 1) / grid) * grid;
    if chunk_start >= target_grid || chunk_start.saturating_add(chunk_len) <= target_grid {
        return chunk_len;
    }
    if !model.can_use_nvme_prefix_snapshot(seq, &prompt_tokens[..target_grid]) {
        return chunk_len;
    }
    let stepped_len = target_grid - chunk_start;
    let fast_widths = model.fast_prefill_chunk_widths();
    if !fast_widths.is_empty() && !fast_widths.contains(&stepped_len) {
        return chunk_len;
    }
    let Ok(key) = PrefixSnapshotKey::from_tokens(
        model_digest,
        kv_dtype,
        block_size_u32,
        &prompt_tokens[..target_grid],
    ) else {
        return chunk_len;
    };
    let already_saved = cache.store.lock().contains_bytes(&key).is_some();
    if already_saved {
        return chunk_len;
    }
    stepped_len
}

/// Best-effort write-behind when `seq.seq_len` lands on an exact `grid_tokens`
/// boundary during or immediately after prefill (before decode mutates GDN/PLE).
pub(crate) fn write_behind_at_prefill_boundary(
    model: &dyn Model,
    seq: &SequenceState,
    prefill_stream: u64,
) {
    let Some(cache) = active() else {
        return;
    };
    let Some((raw_model_digest, kv_dtype, block_size_u32)) = model.prefix_snapshot_key_meta()
    else {
        return;
    };
    let model_digest = salted_model_digest(raw_model_digest, seq.cache_salt);
    let bs = block_size_u32 as usize;
    let Some(grid) = cache.effective_grid(bs) else {
        return;
    };
    if seq.seq_len < grid || !seq.seq_len.is_multiple_of(grid) || seq.tokens.len() < seq.seq_len {
        return;
    }
    save_prefix_at(
        &cache,
        model,
        seq,
        seq.seq_len,
        model_digest,
        kv_dtype,
        block_size_u32,
        Some(prefill_stream),
    );
}

/// Best-effort write-behind at sequence completion (`cache_sequence == true`).
///
/// Persists the longest `grid_tokens`-aligned prefix of the completed sequence
/// (`prompt + generated`) when not already present in `PrefixSnapshotStore` and
/// when exact recurrent state at that boundary is available.
pub(crate) fn write_behind_on_finish(model: &dyn Model, seq: &SequenceState) {
    let Some(cache) = active() else {
        return;
    };
    let Some((raw_model_digest, kv_dtype, block_size_u32)) = model.prefix_snapshot_key_meta()
    else {
        return;
    };
    let model_digest = salted_model_digest(raw_model_digest, seq.cache_salt);
    let bs = block_size_u32 as usize;
    let Some(grid) = cache.effective_grid(bs) else {
        return;
    };
    let usable_len = seq.seq_len.min(seq.tokens.len());
    if usable_len < grid {
        return;
    }
    let aligned = (usable_len / grid) * grid;
    if aligned == 0 {
        return;
    }
    save_prefix_at(
        &cache,
        model,
        seq,
        aligned,
        model_digest,
        kv_dtype,
        block_size_u32,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
fn save_prefix_at(
    cache: &NvmePrefixCache,
    model: &dyn Model,
    seq: &SequenceState,
    prefix_tokens: usize,
    model_digest: String,
    kv_dtype: spark_storage::SnapshotKvDtype,
    block_size_u32: u32,
    sync_stream: Option<u64>,
) {
    if seq.tokens.len() < prefix_tokens
        || !model.can_use_nvme_prefix_snapshot(seq, &seq.tokens[..prefix_tokens])
    {
        return;
    }
    let key = match PrefixSnapshotKey::from_tokens(
        model_digest,
        kv_dtype,
        block_size_u32,
        &seq.tokens[..prefix_tokens],
    ) {
        Ok(k) => k,
        Err(err) => {
            tracing::debug!("NVMe L2 snapshot key construction skipped: {err:#}");
            return;
        }
    };
    let already_saved = cache.store.lock().contains_bytes(&key).is_some();
    if already_saved {
        return;
    }
    if let Some(stream) = sync_stream
        && stream != model.default_stream()
        && let Err(err) = model.synchronize_stream(stream)
    {
        tracing::warn!("NVMe L2 write-behind skipped: prefill stream synchronize failed: {err:#}");
        cache.record_error();
        return;
    }

    let payload = match model.export_prefix_snapshot(seq, prefix_tokens) {
        Ok(Some(p)) => p,
        Ok(None) => return,
        Err(err) => {
            tracing::warn!(
                prefix_tokens,
                "NVMe L2 prefix snapshot export failed (continuing request normally): {err:#}"
            );
            cache.record_error();
            return;
        }
    };

    let content_id = key.content_id();
    let put_res = cache.store.lock().put(key, &payload);
    match put_res {
        Ok(StorePutOutcome::Stored {
            aligned_bytes,
            evicted_entries,
            used_direct_io,
            ..
        }) => {
            cache.record_save();
            tracing::info!(
                prefix_tokens,
                aligned_bytes,
                evicted_entries,
                used_direct_io,
                content_id = %content_id,
                "NVMe L2 prefix snapshot persisted"
            );
        }
        Ok(StorePutOutcome::DailyWriteCapReached {
            attempted_bytes,
            remaining_daily_bytes,
        }) => {
            tracing::debug!(
                prefix_tokens,
                attempted_bytes,
                remaining_daily_bytes,
                content_id = %content_id,
                "NVMe L2 prefix snapshot skipped: daily NVMe write cap reached"
            );
        }
        Ok(StorePutOutcome::ExceedsMaxBudget {
            required_bytes,
            max_bytes,
        }) => {
            tracing::debug!(
                prefix_tokens,
                required_bytes,
                max_bytes,
                content_id = %content_id,
                "NVMe L2 prefix snapshot skipped: payload exceeds store max_bytes"
            );
        }
        Err(err) => {
            cache.record_error();
            tracing::warn!(
                prefix_tokens,
                content_id = %content_id,
                "NVMe L2 prefix snapshot write failed (continuing request normally): {err:#}"
            );
        }
    }
}

#[cfg(test)]
#[path = "nvme_prefix_cache_tests.rs"]
mod tests;
