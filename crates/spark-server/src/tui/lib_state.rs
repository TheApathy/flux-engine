// SPDX-License-Identifier: AGPL-3.0-only

//! Library state: the joined catalogue, the recipe fetch, and the edit form.
//!
//! Nothing here blocks. The fetch runs on its own `std::thread` and is polled
//! with `try_recv` on the normal tick, so a 20-second GitHub round trip never
//! costs a frame — see `recipe::fetch` for the threading contract.

use std::collections::BTreeMap;
use std::sync::mpsc::Receiver;

use crate::recipe::fetch::{self, Index};
use crate::tui::data::catalogue::{self, Entry};
use crate::tui::data::library::LibraryEntry;

const LAUNCH_PREFLIGHT_GRACE: std::time::Duration = std::time::Duration::from_secs(30);

/// Which pane of the Library is showing.
///
/// `List → Cards → Config` — the model, then which recipe for it, then that
/// recipe's settings. A model with ONE recipe still passes through Cards: the
/// card is where the recipe's measured rationale is readable, and the list row
/// has no room for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    /// The joined list, one row per model.
    #[default]
    List,
    /// The selected model's recipes, as cards.
    Cards,
    /// One recipe's settings, editable before launch.
    Config,
}

#[derive(Default)]
pub struct LibState {
    pub view: View,
    pub index: Index,
    pub rows: Vec<Entry>,
    pub selected: usize,
    pub filter: String,
    pub filter_editing: bool,
    /// Which recipe card is selected, within the current model's row.
    pub card: usize,
    /// Set while a fetch is in flight, for the title spinner.
    pub fetching: bool,
    pending: Option<Receiver<Index>>,
    /// Cancels the in-flight index refresh. Set beside `pending` and cleared
    /// with it, so the two cannot disagree about whether one is running.
    fetch_cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// An in-flight scan of the local HF cache.
    pub(super) pending_scan: Option<Receiver<Vec<LibraryEntry>>>,
    /// The local cache needs re-scanning. Set by the reducer, which has no
    /// access to `App`; the event loop drains it into `App::library_dirty`.
    pub mark_dirty: bool,
    /// Starting points synthesized for a no-recipe model: which model they
    /// were built for, and the cards. The model id is the guard — `cards()`
    /// refuses a set built for another row, because those cards would launch
    /// a different checkpoint than the one on screen. See `lib_start`.
    pub(super) starting: Option<(String, Vec<crate::recipe::Recipe>)>,
    /// The recipe id whose date is being looked up, and the channel it will
    /// arrive on. `Some` drives the skeleton placeholder in the detail pane.
    ///
    /// One at a time, and only for the recipe on screen: dating the whole index
    /// costs one rate-limited GitHub call per recipe against a 60/hour limit.
    pub dating: Option<String>,
    pub(super) pending_date: Option<Receiver<(String, Option<String>)>>,
    /// Recipe ids already looked up, so a redraw cannot re-ask. Holds ids whose
    /// lookup FAILED too — an offline box must not spend a thread per frame
    /// rediscovering that it is offline.
    pub(super) dated: std::collections::HashSet<String>,
    /// Dates fetched from GitHub this session, by recipe id.
    ///
    /// Deliberately NOT written back into `index.recipes`: a background refresh
    /// replaces `index` wholesale, which silently discarded them.
    pub(super) fetched_dates: std::collections::HashMap<String, String>,
    /// The loader thread's outcome, if a launch is in flight.
    ///
    /// `launch` returns when the thread is SPAWNED, not when the swap
    /// succeeds, so without this a later failure was a log line and nothing
    /// else — the dashboard kept showing a load that had already given up.
    launch_result: Option<Receiver<String>>,
    /// Cancellation checked while waiting for the swap guard and between
    /// prospective validation stages. It is set when preflight exceeds its
    /// deadline, before any live model is released.
    launch_cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    launch_started: Option<std::time::Instant>,
    /// A timed-out preflight thread may still be unwinding a blocked OS call.
    /// Refuse a second launch instead of queueing another thread behind it.
    launch_restart_required: bool,
    /// The store root, so a refresh knows where the cache lives.
    pub(super) root: Option<std::path::PathBuf>,
    /// There is no recipe store to attach, and there will not be one.
    ///
    /// `AtlasHome::resolve()` fails only on process-lifetime facts — none of
    /// `FLUX_HOME`, `ATLAS_HOME`, or `HOME` set (or override empty) — so a retry
    /// cannot succeed. Without this the tick saw `!attached()` and tried again
    /// ten times a second, warning each time; see `events_rules::tick_work`.
    pub(super) recipes_unavailable: bool,

    // --- config form (the editing logic lives in `lib_config`) ---
    /// Edited values, keyed as the recipe keys them. Only touched keys appear,
    /// so an untouched setting always follows the recipe rather than a stale
    /// copy. A key the recipe does not list is an ADDED setting.
    pub overrides: BTreeMap<String, String>,
    /// Recipe keys the user removed: the flag is not passed and the server's
    /// own default applies. Disjoint from `overrides` by construction —
    /// removing a key drops its override, restoring does not bring it back.
    pub removed: std::collections::BTreeSet<String>,
    /// The open picker, if any. While one is up it owns the keyboard, the
    /// same contract as `editing`.
    pub modal: Option<crate::tui::lib_modal::ConfigModal>,
    /// A free-text setting being added that clap declares no default for:
    /// its key, while the value is still being typed. No override exists
    /// until the commit, so an Esc leaves the form exactly as it was.
    pub pending_add: Option<String>,
    /// Provenance of a borrow: donor recipe id and the model it was measured
    /// on, set when donor parameters are applied over this form. `Some` means
    /// the values below are no longer this recipe's measured configuration —
    /// the form says so for as long as the borrowed values are on it. It does
    /// NOT replace `Recipe::starting_point`: "synthesized card" and "borrowed
    /// values" are different claims, and both can be true at once.
    pub borrowed: Option<String>,
    pub row: usize,
    pub editing: bool,
    pub edit_buffer: String,
    /// Why the current form will not launch, if it will not.
    pub error: Option<String>,
}

impl LibState {
    /// Point the Library at a store and show whatever is already cached.
    ///
    /// The cache read is synchronous and local, so the list is populated on the
    /// first frame; the network only ever improves it.
    pub fn attach(&mut self, root: std::path::PathBuf, local: &[LibraryEntry]) {
        self.index = fetch::cached(&root);
        self.root = Some(root);
        self.rebuild(local);
    }

    /// Start a background refresh. Cheap and idempotent: a second call while
    /// one is in flight is ignored rather than queued.
    pub fn refresh(&mut self) {
        if self.fetching {
            return;
        }
        let Some(root) = &self.root else {
            return;
        };
        let (rx, cancel) = fetch::refresh_in_background(root);
        self.pending = Some(rx);
        self.fetch_cancel = Some(cancel);
        self.fetching = true;
    }

    /// Stop an in-flight refresh, if there is one.
    ///
    /// Called on the way out of the dashboard. Without it, quitting during a
    /// refresh left up to eight workers fetching files for a Library nobody was
    /// going to see, and the process could not finish exiting until the slowest
    /// of them hit the 20 s timeout.
    pub fn cancel_refresh(&self) {
        if let Some(c) = &self.fetch_cancel {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Poll the fetch. Called once per tick; returns true if the list changed.
    pub fn poll(&mut self, local: &[LibraryEntry]) -> bool {
        let Some(rx) = &self.pending else {
            return false;
        };
        match rx.try_recv() {
            Ok(index) => {
                self.index = index;
                self.pending = None;
                self.fetch_cancel = None;
                self.fetching = false;
                self.rebuild(local);
                true
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => false,
            // The fetcher thread died without sending. Stop showing a spinner
            // forever; the cache is still on screen.
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.pending = None;
                self.fetch_cancel = None;
                self.fetching = false;
                false
            }
        }
    }

    /// Re-join, keeping the selection on the MODEL the user had, not the index.
    ///
    /// A background fetch lands on whatever screen the user is on, and the join
    /// re-sorts (runnable rows first, then by id). Clamping an index is not
    /// enough: row 2 before the refresh and row 2 after it can be different
    /// models, so the cards, the settings form, and what `s` launches all
    /// change silently underneath. Anchoring to the model id makes a refresh
    /// invisible when the model survives, and explicit when it does not.
    pub fn rebuild(&mut self, local: &[LibraryEntry]) {
        let anchor = self.current().map(|e| e.model.clone());
        let card_anchor = self.selected_card().map(|r| r.id.clone());
        // Built-in recipes (models the public index does not carry yet) beneath the fetched
        // ones — only for checkpoints that are ON DISK here: a built-in's model is a local
        // directory name, not a downloadable HF id, so listing it anywhere else would offer a
        // model that cannot be fetched. A published recipe with the same id replaces it.
        let recipes = crate::recipe::builtin::with_builtins_for(&self.index.recipes, |model| {
            local.iter().any(|e| e.id == model)
        });
        self.rows = catalogue::join(&recipes, local);

        if let Some(model) = anchor {
            match self.visible().iter().position(|e| e.model == model) {
                Some(i) => self.selected = i,
                // The model the user was reading about is no longer listed.
                // Staying in its cards would show another model's recipes under
                // its heading, so step back to the list rather than lie.
                None => self.view = View::List,
            }
        }
        // Same argument one level down: a model can keep its row and lose a
        // recipe. If the recipe the user was editing is gone, its edits are
        // edits to nothing — carrying them onto whichever recipe inherits the
        // index would silently launch a config the user never typed.
        if let Some(id) = card_anchor {
            match self.cards().iter().position(|r| r.id == id) {
                Some(i) => self.card = i,
                None => {
                    self.overrides.clear();
                    self.removed.clear();
                    self.modal = None;
                    self.pending_add = None;
                    self.borrowed = None;
                    self.editing = false;
                    if self.view == View::Config {
                        self.view = View::Cards;
                    }
                }
            }
        }
        self.clamp();
    }

    fn clamp(&mut self) {
        let n = self.visible().len();
        self.selected = self.selected.min(n.saturating_sub(1));
        // `card` and `row` index into lists that a refresh can shorten.
        let cards = self.cards().len();
        self.card = self.card.min(cards.saturating_sub(1));
        let rows = self.config_rows().len();
        self.row = self.row.min(rows.saturating_sub(1));
    }

    /// Take the loader's failure, if it reported one.
    pub fn poll_launch(&mut self) -> Option<String> {
        let rx = self.launch_result.as_ref()?;
        match rx.try_recv() {
            Ok(msg) => {
                self.launch_result = None;
                self.launch_cancel = None;
                self.launch_started = None;
                Some(msg)
            }
            // Empty: still loading. Disconnected without a message: the thread
            // finished successfully and dropped the sender.
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                if self
                    .launch_started
                    .is_some_and(|started| started.elapsed() >= LAUNCH_PREFLIGHT_GRACE)
                {
                    if let Some(cancel) = self.launch_cancel.take() {
                        cancel.store(true, std::sync::atomic::Ordering::Release);
                    }
                    self.launch_result = None;
                    self.launch_started = None;
                    self.launch_restart_required = true;
                    return Some(
                        "model launch preflight exceeded 30s; the running model is untouched, but this process must be restarted before another launch"
                            .into(),
                    );
                }
                None
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.launch_result = None;
                self.launch_cancel = None;
                self.launch_started = None;
                None
            }
        }
    }

    /// Rows passing the filter.
    pub fn visible(&self) -> Vec<&Entry> {
        self.rows
            .iter()
            .filter(|r| r.matches(&self.filter))
            .collect()
    }

    pub fn current(&self) -> Option<&Entry> {
        self.visible().get(self.selected).copied()
    }

    pub fn move_selection(&mut self, delta: isize) {
        let n = self.visible().len();
        if n == 0 {
            return;
        }
        let next = self.selected as isize + delta;
        self.selected = next.clamp(0, n as isize - 1) as usize;
    }

    /// Open the card view for the selected model.
    ///
    /// A row with no recipe used to be refused here, which made it a dead
    /// end: the user was told to "serve it with explicit flags" and left to
    /// reconstruct a command line outside the dashboard. It now opens on
    /// synthesized starting points instead — see `lib_start` for what they
    /// are and how honestly they are labelled.
    pub fn open_cards(&mut self) -> Result<(), String> {
        let Some(entry) = self.current() else {
            return Err("nothing selected".into());
        };
        if !entry.has_recipe() {
            self.open_starting_points();
        }
        self.card = 0;
        self.view = View::Cards;
        Ok(())
    }

    /// The cards for the selected model: its recipes, or — when it has none —
    /// the starting points built for it.
    ///
    /// Real recipes always win: if a background refresh lands one for this
    /// model while its starting points are open, the guess must give way to
    /// the measurement (the card anchor in `rebuild` then steps the view back
    /// rather than silently swapping what Enter configures).
    pub fn cards(&self) -> &[crate::recipe::Recipe] {
        match self.current() {
            Some(entry) if entry.has_recipe() => &entry.recipes,
            Some(entry) => match &self.starting {
                Some((for_model, cards)) if *for_model == entry.model => cards,
                _ => &[],
            },
            None => &[],
        }
    }

    /// The card the cursor is on.
    pub fn selected_card(&self) -> Option<&crate::recipe::Recipe> {
        self.cards().get(self.card)
    }

    /// Open the config form for the selected card.
    pub fn open_config(&mut self) -> Result<(), String> {
        let Some(recipe) = self.selected_card() else {
            return Err("nothing selected".into());
        };
        if !recipe.is_atlas() {
            return Err(format!(
                "{} is a {} recipe and cannot be configured here",
                recipe.id,
                recipe.runtime.as_deref().unwrap_or("non-flux")
            ));
        }
        self.overrides.clear();
        self.removed.clear();
        self.modal = None;
        self.pending_add = None;
        self.borrowed = None;
        self.error = None;
        self.row = 0;
        self.editing = false;
        self.view = View::Config;
        Ok(())
    }

    /// The recipe backing the config form, if it is open on one.
    pub fn config_recipe(&self) -> Option<&crate::recipe::Recipe> {
        self.selected_card()
    }

    /// Synthesize and validate a zero-flag quick-launch `(ServeArgs, argv, profile)` for a
    /// scanned local model when no recipe is selected (`config_recipe().is_none()`).
    pub(crate) fn prepare_local_quick_launch(
        &self,
        host: &crate::main_modules::model_host::ModelHost,
    ) -> Result<
        (
            crate::cli::ServeArgs,
            Vec<String>,
            Option<crate::main_modules::model_profile::ModelProfile>,
        ),
        String,
    > {
        use clap::Parser as _;

        let entry = self.current().ok_or("no model selected")?;
        let local = entry
            .local
            .as_ref()
            .ok_or("no recipe selected — model is not downloaded locally")?;
        if !local.has_weights {
            return Err("selected model has no weights on disk".into());
        }
        if !local.optimized {
            return Err(format!(
                "no compiled kernels for model_type '{}'",
                local.model_type
            ));
        }

        let cache_dir = host.effective_process_args().and_then(|a| a.cache_dir);
        let catalog_entry =
            crate::main_modules::model_catalog::find_entry_for_local(local, cache_dir.as_deref())
                .unwrap_or_else(|| {
                    let is_hf_id = local.id.contains('/');
                    let serve_spec = if is_hf_id || local.snapshot_dir.as_os_str().is_empty() {
                        local.id.clone()
                    } else {
                        local.snapshot_dir.to_string_lossy().into_owned()
                    };
                    crate::main_modules::model_catalog::CatalogEntry {
                        name: local.id.clone(),
                        path: local.snapshot_dir.clone(),
                        serve_spec,
                        source: if is_hf_id { "hf_cache" } else { "local" }.to_string(),
                        model_type: local.model_type.clone(),
                        architectures: Vec::new(),
                        quant: local.quant.clone(),
                        size_bytes: local.size_bytes,
                        has_weights: local.has_weights,
                        kernel_supported: local.optimized,
                        layers: local.layers,
                        hidden_size: local.hidden,
                        experts: local.experts,
                        context: local.context,
                        drafter_path: None,
                        drafter_label: None,
                        uncensored: crate::main_modules::model_catalog::detect_uncensored(
                            &local.id, None,
                        ),
                        active: false,
                    }
                });

        let argv = crate::main_modules::model_catalog::build_local_launch_argv(
            &catalog_entry,
            &crate::main_modules::model_catalog::DrafterSelection::Auto,
        );
        let parsed =
            crate::cli::Cli::try_parse_from(&argv).map_err(|e| problem_line(&format!("{e:#}")))?;
        let crate::cli::Command::Serve(args) = parsed.command;
        crate::cli::validate_serve_args(&args).map_err(|e| problem_line(&e))?;
        let launch_profile =
            crate::main_modules::model_swap::profile_for_switch(&args, &catalog_entry.model_type)
                .map_err(|e| problem_line(&format!("{e:#}")))?;
        Ok((args, argv, launch_profile))
    }

    /// Start the selected recipe (or synthesize a zero-flag quick launch for a ready local
    /// model when no recipe is selected), replacing whatever is running.
    ///
    /// The worker validates the exact edited recipe while the current model
    /// stays live, then replaces the process with that recipe. This clean
    /// boundary is intentional: a Rust thread cannot be killed safely if a
    /// scheduler, driver call, or PLE read stops retiring. A bounded preflight
    /// timeout cancels at the validation boundaries and requires a restart
    /// before another launch rather than accumulating detached workers.
    pub fn launch(
        &mut self,
        host: &std::sync::Arc<crate::main_modules::model_host::ModelHost>,
    ) -> Result<(), String> {
        if self.launch_restart_required {
            return Err(
                "a prior model launch preflight timed out; restart Flux before launching again"
                    .into(),
            );
        }
        let (args, argv, launch_profile) = if let Some(recipe) = self.config_recipe() {
            // Built and VALIDATED on this thread, before anything is spawned. A
            // recipe that cannot produce a legal command line is a form error the
            // user can fix, and it must read as one — not as a load that starts,
            // tears the running model down, and then discovers the same thing.
            let mut args = recipe
                .serve_args_edited(&self.overrides, &self.removed)
                .map_err(|e| problem_line(&format!("{e:#}")))?;
            // A checkpoint listed from `ATLAS_MODEL_DIRS` is named by its DIRECTORY, which the
            // model resolver cannot find from anywhere but that root. Serve its path instead.
            // The same command line as argv, for a swap that has to re-exec (`swap_env`).
            let mut argv = recipe
                .argv_edited(&self.overrides, &self.removed)
                .map_err(|e| problem_line(&format!("{e:#}")))?;
            if let Some(path) =
                local_model_path(&recipe.model, self.current().and_then(|e| e.local.as_ref()))
            {
                args.model = Some(path.to_string_lossy().into_owned());
                argv[2] = path.to_string_lossy().into_owned();
            }
            let launch_profile = crate::main_modules::model_profile::profile_for_recipe(recipe)
                .map_err(|e| problem_line(&format!("{e:#}")))?;
            (args, argv, launch_profile)
        } else {
            self.prepare_local_quick_launch(host)?
        };

        let host = host.clone();
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_cancel = std::sync::Arc::clone(&cancel);
        std::thread::Builder::new()
            .name("atlas-swap".into())
            .spawn(move || {
                // Send, do not log-and-forget: the dashboard owns this
                // terminal, so a `tracing::error` here is a line in the log
                // pane the user may never scroll to, while the load pill sits
                // on LOADING forever. Dropping the sender on success is what
                // `poll_launch` reads as "it worked".
                if let Err(e) = crate::main_modules::model_swap::swap_with_profile_cancel(
                    &host,
                    args,
                    Some(argv),
                    launch_profile,
                    Some(&worker_cancel),
                ) {
                    let _ = tx.send(format!("{e:#}"));
                }
            })
            .map_err(|e| format!("could not start the loader thread: {e}"))?;
        self.launch_result = Some(rx);
        self.launch_cancel = Some(cancel);
        self.launch_started = Some(std::time::Instant::now());
        Ok(())
    }

    /// A launch's loader thread is still out — its result channel has not
    /// settled. What the quit guard asks about: minutes of shard reading the
    /// user cannot resume.
    pub fn launch_in_flight(&self) -> bool {
        self.launch_result.is_some()
    }

    /// Are the selected model's weights actually on disk and complete?
    ///
    /// `has_weights` means "the resolver would load this" — a real shard AND a
    /// published `refs/main` — so a half-finished download reads as false,
    /// which is what makes the refusal above correct rather than merely
    /// cautious.
    pub fn selected_has_weights(&self) -> bool {
        self.current().is_some_and(|e| e.has_weights())
    }
}
/// Reduce a validation report to the one line a form field can show.
///
/// The validator's report is a header, then `  [1] <what>` / `why:` / `fix:`.
/// Taking the FIRST line yields only "Atlas CLI: 1 invalid flag combination",
/// which tells the reader nothing they did not already know — the actionable
/// part is `what`, and `fix` when it fits. clap's own errors have no `[1]`
/// block, so those fall back to their first `error:` line.
pub(crate) fn problem_line(s: &str) -> String {
    let lines: Vec<&str> = s.lines().map(str::trim).collect();
    let what = lines
        .iter()
        .find_map(|l| l.strip_prefix("[").and_then(|r| r.split_once("] ")))
        .map(|(_, what)| what);
    let fix = lines
        .iter()
        .find_map(|l| l.strip_prefix("fix: "))
        .filter(|f| !f.is_empty());
    match (what, fix) {
        (Some(what), Some(fix)) => format!("{what} — {fix}"),
        (Some(what), None) => what.to_string(),
        (None, _) => lines
            .iter()
            .find(|l| !l.is_empty() && !l.starts_with("Atlas CLI:") && !l.starts_with("Flux CLI:"))
            .unwrap_or(&"invalid")
            .to_string(),
    }
}

#[cfg(test)]
#[path = "lib_state_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "lib_state_more_tests.rs"]
mod more_tests;

#[cfg(test)]
#[path = "lib_state_recipe_tests.rs"]
mod recipe_tests;

#[cfg(test)]
#[path = "lib_state_list_tests.rs"]
mod list_tests;

#[cfg(test)]
#[path = "lib_state_localpath_tests.rs"]
mod localpath_tests;

/// The on-disk path to serve for a model listed from a plain directory root.
///
/// `None` for a HuggingFace id (`org/name`, resolved through the hub cache) and for a row with
/// no local copy. A plain-root row's id is its directory NAME; passed as the model argument it
/// resolves only when the process happens to run inside that root, so the TUI serves the
/// snapshot path the scan already found.
pub(crate) fn local_model_path(
    model: &str,
    local: Option<&crate::tui::data::library::LibraryEntry>,
) -> Option<std::path::PathBuf> {
    let entry = local?;
    if model.contains('/') || entry.id != model {
        return None;
    }
    entry
        .snapshot_dir
        .join("config.json")
        .is_file()
        .then(|| entry.snapshot_dir.clone())
}
