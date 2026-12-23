// SPDX-License-Identifier: AGPL-3.0-only

//! One shutdown path for every trigger.
//!
//! Sources that request shutdown:
//!  * plain mode: `SIGINT` (Ctrl+C) / `SIGTERM` via the tokio signal listener
//!    installed by [`install_signal_listeners`] — nothing handled these before
//!    this module; the process just died mid-write.
//!  * TUI mode: raw mode swallows `SIGINT`, so Ctrl+C arrives as a KEY event —
//!    the event loop calls [`request`]. (`SIGTERM`, e.g. `docker stop`, still
//!    arrives as a signal and is caught by the same listener.)
//!  * `/quit` in the Terminal tab.
//!
//! Effect: the router's accept loop (which `select!`s on [`wait`]) stops
//! accepting, waits for in-flight requests to drain (bounded grace), and
//! returns — unwinding `serve()` normally so Drop impls (TerminalGuard, tee
//! flush) run. That IS the clean shutdown: no `exit()` shortcuts.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tokio::sync::{Notify, oneshot};

/// Where the process is in its shutdown sequence.
///
/// One object rather than two loose flags: they are read together on every
/// path that decides HOW to shut down (the startup escape applies only while
/// `in_startup`), and a value set without the other is a state that does not
/// exist. Plain atomics, no lock — the async signal listener task, TUI thread,
/// and request handlers read them without lock contention.
struct Phase {
    /// Set once a shutdown has been requested, from any trigger.
    requested: AtomicBool,
    /// Whether a request should still take the startup escape. Cleared when
    /// the accept loop takes over.
    in_startup: AtomicBool,
}

// STATIC, DELIBERATELY — process lifecycle. A shutdown request is a property of
// the PROCESS, and the things that raise one (the async signal listener task,
// a key event in the TUI thread, `/quit`) run in contexts decoupled from the
// server state carrier.
static PHASE: Phase = Phase {
    requested: AtomicBool::new(false),
    in_startup: AtomicBool::new(true),
};

/// The two channels a shutdown travels over: the wakeup for whoever is
/// awaiting it, and the startup escape hatch. One object because they are the
/// same decision seen from two phases — `Phase::in_startup` picks which one a
/// request takes.
#[derive(Default)]
struct Channels {
    notify: Notify,
    escape: std::sync::Mutex<Option<oneshot::Sender<&'static str>>>,
}

// Lazily built, unlike `PHASE`: `Notify` has no const constructor. Kept
// separate from the lock-free `PHASE` atomics so status queries (`requested()`)
// never touch the mutex or `OnceLock`.
static CHANNELS: OnceLock<Channels> = OnceLock::new();

fn channels() -> &'static Channels {
    CHANNELS.get_or_init(Channels::default)
}

fn notify() -> &'static Notify {
    &channels().notify
}

/// The startup escape hatch: the sending half of `main`'s one-shot, held so
/// that whichever trigger fires FIRST takes it and the rest are no-ops.
///
/// `serve()` is `async` but never awaits between the banner and the accept loop
/// — startup is one blocking sequence (weight load, KV alloc, kernel audit). So
/// the accept loop's `select!` on [`wait`] cannot be reached while a model is
/// loading, and Ctrl+C looked ignored for the whole load. `main` now races the
/// spawned `serve()` task against this channel, which needs no cooperation from
/// the blocking code at all.
///
/// It is DISARMED by [`disarm_startup_escape`] the moment the accept loop takes
/// over. After that a shutdown must go through the graceful path below, or a
/// Ctrl+C on a live server would exit while requests were still in flight.
fn escape() -> &'static std::sync::Mutex<Option<oneshot::Sender<&'static str>>> {
    &channels().escape
}

/// Arm the startup escape with `main`'s sender. Called once, before `serve()`.
pub fn arm_startup_escape(tx: oneshot::Sender<&'static str>) {
    *escape().lock().expect("shutdown escape poisoned") = Some(tx);
}

/// Close the startup escape once the server is accepting: from here on, shutdown
/// means "stop accepting and drain", not "return from main".
///
/// This only flips a flag — it must NOT drop the sender. Dropping it closes the
/// channel, which resolves `main`'s receiver with `Err(RecvError)`; that is
/// indistinguishable from a shutdown unless the receiving side special-cases it,
/// and taking it at face value exits a healthy server the instant it comes up.
/// Parking the sender here for the life of the process means the channel simply
/// never closes and there is no such edge to get wrong.
pub fn disarm_startup_escape() {
    PHASE.in_startup.store(false, Ordering::SeqCst);
}

/// Request a clean shutdown. Idempotent; safe from any thread.
pub fn request(reason: &'static str) {
    if !PHASE.requested.swap(true, Ordering::SeqCst) {
        tracing::info!("Shutdown requested ({reason}) — draining in-flight requests");
    }
    // Still in startup? Hand the reason to main's select! and let it unwind
    // there. Taking the sender is the one legitimate way it is consumed — only
    // the first trigger sends, and the process is on its way out. Once the accept
    // loop owns shutdown the sender stays parked and untouched, so the channel
    // never closes and the notification below is what does the work.
    if PHASE.in_startup.load(Ordering::SeqCst)
        && let Ok(mut slot) = escape().lock()
        && let Some(tx) = slot.take()
    {
        let _ = tx.send(reason);
    }
    notify().notify_waiters();
}

/// Has shutdown been requested?
pub fn requested() -> bool {
    PHASE.requested.load(Ordering::SeqCst)
}

/// Run the body of a test that calls [`request`] in a child process.
///
/// The latch is process-wide and never resets. Set inside the shared test binary, it makes
/// every later model-switch test there answer 409 "shutdown is in progress".
/// `module` is the caller's `module_path!()` and `name` its `#[test]` function.
#[cfg(test)]
pub(crate) fn test_in_child(module: &str, name: &str, body: impl FnOnce()) {
    const CHILD: &str = "SHUTDOWN_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        body();
        assert!(requested(), "{name} was expected to request a shutdown");
        return;
    }
    let (_, module) = module.split_once("::").expect("crate::module path");
    let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", &format!("{module}::{name}")])
        .env(CHILD, "1")
        .output()
        .expect("start the child test");
    let stdout = String::from_utf8_lossy(&child.stdout);
    // A filter that matches nothing also exits 0, hence "1 passed".
    assert!(
        child.status.success() && stdout.contains("1 passed"),
        "{stdout}{}",
        String::from_utf8_lossy(&child.stderr)
    );
}

/// Resolve when shutdown is requested (immediately if it already was).
pub async fn wait() {
    if requested() {
        return;
    }
    // Register interest BEFORE re-checking to close the race with `request`.
    let notified = notify().notified();
    if requested() {
        return;
    }
    notified.await;
}

/// Spawn an async signal listener task (`tokio::signal`) for `SIGINT` +
/// `SIGTERM` on the tokio runtime (not a POSIX signal handler). Called once
/// from `serve()`; both modes need it (`SIGTERM` is how `docker stop` speaks
/// even when the TUI owns the keyboard).
pub fn install_signal_listeners() {
    tokio::spawn(async {
        let ctrl_c = tokio::signal::ctrl_c();
        #[cfg(unix)]
        {
            let mut term =
                match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!("SIGTERM listener unavailable: {e}");
                        if ctrl_c.await.is_ok() {
                            request("SIGINT");
                        }
                        return;
                    }
                };
            tokio::select! {
                r = ctrl_c => { if r.is_ok() { request("SIGINT"); } }
                _ = term.recv() => { request("SIGTERM"); }
            }
        }
        #[cfg(not(unix))]
        {
            if ctrl_c.await.is_ok() {
                request("SIGINT");
            }
        }
    });
}

/// Post-accept-loop drain: wait until no requests are active or the grace
/// window expires. Uses the existing `REQUESTS_ACTIVE` gauge — no new
/// scheduler plumbing, and honest about what "drained" means.
pub async fn drain_in_flight(grace: Duration) {
    drain_until_idle(grace, || crate::metrics::REQUESTS_ACTIVE.get()).await
}

/// [`drain_in_flight`] over any active-request count. The tests hand it a
/// count of their own: the real gauge is process-global and other tests in
/// this binary move it, so asserting on it from here was never isolated.
async fn drain_until_idle(grace: Duration, active_requests: impl Fn() -> i64) {
    let start = std::time::Instant::now();
    loop {
        let active = active_requests();
        if active <= 0 {
            tracing::info!("Drain complete — no active requests");
            return;
        }
        if start.elapsed() >= grace {
            tracing::warn!(
                "Drain grace ({}s) expired with {active} request(s) still active — exiting",
                grace.as_secs()
            );
            return;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[cfg(test)]
#[path = "shutdown_tests.rs"]
mod tests;
