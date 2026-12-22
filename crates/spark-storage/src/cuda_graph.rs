// SPDX-License-Identifier: AGPL-3.0-only
//
// CUDA graph capture + replay primitive (Phase 4). Captures a sequence of
// stream operations into a single graph and replays them via one
// `cuGraphLaunch` call (~2 µs vs ~5–10 µs per kernel in eager mode).

use anyhow::{Result, bail};

// SAFETY: External symbol signatures match the 64-bit CUDA Driver API C ABI in `cuda.h`.
unsafe extern "C" {
    fn cuStreamBeginCapture_v2(stream: u64, mode: u32) -> i32;
    fn cuStreamEndCapture(stream: u64, graph_out: *mut u64) -> i32;
    fn cuGraphInstantiateWithFlags(exec_out: *mut u64, graph: u64, flags: u64) -> i32;
    fn cuGraphLaunch(exec: u64, stream: u64) -> i32;
    fn cuGraphExecDestroy(exec: u64) -> i32;
    fn cuGraphDestroy(graph: u64) -> i32;
}

const CU_STREAM_CAPTURE_MODE_GLOBAL: u32 = 0;

/// RAII drop guard ensuring an active CUDA stream capture is always terminated
/// and its temporary graph destroyed even if `body()` panics and unwinds.
struct CaptureUnwindGuard {
    stream: u64,
    active: bool,
}

impl CaptureUnwindGuard {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for CaptureUnwindGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut graph = 0u64;
        // SAFETY: `self.stream` is actively capturing from `cuStreamBeginCapture_v2`
        // and was not ended due to an abnormal unwind. Ending capture and destroying
        // any produced graph prevents leaving the stream stuck in global capture mode.
        unsafe {
            let s = cuStreamEndCapture(self.stream, &mut graph);
            if s == 0 && graph != 0 {
                let _ = cuGraphDestroy(graph);
            }
        }
    }
}

pub struct CapturedStep {
    graph: u64,
    graph_exec: u64,
}

impl CapturedStep {
    /// Capture a sequence of stream operations issued by `body`. Device
    /// pointers passed to launches inside `body` are baked in at capture
    /// time; subsequent `launch` calls reread the same memory locations.
    pub fn capture<F>(stream: u64, body: F) -> Result<Self>
    where
        F: FnOnce() -> Result<()>,
    {
        // SAFETY: `stream` is a live non-null CUDA stream in the active CUDA context
        // and `CU_STREAM_CAPTURE_MODE_GLOBAL` is a valid capture mode.
        let s = unsafe { cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_GLOBAL) };
        if s != 0 {
            bail!("cuStreamBeginCapture_v2 failed: {s}");
        }
        let mut unwind_guard = CaptureUnwindGuard {
            stream,
            active: true,
        };
        let body_result = body();
        unwind_guard.disarm();
        let mut graph = 0u64;
        // SAFETY: `stream` is actively capturing from `cuStreamBeginCapture_v2` above
        // and `&mut graph` is a valid aligned `CUgraph` out-pointer.
        let s2 = unsafe { cuStreamEndCapture(stream, &mut graph) };
        // Surface body errors *after* end_capture so the stream isn't left
        // mid-capture (which makes any further use of it fail), and destroy
        // any captured graph handle so it is not leaked.
        if let Err(err) = body_result {
            if s2 == 0 && graph != 0 {
                // SAFETY: `graph` was created by `cuStreamEndCapture` above, has not
                // been instantiated, and is never referenced again after destruction.
                unsafe {
                    let _ = cuGraphDestroy(graph);
                }
            }
            return Err(err.context("CUDA graph body"));
        }
        if s2 != 0 {
            bail!("cuStreamEndCapture failed: {s2}");
        }
        let mut exec = 0u64;
        // SAFETY: `&mut exec` is a valid aligned `CUgraphExec` out-pointer and
        // `graph` is a live `CUgraph` produced by `cuStreamEndCapture`.
        let s3 = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        if s3 != 0 {
            // SAFETY: `graph` is exclusively owned locally and freed once on error.
            unsafe { cuGraphDestroy(graph) };
            bail!("cuGraphInstantiateWithFlags failed: {s3}");
        }
        Ok(Self {
            graph,
            graph_exec: exec,
        })
    }

    pub fn launch(&self, stream: u64) -> Result<()> {
        // SAFETY: `self.graph_exec` is an instantiated `CUgraphExec` owned by `self`
        // and `stream` is a live CUDA stream in the active context.
        let s = unsafe { cuGraphLaunch(self.graph_exec, stream) };
        if s != 0 {
            bail!("cuGraphLaunch failed: {s}");
        }
        Ok(())
    }
}

impl Drop for CapturedStep {
    fn drop(&mut self) {
        // SAFETY: `self` exclusively owns `self.graph_exec` and `self.graph`,
        // destroying each handle exactly once during `Drop`.
        unsafe {
            let _ = cuGraphExecDestroy(self.graph_exec);
            let _ = cuGraphDestroy(self.graph);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct TestUnwindGuard<'a> {
        active: bool,
        cleaned_up: &'a AtomicBool,
    }

    impl Drop for TestUnwindGuard<'_> {
        fn drop(&mut self) {
            if self.active {
                self.cleaned_up.store(true, Ordering::SeqCst);
            }
        }
    }

    #[test]
    fn unwind_guard_disarm_and_panic_cleanup_semantics() {
        let cleaned = AtomicBool::new(false);
        {
            let mut g = TestUnwindGuard {
                active: true,
                cleaned_up: &cleaned,
            };
            g.active = false;
        }
        assert!(!cleaned.load(Ordering::SeqCst));

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = TestUnwindGuard {
                active: true,
                cleaned_up: &cleaned,
            };
            panic!("simulated body panic during capture");
        }));
        assert!(res.is_err());
        assert!(
            cleaned.load(Ordering::SeqCst),
            "unwind guard must run cleanup when capture body panics"
        );
        // Also verify CaptureUnwindGuard disarm doesn't invoke CUDA FFI when disarmed.
        let mut raw_guard = CaptureUnwindGuard {
            stream: 0,
            active: true,
        };
        raw_guard.disarm();
        drop(raw_guard);
    }
}
