// SPDX-License-Identifier: AGPL-3.0-only

//! Deadline-bounded `io_uring` completion waits.
//!
//! Returning while fixed-buffer I/O is still live would let the reader reuse
//! or free memory the kernel can still write.  A timed-out wait therefore uses
//! bounded synchronous cancellation.  If the kernel cannot prove cancellation
//! complete, the only memory-safe outcome is fail-stop so the OS reclaims the
//! whole address space.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use io_uring::IoUring;
use io_uring::types::{CancelBuilder, SubmitArgs, Timespec};

const CANCEL_GRACE: Duration = Duration::from_secs(2);

fn fail_stop(operation: &str, detail: &str) -> ! {
    eprintln!(
        "fatal: {operation}: {detail}; aborting without unwinding before fixed I/O buffers can be reused"
    );
    std::process::abort()
}

fn require_empty_submission_queue(ring: &mut IoUring, operation: &str) {
    let pending = ring.submission().len();
    if pending != 0 {
        // `IORING_REGISTER_SYNC_CANCEL` does not cover SQEs that userspace
        // published but the kernel has not consumed. There is no safe return
        // while those entries still name fixed buffers the caller may reuse.
        fail_stop(
            operation,
            &format!("{pending} submission queue entries were not consumed"),
        );
    }
}

/// Cancel every submitted request and drain all `in_flight` CQEs before fixed
/// buffers are reused.
///
/// Crucially, `-ENOENT` from `IORING_REGISTER_SYNC_CANCEL` does **not** prove
/// zero DMA in flight: an `O_DIRECT` NVMe read already queued on the block
/// device (`-EIOCBQUEUED`) is no longer in io_uring's cancellable request list
/// while hardware DMA still targets the registered buffer. We therefore ALWAYS
/// wait for every one of the `in_flight` CQEs to retire within `CANCEL_GRACE`,
/// and fail-stop via `std::process::abort()` if any CQE fails to arrive.
pub(crate) fn cancel_and_drain_or_exit(ring: &mut IoUring, in_flight: usize, operation: &str) {
    require_empty_submission_queue(ring, operation);
    let mut remaining = in_flight.saturating_sub(ring.completion().count());
    if remaining == 0 {
        return;
    }

    let cancel_deadline = Instant::now() + CANCEL_GRACE;
    loop {
        let rem = cancel_deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            break;
        }
        let cancel_timeout = Timespec::from(rem);
        match ring
            .submitter()
            .register_sync_cancel(Some(cancel_timeout), CancelBuilder::any())
        {
            Ok(()) => break,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            // ENOENT means no cancellable io_uring request remained, NOT that
            // in-flight O_DIRECT NVMe DMA has finished; fall through to the CQE
            // drain loop below to prove all `remaining` completions retire.
            Err(error) if error.raw_os_error() == Some(libc::ENOENT) => break,
            Err(error) => {
                fail_stop(
                    operation,
                    &format!("io_uring cancellation failed within {CANCEL_GRACE:?}: {error}"),
                );
            }
        }
    }
    require_empty_submission_queue(ring, operation);

    while remaining > 0 {
        let popped = ring.completion().count();
        remaining = remaining.saturating_sub(popped);
        if remaining == 0 {
            return;
        }
        let rem = cancel_deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            fail_stop(
                operation,
                &format!(
                    "{remaining}/{in_flight} in-flight io_uring completions did not retire within {CANCEL_GRACE:?}"
                ),
            );
        }
        let spec = Timespec::from(rem);
        let args = SubmitArgs::new().timespec(&spec);
        match ring.submitter().submit_with_args(1, &args) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) if error.raw_os_error() == Some(libc::ETIME) => {
                let popped = ring.completion().count();
                remaining = remaining.saturating_sub(popped);
                if remaining == 0 {
                    return;
                }
                fail_stop(
                    operation,
                    &format!(
                        "{remaining}/{in_flight} in-flight io_uring completions timed out during cancel drain"
                    ),
                );
            }
            Err(error) => {
                fail_stop(
                    operation,
                    &format!(
                        "io_uring submit_with_args failed during cancel drain with {remaining}/{in_flight} in flight: {error}"
                    ),
                );
            }
        }
    }
}

pub(crate) fn submit_and_wait_bounded(
    ring: &mut IoUring,
    want: usize,
    in_flight: usize,
    timeout: Duration,
    operation: &str,
) -> Result<()> {
    if want == 0 {
        require_empty_submission_queue(ring, operation);
        anyhow::bail!("{operation}: completion count must be positive");
    }
    if timeout.is_zero() {
        require_empty_submission_queue(ring, operation);
        anyhow::bail!("{operation}: I/O timeout must be positive");
    }
    if !ring.params().is_feature_ext_arg() {
        require_empty_submission_queue(ring, operation);
        anyhow::bail!("{operation}: kernel lacks IORING_FEAT_EXT_ARG required for bounded waits");
    }

    let deadline = Instant::now() + timeout;
    let wait_detail: String = loop {
        let ready = ring.completion().len();
        if ready >= want && ring.submission().is_empty() {
            return Ok(());
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            require_empty_submission_queue(ring, operation);
            let completed = ring.completion().len();
            if completed >= want {
                return Ok(());
            }
            break format!("only {completed}/{want} completions arrived before deadline");
        }
        let timeout_spec = Timespec::from(rem);
        let args = SubmitArgs::new().timespec(&timeout_spec);
        let need = want.saturating_sub(ready).max(1);
        match ring.submitter().submit_with_args(need, &args) {
            Ok(_) => {
                require_empty_submission_queue(ring, operation);
                let completed = ring.completion().len();
                if completed >= want {
                    return Ok(());
                }
                // Spurious short wakeup with deadline remaining: continue waiting.
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                // Retry EINTR with recomputed remaining deadline rather than aborting
                // healthy in-flight O_DIRECT reads.
                continue;
            }
            Err(error) => {
                require_empty_submission_queue(ring, operation);
                let completed = ring.completion().len();
                if completed >= want {
                    return Ok(());
                }
                break error.to_string();
            }
        }
    };

    cancel_and_drain_or_exit(ring, in_flight, operation);
    Err(anyhow::anyhow!(
        "{operation} exceeded its {timeout:?} deadline ({wait_detail}); all in-flight reads were cancelled and drained"
    ))
    .context("bounded io_uring wait")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_deadline_before_submission() {
        let mut ring = match IoUring::new(2) {
            Ok(ring) => ring,
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => return,
            Err(error) => panic!("create test ring: {error}"),
        };
        let error = submit_and_wait_bounded(&mut ring, 1, 0, Duration::ZERO, "test")
            .unwrap_err()
            .to_string();
        assert!(error.contains("I/O timeout must be positive"));
    }

    #[test]
    fn completed_operation_remains_available_to_caller() {
        let mut ring = match IoUring::new(2) {
            Ok(ring) => ring,
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => return,
            Err(error) => panic!("create test ring: {error}"),
        };
        let entry = io_uring::opcode::Nop::new().build().user_data(77);
        unsafe { ring.submission().push(&entry) }.unwrap();
        submit_and_wait_bounded(&mut ring, 1, 1, Duration::from_secs(1), "test nop").unwrap();
        let completion = ring.completion().next().expect("NOP completion retained");
        assert_eq!(completion.user_data(), 77);
        assert_eq!(completion.result(), 0);
    }

    #[test]
    fn cancel_and_drain_waits_for_all_in_flight_completions() {
        let mut ring = match IoUring::new(4) {
            Ok(ring) => ring,
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => return,
            Err(error) => panic!("create test ring: {error}"),
        };
        for i in 0..2u64 {
            let entry = io_uring::opcode::Nop::new().build().user_data(i);
            unsafe { ring.submission().push(&entry) }.unwrap();
        }
        ring.submit().unwrap();
        // Even though NOPs complete fast and register_sync_cancel sees ENOENT,
        // cancel_and_drain_or_exit must drain both in-flight completions cleanly.
        cancel_and_drain_or_exit(&mut ring, 2, "test cancel drain");
        assert_eq!(ring.completion().len(), 0);
    }
}
