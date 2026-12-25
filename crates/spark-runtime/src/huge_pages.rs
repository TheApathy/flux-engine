// SPDX-License-Identifier: AGPL-3.0-only

//! Transparent huge pages of this process.

/// Give this process no transparent huge pages from now on. For a process that page-locks most of
/// the machine's memory: finding room for a huge page then means compacting memory that cannot move.
#[cfg(target_os = "linux")]
pub fn disable() -> std::io::Result<()> {
    // SAFETY: PR_SET_THP_DISABLE takes integers only and touches no memory of ours.
    if unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, 1, 0, 0, 0) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Only Linux has them.
#[cfg(not(target_os = "linux"))]
pub fn disable() -> std::io::Result<()> {
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    #[test]
    fn disabling_shows_in_the_process_status() {
        super::disable().unwrap();
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        // Kernels before 5.0 have no such line.
        if let Some(line) = status.lines().find(|l| l.starts_with("THP_enabled:")) {
            assert_eq!(line.split_whitespace().last(), Some("0"));
        }
    }
}
