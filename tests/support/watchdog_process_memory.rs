//! Peak resident memory reported for a fresh, single-child measurement supervisor.
//!
//! Call after the sole measurement child has been reaped. `RUSAGE_CHILDREN`
//! covers terminated children of this process, so the result is attributable
//! to that child only when the supervisor has reaped no other children. The
//! value is an observed kernel-reported peak, not an enforced RSS cap.

#[cfg(target_os = "macos")]
pub(super) fn observed_child_peak_rss_bytes() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<nix::libc::rusage>::uninit();
    // SAFETY: `usage` points to writable storage for the rusage structure, and
    // the kernel initializes it when getrusage returns success.
    if unsafe { nix::libc::getrusage(nix::libc::RUSAGE_CHILDREN, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: getrusage reported success and initialized the entire structure.
    let usage = unsafe { usage.assume_init() };
    u64::try_from(usage.ru_maxrss)
        .ok()
        .filter(|bytes| *bytes > 0)
}

#[cfg(not(target_os = "macos"))]
pub(super) fn observed_child_peak_rss_bytes() -> Option<u64> {
    None
}
