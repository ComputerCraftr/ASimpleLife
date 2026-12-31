//! Bounded pipe capture and owned process groups. No child survives its owner.
use crate::cli::report_error;
#[path = "process_core.rs"]
mod process_core;
pub use process_core::ProcessFailure;
#[cfg(test)]
use process_core::spool;

pub fn run(
    command: &mut std::process::Command,
    directory: &std::path::Path,
    phase: &'static str,
    timeout: std::time::Duration,
    stdout_limit: usize,
) -> Result<std::process::Output, ProcessFailure> {
    process_core::run(
        command,
        directory,
        phase,
        timeout,
        stdout_limit,
        #[cfg(all(test, target_os = "macos"))]
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::spool;
    use crate::RequiredExt;
    use std::io::{self, Read};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct FailedReader;
    impl Read for FailedReader {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("injected pipe read failure"))
        }
    }

    #[test]
    fn running_spool_io_failures_notify_the_process_owner() {
        let root = super::super::tests::TestRoot::new();
        let work = super::super::storage::Workspace::create(&root.0).or_invariant("workspace");
        let path = work.path.join("spool");
        let exceeded = AtomicBool::new(false);
        let failed = AtomicBool::new(false);
        let file = std::fs::File::create(&path).or_invariant("spool");
        assert!(spool(FailedReader, file, &path, 1024, &exceeded, &failed).is_err());
        assert!(failed.load(Ordering::Relaxed));
        assert!(!exceeded.load(Ordering::Relaxed));

        let failed = AtomicBool::new(false);
        let read_only = std::fs::File::open(&path).or_invariant("read-only spool");
        assert!(spool(&b"output"[..], read_only, &path, 1024, &exceeded, &failed).is_err());
        assert!(failed.load(Ordering::Relaxed));
        assert!(!exceeded.load(Ordering::Relaxed));
        work.finish().or_invariant("cleanup after reader failure");
    }
}
