use super::{TerminalProcess, TestResult, terminal_snapshot};
use nix::sys::signal::Signal;
use std::thread;
use std::time::{Duration, Instant};

impl TerminalProcess {
    pub(super) fn assert_parent_terminal_unchanged(&self) -> TestResult {
        if let Some((terminal, original)) = &self.parent_terminal {
            assert_eq!(
                &terminal_snapshot(terminal)
                    .map_err(|error| format!("recheck parent terminal: {error}"))?,
                original,
                "test child modified the caller's terminal"
            );
        }
        Ok(())
    }
}

impl Drop for TerminalProcess {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None))
            && let Err(error) = self.signal(Signal::SIGKILL)
        {
            a_simple_life::cli::report_error(format_args!("terminal termination failed: {error}"));
        }
        // Darwin may wait for terminal output to drain during session teardown.
        // Never block failure cleanup in wait(): keep consuming output while
        // reaping, and release the PTY descriptors if teardown exceeds the bound.
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut drain_open = true;
        loop {
            if drain_open && let Err(error) = self.drain() {
                drain_open = false;
                a_simple_life::cli::report_error(format_args!("terminal drain failed: {error}"));
            }
            if !matches!(self.child.try_wait(), Ok(None)) || Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}
