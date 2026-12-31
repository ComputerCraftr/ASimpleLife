mod analysis;
mod headless;
mod protocol;
mod source;
mod termination;
mod ui;
mod worker;

#[cfg(all(feature = "future-memory-audit", feature = "resumable-gc"))]
#[doc(hidden)]
pub use headless::run_headless_observed;
pub use headless::run_headless_source;
#[cfg(feature = "resumable-gc")]
pub use protocol::PreparedSource;
pub use protocol::{ControlCommand, MAX_CONTINUOUS_QUANTUM, WorkerEvent};
pub use source::{prepare_config_source, prepare_file_source};
pub use termination::TuiExit;
#[cfg(feature = "resumable-gc")]
pub use ui::run_prepared;
pub use ui::{run, should_run_tui};

// A destructor cannot propagate errors or assume stderr is still open.
fn report_cleanup(message: std::fmt::Arguments<'_>) {
    use std::io::Write;
    match writeln!(std::io::stderr().lock(), "{message}") {
        Ok(()) => (),
        Err(_) => {
            // No second diagnostic sink during teardown.
        }
    }
}
