mod analysis;
mod headless;
mod protocol;
mod source;
mod termination;
mod ui;
mod worker;

pub use headless::run_headless_source;
#[cfg(feature = "resumable-gc")]
pub use protocol::PreparedSource;
pub use protocol::{ControlCommand, MAX_CONTINUOUS_QUANTUM, WorkerEvent};
pub use source::{prepare_bf_source, prepare_config_source, prepare_file_source};
pub use termination::TuiExit;
#[cfg(feature = "resumable-gc")]
pub use ui::run_prepared;
pub use ui::{run, should_run_tui};
