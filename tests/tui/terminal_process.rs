use super::{TerminalProcess, TestResult, terminal_snapshot};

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
