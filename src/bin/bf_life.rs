use a_simple_life::bf::{self, CliError};
use std::io::Write;
use std::process::ExitCode;

fn main() -> ExitCode {
    let error = match bf::run() {
        Ok(()) => return ExitCode::SUCCESS,
        Err(error) => error,
    };
    let (code, message) = match &error {
        CliError::Usage(message) => (2, *message),
        CliError::Failure(message) => (1, message.as_str()),
    };
    let _ = writeln!(std::io::stderr().lock(), "{message}");
    ExitCode::from(code)
}
