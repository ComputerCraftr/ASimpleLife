use a_simple_life::bf::{self, CliError};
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
    a_simple_life::cli::report_error(format_args!("{message}"));
    ExitCode::from(code)
}
