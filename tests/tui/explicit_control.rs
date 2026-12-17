#![cfg(all(
    any(target_os = "android", target_os = "linux"),
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
))]

use std::error::Error;
use std::io::Write;
use std::process::Command;

use super::TerminalProcess;
use super::terminal_snapshot::configure_control;

type TestResult = Result<(), Box<dyn Error>>;

#[test]
fn input_speed_encodings_survive_normal_tui_exit() -> TestResult {
    for control in [0xbf, 0xf00bf] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_a_simple_life"));
        command.args(["--tui", "--pattern", "block", "--delay-ms", "16"]);
        let mut process =
            TerminalProcess::start_command_configured(true, 24, 120, command, |slave| {
                configure_control(slave, control)?;
                Ok(())
            })?;
        assert_eq!(process.original.control, control);
        assert_eq!(
            (process.original.input_speed, process.original.output_speed),
            (38_400, 38_400)
        );
        process.master.write_all(b"q")?;
        process.finish(0)?;
        eprintln!("tui_exit control={control:#x} speeds=38400/38400 restored_exactly");
    }
    Ok(())
}
