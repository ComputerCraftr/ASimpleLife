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
use std::fs::File;
use std::process::{Command, Stdio};

use nix::pty::openpty;

#[path = "../support/pty_session.rs"]
mod pty_session;

type TestResult = Result<(), Box<dyn Error>>;

#[path = "../support/kernel_termios.rs"]
mod kernel_termios;
use kernel_termios::{configure_control, kernel_termios};

#[test]
fn raw_mode_child() -> TestResult {
    if std::env::var_os("ASL_RAW_MODE_PROBE_CHILD").is_none() {
        return Ok(());
    }
    crossterm::terminal::enable_raw_mode()?;
    crossterm::terminal::disable_raw_mode()?;
    // A distinctive status proves the exact helper ran in the subprocess.
    std::process::exit(42)
}

#[test]
fn crossterm_raw_mode_restores_full_termios() -> TestResult {
    let parent = File::open("/dev/tty")
        .ok()
        .map(|file| kernel_termios(&file).map(|attrs| (file, attrs)))
        .transpose()?;
    for control in [0xbf, 0xf00bf] {
        let pty = openpty(None, None).map_err(|error| format!("open raw-mode PTY: {error}"))?;
        let master = File::from(pty.master);
        let slave = File::from(pty.slave);
        configure_control(&slave, control)?;
        let original = kernel_termios(&master)?;
        assert_eq!(original.control, control, "fixture control flags");

        let mut command = Command::new(std::env::current_exe()?);
        command
            .args(["--exact", "raw_mode_child", "--nocapture"])
            .env("ASL_RAW_MODE_PROBE_CHILD", "1")
            .stdin(Stdio::from(slave.try_clone()?))
            .stdout(Stdio::from(slave.try_clone()?))
            .stderr(Stdio::from(slave.try_clone()?));
        let status = pty_session::spawn(command)
            .map_err(|error| format!("spawn raw-mode PTY child: {error}"))?
            .wait()?;
        assert_eq!(
            status.code(),
            Some(42),
            "raw-mode helper did not complete: {status}"
        );
        let restored = kernel_termios(&master)?;
        assert_eq!(
            restored, original,
            "raw-mode round trip changed PTY attributes: original c_cflag={:#x}, restored={:#x}",
            original.control, restored.control
        );
        eprintln!("raw_mode control={control:#x} restored_exactly");
    }
    if let Some((file, attributes)) = parent {
        assert_eq!(
            kernel_termios(&file)?,
            attributes,
            "parent terminal changed"
        );
    }
    Ok(())
}
