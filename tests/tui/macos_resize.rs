use std::io::Write;

use nix::sys::signal::Signal;

use super::{TerminalProcess, TestResult};

#[test]
fn one_quit_key_survives_simultaneous_resize_readiness() -> TestResult {
    // Exercise the race between the signal pipe and terminal input. Waiting
    // for a redraw here would serialize them and mask a lost readiness edge.
    for _ in 0..8 {
        let mut process = TerminalProcess::start(true)?;
        process.signal(Signal::SIGWINCH)?;
        process.master.write_all(b"q")?;
        process.finish(0)?;
    }
    Ok(())
}
