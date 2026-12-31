#![cfg(unix)]

use std::error::Error;
use std::fs::File;
use std::io::{self, Read, Write};
use std::num::NonZeroU16;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use nix::fcntl::{FcntlArg, FdFlag, OFlag, fcntl};
use nix::pty::{Winsize, openpty};
use nix::sys::signal::{Signal, kill};
use nix::sys::termios::{LocalFlags, tcgetattr};
#[path = "../support/terminal_snapshot.rs"]
mod terminal_snapshot;
use nix::unistd::Pid;
use terminal_snapshot::{TerminalSnapshot, terminal_snapshot};

#[path = "explicit_control.rs"]
mod explicit_control;
#[cfg(feature = "resumable-gc")]
#[path = "../support/gc_macrocell_fixture.rs"]
mod gc_macrocell_fixture;
#[cfg(target_os = "macos")]
mod macos_resize;
#[path = "../support/pty_session.rs"]
mod pty_session;
#[path = "terminal_process.rs"]
mod terminal_process;

type TestResult = Result<(), Box<dyn Error>>;
const TIMEOUT: Duration = Duration::from_secs(10);

struct TerminalProcess {
    child: Child,
    master: File,
    slave: File,
    original: TerminalSnapshot,
    output: Vec<u8>,
    cursor_queries_answered: usize,
    answer_cursor_queries: bool,
    screen: vt100::Parser,
    parent_terminal: Option<(File, TerminalSnapshot)>,
}

impl TerminalProcess {
    fn start(answer_cursor_queries: bool) -> Result<Self, Box<dyn Error>> {
        Self::start_with_size(answer_cursor_queries, 24, 120)
    }

    fn start_with_size(
        answer_cursor_queries: bool,
        rows: u16,
        columns: u16,
    ) -> Result<Self, Box<dyn Error>> {
        let mut command = Command::new(env!("CARGO_BIN_EXE_a_simple_life"));
        command.args(["--tui", "--pattern", "block", "--delay-ms", "16"]);
        Self::start_command(answer_cursor_queries, rows, columns, command)
    }

    fn start_command(
        answer_cursor_queries: bool,
        rows: u16,
        columns: u16,
        command: Command,
    ) -> Result<Self, Box<dyn Error>> {
        Self::start_command_configured(answer_cursor_queries, rows, columns, command, |_| Ok(()))
    }

    fn start_command_configured(
        answer_cursor_queries: bool,
        rows: u16,
        columns: u16,
        command: Command,
        configure: impl FnOnce(&File) -> TestResult,
    ) -> Result<Self, Box<dyn Error>> {
        let screen_rows = NonZeroU16::new(rows).ok_or("terminal rows must be nonzero")?;
        let screen_columns = NonZeroU16::new(columns).ok_or("terminal columns must be nonzero")?;
        let parent_terminal = File::open("/dev/tty")
            .ok()
            .map(|file| {
                terminal_snapshot(&file)
                    .map(|attributes| (file, attributes))
                    .map_err(|error| format!("read parent tty attributes: {error}"))
            })
            .transpose()?;
        let size = Winsize {
            ws_row: rows,
            ws_col: columns,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        // FreeBSD openpty uses shared storage for the slave pathname.
        #[cfg(target_os = "freebsd")]
        let _open = {
            static OPEN: std::sync::Mutex<()> = std::sync::Mutex::new(());
            OPEN.lock().map_err(|_| "PTY allocation poisoned")?
        };
        let pty = openpty(Some(&size), None)?;
        #[cfg(target_os = "freebsd")]
        drop(_open);
        #[cfg(target_os = "freebsd")]
        let mut command = pty_session::draining_leader(&command);
        let master = File::from(pty.master);
        let slave = File::from(pty.slave);
        configure(&slave)?;
        for descriptor in [&master, &slave] {
            fcntl(descriptor, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))?;
        }
        let original = terminal_snapshot(&master)
            .map_err(|error| format!("read initial PTY attributes: {error}"))?;
        let flags = OFlag::from_bits_truncate(fcntl(&master, FcntlArg::F_GETFL)?);
        fcntl(&master, FcntlArg::F_SETFL(flags | OFlag::O_NONBLOCK))?;
        #[cfg(not(target_os = "freebsd"))]
        let mut command = command;
        command
            .env("TERM", "xterm-256color")
            .stdin(Stdio::from(slave.try_clone()?))
            .stdout(Stdio::from(slave.try_clone()?))
            .stderr(Stdio::from(slave.try_clone()?));
        let child = pty_session::spawn(command)
            .map_err(|error| format!("spawn controlling PTY child: {error}"))?;
        let mut process = Self {
            child,
            master,
            slave,
            original,
            output: Vec::new(),
            cursor_queries_answered: 0,
            answer_cursor_queries,
            screen: vt100::Parser::new(screen_rows, screen_columns, 0),
            parent_terminal,
        };
        process.wait_for_text(if answer_cursor_queries {
            b"Universe"
        } else {
            b"\x1b[6n"
        })?;
        let attributes = tcgetattr(&process.master)
            .map_err(|error| format!("read running PTY attributes: {error}"))?;
        assert!(
            !attributes
                .local_flags
                .intersects(LocalFlags::ICANON | LocalFlags::ECHO | LocalFlags::ISIG),
            "raw mode was not applied to the test PTY: {attributes:?}"
        );
        process.assert_parent_terminal_unchanged()?;
        Ok(process)
    }

    fn resize(&mut self, rows: u16, columns: u16, expected: &str) -> TestResult {
        let screen_rows = NonZeroU16::new(rows).ok_or("terminal rows must be nonzero")?;
        let screen_columns = NonZeroU16::new(columns).ok_or("terminal columns must be nonzero")?;
        self.drain()?;
        let start = self.output.len();
        // A real terminal retains parser/cursor state across a resize; creating
        // a fresh parser can lose a split escape sequence or a pending redraw.
        self.screen
            .screen_mut()
            .set_size(screen_rows, screen_columns);
        let status = Command::new("stty")
            .args(["rows", &rows.to_string(), "cols", &columns.to_string()])
            .stdin(Stdio::from(self.slave.try_clone()?))
            .status()?;
        assert!(
            status.success(),
            "PTY resize failed for {columns}x{rows}: {status}"
        );
        // TIOCSWINSZ already notifies the foreground process group.
        // The child owns this controlling PTY. Injecting another SIGWINCH
        // after stty exits races the next key with a duplicate resize.
        self.wait_for_text_since(start, expected.as_bytes())?;
        if rows >= 12 && columns >= 24 {
            self.wait_until("a complete resized border", |process| {
                let screen = process.screen.screen();
                screen
                    .cell(0, columns - 1)
                    .is_some_and(|cell| cell.contents() == "┐")
                    && screen
                        .cell(rows - 1, columns - 1)
                        .is_some_and(|cell| cell.contents() == "┘")
            })?;
        }
        Ok(())
    }

    fn drain(&mut self) -> io::Result<()> {
        let mut buffer = [0; 8192];
        loop {
            match self.master.read(&mut buffer) {
                Ok(0) => return Ok(()),
                Ok(count) => {
                    self.screen.process(&buffer[..count]);
                    self.output.extend_from_slice(&buffer[..count]);
                    // A PTY transports bytes but does not emulate the terminal's
                    // response to Crossterm's cursor-position query.
                    let queries = self
                        .output
                        .windows(4)
                        .filter(|text| *text == b"\x1b[6n")
                        .count();
                    while self.answer_cursor_queries && self.cursor_queries_answered < queries {
                        self.master.write_all(b"\x1b[1;1R")?;
                        self.cursor_queries_answered += 1;
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(()),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
    }

    fn wait_for_text(&mut self, expected: &[u8]) -> TestResult {
        self.wait_for_text_since(0, expected)
    }

    fn wait_for_text_since(&mut self, start: usize, expected: &[u8]) -> TestResult {
        self.wait_until(
            &format!("rendered {:?}", String::from_utf8_lossy(expected)),
            |process| {
                if expected.starts_with(b"\x1b") {
                    process.output[start..]
                        .windows(expected.len())
                        .any(|text| text == expected)
                } else {
                    process.output.len() > start
                        && process
                            .screen
                            .screen()
                            .contents()
                            .contains(String::from_utf8_lossy(expected).trim_end())
                }
            },
        )
    }

    fn wait_until(&mut self, expected: &str, ready: impl Fn(&Self) -> bool) -> TestResult {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            self.drain()?;
            if ready(self) {
                return Ok(());
            }
            let status = self.child.try_wait()?;
            if status.is_some() || Instant::now() >= deadline {
                return Err(format!(
                    "TUI never {expected}; child={status:?}; size={:?}; screen={:?}",
                    self.screen.screen().size(),
                    self.screen.screen().contents()
                )
                .into());
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn signal(&self, signal: Signal) -> TestResult {
        let pid = i32::try_from(self.child.id())?;
        // The child established its own foreground group in pre_exec.
        kill(Pid::from_raw(-pid), signal)?;
        Ok(())
    }

    fn wait_for_exit(&mut self) -> Result<ExitStatus, Box<dyn Error>> {
        let deadline = Instant::now() + TIMEOUT;
        let status: ExitStatus = loop {
            self.drain()?;
            if let Some(status) = self.child.try_wait()? {
                break status;
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "TUI did not shut down after {} bytes, final screen={:?}",
                    self.output.len(),
                    self.screen.screen().contents()
                )
                .into());
            }
            thread::sleep(Duration::from_millis(5));
        };
        self.drain()?;
        Ok(status)
    }

    fn finish(&mut self, expected_code: i32) -> TestResult {
        let status = self.wait_for_exit()?;
        assert_eq!(
            status.code(),
            Some(expected_code),
            "status={status}; output={:?}",
            String::from_utf8_lossy(&self.output)
        );
        assert_eq!(
            // macOS revokes slave descriptors when their session leader exits.
            // The retained master still exposes the same PTY's termios state.
            terminal_snapshot(&self.master)
                .map_err(|error| format!("read restored PTY attributes: {error}"))?,
            self.original,
            "exit {expected_code} left terminal attributes changed"
        );
        self.assert_parent_terminal_unchanged()?;
        for sequence in [b"\x1b[?1049l".as_slice(), b"\x1b[?25h".as_slice()] {
            assert!(
                self.output
                    .windows(sequence.len())
                    .any(|text| text == sequence),
                "exit {expected_code} omitted terminal restoration {:?}; output={:?}",
                String::from_utf8_lossy(sequence),
                String::from_utf8_lossy(&self.output)
            );
        }
        Ok(())
    }
}

#[test]
fn repeated_pty_resizing_redraws_layout_and_remains_interactive() -> TestResult {
    let mut process = TerminalProcess::start(true)?;
    for (rows, columns, expected) in [
        (8, 20, "Terminal too small"),
        (24, 80, "Universe"),
        (18, 40, "all controls"),
        (24, 120, "Universe"),
    ] {
        process.resize(rows, columns, expected)?;
    }
    process.master.write_all(b"q")?;
    process.finish(0)
}

#[test]
fn retired_bf_key_leaves_the_current_session_interactive() -> TestResult {
    let mut process = TerminalProcess::start_with_size(true, 36, 180)?;
    process.master.write_all(b" ")?;
    process.wait_for_text(b"paused quantum=")?;
    process.master.write_all(b"b")?;
    process.wait_for_text(b"use --bf-qft")?;
    process.master.write_all(b"o")?;
    process.wait_for_text(b"Open>")?;
    process.master.write_all(b"\x1b")?;
    process.wait_until("closed file prompt and retained pause", |p| {
        let screen = p.screen.screen().contents();
        !screen.contains("Open>") && screen.contains("paused quantum=")
    })?;
    process.master.write_all(b"q")?;
    process.finish(0)
}

#[test]
fn active_group_keys_and_help_render_in_a_real_terminal() -> TestResult {
    let mut process = TerminalProcess::start(true)?;
    process.master.write_all(b"?")?;
    process.wait_for_text(b"Tab / Shift+Tab: next / previous active group")?;
    process.master.write_all(b"\x1b")?;
    process.wait_for_text(b"Universe")?;
    // The Universe border can appear before the first worker frame. Until
    // that frame arrives the status fits on one line and PageDown clamps to zero.
    process.master.write_all(b" ")?;
    process.wait_for_text(b"paused quantum=")?;
    process.master.write_all(b"\t\x1b[Z\x1b[6~")?;
    process.wait_for_text(b"no next active group found")?;
    process.wait_for_text(b"paused")?;
    process.master.write_all(b"q")?;
    process.finish(0)
}

#[test]
fn space_cancels_a_pending_exact_advance_and_stays_paused() -> TestResult {
    let mut process = TerminalProcess::start_with_size(true, 36, 180)?;
    process.master.write_all(b"f")?;
    process.wait_for_text(b"Forward> ")?;
    process.master.write_all(b"9223372036854775808\r ")?;
    process.wait_until("interrupted exact advance and paused state", |process| {
        let contents = process.screen.screen().contents();
        contents.contains("requested generation(s)")
            && contents.contains("paused")
            && !contents.contains("advanced 9223372036854775808 of")
    })?;
    process.master.write_all(b"q")?;
    process.finish(0)
}

#[cfg(feature = "resumable-gc")]
#[test]
fn gc_pending_pty_fixture() -> TestResult {
    let Some(path) = std::env::var_os("ASL_GC_PTY_FIXTURE") else {
        return Ok(());
    };
    use a_simple_life::bitgrid::BitGrid;
    use a_simple_life::engine::SimulationSession;
    use a_simple_life::hashlife::HashLifeLimits;
    let small = BitGrid::from_cells(&[
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (1500, 1500),
        (1501, 1500),
        (1500, 1501),
        (1501, 1501),
    ]);
    let mut session = SimulationSession::new();
    session
        .try_load_hashlife_state(&small)
        .map_err(|e| format!("small: {e:?}"))?;
    session
        .load_hashlife_macrocell_reader(File::open(path)?)
        .map_err(|e| format!("macrocell: {e:?}"))?;
    session
        .try_load_hashlife_state(&small)
        .map_err(|e| format!("reload: {e:?}"))?;
    let before = session.hashlife_execution_stats().allocated_bytes;
    let hard = 33_554_432_u128;
    assert!(
        before >= hard * 3 / 4 && before <= hard,
        "fixture not under real pressure: {before}"
    );
    eprintln!("GC_FIXTURE_OWNED={before} HARD={hard}");
    session.set_hashlife_limits(HashLifeLimits {
        soft_memory_bytes: hard * 3 / 5,
        hard_memory_bytes: hard,
    });
    let config = a_simple_life::cli::Config {
        delay_ms: 16,
        ..Default::default()
    };
    let prepared = a_simple_life::tui::PreparedSource {
        session,
        label: "near-cap GC fixture".into(),
    };
    a_simple_life::tui::run_prepared(config, prepared).map_err(|e| format!("TUI: {e}"))?;
    Ok(())
}

#[cfg(feature = "resumable-gc")]
#[test]
fn near_cap_gc_pending_handles_resize_pause_save_and_reload() -> TestResult {
    use a_simple_life::generators::random_soup;
    let dir = std::env::temp_dir().join(format!("asl-gc-pty-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let source = dir.join("large.mc");
    let saved = dir.join("saved.hldb");
    let replacement = dir.join("replacement.rle");
    // Compact handles retain fewer bytes per row. Keep the same pressure floor.
    let side: usize = if cfg!(all(
        feature = "pooled-loader-scratch",
        feature = "compact-node-index"
    )) {
        2944
    } else if cfg!(all(
        feature = "compact-node-index",
        feature = "pressure-short-prefix"
    )) {
        2880
    } else if cfg!(all(
        feature = "compact-node-index",
        feature = "authoritative-d4"
    )) {
        2688
    } else if cfg!(feature = "compact-node-index") {
        2560
    } else {
        1600
    };
    let width = i64::try_from(side)?;
    let large = random_soup(width, width, 37, 0x8a4d_41c2_7073_1111);
    gc_macrocell_fixture::write_macrocell(
        &large,
        side.next_power_of_two(),
        source.to_str().ok_or("source path")?,
    )?;
    drop(large);
    std::fs::write(&replacement, b"x = 2, y = 2, rule = B3/S23\n2o$2o!\n")?;
    let mut command = Command::new(std::env::current_exe()?);
    command
        .args(["--exact", "gc_pending_pty_fixture", "--nocapture"])
        .env("ASL_GC_PTY_FIXTURE", &source)
        .env("ASL_TRACE_GC_PENDING", "1");
    let mut process = TerminalProcess::start_command(true, 24, 120, command)?;
    let startup = String::from_utf8_lossy(&process.output);
    let pressure = startup
        .split("GC_FIXTURE_OWNED=")
        .nth(1)
        .and_then(|tail| tail.split_whitespace().next())
        .ok_or("fixture pressure trace")?;
    println!("gc_pending_pty_owned_bytes={pressure}");
    process.wait_for_text(b"GC_PENDING_1")?;
    let pending_origin = |screen: &str, marker: &str| {
        screen
            .lines()
            .find_map(|line| line.split_once(marker))
            .map(|(_, origin)| origin.split('│').next().unwrap_or(origin).trim().to_owned())
    };
    let first_origin = pending_origin(&process.screen.screen().contents(), "GC_PENDING_1 anchor=")
        .ok_or("first trace origin")?;
    assert!(
        first_origin.starts_with("Some("),
        "camera anchor was unavailable: {first_origin}"
    );
    process.resize(20, 100, "Universe")?;
    process.wait_for_text(b"GC_PENDING_2")?;
    let second_origin = pending_origin(&process.screen.screen().contents(), "GC_PENDING_2 anchor=")
        .ok_or("second trace origin")?;
    assert_eq!(
        first_origin, second_origin,
        "camera moved during pending-GC resize"
    );
    println!("gc_pending_resize_anchor={first_origin}");
    process.master.write_all(b" ")?;
    process.wait_for_text(b"paused")?;
    process.master.write_all(b" ")?;
    process.wait_for_text(b"GC_PENDING_3")?;
    process.master.write_all(b"\x13")?;
    process.wait_for_text(b"Save>")?;
    process.master.write_all(&[0x7f; 10])?;
    process
        .master
        .write_all(saved.to_str().ok_or("save path")?.as_bytes())?;
    process.master.write_all(b"\r")?;
    process.wait_until("saved pending GC snapshot", |_| saved.exists())?;
    let mut restored = a_simple_life::hashlife::HashLifeSession::new();
    restored
        .load_binary_snapshot_reader(File::open(&saved)?)
        .map_err(|e| format!("restore: {e:?}"))?;
    assert_eq!(restored.generation(), 0);
    assert_eq!(
        restored.population_count(),
        Some(a_simple_life::hashlife::PopulationCount::Exact(8))
    );
    for cell in [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (1500, 1500),
        (1501, 1500),
        (1500, 1501),
        (1501, 1501),
    ] {
        assert_eq!(restored.sample_cell(cell.0, cell.1), Some(true));
    }
    process.wait_for_text(b"GC_PENDING_4")?;
    process.master.write_all(b"o")?;
    process.wait_for_text(b"Open>")?;
    // The compact layout hides the source row. A subsequent GC notice can
    // replace the transient load notice before the next terminal redraw.
    process.resize(32, 160, "Open>")?;
    process
        .master
        .write_all(replacement.to_str().ok_or("replacement path")?.as_bytes())?;
    process.master.write_all(b"\r")?;
    let loaded_source = format!("source={}", replacement.display());
    process.wait_until("replacement loaded", |p| {
        let screen = p.screen.screen().contents();
        screen.contains(&loaded_source) && screen.contains("population=4")
    })?;
    process.master.write_all(b"q")?;
    process.finish(0)?;

    // A fresh identical fixture is allowed to finish, proving the traced
    // worker path releases arena storage rather than only cancelling it.
    let unthrottle = dir.join("gc-unthrottle");
    let mut command = Command::new(std::env::current_exe()?);
    command
        .args(["--exact", "gc_pending_pty_fixture", "--nocapture"])
        .env("ASL_GC_PTY_FIXTURE", &source)
        .env("ASL_TRACE_GC_PENDING", "1")
        .env("ASL_TRACE_GC_UNTHROTTLE_FILE", &unthrottle);
    let mut completed = TerminalProcess::start_command(true, 24, 120, command)?;
    completed.wait_for_text(b"GC_PENDING_1")?;
    // The pending state has been observed; let real collection finish at its
    // ordinary polling speed while retaining the positive release assertion.
    std::fs::write(&unthrottle, b"go")?;
    // Observe the release after the worker has had time to start another
    // advance. A one-frame notification can be lost on a busy terminal.
    completed.wait_until("two committed generations after reclaim", |p| {
        p.screen.screen().contents().lines().any(|line| {
            line.split_once("generation=")
                .and_then(|(_, rest)| rest.split_whitespace().next())
                .and_then(|value| value.parse::<u64>().ok())
                .is_some_and(|generation| generation >= 2)
        })
    })?;
    completed.wait_for_text(b"GC_RELEASED_")?;
    let screen = completed.screen.screen().contents();
    let released = screen
        .lines()
        .find_map(|line| {
            line.split_once("GC_RELEASED_")
                .and_then(|(_, suffix)| suffix.split(|c: char| !c.is_ascii_digit()).next())
                .and_then(|number| number.parse::<usize>().ok())
        })
        .ok_or("released-byte trace")?;
    assert!(released > 0);
    println!("gc_pending_pty_released_bytes={released}");
    completed.master.write_all(b" ")?;
    completed.wait_for_text(b"paused")?;
    completed.master.write_all(b"q")?;
    completed.finish(0)?;
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn classification_scope_dialog_and_result_leave_paused_simulation_unchanged() -> TestResult {
    let mut process = TerminalProcess::start_with_size(true, 36, 180)?;
    process.master.write_all(b" ")?;
    process.wait_for_text(b"paused")?;
    let before = process.screen.screen().contents();
    let generation = before
        .split("generation=")
        .nth(1)
        .ok_or("generation missing")?
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    process.master.write_all(b"c")?;
    process.wait_for_text(b"enter whole or region")?;
    process.master.write_all(b"whole\r")?;
    process.wait_for_text(b"still life at capture")?;
    process.wait_for_text(b"captured generation=")?;
    let after = process.screen.screen().contents();
    assert!(
        after.contains(&format!(
            "generation={generation} | view generation={generation}"
        )),
        "classification changed committed/displayed progress: {after}"
    );
    assert!(
        after.contains("paused"),
        "classification changed run state: {after}"
    );
    process.master.write_all(b"q")?;
    process.finish(0)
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

#[test]
fn unix_signals_preserve_exit_status_and_restore_terminal() -> TestResult {
    for (signal, code) in [
        (Signal::SIGHUP, 129),
        (Signal::SIGINT, 130),
        (Signal::SIGTERM, 143),
    ] {
        let mut process = TerminalProcess::start(true)?;
        process.signal(signal)?;
        process.finish(code)?;
    }
    Ok(())
}

#[test]
fn raw_control_c_exits_from_a_dialog_and_restores_terminal() -> TestResult {
    let mut process = TerminalProcess::start(true)?;
    process.master.write_all(b"f")?;
    process.wait_for_text(b"Forward> ")?;
    process.master.write_all(b"\x03")?;
    process.finish(130)
}

#[test]
fn escape_cancels_a_dialog_before_it_quits_the_tui() -> TestResult {
    let mut process = TerminalProcess::start(true)?;
    process.master.write_all(b"f")?;
    process.wait_for_text(b"Forward> ")?;
    process.master.write_all(b"\x1b")?;
    thread::sleep(Duration::from_millis(50));
    process.drain()?;
    assert!(
        process.child.try_wait()?.is_none(),
        "Escape in a dialog unexpectedly exited the TUI"
    );
    process.master.write_all(b"q")?;
    process.finish(0)
}

#[test]
fn failed_source_preparation_keeps_the_tui_usable() -> TestResult {
    let mut process = TerminalProcess::start_with_size(true, 24, 80)?;
    process.master.write_all(b"n")?;
    process.wait_for_text(b"Seed> ")?;
    process.master.write_all(b"not-a-life-seed\r")?;
    process.wait_for_text(b"\"not-a-life-seed\"")?;
    process.wait_for_text(b"source=block")?;
    process.wait_for_text(b"population=4")?;
    process.master.write_all(b" ")?;
    process.wait_for_text(b"paused")?;
    process.master.write_all(b"q")?;
    process.finish(0)
}

#[test]
fn normal_quit_keys_exit_successfully_and_restore_terminal() -> TestResult {
    for key in [b"q".as_slice(), b"\x1b".as_slice()] {
        let mut process = TerminalProcess::start(true)?;
        process.master.write_all(key)?;
        process.finish(0)?;
    }
    Ok(())
}

#[test]
fn restoration_check_detects_raw_mode_left_by_an_abrupt_exit() -> TestResult {
    let mut process = TerminalProcess::start(true)?;
    // SIGKILL cannot run the application's RAII guard. Prove our retained-master
    // check sees that failure rather than a kernel reset masquerading as cleanup.
    process.signal(Signal::SIGKILL)?;
    let status = process.wait_for_exit()?;
    assert!(
        !status.success(),
        "forced exit unexpectedly succeeded: {status}"
    );
    assert_ne!(
        terminal_snapshot(&process.master)?,
        process.original,
        "PTY restoration check cannot distinguish SIGKILL from orderly cleanup"
    );
    process.assert_parent_terminal_unchanged()
}

#[test]
fn termination_status_survives_terminal_initialization_errors() -> TestResult {
    for (signal, code) in [(Signal::SIGHUP, 129), (Signal::SIGTERM, 143)] {
        let mut process = TerminalProcess::start(false)?;
        process.signal(signal)?;
        process.finish(code)?;
    }
    Ok(())
}

#[test]
fn terminal_initialization_failure_without_a_signal_remains_an_error() -> TestResult {
    let mut process = TerminalProcess::start(false)?;
    process.finish(1)
}

#[test]
fn legacy_snapshot_open_and_native_binary_save() -> TestResult {
    let dir = std::env::temp_dir().join(format!("asimplelife-pty-native-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let source = dir.join("old.hls");
    let output = dir.join("new.hldb");
    let xrle = dir.join("new.rle");
    std::fs::write(
        &source,
        "# hashlife-snapshot v1\ngeneration 17\norigin -4 4\nroot N0@0\nnodes 1\nnode 1 L@0 L@0 L@0 L@0\n",
    )?;
    let mut process = TerminalProcess::start_with_size(true, 36, 180)?;
    process.master.write_all(b" ")?;
    process.wait_for_text(b"paused")?;
    process.master.write_all(b"o")?;
    process.wait_for_text(b"Open>")?;
    process
        .master
        .write_all(source.to_str().ok_or("source path UTF-8")?.as_bytes())?;
    process.master.write_all(b"\r")?;
    process.wait_until("legacy source generation", |p| {
        let screen = p.screen.screen().contents();
        screen.contains("generation=17") && screen.contains(source.to_string_lossy().as_ref())
    })?;
    for destination in [&output, &xrle] {
        process.master.write_all(b"\x13")?;
        process.wait_for_text(b"Save>")?;
        process.master.write_all(&[0x7f; 10])?;
        process
            .master
            .write_all(destination.to_str().ok_or("output path UTF-8")?.as_bytes())?;
        process.master.write_all(b"\r")?;
        process.wait_until("snapshot saved", |_| destination.exists())?;
    }
    process.master.write_all(b"q")?;
    process.finish(0)?;
    let bytes = std::fs::read(&output)?;
    assert!(bytes.starts_with(a_simple_life::persistence::HASHLIFE_BINARY_MAGIC.as_bytes()));
    let mut session = a_simple_life::hashlife::HashLifeSession::new();
    session
        .load_snapshot_reader(bytes.as_slice())
        .map_err(|error| format!("binary reload failed: {error:?}"))?;
    assert_eq!(session.generation(), 17);
    assert_eq!(session.sample_cell(-4, 4), Some(true));
    assert_eq!(
        session.population_count(),
        Some(a_simple_life::hashlife::PopulationCount::Exact(4))
    );
    let pattern = a_simple_life::rle::parse_rle(&std::fs::read_to_string(xrle)?)?;
    assert_eq!(pattern.generation, 17);
    assert_eq!(pattern.cells, vec![(-4, 4), (-4, 5), (-3, 4), (-3, 5)]);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn legacy_pattern_open_and_save_in_terminal() -> TestResult {
    let dir = std::env::temp_dir().join(format!("asimplelife-pty-legacy-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let source = dir.join("input.cells");
    let output = dir.join("output.lif");
    let invalid = dir.join("invalid.lif");
    std::fs::write(&invalid, "#Life 1.06\n#P 7 7\n1 1\n")?;
    std::fs::write(&source, "!Name: glider\n.O.\n..O\nOOO\n")?;
    let mut process = TerminalProcess::start_with_size(true, 36, 180)?;
    process.master.write_all(b" ")?;
    process.wait_for_text(b"paused")?;
    process.master.write_all(b"o")?;
    process.wait_for_text(b"Open>")?;
    process
        .master
        .write_all(source.to_str().ok_or("source path UTF-8")?.as_bytes())?;
    process.master.write_all(b"\r")?;
    process.wait_until("legacy pattern loaded", |p| {
        let screen = p.screen.screen().contents();
        screen.contains(&format!("source={}", source.display())) && screen.contains("population=5")
    })?;
    process.master.write_all(b"o")?;
    process.wait_until("second open prompt", |p| {
        p.screen.screen().contents().contains("Open>")
    })?;
    process
        .master
        .write_all(invalid.to_str().ok_or("invalid path UTF-8")?.as_bytes())?;
    process.master.write_all(b"\r")?;
    process.wait_for_text(b"current universe unchanged")?;
    assert!(
        process
            .screen
            .screen()
            .contents()
            .contains(source.to_string_lossy().as_ref())
    );
    process.master.write_all(b"o")?;
    process.wait_until("open prompt before cancellation", |p| {
        p.screen.screen().contents().contains("Open>")
    })?;
    process.resize(32, 160, "Open>")?;
    process.master.write_all(b"\x1b")?;
    process.wait_until("cancel preserves source", |p| {
        let screen = p.screen.screen().contents();
        !screen.contains("Open>") && screen.contains(source.to_string_lossy().as_ref())
    })?;
    process.master.write_all(b"\x13")?;
    process.wait_for_text(b"Save>")?;
    process.master.write_all(&[0x7f; 10])?;
    process
        .master
        .write_all(output.to_str().ok_or("output path UTF-8")?.as_bytes())?;
    process.master.write_all(b"\r")?;
    process.wait_until("legacy pattern saved", |_| output.exists())?;
    process.master.write_all(b"q")?;
    process.finish(0)?;
    let grid = a_simple_life::persistence::deserialize_grid(&std::fs::read_to_string(&output)?)?;
    assert_eq!(grid.population(), 5);
    assert!(grid.get(1, 0));
    assert!(grid.get(2, 1));
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn native_save_stop_during_stream_is_bounded_and_atomic() -> TestResult {
    let Some(source) = std::env::var_os("ASL_NATIVE_STOP_FIXTURE") else {
        return Ok(());
    };
    let source = std::path::PathBuf::from(source);
    let dir = std::env::temp_dir().join(format!("asimplelife-pty-stop-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let output = dir.join("state.hldb");
    std::fs::write(&output, b"previous")?;
    let mut process = TerminalProcess::start_with_size(true, 36, 180)?;
    process.master.write_all(b" ")?;
    process.wait_for_text(b"paused")?;
    process.master.write_all(b"o")?;
    process.wait_for_text(b"Open>")?;
    process
        .master
        .write_all(source.to_str().ok_or("fixture path UTF-8")?.as_bytes())?;
    process.master.write_all(b"\r")?;
    process.wait_until("stress source loaded", |p| {
        p.screen
            .screen()
            .contents()
            .contains(source.to_string_lossy().as_ref())
    })?;
    process.master.write_all(b"\x13")?;
    process.wait_for_text(b"Save>")?;
    process.master.write_all(&[0x7f; 10])?;
    process
        .master
        .write_all(output.to_str().ok_or("output path UTF-8")?.as_bytes())?;
    process.master.write_all(b"\r")?;
    let deadline = Instant::now() + TIMEOUT;
    let observed = loop {
        let active = std::fs::read_dir(&dir)?
            .filter_map(Result::ok)
            .any(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".asimplelife-save-")
            });
        if active {
            break true;
        }
        if Instant::now() >= deadline || process.child.try_wait()?.is_some() {
            break false;
        }
        process.drain()?;
        std::thread::yield_now();
    };
    assert!(observed, "could not observe an in-progress native save");
    let started = Instant::now();
    process.master.write_all(b"q")?;
    process.finish(0)?;
    let elapsed = started.elapsed();
    let bytes = std::fs::read(&output)?;
    let outcome = if bytes == b"previous" {
        "cancelled-before-publication"
    } else {
        assert!(bytes.starts_with(a_simple_life::persistence::HASHLIFE_BINARY_MAGIC.as_bytes()));
        let mut session = a_simple_life::hashlife::HashLifeSession::new();
        session
            .load_snapshot_reader(bytes.as_slice())
            .map_err(|error| format!("saved snapshot invalid: {error:?}"))?;
        "completed-before-stop"
    };
    println!(
        "native-save-stop elapsed_ms={} outcome={outcome}",
        elapsed.as_millis()
    );
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn manual_camera_keys_can_switch_distant_groups_and_pan_after_resize() -> TestResult {
    let source = std::env::temp_dir().join(format!("asl-two-blinkers-{}.lif", std::process::id()));
    std::fs::write(
        &source,
        "#Life 1.06\n0 0\n1 0\n2 0\n1000 0\n1001 0\n1002 0\n",
    )?;
    let mut process = TerminalProcess::start_with_size(true, 36, 180)?;
    process.master.write_all(b" ")?;
    process.wait_for_text(b"paused")?;
    process.master.write_all(b"o")?;
    process.wait_for_text(b"Open>")?;
    process
        .master
        .write_all(source.to_str().ok_or("fixture path")?.as_bytes())?;
    process.master.write_all(b"\r")?;
    process.wait_until("two active groups", |p| {
        p.screen.screen().contents().contains("active=1/2")
    })?;
    process.master.write_all(b"\t")?;
    process.wait_until("distant group pinned", |p| {
        p.screen
            .screen()
            .contents()
            .contains("auto pinned active=2/2")
    })?;
    process.resize(32, 170, "Universe")?;
    process.master.write_all(b"\x1b[Z")?;
    process.wait_until("first group selected again", |p| {
        p.screen
            .screen()
            .contents()
            .contains("auto pinned active=1/2")
    })?;
    process.master.write_all(b"\x1b[C")?;
    process.wait_until("manual pan", |p| {
        let screen = p.screen.screen().contents();
        screen.contains("viewport=manual") && screen.contains("paused")
    })?;
    process.master.write_all(b"q")?;
    process.finish(0)?;
    std::fs::remove_file(source)?;
    Ok(())
}
