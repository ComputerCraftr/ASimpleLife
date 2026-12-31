//! Private Linux subreaper for a single test command and its descendants.
use super::{
    Arc, AtomicBool, Command, Duration, Instant, Ordering, Output, Path, ProcessFailure, Read,
    Stdio, Write, command_description, io, spool, thread, tree,
};
use nix::fcntl::{FcntlArg, FdFlag, fcntl};
use nix::sys::signal::{Signal, kill};
use nix::sys::wait::{WaitPidFlag, WaitStatus, waitpid};
use nix::unistd::Pid;
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::net::UnixStream;
use std::os::unix::process::{CommandExt, ExitStatusExt};

const WORKER_ENV: &str = "ASIMPLELIFE_PRIVATE_SUBREAPER";
const CLEAR_ENV: &str = "ASIMPLELIFE_WATCHDOG_CLEAR_ENV";

#[derive(Serialize, Deserialize)]
struct Spec {
    program: Vec<u8>,
    args: Vec<Vec<u8>>,
    environment: Vec<(Vec<u8>, Vec<u8>)>,
    cwd: Option<Vec<u8>>,
    parent: u32,
    stdout_fd: i32,
    stderr_fd: i32,
    status_fd: i32,
}

#[derive(Serialize, Deserialize)]
struct Completion {
    status: i32,
    retired: bool,
    error: Option<String>,
    error_code: Option<i32>,
}

fn signal_owned(pid: i32, signal: Signal) {
    if let Err(error) = kill(Pid::from_raw(pid), signal)
        && error != nix::errno::Errno::ESRCH
    {
        super::report_error(format_args!("cannot signal owned process {pid}: {error}"));
    }
}

struct WorkerGuard<'a>(tree::Tree, &'a AtomicBool);

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        self.1.store(true, Ordering::Relaxed);
        if self.0.child.try_wait().ok().flatten().is_some() {
            return;
        }
        if let Ok(pid) = i32::try_from(self.0.child.id()) {
            signal_owned(pid, Signal::SIGTERM);
        }
        let started = Instant::now();
        while started.elapsed() < Duration::from_secs(2) {
            if self.0.child.try_wait().ok().flatten().is_some() {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        self.0.terminate();
    }
}

struct PipeReader<'a> {
    stream: UnixStream,
    owner_finished: &'a AtomicBool,
}

impl Read for PipeReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        loop {
            match self.stream.read(buffer) {
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    if self.owner_finished.load(Ordering::Relaxed) {
                        return Ok(0);
                    }
                }
                result => return result,
            }
        }
    }
}

pub(super) fn run(
    command: &mut Command,
    directory: &Path,
    phase: &'static str,
    timeout: Duration,
    stdout_limit: usize,
) -> Result<Output, ProcessFailure> {
    let out_path = directory.join(format!("{phase}.stdout"));
    let err_path = directory.join(format!("{phase}.stderr"));
    let out_file = std::fs::File::create(&out_path)?;
    let err_file = std::fs::File::create(&err_path)?;
    let (stdout, worker_stdout) = UnixStream::pair()?;
    let (stderr, worker_stderr) = UnixStream::pair()?;
    let (mut status, worker_status) = UnixStream::pair()?;
    stdout.set_read_timeout(Some(Duration::from_millis(100)))?;
    stderr.set_read_timeout(Some(Duration::from_millis(100)))?;
    let clear_environment = command
        .get_envs()
        .any(|(key, value)| key == CLEAR_ENV && value.is_some_and(|value| value == "1"));
    let mut environment: std::collections::BTreeMap<OsString, OsString> = if clear_environment {
        Default::default()
    } else {
        std::env::vars_os().collect()
    };
    for (key, value) in command.get_envs() {
        if key == CLEAR_ENV {
            continue;
        }
        if let Some(value) = value {
            environment.insert(key.into(), value.into());
        } else {
            environment.remove(key);
        }
    }
    let spec = Spec {
        program: command.get_program().as_bytes().to_vec(),
        args: command.get_args().map(|v| v.as_bytes().to_vec()).collect(),
        environment: environment
            .into_iter()
            .map(|(k, v)| (k.into_vec(), v.into_vec()))
            .collect(),
        cwd: command
            .get_current_dir()
            .map(|p| p.as_os_str().as_bytes().to_vec()),
        parent: std::process::id(),
        stdout_fd: worker_stdout.as_raw_fd(),
        stderr_fd: worker_stderr.as_raw_fd(),
        status_fd: worker_status.as_raw_fd(),
    };
    let mut worker_command = Command::new(std::env::current_exe()?);
    worker_command
        .arg("linux_watchdog_subreaper_worker")
        .args(["--nocapture", "--test-threads=1"])
        .env(WORKER_ENV, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let inherited = [
        worker_stdout.as_raw_fd(),
        worker_stderr.as_raw_fd(),
        worker_status.as_raw_fd(),
    ];
    // SAFETY: fcntl is async-signal-safe, and these live descriptors are copied
    // into the child before this callback runs. The parent keeps CLOEXEC set.
    unsafe {
        worker_command.pre_exec(move || {
            for fd in inherited {
                if nix::libc::fcntl(fd, nix::libc::F_SETFD, 0) == -1 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let mut worker = tree::Tree::spawn(&mut worker_command)?;
    drop(worker_stdout);
    drop(worker_stderr);
    drop(worker_status);
    let mut input = worker
        .child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("worker input absent"))?;
    let spec = serde_json::to_vec(&spec).map_err(io::Error::other)?;
    let exceeded = Arc::new(AtomicBool::new(false));
    let failed = AtomicBool::new(false);
    let owner_finished = AtomicBool::new(false);
    let started = Instant::now();
    thread::scope(|scope| {
        let mut worker = WorkerGuard(worker, &owner_finished);
        let input_writer = scope.spawn(move || input.write_all(&spec));
        let out = scope.spawn(|| {
            spool(
                PipeReader {
                    stream: stdout,
                    owner_finished: &owner_finished,
                },
                out_file,
                &out_path,
                stdout_limit,
                &exceeded,
                &failed,
            )
        });
        let err = scope.spawn(|| {
            spool(
                PipeReader {
                    stream: stderr,
                    owner_finished: &owner_finished,
                },
                err_file,
                &err_path,
                4 * 1024 * 1024,
                &exceeded,
                &failed,
            )
        });
        let mut interrupted = false;
        let mut timeout_hit = false;
        let mut cleanup_start = None;
        let child_status = loop {
            if !interrupted
                && (exceeded.load(Ordering::Relaxed)
                    || failed.load(Ordering::Relaxed)
                    || super::proof_termination_requested()
                    || started.elapsed() >= timeout)
            {
                timeout_hit = started.elapsed() >= timeout;
                interrupted = true;
                cleanup_start = Some(Instant::now());
                let pid = i32::try_from(worker.0.child.id()).map_err(io::Error::other)?;
                signal_owned(pid, Signal::SIGTERM);
            }
            if cleanup_start.is_some_and(|start| start.elapsed() >= Duration::from_secs(2)) {
                worker.0.terminate();
                break Err(io::Error::other(
                    "subreaper did not confirm cleanup; descendants may remain",
                ));
            }
            match worker.0.child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) => thread::sleep(Duration::from_millis(10)),
                Err(error) => break Err(error),
            }
        };
        worker.0.terminate();
        owner_finished.store(true, Ordering::Relaxed);
        let input_result = input_writer
            .join()
            .map_err(|_| io::Error::other("worker input panicked"))?;
        let stdout = out
            .join()
            .map_err(|_| io::Error::other("stdout reader panicked"))??;
        let stderr = err
            .join()
            .map_err(|_| io::Error::other("stderr reader panicked"))??;
        let worker_status = child_status?;
        input_result?;
        if !worker_status.success() {
            return Err(
                io::Error::other("subreaper failed; descendant cleanup is unconfirmed").into(),
            );
        }
        let completion: Completion =
            serde_json::from_reader(&mut status).map_err(io::Error::other)?;
        if let Some(error) = completion.error {
            return Err(match completion.error_code {
                Some(code) => io::Error::from_raw_os_error(code),
                None => io::Error::other(error),
            }
            .into());
        }
        let diagnostics = || {
            format!(
                "command={} elapsed={:?}\nstderr tail={}",
                command_description(command),
                started.elapsed(),
                String::from_utf8_lossy(&stderr[stderr.len().saturating_sub(8192)..])
            )
        };
        if exceeded.load(Ordering::Relaxed) {
            return Err(ProcessFailure::OutputLimitExceeded {
                phase,
                diagnostics: diagnostics(),
            });
        }
        if timeout_hit {
            return Err(ProcessFailure::Timeout {
                phase,
                diagnostics: diagnostics(),
            });
        }
        if super::proof_termination_requested() {
            return Err(ProcessFailure::Interrupted { phase });
        }
        if completion.retired {
            return Err(ProcessFailure::DescendantsRetired { phase });
        }
        Ok(Output {
            status: std::process::ExitStatus::from_raw(completion.status),
            stdout,
            stderr,
        })
    })
}

// This private helper runs exactly one test on one worker thread. Only that
// thread calls waitpid or Child::try_wait. Every PID read from its task children
// files denotes an owned direct child, and the kernel cannot reuse its PID until
// this helper reaps it. No wait occurs between enumeration and signalling.
fn children() -> io::Result<Vec<i32>> {
    let mut result = Vec::new();
    for task in std::fs::read_dir("/proc/self/task")? {
        let path = task?.path().join("children");
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        for pid in text.split_whitespace() {
            result.push(pid.parse().map_err(io::Error::other)?);
        }
    }
    Ok(result)
}

struct EmergencyCleanup(bool);

impl Drop for EmergencyCleanup {
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        let started = Instant::now();
        while started.elapsed() < Duration::from_millis(1800) {
            match waitpid(Pid::from_raw(-1), Some(WaitPidFlag::WNOHANG)) {
                Err(nix::errno::Errno::ECHILD) => return,
                Ok(WaitStatus::StillAlive) => {
                    if let Ok(children) = children() {
                        for child in children {
                            signal_owned(child, Signal::SIGKILL);
                        }
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Ok(_) => {}
                Err(_) => return,
            }
        }
    }
}

fn worker_main() -> io::Result<()> {
    let spec: Spec = serde_json::from_reader(io::stdin()).map_err(io::Error::other)?;
    // SAFETY: the private worker protocol requires the launching supervisor to
    // pass three distinct, open descriptors which it transferred to this child;
    // this worker takes ownership of each exactly once. This assumes the worker
    // is entered only with an untampered supervisor-generated specification.
    let (out, err, mut status) = unsafe {
        (
            OwnedFd::from_raw_fd(spec.stdout_fd),
            OwnedFd::from_raw_fd(spec.stderr_fd),
            UnixStream::from_raw_fd(spec.status_fd),
        )
    };
    fcntl(&status, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC)).map_err(io::Error::other)?;
    let cancelled = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&cancelled))?;
    nix::sys::prctl::set_child_subreaper(true).map_err(io::Error::other)?;
    nix::sys::prctl::set_pdeathsig(Signal::SIGTERM).map_err(io::Error::other)?;
    if nix::unistd::getppid().as_raw() != i32::try_from(spec.parent).map_err(io::Error::other)? {
        return Err(io::Error::other("subreaper parent exited before launch"));
    }
    let mut command = Command::new(OsString::from_vec(spec.program));
    command
        .args(spec.args.into_iter().map(OsString::from_vec))
        .env_clear()
        .envs(
            spec.environment
                .into_iter()
                .map(|(k, v)| (OsString::from_vec(k), OsString::from_vec(v))),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err));
    if let Some(cwd) = spec.cwd {
        command.current_dir(OsString::from_vec(cwd));
    }
    let mut leader = match command.spawn() {
        Ok(leader) => leader,
        Err(error) => {
            let completion = Completion {
                status: 0,
                retired: false,
                error_code: error.raw_os_error(),
                error: Some(error.to_string()),
            };
            serde_json::to_writer(&mut status, &completion).map_err(io::Error::other)?;
            status.flush()?;
            return Ok(());
        }
    };
    let mut emergency_cleanup = EmergencyCleanup(true);
    let mut raw_status = None;
    while !cancelled.load(Ordering::Relaxed) {
        if let Some(exit) = leader.try_wait()? {
            raw_status = Some(exit.into_raw());
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    let cleanup_started = Instant::now();
    let mut retired = false;
    loop {
        match waitpid(Pid::from_raw(-1), Some(WaitPidFlag::WNOHANG)) {
            Ok(WaitStatus::Exited(pid, code)) => {
                if u32::try_from(pid.as_raw()).ok() == Some(leader.id()) {
                    raw_status = Some(code << 8);
                }
                continue;
            }
            Ok(WaitStatus::Signaled(pid, signal, _)) => {
                if u32::try_from(pid.as_raw()).ok() == Some(leader.id()) {
                    raw_status = Some(signal as i32);
                }
                continue;
            }
            Err(nix::errno::Errno::ECHILD) => break,
            Err(error) => return Err(io::Error::other(error)),
            _ => {}
        }
        retired = true;
        if cleanup_started.elapsed() >= Duration::from_millis(1800) {
            return Err(io::Error::other("subreaper still has live children"));
        }
        let signal = if cleanup_started.elapsed() < Duration::from_millis(200) {
            Signal::SIGTERM
        } else {
            Signal::SIGKILL
        };
        for child in children()? {
            signal_owned(child, signal);
        }
        thread::sleep(Duration::from_millis(10));
    }
    emergency_cleanup.0 = false;
    let completion = Completion {
        status: raw_status.ok_or_else(|| io::Error::other("leader status missing"))?,
        retired,
        error: None,
        error_code: None,
    };
    serde_json::to_writer(&mut status, &completion).map_err(io::Error::other)?;
    status.flush()?;
    Ok(())
}

#[test]
fn linux_watchdog_subreaper_worker() {
    if std::env::var_os(WORKER_ENV).is_none() {
        return;
    }
    if worker_main().is_ok() {
        std::process::exit(0);
    }
    std::process::exit(1);
}
