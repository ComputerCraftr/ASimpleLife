//! Bounded pipe capture and owned process groups. No child survives its owner.
use super::report_error;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(all(test, unix))]
pub static PROOF_TERMINATION: std::sync::OnceLock<Arc<AtomicBool>> = std::sync::OnceLock::new();

#[cfg(all(test, unix))]
fn proof_termination_requested() -> bool {
    PROOF_TERMINATION
        .get()
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
}

#[cfg(unix)]
fn terminate_group(pgid: i32) {
    if let Err(error) = nix::sys::signal::killpg(
        nix::unistd::Pid::from_raw(pgid),
        nix::sys::signal::Signal::SIGKILL,
    ) && error != nix::errno::Errno::ESRCH
    {
        report_error(format_args!("group {pgid} termination failed: {error}"));
    }
}

#[cfg(unix)]
mod tree {
    use super::{Child, Command, io};
    use std::os::unix::process::CommandExt;
    pub struct Tree {
        pub child: Child,
        terminated: bool,
    }
    impl Tree {
        pub fn spawn(command: &mut Command) -> io::Result<Self> {
            command.process_group(0);
            Ok(Self {
                child: command.spawn()?,
                terminated: false,
            })
        }
        #[cfg(target_os = "macos")]
        #[allow(unsafe_code)]
        pub fn spawn_session(command: &mut Command) -> io::Result<Self> {
            // SAFETY: setsid is async-signal-safe and touches no Rust memory.
            unsafe {
                command.pre_exec(|| {
                    if nix::libc::setsid() == -1 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
            Ok(Self {
                child: command.spawn()?,
                terminated: false,
            })
        }
        #[cfg(target_os = "macos")]
        pub fn reap_after_containment(&mut self) {
            if self.terminated {
                return;
            }
            self.terminated = true;
            if self.child.try_wait().ok().flatten().is_none()
                && let Err(error) = self.child.kill()
            {
                super::report_error(format_args!(
                    "contained command termination failed: {error}"
                ));
            }
            if let Err(error) = self.child.wait() {
                super::report_error(format_args!("command reap failed: {error}"));
            }
        }
        pub fn terminate(&mut self) {
            if self.terminated {
                return;
            }
            self.terminated = true;
            if let Ok(pid) = i32::try_from(self.child.id()) {
                super::terminate_group(pid);
            }
            if let Err(error) = self.child.wait() {
                super::report_error(format_args!("command reap failed: {error}"));
            }
        }
    }
    impl Drop for Tree {
        fn drop(&mut self) {
            self.terminate();
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
#[allow(unsafe_code)]
#[path = "process_darwin.rs"]
mod darwin;

#[cfg(all(test, target_os = "linux"))]
#[allow(unsafe_code)]
#[path = "process_linux.rs"]
mod linux;

#[cfg(all(not(test), target_os = "macos"))]
fn darwin_group_alive(pid: i32) -> io::Result<bool> {
    match nix::sys::signal::killpg(nix::unistd::Pid::from_raw(pid), None) {
        Ok(()) => Ok(true),
        Err(nix::errno::Errno::ESRCH) => Ok(false),
        Err(error) => Err(io::Error::other(error)),
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
#[path = "process_windows.rs"]
mod tree;

#[derive(Debug)]
pub enum ProcessFailure {
    Io(io::Error),
    #[cfg(all(test, unix))]
    Interrupted {
        phase: &'static str,
    },
    Timeout {
        phase: &'static str,
        diagnostics: String,
    },
    OutputLimitExceeded {
        phase: &'static str,
        diagnostics: String,
    },
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    DescendantsRetired {
        phase: &'static str,
    },
}
impl From<io::Error> for ProcessFailure {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}
impl std::fmt::Display for ProcessFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "child I/O failed: {error}"),
            #[cfg(all(test, unix))]
            Self::Interrupted { phase } => write!(f, "{phase} interrupted after child retirement"),
            Self::Timeout { phase, diagnostics } => write!(f, "{phase} timed out: {diagnostics}"),
            Self::OutputLimitExceeded { phase, diagnostics } => {
                write!(f, "{phase} output limit exceeded: {diagnostics}")
            }
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            Self::DescendantsRetired { phase } => {
                write!(f, "{phase} left descendants that were retired")
            }
        }
    }
}
impl std::error::Error for ProcessFailure {}

pub(super) fn command_description(command: &Command) -> String {
    format!(
        "{:?} {:?}",
        command.get_program(),
        command.get_args().collect::<Vec<_>>()
    )
}

#[cfg(all(test, target_os = "macos"))]
pub(super) fn spool_redacted(
    mut input: impl Read,
    mut file: std::fs::File,
    path: &Path,
    limit: usize,
    exceeded: &AtomicBool,
    failed: &AtomicBool,
    secret: Option<&[u8]>,
) -> io::Result<Vec<u8>> {
    let Some(secret) = secret else {
        return spool(input, file, path, limit, exceeded, failed);
    };
    let result = (|| {
        let mut size = 0;
        let mut pending = Vec::new();
        let mut buffer = [0_u8; 8192];
        loop {
            let read = input.read(&mut buffer)?;
            let keep = read.min(limit - size);
            pending.extend_from_slice(&buffer[..keep]);
            size += keep;
            let end = read == 0 || keep != read;
            let safe = if end {
                pending.len()
            } else {
                pending.len().saturating_sub(secret.len() - 1)
            };
            let mut output = Vec::with_capacity(pending.len());
            let mut index = 0;
            while index < safe {
                if pending[index..].starts_with(secret) {
                    output.extend(std::iter::repeat_n(b'*', secret.len()));
                    index += secret.len();
                } else {
                    output.push(pending[index]);
                    index += 1;
                }
            }
            file.write_all(&output)?;
            pending.drain(..index);
            if end {
                if keep != read {
                    exceeded.store(true, Ordering::Relaxed);
                }
                break;
            }
        }
        file.flush()?;
        std::fs::read(path)
    })();
    if result.is_err() {
        failed.store(true, Ordering::Relaxed);
    }
    result
}

pub(super) fn spool(
    mut input: impl Read,
    file: std::fs::File,
    path: &Path,
    limit: usize,
    exceeded: &AtomicBool,
    failed: &AtomicBool,
) -> io::Result<Vec<u8>> {
    let result = spool_inner(&mut input, file, path, limit, exceeded);
    if result.is_err() {
        failed.store(true, Ordering::Relaxed);
    }
    result
}

fn spool_inner(
    mut input: impl Read,
    mut file: std::fs::File,
    path: &Path,
    limit: usize,
    exceeded: &AtomicBool,
) -> io::Result<Vec<u8>> {
    let mut size = 0;
    let mut buffer = [0_u8; 8192];
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        let keep = read.min(limit - size);
        file.write_all(&buffer[..keep])?;
        size += keep;
        if keep != read {
            exceeded.store(true, Ordering::Relaxed);
            break;
        }
    }
    file.flush()?;
    // Loading is bounded by the same spool limit, never by child output size.
    std::fs::read(path)
}

/// On Darwin this owns the launched process group. Callers must only use it
/// for commands whose descendants stay in that group; Isabelle requires its
/// separately validated registration protocol before it can be launched.
pub fn run(
    command: &mut Command,
    directory: &Path,
    phase: &'static str,
    timeout: Duration,
    stdout_limit: usize,
    #[cfg(all(test, target_os = "macos"))] isabelle: bool,
) -> Result<Output, ProcessFailure> {
    #[cfg(all(test, target_os = "linux"))]
    {
        linux::run(command, directory, phase, timeout, stdout_limit)
    }
    #[cfg(all(test, target_os = "macos"))]
    {
        if isabelle {
            let mut session = darwin::Session::new(command, timeout, directory, phase)?;
            run_group(
                command,
                directory,
                phase,
                timeout,
                stdout_limit,
                Some(&mut session),
            )
        } else {
            run_group(command, directory, phase, timeout, stdout_limit, None)
        }
    }
    #[cfg(not(any(all(test, target_os = "linux"), all(test, target_os = "macos"))))]
    {
        run_group(command, directory, phase, timeout, stdout_limit, None)
    }
}

#[cfg(not(all(test, target_os = "linux")))]
fn run_group(
    command: &mut Command,
    directory: &Path,
    phase: &'static str,
    timeout: Duration,
    stdout_limit: usize,
    #[cfg(all(test, target_os = "macos"))] mut session: Option<&mut darwin::Session>,
    #[cfg(not(all(test, target_os = "macos")))] _session: Option<()>,
) -> Result<Output, ProcessFailure> {
    // Reject unusable spools before launching a process tree. Reader-thread
    // scheduling must not determine how long a setup failure takes to surface.
    let out_path = directory.join(format!("{phase}.stdout"));
    let err_path = directory.join(format!("{phase}.stderr"));
    let out_file = std::fs::File::create(&out_path)?;
    let err_file = std::fs::File::create(&err_path)?;
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(all(test, target_os = "macos"))]
    let mut tree = if session.is_some() {
        tree::Tree::spawn_session(command)?
    } else {
        tree::Tree::spawn(command)?
    };
    #[cfg(not(all(test, target_os = "macos")))]
    let mut tree = tree::Tree::spawn(command)?;
    #[cfg(all(test, target_os = "macos"))]
    if let Some(session) = session.as_ref() {
        session.bind(tree.child.id())?;
    }
    let stdout = tree
        .child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("stdout pipe absent"))?;
    let stderr = tree
        .child
        .stderr
        .take()
        .ok_or_else(|| io::Error::other("stderr pipe absent"))?;
    let exceeded = Arc::new(AtomicBool::new(false));
    let failed = AtomicBool::new(false);
    let command_description = command_description(command);
    #[cfg(all(test, target_os = "macos"))]
    let secret = session
        .as_ref()
        .map(|session| session.token())
        .transpose()?;
    let started = Instant::now();
    thread::scope(|scope| {
        // Own the tree inside the scope closure: unwind must kill children
        // before thread::scope waits for pipe-reader threads to finish.
        let mut tree = tree;
        let out = scope.spawn(|| {
            #[cfg(all(test, target_os = "macos"))]
            {
                spool_redacted(
                    stdout,
                    out_file,
                    &out_path,
                    stdout_limit,
                    &exceeded,
                    &failed,
                    secret.as_deref().map(str::as_bytes),
                )
            }
            #[cfg(not(all(test, target_os = "macos")))]
            {
                spool(
                    stdout,
                    out_file,
                    &out_path,
                    stdout_limit,
                    &exceeded,
                    &failed,
                )
            }
        });
        let err = scope.spawn(|| {
            #[cfg(all(test, target_os = "macos"))]
            {
                spool_redacted(
                    stderr,
                    err_file,
                    &err_path,
                    4 * 1024 * 1024,
                    &exceeded,
                    &failed,
                    secret.as_deref().map(str::as_bytes),
                )
            }
            #[cfg(not(all(test, target_os = "macos")))]
            {
                spool(
                    stderr,
                    err_file,
                    &err_path,
                    4 * 1024 * 1024,
                    &exceeded,
                    &failed,
                )
            }
        });
        let result = loop {
            if exceeded.load(Ordering::Relaxed)
                || failed.load(Ordering::Relaxed)
                || started.elapsed() >= timeout
                || proof_interrupted()
            {
                break None;
            }
            match tree.child.try_wait() {
                Ok(Some(status)) => break Some(Ok(status)),
                Ok(None) => thread::sleep(Duration::from_millis(2)),
                Err(error) => break Some(Err(error)),
            }
        };
        // On Darwin, a surviving group after the leader was reaped means that
        // compatible descendants outlived it. The group remains pinned while
        // any member exists, and cleanup must not be reported as success.
        #[cfg(all(test, target_os = "macos"))]
        let registered_cleanup = if let Some(session) = session.as_mut() {
            session.finish().map(Some)
        } else {
            Ok(None)
        };
        #[cfg(target_os = "macos")]
        let group_pid = i32::try_from(tree.child.id()).map_err(io::Error::other)?;
        #[cfg(all(test, target_os = "macos"))]
        let retired_descendants = session.is_none()
            && result.as_ref().is_some_and(Result::is_ok)
            && darwin::known_group_alive(group_pid)?;
        #[cfg(all(not(test), target_os = "macos"))]
        let retired_descendants =
            result.as_ref().is_some_and(Result::is_ok) && darwin_group_alive(group_pid)?;
        // Terminate remaining group members even when the leader exited, before
        // joining readers that a descendant could otherwise keep blocked.
        #[cfg(all(test, target_os = "macos"))]
        if session.is_some() {
            // Authenticated anchors already signalled their pinned groups. Do
            // not signal an unpinned PGID again after an anchor has exited.
            tree.reap_after_containment();
        } else {
            tree.terminate();
        }
        #[cfg(not(all(test, target_os = "macos")))]
        tree.terminate();
        // The group was created for this child and was signalled before this
        // read-only inspection. Darwin killpg(0) may report EPERM for zombie
        // members; inspect kernel state and retry ambiguous observations within
        // the existing cleanup deadline instead of reporting a false failure.
        #[cfg(all(test, target_os = "macos"))]
        let root_cleanup = darwin::check_retired_groups_with_deadline(
            &[group_pid],
            darwin::known_group_alive,
            Duration::from_millis(1800),
        )
        .map_err(|error| {
            io::Error::other(format!(
                "Darwin root group {group_pid} cleanup check failed: {error}"
            ))
        });
        #[cfg(all(not(test), target_os = "macos"))]
        let root_cleanup: io::Result<()> = (|| {
            let cleanup_started = Instant::now();
            loop {
                let alive = darwin_group_alive(group_pid).map_err(|error| {
                    io::Error::other(format!(
                        "Darwin root group {group_pid} cleanup check failed: {error}"
                    ))
                })?;
                if !alive {
                    break;
                }
                if cleanup_started.elapsed() >= Duration::from_millis(1800) {
                    return Err(io::Error::other(format!(
                        "Darwin root group {group_pid} cleanup is unconfirmed"
                    )));
                }
                thread::sleep(Duration::from_millis(10));
            }
            Ok(())
        })();
        let stdout = out
            .join()
            .map_err(|_| io::Error::other("stdout reader panicked"))??;
        let stderr = err
            .join()
            .map_err(|_| io::Error::other("stderr reader panicked"))??;
        #[cfg(all(test, target_os = "macos"))]
        let confirmation = if root_cleanup.is_ok() {
            session
                .as_ref()
                .map_or(Ok(()), |session| session.confirm_root_cleanup())
        } else {
            Ok(())
        };
        #[cfg(all(test, target_os = "macos"))]
        let registered_retired = registered_cleanup.map_err(|error| {
            let start = stderr.len().saturating_sub(8192);
            io::Error::other(format!(
                "Isabelle registration cleanup failed: {error}; stderr tail={}",
                String::from_utf8_lossy(&stderr[start..])
            ))
        })?;
        #[cfg(target_os = "macos")]
        root_cleanup?;
        #[cfg(all(test, target_os = "macos"))]
        confirmation?;
        let diagnostics = || {
            let start = stderr.len().saturating_sub(8192);
            format!(
                "command={command_description} elapsed={:?}\nstderr tail={}",
                started.elapsed(),
                String::from_utf8_lossy(&stderr[start..])
            )
        };
        if exceeded.load(Ordering::Relaxed) {
            return Err(ProcessFailure::OutputLimitExceeded {
                phase,
                diagnostics: diagnostics(),
            });
        }
        #[cfg(all(test, unix))]
        if proof_termination_requested() {
            return Err(ProcessFailure::Interrupted { phase });
        }
        let status = result.ok_or_else(|| ProcessFailure::Timeout {
            phase,
            diagnostics: diagnostics(),
        })??;
        #[cfg(all(test, target_os = "macos"))]
        if retired_descendants || registered_retired.unwrap_or(false) {
            return Err(ProcessFailure::DescendantsRetired { phase });
        }
        #[cfg(all(not(test), target_os = "macos"))]
        if retired_descendants {
            return Err(ProcessFailure::DescendantsRetired { phase });
        }
        Ok(Output {
            status,
            stdout,
            stderr,
        })
    })
}

#[cfg(not(all(test, target_os = "linux")))]
fn proof_interrupted() -> bool {
    #[cfg(all(test, unix))]
    {
        proof_termination_requested()
    }
    #[cfg(not(all(test, unix)))]
    {
        false
    }
}
