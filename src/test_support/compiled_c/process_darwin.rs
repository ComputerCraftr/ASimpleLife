//! Authenticated Isabelle Bash.Process registration and anchored group cleanup.
use super::{Arc, AtomicBool, Command, Duration, Instant, Ordering, Path, Read, Write, io, thread};
use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::{Condvar, Mutex};

const SOCKET_ENV: &str = "NC_DARWIN_ISABELLE_SOCKET";
const TOKEN_ENV: &str = "NC_DARWIN_ISABELLE_TOKEN";
const WRAPPER_ENV: &str = "NC_DARWIN_ISABELLE_WRAPPER";
const BOOTSTRAP_ENV: &str = "NC_DARWIN_ISABELLE_BOOTSTRAP";

// Match the complete kernel ABI, including fields not otherwise read here.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BsdInfo {
    _flags: u32,
    status: u32,
    _xstatus: u32,
    pid: u32,
    ppid: u32,
    _uid: u32,
    _gid: u32,
    _ruid: u32,
    _rgid: u32,
    _svuid: u32,
    _svgid: u32,
    _reserved: u32,
    _comm: [u8; 16],
    _name: [u8; 32],
    _nfiles: u32,
    pgid: u32,
    _jobc: u32,
    _tdev: u32,
    _tpgid: u32,
    _nice: i32,
    start_sec: u64,
    start_usec: u64,
}

#[link(name = "proc")]
unsafe extern "C" {
    fn proc_pidinfo(
        pid: i32,
        flavor: i32,
        arg: u64,
        buffer: *mut std::ffi::c_void,
        size: i32,
    ) -> i32;
    fn proc_listpids(
        kind: u32,
        typeinfo: u32,
        buffer: *mut std::ffi::c_void,
        buffersize: i32,
    ) -> i32;
}

#[derive(Clone, Copy)]
struct Identity {
    pid: i32,
    ppid: i32,
    pgid: i32,
    status: u32,
    started: (u64, u64),
}
impl Identity {
    fn same(self, other: Self) -> bool {
        self.pid == other.pid && self.started == other.started
    }
}

fn identity(pid: i32) -> io::Result<Identity> {
    let mut info = BsdInfo::default();
    let size = i32::try_from(std::mem::size_of::<BsdInfo>()).map_err(io::Error::other)?;
    // SAFETY: buffer is writable for its complete size and proc_pidinfo only fills it.
    let actual = unsafe { proc_pidinfo(pid, 3, 0, (&raw mut info).cast(), size) };
    if actual != size || i32::try_from(info.pid).ok() != Some(pid) {
        return Err(io::Error::other(format!(
            "cannot authenticate Darwin process {pid}"
        )));
    }
    Ok(Identity {
        pid,
        ppid: i32::try_from(info.ppid).map_err(io::Error::other)?,
        pgid: i32::try_from(info.pgid).map_err(io::Error::other)?,
        status: info.status,
        started: (info.start_sec, info.start_usec),
    })
}

fn peer_pid(channel: &UnixStream) -> io::Result<i32> {
    let mut pid = 0_i32;
    let mut size =
        nix::libc::socklen_t::try_from(std::mem::size_of_val(&pid)).map_err(io::Error::other)?;
    // SAFETY: pid and size are valid writable pointers for getsockopt.
    let result = unsafe {
        nix::libc::getsockopt(
            channel.as_raw_fd(),
            0,
            2,
            (&raw mut pid).cast(),
            &raw mut size,
        )
    };
    if result != 0 || usize::try_from(size).ok() != Some(std::mem::size_of_val(&pid)) {
        return Err(io::Error::last_os_error());
    }
    Ok(pid)
}

fn group_members(pgid: i32) -> io::Result<Vec<Identity>> {
    for attempt in 0..3 {
        match group_members_once(pgid) {
            Ok(members) => return Ok(members),
            Err(error) if attempt == 2 => {
                return Err(io::Error::other(format!(
                    "known group {pgid} membership remained ambiguous: {error}"
                )));
            }
            Err(_) => thread::sleep(Duration::from_millis(10)),
        }
    }
    Err(io::Error::other("known group membership retry exhausted"))
}

fn group_members_once(pgid: i32) -> io::Result<Vec<Identity>> {
    let mut pids = [0_i32; 4096];
    let bytes = i32::try_from(std::mem::size_of_val(&pids)).map_err(io::Error::other)?;
    // SAFETY: the kernel receives a writable array and its exact byte length.
    let result = unsafe {
        proc_listpids(
            2,
            u32::try_from(pgid).map_err(io::Error::other)?,
            pids.as_mut_ptr().cast(),
            bytes,
        )
    };
    if result < 0 || result >= bytes || result % 4 != 0 {
        return Err(io::Error::other("ambiguous authenticated group membership"));
    }
    let count = usize::try_from(result / 4).map_err(io::Error::other)?;
    pids[..count]
        .iter()
        .filter(|pid| **pid != 0)
        .map(|pid| identity(*pid))
        .collect()
}

pub(super) fn known_group_alive(pgid: i32) -> io::Result<bool> {
    // Query only a previously authenticated group. Darwin can return EPERM
    // for killpg(0) when the remaining group members are zombies.
    let members = group_members(pgid)?;
    if members.iter().any(|member| member.status == 0) {
        return Err(io::Error::other("ambiguous process state in known group"));
    }
    Ok(members.iter().any(|member| member.status != 5))
}

// Check only groups authenticated during registration; a failed membership query
// is evidence of unconfirmed cleanup, never evidence that the group vanished.
fn check_retired_groups(
    pgids: &[i32],
    alive: impl FnMut(i32) -> io::Result<bool>,
) -> io::Result<()> {
    check_retired_groups_with_deadline(pgids, alive, Duration::from_secs(2))
}

pub(super) fn check_retired_groups_with_deadline(
    pgids: &[i32],
    mut alive: impl FnMut(i32) -> io::Result<bool>,
    timeout: Duration,
) -> io::Result<()> {
    let started = Instant::now();
    loop {
        let mut any_live = false;
        let mut ambiguous = None;
        for &pgid in pgids {
            match alive(pgid) {
                Ok(live) => any_live |= live,
                Err(problem) => {
                    ambiguous.get_or_insert_with(|| {
                        format!("registered group {pgid} cleanup check failed: {problem}")
                    });
                }
            }
        }
        if !any_live && ambiguous.is_none() {
            return Ok(());
        }
        if started.elapsed() >= timeout {
            return Err(io::Error::other(ambiguous.unwrap_or_else(|| {
                "authenticated Isabelle cleanup unconfirmed".into()
            })));
        }
        thread::sleep(Duration::from_millis(10).min(timeout.saturating_sub(started.elapsed())));
    }
}

struct Group {
    anchor: Identity,
    channel: UnixStream,
}
struct State {
    root: Option<Identity>,
    setup: Option<Identity>,
    initialized: bool,
    launchers: BTreeMap<i32, (Identity, UnixStream)>,
    groups: BTreeMap<i32, Group>,
    failed: Option<String>,
    token: String,
    disconnect_relay: bool,
}
struct Shared {
    state: Mutex<State>,
    ready: Condvar,
    stop: AtomicBool,
}

fn descendant(mut peer: Identity, root: Identity) -> io::Result<bool> {
    for _ in 0..128 {
        if peer.same(root) {
            return Ok(true);
        }
        if peer.ppid <= 1 {
            return Ok(false);
        }
        peer = identity(peer.ppid)?;
    }
    Ok(false)
}

fn session_id(pid: i32) -> io::Result<i32> {
    // SAFETY: getsid observes a process and does not access Rust memory.
    let id = unsafe { nix::libc::getsid(pid) };
    if id < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(id)
    }
}

fn read_registration_request(channel: &mut UnixStream) -> io::Result<[u8; 66]> {
    // Darwin can inherit O_NONBLOCK from the listener. A registration may
    // arrive in several writes, so use the bounded blocking read.
    channel.set_nonblocking(false)?;
    channel.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut payload = [0_u8; 66];
    channel.read_exact(&mut payload)?;
    Ok(payload)
}

fn admit(mut channel: UnixStream, shared: &Shared) -> io::Result<()> {
    let payload = read_registration_request(&mut channel)?;
    let peer = identity(peer_pid(&channel)?)?;
    let mut state = shared
        .state
        .lock()
        .map_err(|_| io::Error::other("registration lock poisoned"))?;
    while state.root.is_none() && !shared.stop.load(Ordering::Relaxed) {
        state = shared
            .ready
            .wait(state)
            .map_err(|_| io::Error::other("registration lock poisoned"))?;
    }
    let token_mismatch = payload[1..65]
        .iter()
        .zip(state.token.as_bytes())
        .fold(0_u8, |mismatch, (actual, expected)| {
            mismatch | (actual ^ expected)
        });
    if token_mismatch != 0 || payload[65] != b'\n' {
        return Err(io::Error::other("untrusted Isabelle registration"));
    }
    let root = state
        .root
        .ok_or_else(|| io::Error::other("missing Isabelle root"))?;
    match payload[0] {
        b'S' | b'L' => {
            if !descendant(peer, root)? {
                return Err(io::Error::other("launcher outside Isabelle tree"));
            }
            if payload[0] == b'S' {
                if state.setup.replace(peer).is_some() {
                    return Err(io::Error::other("duplicate setup"));
                }
                channel.write_all(b"1")?;
            } else {
                if state.launchers.len() >= 512 {
                    return Err(io::Error::other("too many launchers"));
                }
                channel.write_all(b"1")?;
                state.launchers.insert(peer.pid, (peer, channel));
            }
        }
        b'R' => {
            let parent = identity(peer.ppid)?;
            if !state.setup.is_some_and(|setup| setup.same(parent))
                || peer.pgid != root.pid
                || session_id(peer.pid)? != root.pid
                || state.groups.contains_key(&root.pid)
            {
                return Err(io::Error::other("root anchor has another owner"));
            }
            channel.write_all(b"1")?;
            channel.set_read_timeout(None)?;
            state.groups.insert(
                root.pid,
                Group {
                    anchor: peer,
                    channel,
                },
            );
            state.initialized = true;
        }
        b'A' => {
            let helper = identity(peer.ppid)?;
            let leader = identity(helper.ppid)?;
            if peer.pgid != leader.pid
                || leader.pgid != leader.pid
                || session_id(leader.pid)? != leader.pid
            {
                return Err(io::Error::other("anchor has another session"));
            }
            let mut parent = identity(leader.ppid)?;
            if !state.launchers.contains_key(&parent.pid) {
                parent = identity(parent.ppid)?;
            }
            let (original, mut launcher) = state
                .launchers
                .remove(&parent.pid)
                .ok_or_else(|| io::Error::other("anchor lacks authenticated launcher"))?;
            if !original.same(parent)
                || state.groups.contains_key(&leader.pid)
                || state.groups.len() >= 512
            {
                return Err(io::Error::other(
                    "invalid Isabelle launcher or duplicate group",
                ));
            }
            channel.write_all(b"1")?;
            channel.set_read_timeout(None)?;
            state.groups.insert(
                leader.pid,
                Group {
                    anchor: peer,
                    channel,
                },
            );
            if state.disconnect_relay {
                launcher.shutdown(std::net::Shutdown::Both)?;
            }
            writeln!(launcher, "G{}", leader.pid)?;
        }
        _ => return Err(io::Error::other("unknown Isabelle registration role")),
    }
    Ok(())
}

pub(super) struct Session {
    directory: std::path::PathBuf,
    shared: Arc<Shared>,
    listener: Option<thread::JoinHandle<()>>,
    receipt: std::path::PathBuf,
    client_sha256: String,
    finished: bool,
}
impl Session {
    pub fn new(
        command: &mut Command,
        timeout: Duration,
        output: &Path,
        phase: &str,
    ) -> io::Result<Self> {
        if Path::new(command.get_program())
            .file_name()
            .and_then(|name| name.to_str())
            != Some("isabelle")
        {
            return Err(io::Error::other("unsupported Isabelle launcher"));
        }
        let disconnect_relay = command.get_envs().any(|(key, value)| {
            key == "ASL_FIXTURE_DISCONNECT_RELAY" && value.is_some_and(|value| value == "1")
        });
        let client_override = match command
            .get_envs()
            .find(|(key, _)| *key == "ASL_ISABELLE_REGISTRATION_CLIENT")
        {
            Some((_, value)) => value.map(std::ffi::OsStr::to_owned),
            None => std::env::var_os("ASL_ISABELLE_REGISTRATION_CLIENT"),
        };
        let build_rust = client_override.is_none();
        let mut client = match client_override {
            Some(path) => {
                let path = std::path::PathBuf::from(path);
                if !path.is_absolute() || !path.is_file() {
                    return Err(io::Error::other(
                        "Rust registration client must be an absolute regular file",
                    ));
                }
                path
            }
            None => std::path::PathBuf::new(),
        };
        let mut random = [0_u8; 40];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut random)?;
        let token: String = random[..32]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let directory_nonce: String = random[32..]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let directory = std::env::temp_dir().join(format!(
            "asl-isabelle-{}-{}",
            std::process::id(),
            directory_nonce
        ));
        std::fs::create_dir(&directory)?;
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700))?;
        if build_rust {
            client = directory.join("isabelle-registration");
            let build_logs = output.join(format!("{phase}-client-build"));
            std::fs::create_dir_all(&build_logs)?;
            // The command's working directory identifies this checkout. Cargo
            // may reuse a test executable built from a different worktree.
            let base = std::env::current_dir()?;
            let root = command
                .get_current_dir()
                .map_or(base.clone(), |cwd| base.join(cwd));
            let source = root.join("src/test_support/compiled_c/isabelle_registration.rs");
            let mut compiler = Command::new("rustc");
            compiler
                .args(["--edition", "2024"])
                .arg(source)
                .arg("-o")
                .arg(&client);
            let build = super::run(
                &mut compiler,
                &build_logs,
                "registration-client-build",
                Duration::from_secs(120),
                1024 * 1024,
                false,
            );
            match build {
                Ok(result) if result.status.success() => {}
                Ok(result) => {
                    if let Err(cleanup) = std::fs::remove_dir_all(&directory) {
                        super::report_error(format_args!(
                            "registration build cleanup failed: {cleanup}"
                        ));
                    }
                    return Err(io::Error::other(format!(
                        "Rust registration client build failed: {}",
                        String::from_utf8_lossy(&result.stderr)
                    )));
                }
                Err(error) => {
                    if let Err(cleanup) = std::fs::remove_dir_all(&directory) {
                        super::report_error(format_args!(
                            "registration build cleanup failed: {cleanup}"
                        ));
                    }
                    return Err(io::Error::other(format!(
                        "Rust registration client build failed: {error}"
                    )));
                }
            }
        }
        let client_sha256 = {
            use sha2::{Digest, Sha256};
            let mut file = std::fs::File::open(&client)?;
            let mut hash = Sha256::new();
            let mut buffer = [0_u8; 8192];
            loop {
                let count = file.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                hash.update(&buffer[..count]);
            }
            hash.finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect()
        };
        let socket = directory.join("s");
        let listener = UnixListener::bind(&socket)?;
        listener.set_nonblocking(true)?;
        let quote = |path: &Path| format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"));
        let shell_client = quote(&client);
        let wrapper = directory.join("bash-process");
        std::fs::write(
            &wrapper,
            format!("#!/bin/sh\nexec {shell_client} launch \"$@\"\n"),
        )?;
        std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o700))?;
        let bootstrap = directory.join("bash-env");
        std::fs::write(
            &bootstrap,
            format!(
                "if [ -n \"$NC_DARWIN_ISABELLE_OLD_BASH_ENV\" ]; then source \"$NC_DARWIN_ISABELLE_OLD_BASH_ENV\" || exit 125; fi\n{shell_client} bootstrap || exit 125\nif [ -n \"$NC_DARWIN_ISABELLE_OLD_BASH_ENV\" ]; then export BASH_ENV=\"$NC_DARWIN_ISABELLE_OLD_BASH_ENV\"; else unset BASH_ENV; fi\n"
            ),
        )?;
        let program = command.get_program().to_owned();
        let args: Vec<_> = command.get_args().map(std::ffi::OsStr::to_owned).collect();
        let mut monotonic = nix::libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: monotonic points to valid writable timespec storage.
        if unsafe { nix::libc::clock_gettime(nix::libc::CLOCK_MONOTONIC, &raw mut monotonic) } != 0
        {
            return Err(io::Error::last_os_error());
        }
        let deadline = monotonic.tv_sec as f64
            + (monotonic.tv_nsec as f64 / 1_000_000_000.0)
            + timeout.as_secs_f64();
        let mut wrapped = Command::new(&program);
        wrapped
            .arg("env")
            .arg(&client)
            .arg("setup")
            .arg(&program)
            .args(args);
        if let Some(cwd) = command.get_current_dir() {
            wrapped.current_dir(cwd);
        }
        for (key, value) in command.get_envs() {
            if let Some(value) = value {
                wrapped.env(key, value);
            } else {
                wrapped.env_remove(key);
            }
        }
        wrapped
            .env(SOCKET_ENV, &socket)
            .env(TOKEN_ENV, &token)
            .env(WRAPPER_ENV, &wrapper)
            .env(BOOTSTRAP_ENV, &bootstrap)
            .env("NUMBER_COMPILER_DEADLINE_MONOTONIC", deadline.to_string());
        *command = wrapped;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                root: None,
                setup: None,
                initialized: false,
                launchers: BTreeMap::new(),
                groups: BTreeMap::new(),
                failed: None,
                token,
                disconnect_relay,
            }),
            ready: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let server = Arc::clone(&shared);
        let thread = thread::spawn(move || {
            while !server.stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((channel, _)) => {
                        if let Err(error) = admit(channel, &server)
                            && let Ok(mut state) = server.state.lock()
                        {
                            state.failed = Some(error.to_string());
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10))
                    }
                    Err(error) => {
                        if let Ok(mut state) = server.state.lock() {
                            state.failed = Some(error.to_string());
                        }
                        break;
                    }
                }
            }
        });
        Ok(Self {
            directory,
            shared,
            listener: Some(thread),
            receipt: output.join(format!("{phase}.registration.json")),
            client_sha256,
            finished: false,
        })
    }
    pub fn token(&self) -> io::Result<String> {
        self.shared
            .state
            .lock()
            .map(|state| state.token.clone())
            .map_err(|_| io::Error::other("registration lock poisoned"))
    }
    pub fn bind(&self, pid: u32) -> io::Result<()> {
        let root = identity(i32::try_from(pid).map_err(io::Error::other)?)?;
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| io::Error::other("registration lock poisoned"))?;
        state.root = Some(root);
        self.shared.ready.notify_all();
        Ok(())
    }
    pub fn confirm_root_cleanup(&self) -> io::Result<()> {
        let mut receipt: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&self.receipt)?).map_err(io::Error::other)?;
        let registered = receipt["registeredGroupsCleanupConfirmed"]
            .as_bool()
            .unwrap_or(false);
        receipt["cleanupConfirmed"] = serde_json::Value::Bool(registered);
        std::fs::write(
            &self.receipt,
            serde_json::to_vec(&receipt).map_err(io::Error::other)?,
        )
    }
    pub fn finish(&mut self) -> io::Result<bool> {
        // Never retry a partially consumed cleanup from Drop: that would erase
        // the original registered-group count and overwrite its failure receipt.
        self.finished = true;
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.ready.notify_all();
        if let Some(listener) = self.listener.take() {
            listener
                .join()
                .map_err(|_| io::Error::other("registration listener panicked"))?;
        }
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| io::Error::other("registration lock poisoned"))?;
        let root_group = state.root.map(|root| root.pid);
        let initialized = state.initialized;
        let group_count = state.groups.len();
        let mut cleanup_confirmed = state.initialized && state.launchers.is_empty();
        let anchors: BTreeSet<i32> = state
            .groups
            .values()
            .map(|group| group.anchor.pid)
            .collect();
        let mut error = state.failed.take();
        if !state.initialized || !state.launchers.is_empty() {
            let detail = format!(
                "incomplete Isabelle registration (initialized={}, pending_launchers={})",
                state.initialized,
                state.launchers.len()
            );
            error = Some(match error {
                Some(previous) => format!("{previous}; {detail}"),
                None => detail,
            });
        }
        let mut retired = false;
        for (&pgid, group) in &state.groups {
            match identity(group.anchor.pid) {
                Ok(live) if live.same(group.anchor) && live.pgid == pgid => {
                    match group_members(pgid) {
                        Ok(members) => {
                            if !members.iter().any(|member| member.same(group.anchor)) {
                                cleanup_confirmed = false;
                                error.get_or_insert_with(|| {
                                    "registered anchor absent from group".into()
                                });
                            }
                            retired |= members
                                .iter()
                                .any(|member| member.status != 5 && !anchors.contains(&member.pid));
                        }
                        Err(problem) => {
                            cleanup_confirmed = false;
                            error.get_or_insert_with(|| problem.to_string());
                        }
                    }
                }
                _ => match known_group_alive(pgid) {
                    Ok(false) => {}
                    Ok(true) => {
                        cleanup_confirmed = false;
                        error.get_or_insert_with(|| {
                            format!("anchor lost while group {pgid} remains")
                        });
                    }
                    Err(problem) => {
                        cleanup_confirmed = false;
                        error.get_or_insert_with(|| {
                            format!("cannot verify group {pgid}: {problem}")
                        });
                    }
                },
            }
        }
        let mut pgids = Vec::new();
        let mut group_order: Vec<i32> = state.groups.keys().copied().collect();
        group_order.sort_by_key(|pgid| Some(*pgid) == root_group);
        for pgid in group_order {
            let group = state
                .groups
                .get_mut(&pgid)
                .ok_or_else(|| io::Error::other("registered group disappeared"))?;
            if identity(group.anchor.pid)
                .is_ok_and(|live| live.same(group.anchor) && live.pgid == pgid)
            {
                let sent = group
                    .channel
                    .set_write_timeout(Some(Duration::from_millis(500)))
                    .and_then(|()| group.channel.write_all(b"K"));
                if sent.is_err() {
                    // A broken relay is not itself a cleanup failure. The
                    // authenticated live anchor pins the group for fallback;
                    // the subsequent known-group check determines whether
                    // retirement succeeded, including a failed signal or a
                    // race where the anchor has already exited.
                    if identity(group.anchor.pid)
                        .is_ok_and(|live| live.same(group.anchor) && live.pgid == pgid)
                    {
                        super::terminate_group(pgid);
                    }
                }
                // The outer watchdog reaps and verifies the root group after
                // this method returns; its exited leader may still be a zombie.
                if Some(pgid) != root_group {
                    pgids.push(pgid);
                }
            } else {
                match known_group_alive(pgid) {
                    Ok(false) => {}
                    Ok(true) => {
                        cleanup_confirmed = false;
                        error.get_or_insert_with(|| {
                            format!("anchor lost while group {pgid} remains")
                        });
                    }
                    Err(problem) => {
                        cleanup_confirmed = false;
                        error.get_or_insert_with(|| {
                            format!("cannot verify group {pgid}: {problem}")
                        });
                    }
                }
            }
        }
        state.groups.clear();
        state.launchers.clear();
        drop(state);
        if let Err(problem) = check_retired_groups(&pgids, known_group_alive) {
            cleanup_confirmed = false;
            error.get_or_insert_with(|| problem.to_string());
        }
        let receipt = serde_json::json!({
            "registrationClient": "rust",
            "registrationClientSha256": self.client_sha256,
            "rootAuthenticated": initialized,
            "registeredGroups": group_count.saturating_sub(usize::from(initialized)),
            "retiredDescendants": retired,
            "registeredGroupsCleanupConfirmed": cleanup_confirmed,
            "cleanupConfirmed": false,
            "error": error,
        });
        std::fs::write(
            &self.receipt,
            serde_json::to_vec(&receipt).map_err(io::Error::other)?,
        )?;
        if let Some(error) = error {
            Err(io::Error::other(format!(
                "{error}; registered_groups={group_count}; cleanup_confirmed={cleanup_confirmed}"
            )))
        } else {
            Ok(retired)
        }
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        if !self.finished
            && let Err(error) = self.finish()
        {
            super::report_error(format_args!("registration shutdown failed: {error}"));
        }
        if let Err(error) = std::fs::remove_dir_all(&self.directory) {
            super::report_error(format_args!(
                "registration directory cleanup failed: {error}"
            ));
        }
    }
}

#[cfg(test)]
mod cleanup_tests {
    use super::{
        Duration, UnixStream, Write, check_retired_groups_with_deadline, io,
        read_registration_request, thread,
    };

    #[test]
    fn registration_reads_a_split_request_on_a_nonblocking_socket() -> io::Result<()> {
        let (mut peer, mut channel) = UnixStream::pair()?;
        channel.set_nonblocking(true)?;
        let mut payload = [b'a'; 66];
        payload[0] = b'L';
        payload[65] = b'\n';
        peer.write_all(&payload[..1])?;

        thread::scope(|scope| -> io::Result<()> {
            let writer = scope.spawn(move || {
                thread::sleep(Duration::from_millis(30));
                peer.write_all(&payload[1..])
            });
            assert_eq!(read_registration_request(&mut channel)?, payload);
            writer
                .join()
                .map_err(|_| io::Error::other("registration fixture writer panicked"))?
        })
    }

    #[test]
    fn registered_group_transient_query_error_then_gone_is_confirmed() {
        let mut attempts = 0;
        let result = check_retired_groups_with_deadline(
            &[123],
            |_| {
                attempts += 1;
                if attempts == 1 {
                    Err(io::Error::from(io::ErrorKind::NotFound))
                } else {
                    Ok(false)
                }
            },
            Duration::from_millis(100),
        );
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(attempts, 2);
    }

    #[test]
    fn registered_group_query_error_is_unconfirmed() {
        let result = check_retired_groups_with_deadline(
            &[123],
            |_| Err(io::Error::from(io::ErrorKind::PermissionDenied)),
            Duration::from_millis(20),
        );
        assert!(matches!(
            result,
            Err(error) if error.to_string().contains("registered group 123 cleanup check failed")
        ));
    }
}
