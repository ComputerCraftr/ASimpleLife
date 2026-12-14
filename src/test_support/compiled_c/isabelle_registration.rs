//! Private Isabelle registration client. The parent Rust supervisor owns policy.
#![allow(unsafe_code)]

#[cfg(target_os = "macos")]
mod darwin {
    use std::ffi::{OsStr, OsString};
    use std::io::{self, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::{CommandExt, ExitStatusExt};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::Duration;

    const SOCKET_ENV: &str = "NC_DARWIN_ISABELLE_SOCKET";
    const TOKEN_ENV: &str = "NC_DARWIN_ISABELLE_TOKEN";
    const WRAPPER_ENV: &str = "NC_DARWIN_ISABELLE_WRAPPER";
    const BOOTSTRAP_ENV: &str = "NC_DARWIN_ISABELLE_BOOTSTRAP";
    const ORIGINAL_ENV: &str = "NC_DARWIN_ISABELLE_ORIGINAL";
    const OLD_BASH_ENV: &str = "NC_DARWIN_ISABELLE_OLD_BASH_ENV";

    #[repr(C)]
    struct Timespec {
        seconds: i64,
        nanoseconds: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: i32, result: *mut Timespec) -> i32;
        fn getppid() -> i32;
        fn getpgrp() -> i32;
        fn getpgid(pid: i32) -> i32;
        fn getsid(pid: i32) -> i32;
        fn killpg(pgid: i32, signal: i32) -> i32;
        fn signal(signal: i32, handler: usize) -> usize;
    }

    fn required(name: &str) -> io::Result<OsString> {
        std::env::var_os(name).ok_or_else(|| io::Error::other(format!("missing {name}")))
    }

    fn remaining() -> io::Result<Duration> {
        let deadline: f64 = std::env::var("NUMBER_COMPILER_DEADLINE_MONOTONIC")
            .map_err(io::Error::other)?
            .parse()
            .map_err(io::Error::other)?;
        let mut now = Timespec {
            seconds: 0,
            nanoseconds: 0,
        };
        // SAFETY: the pointer is valid, and Darwin CLOCK_MONOTONIC has value 6.
        if unsafe { clock_gettime(6, &raw mut now) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let seconds = deadline - (now.seconds as f64 + now.nanoseconds as f64 / 1_000_000_000.0);
        if !seconds.is_finite() || seconds <= 0.0 {
            return Err(io::Error::other("registration deadline expired"));
        }
        Duration::try_from_secs_f64(seconds).map_err(io::Error::other)
    }

    fn connect(role: u8) -> io::Result<UnixStream> {
        let socket = PathBuf::from(required(SOCKET_ENV)?);
        let token = std::env::var(TOKEN_ENV).map_err(io::Error::other)?;
        if token.len() != 64 || !token.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(io::Error::other("invalid registration token"));
        }
        let mut channel = UnixStream::connect(socket)?;
        channel.set_read_timeout(Some(remaining()?))?;
        channel.set_write_timeout(Some(remaining()?))?;
        channel.write_all(&[role])?;
        channel.write_all(token.as_bytes())?;
        channel.write_all(b"\n")?;
        let mut ack = [0_u8; 1];
        channel.read_exact(&mut ack)?;
        if ack != *b"1" {
            return Err(io::Error::other("registration refused"));
        }
        Ok(channel)
    }

    fn spawn_anchor(role: &str) -> io::Result<()> {
        let mut child = Command::new(std::env::current_exe()?)
            .arg("anchor")
            .arg(role)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("anchor readiness pipe missing"))?;
        let mut ack = [0_u8; 1];
        stdout.read_exact(&mut ack)?;
        if ack != *b"1" {
            return Err(io::Error::other("anchor registration refused"));
        }
        Ok(())
    }

    fn setup(arguments: &[OsString]) -> io::Result<i32> {
        let (program, args) = arguments
            .split_first()
            .ok_or_else(|| io::Error::other("setup program missing"))?;
        let original = required("ISABELLE_BASH_PROCESS")?;
        let original_path = std::fs::canonicalize(Path::new(&original))?;
        let contrib =
            std::fs::canonicalize(PathBuf::from(required("ISABELLE_HOME")?).join("contrib"))?;
        if !original_path.is_file()
            || original_path.file_name() != Some(OsStr::new("bash_process"))
            || !original_path.starts_with(contrib)
        {
            return Err(io::Error::other(
                "Isabelle Bash.Process is not the local bundled component",
            ));
        }
        drop(connect(b'S')?);
        spawn_anchor("R")?;
        let old = std::env::var_os("BASH_ENV").unwrap_or_default();
        Err(Command::new(program)
            .args(args)
            .env(ORIGINAL_ENV, original)
            .env(OLD_BASH_ENV, old)
            .env("ISABELLE_BASH_PROCESS", required(WRAPPER_ENV)?)
            .exec())
    }

    fn line(input: &mut impl Read) -> io::Result<Vec<u8>> {
        let mut result = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut byte = [0_u8; 1];
            input.read_exact(&mut byte)?;
            result.push(byte[0]);
            if byte[0] == b'\n' {
                return Ok(result);
            }
        }
        Err(io::Error::other("registration line exceeds bound"))
    }

    fn launcher(arguments: &[OsString]) -> io::Result<i32> {
        let mut channel = connect(b'L')?;
        let mut process = Command::new(required(ORIGINAL_ENV)?)
            .args(arguments)
            .env("BASH_ENV", required(BOOTSTRAP_ENV)?)
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdout = process
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("helper output absent"))?;
        let first = line(&mut stdout)?;
        let receipt = line(&mut channel)?;
        let mut expected = vec![b'G'];
        expected.extend_from_slice(&first);
        if receipt != expected {
            return Err(io::Error::other(
                "helper group lacks an authenticated anchor",
            ));
        }
        let mut output = io::stdout().lock();
        output.write_all(&first)?;
        output.flush()?;
        io::copy(&mut stdout, &mut output)?;
        output.flush()?;
        let status = process.wait()?;
        Ok(status
            .code()
            .unwrap_or_else(|| 128 + status.signal().unwrap_or(1)))
    }

    fn bootstrap() -> io::Result<i32> {
        // SAFETY: these calls only read process identifiers.
        let shell = unsafe { getppid() };
        // SAFETY: getsid and getpgid only query the supplied process ID; failures
        // are checked below before the IDs are used for registration.
        let (session, group) = unsafe { (getsid(shell), getpgid(shell)) };
        if session < 0 || group < 0 {
            return Err(io::Error::last_os_error());
        }
        if session == shell && group == shell {
            spawn_anchor("A")?;
        }
        Ok(0)
    }

    fn anchor(role: &str) -> io::Result<i32> {
        if !matches!(role, "R" | "A") {
            return Err(io::Error::other("invalid anchor role"));
        }
        // SAFETY: signal uses Darwin's SIG_IGN value and changes only this client.
        unsafe {
            for number in [15, 2, 3] {
                if signal(number, 1) == usize::MAX {
                    return Err(io::Error::last_os_error());
                }
            }
        }
        let mut channel = connect(role.as_bytes()[0])?;
        channel.set_read_timeout(None)?;
        channel.set_write_timeout(None)?;
        io::stdout().write_all(b"1")?;
        io::stdout().flush()?;
        let mut request = [0_u8; 1];
        loop {
            if channel.read(&mut request)? == 0 || request == *b"C" {
                return Ok(0);
            }
            match request[0] {
                b'T' => {
                    // SAFETY: the supervisor authenticated and pinned this group.
                    if unsafe { killpg(getpgrp(), 15) } != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    channel.write_all(b"1")?;
                }
                b'K' => {
                    // SAFETY: the supervisor authenticated and pinned this group.
                    if unsafe { killpg(getpgrp(), 9) } != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    return Err(io::Error::other("SIGKILL unexpectedly returned"));
                }
                _ => return Err(io::Error::other("invalid anchor request")),
            }
        }
    }

    pub fn main() -> io::Result<i32> {
        let mut args = std::env::args_os().skip(1);
        let role = args
            .next()
            .ok_or_else(|| io::Error::other("registration role missing"))?;
        let arguments: Vec<_> = args.collect();
        match role.to_str() {
            Some("setup") => setup(&arguments),
            Some("launch") => launcher(&arguments),
            Some("bootstrap") if arguments.is_empty() => bootstrap(),
            Some("anchor") if arguments.len() == 1 => anchor(arguments[0].to_str().unwrap_or("")),
            _ => Err(io::Error::other("unsupported registration role")),
        }
    }
}

#[cfg(target_os = "macos")]
fn main() {
    match darwin::main() {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("Isabelle registration client: {error}");
            std::process::exit(1);
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Isabelle registration client requires Darwin");
    std::process::exit(1);
}
