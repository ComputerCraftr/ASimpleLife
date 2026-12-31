//! Native Isabelle builds use the same process-tree watchdog as compiled-C tests.
#[path = "../src/test_support/compiled_c/process_core.rs"]
mod process;
use a_simple_life::cli::report_error;

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

#[path = "support/isabelle_proof.rs"]
mod isabelle_proof;
#[path = "support/watchdog_process_memory.rs"]
mod watchdog_process_memory;

#[cfg(target_os = "macos")]
#[path = "support/cli_benchmark_guard.rs"]
mod cli_benchmark_guard;
#[cfg(target_os = "macos")]
#[path = "support/darwin_cli.rs"]
mod darwin_cli;

fn run_isabelle(
    command: &mut Command,
    directory: &std::path::Path,
    phase: &'static str,
    timeout: Duration,
    stdout_limit: usize,
) -> Result<std::process::Output, process::ProcessFailure> {
    process::run(
        command,
        directory,
        phase,
        timeout,
        stdout_limit,
        #[cfg(target_os = "macos")]
        true,
    )
}

#[test]
fn native_isabelle_proof() -> Result<(), Box<dyn std::error::Error>> {
    isabelle_proof::run()
}

/// Standalone entry for benchmark controllers that already own their policy.
#[test]
fn supervise_requested_command() -> Result<(), Box<dyn std::error::Error>> {
    let Some(request) = std::env::var_os("ASL_WATCHDOG_REQUEST") else {
        return Ok(());
    };
    #[derive(serde::Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct Request {
        program: PathBuf,
        args: Vec<String>,
        cwd: PathBuf,
        output_directory: PathBuf,
        timeout_millis: u64,
        stdout_limit: usize,
        program_sha256: Option<String>,
    }
    let request_path = PathBuf::from(request);
    if !request_path.is_absolute() {
        return Err("watchdog request path must be absolute".into());
    }
    let request: Request = serde_json::from_slice(&std::fs::read(request_path)?)?;
    if !request.program.is_absolute()
        || !request.cwd.is_absolute()
        || !request.output_directory.is_absolute()
    {
        return Err("watchdog paths must be absolute".into());
    }
    #[cfg(target_os = "macos")]
    let request = {
        let mut request = request;
        let resolved = std::fs::canonicalize(&request.program)?;
        match resolved.file_name().and_then(|name| name.to_str()) {
            Some("future_measure") => {}
            Some("a_simple_life") => {
                let checked = cli_benchmark_guard::validate_cli_benchmark(
                    &resolved,
                    &request.args,
                    &request.cwd,
                    &request.output_directory,
                    request.program_sha256.as_deref(),
                    request.timeout_millis,
                    request.stdout_limit,
                )?;
                request.program = checked.program;
                request.args = checked.args;
                request.cwd = checked.cwd;
                request.output_directory = checked.output_directory;
            }
            _ => {
                return Err(
                    "Darwin supervision admits only approved non-detaching benchmark executables"
                        .into(),
                );
            }
        }
        request
    };
    #[cfg(not(target_os = "macos"))]
    let _ = &request.program_sha256;
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = Command::new("/usr/bin/sandbox-exec");
        command.args(["-p", "(version 1) (allow default) (deny process-fork)"]);
        command.arg(request.program);
        command
    };
    #[cfg(not(target_os = "macos"))]
    let mut command = Command::new(request.program);
    command.args(request.args).current_dir(request.cwd);
    std::fs::create_dir_all(&request.output_directory)?;
    let started = std::time::Instant::now();
    let result = process::run(
        &mut command,
        &request.output_directory,
        "supervised",
        Duration::from_millis(request.timeout_millis),
        request.stdout_limit,
        #[cfg(target_os = "macos")]
        false,
    );
    let elapsed_nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let summary = match &result {
        Ok(output) => {
            serde_json::json!({
                "elapsedNanos": elapsed_nanos,
                "status": output.status.code(),
                "success": output.status.success(),
                "observedChildPeakRssBytes": watchdog_process_memory::observed_child_peak_rss_bytes(),
            })
        }
        Err(error) => serde_json::json!({"success": false, "error": error.to_string()}),
    };
    std::fs::write(
        request.output_directory.join("supervised.status.json"),
        serde_json::to_vec(&summary)?,
    )?;
    let output = result?;
    if !output.status.success() {
        return Err("supervised command failed".into());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_generic_driver_rejects_arbitrary_executable() -> Result<(), Box<dyn std::error::Error>> {
    let directory = std::env::temp_dir().join(format!("watchdog-denial-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let request = directory.join("request.json");
    std::fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "program": "/bin/sh", "args": ["-c", "exit 0"], "cwd": directory,
            "outputDirectory": directory, "timeoutMillis": 1000, "stdoutLimit": 1024
        }))?,
    )?;
    let mut child = Command::new(std::env::current_exe()?);
    child
        .args(["--exact", "supervise_requested_command", "--nocapture"])
        .env("ASL_WATCHDOG_REQUEST", &request);
    let output = process::run(
        &mut child,
        &directory,
        "denial",
        Duration::from_secs(5),
        4096,
        #[cfg(target_os = "macos")]
        false,
    )?;
    assert!(!output.status.success());
    assert!(!directory.join("supervised.status.json").exists());
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn darwin_registration_fixture(
    disconnect: bool,
    automatic: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::os::unix::fs::PermissionsExt;
    struct Other(std::process::Child);
    impl Drop for Other {
        fn drop(&mut self) {
            if let Err(error) = self.0.kill() {
                report_error(format_args!("fixture termination failed: {error}"));
            }
            if let Err(error) = self.0.wait() {
                report_error(format_args!("fixture reap failed: {error}"));
            }
        }
    }
    let root = std::env::temp_dir().join(format!(
        "asl-registration-fixture-{}-{disconnect}-{automatic}",
        std::process::id()
    ));
    std::fs::create_dir(&root)?;
    let forbidden_marker = root.join("forbidden");
    let mut forbidden = Command::new("/bin/sh");
    forbidden
        .arg("-c")
        .arg(r#"printf bad > "$MARKER""#)
        .env("MARKER", &forbidden_marker);
    assert!(
        run_isabelle(
            &mut forbidden,
            &root,
            "unsupported",
            Duration::from_secs(5),
            1024
        )
        .is_err()
    );
    assert!(!forbidden_marker.exists());
    let fake = root.join("isabelle");
    std::fs::write(&fake, include_str!("support/darwin_isabelle_fixture.py"))?;
    std::fs::write(
        root.join("python_process.py"),
        include_str!("../verified_tooling/process/python_process.py"),
    )?;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o700))?;
    let home = root.join("isabelle-home");
    let helper = home.join("contrib/fixture/bash_process");
    std::fs::create_dir_all(home.join("contrib/fixture"))?;
    std::fs::copy(&fake, &helper)?;
    std::fs::copy(
        root.join("python_process.py"),
        home.join("contrib/fixture/python_process.py"),
    )?;
    let job = std::env::current_dir()?.join("verified_tooling/process/isabelle_job.py");
    let mut other = Other(Command::new("/bin/sleep").arg("30").spawn()?);
    let modes: &[&'static str] = if disconnect {
        &["disconnect"]
    } else {
        &["sequential", "orphan", "timeout", "self-kill"]
    };
    for &mode in modes {
        let marker = root.join(format!("{mode}.pid"));
        let mut command = Command::new(&fake);
        command
            .arg("build")
            .env("NC_FAKE_HOME", &home)
            .env("NC_FAKE_HELPER", &helper)
            .env("NC_FAKE_JOB", &job)
            .env("NC_FAKE_MARKER", &marker)
            .env("NC_FAKE_MODE", if disconnect { "orphan" } else { mode })
            .env("NC_FAKE_TIMING", "");
        if disconnect {
            command.env("ASL_FIXTURE_DISCONNECT_RELAY", "1");
        }
        if automatic {
            command.env_remove("ASL_ISABELLE_REGISTRATION_CLIENT");
        }
        let timeout = if mode == "timeout" {
            Duration::from_secs(3)
        } else {
            Duration::from_secs(10)
        };
        let result = run_isabelle(&mut command, &root, mode, timeout, 4096);
        match mode {
            "sequential" => assert!(
                result
                    .map_err(|error| format!("{mode}: {error}"))?
                    .status
                    .success()
            ),
            "self-kill" => assert!(
                !result
                    .map_err(|error| format!("{mode}: {error}"))?
                    .status
                    .success()
            ),
            "disconnect" => {
                let error = result
                    .err()
                    .ok_or("relay disconnect unexpectedly succeeded")?
                    .to_string();
                assert!(error.contains("registered_groups=2"), "{error}");
                assert!(error.contains("cleanup_confirmed=true"), "{error}");
                let observed = std::fs::read_to_string(root.join("disconnect.stdout"))?;
                assert!(
                    !observed.contains("worker "),
                    "unconfirmed helper PID was forwarded"
                );
            }
            "orphan" => assert!(matches!(
                result,
                Err(process::ProcessFailure::DescendantsRetired { .. })
            )),
            _ => assert!(
                matches!(&result, Err(process::ProcessFailure::Timeout { .. })),
                "timeout returned {result:?}"
            ),
        }
        let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(
            root.join(format!("{mode}.registration.json")),
        )?)?;
        assert_eq!(receipt["registrationClient"], "rust");
        assert_eq!(
            receipt["registrationClientSha256"].as_str().map(str::len),
            Some(64)
        );
        assert_eq!(receipt["rootAuthenticated"], true);
        assert_eq!(receipt["cleanupConfirmed"], true);
        assert_eq!(
            receipt["registeredGroups"],
            if mode == "sequential" { 3 } else { 1 }
        );
        if marker.exists() {
            let pid: i32 = std::fs::read_to_string(marker)?.trim().parse()?;
            assert!(nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None).is_err());
        }
        assert!(other.0.try_wait()?.is_none());
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_registered_isabelle_anchors_own_orphans_and_unrelated_groups()
-> Result<(), Box<dyn std::error::Error>> {
    darwin_registration_fixture(false, false)
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_registered_anchor_survives_relay_disconnect() -> Result<(), Box<dyn std::error::Error>> {
    darwin_registration_fixture(true, false)
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_supervisor_redacts_relay_tokens_and_environment() -> Result<(), Box<dyn std::error::Error>>
{
    use std::io::{self, Read};
    use std::sync::atomic::AtomicBool;
    struct Fragmented<'a>(&'a [u8]);
    impl Read for Fragmented<'_> {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            let count = output.len().min(self.0.len()).min(7);
            output[..count].copy_from_slice(&self.0[..count]);
            self.0 = &self.0[count..];
            Ok(count)
        }
    }
    let token = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let mut command = Command::new("/usr/bin/true");
    command.env("PRIVATE_TOKEN", token);
    assert!(!process::command_description(&command).contains(token));
    let path = std::env::temp_dir().join(format!("asl-redaction-{}", std::process::id()));
    let file = std::fs::File::create(&path)?;
    let input = format!("before {token} after {token}");
    let output = process::spool_redacted(
        Fragmented(input.as_bytes()),
        file,
        &path,
        4096,
        &AtomicBool::new(false),
        &AtomicBool::new(false),
        Some(token.as_bytes()),
    )?;
    assert!(!String::from_utf8_lossy(&output).contains(token));
    assert_eq!(output, std::fs::read(&path)?);
    assert_eq!(
        output,
        format!("before {} after {}", "*".repeat(64), "*".repeat(64)).as_bytes()
    );
    std::fs::remove_file(path)?;
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_build_rust_registration_client() -> Result<(), Box<dyn std::error::Error>> {
    let Some(output) = std::env::var_os("ASL_BUILD_ISABELLE_REGISTRATION_CLIENT") else {
        return Ok(());
    };
    let output = PathBuf::from(output);
    if !output.is_absolute() {
        return Err("registration client output must be absolute".into());
    }
    let directory = output
        .parent()
        .ok_or("registration client output has no parent")?;
    std::fs::create_dir_all(directory)?;
    let source =
        std::env::current_dir()?.join("src/test_support/compiled_c/isabelle_registration.rs");
    let mut command = Command::new("rustc");
    command
        .args(["--edition", "2024"])
        .arg(source)
        .arg("-o")
        .arg(&output);
    let result = process::run(
        &mut command,
        directory,
        "registration-client-build",
        Duration::from_secs(120),
        1024 * 1024,
        #[cfg(target_os = "macos")]
        false,
    )?;
    if !result.status.success() {
        return Err(format!(
            "registration client compiler failed: {}",
            String::from_utf8_lossy(&result.stderr)
        )
        .into());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_invalid_registration_client_never_falls_back() -> Result<(), Box<dyn std::error::Error>> {
    use std::os::unix::fs::PermissionsExt;
    let root = std::env::temp_dir().join(format!("asl-invalid-client-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let fake = root.join("isabelle");
    std::fs::write(&fake, "#!/bin/sh\nprintf launched > \"$MARKER\"\n")?;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o700))?;
    let marker = root.join("launched");
    let mut command = Command::new(&fake);
    command.arg("build").env("MARKER", &marker).env(
        "ASL_ISABELLE_REGISTRATION_CLIENT",
        root.join("missing-client"),
    );
    let error = run_isabelle(
        &mut command,
        &root,
        "invalid-client",
        Duration::from_secs(5),
        1024,
    )
    .err()
    .ok_or("invalid client unexpectedly succeeded")?;
    assert!(
        error.to_string().contains("absolute regular file"),
        "{error}"
    );
    assert!(!marker.exists());
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_automatic_rust_registration_client() -> Result<(), Box<dyn std::error::Error>> {
    darwin_registration_fixture(false, true)
}
