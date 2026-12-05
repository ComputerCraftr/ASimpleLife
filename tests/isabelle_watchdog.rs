//! Native Isabelle builds use the same process-tree watchdog as compiled-C tests.
#[path = "../src/test_support/compiled_c/process_core.rs"]
mod process;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

fn executable() -> PathBuf {
    std::env::var_os("ISABELLE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let mac = Path::new("/Applications/Isabelle2026.app/bin/isabelle");
            if mac.is_file() {
                mac.to_owned()
            } else {
                PathBuf::from("isabelle")
            }
        })
}

#[test]
fn native_isabelle_proof() -> Result<(), Box<dyn std::error::Error>> {
    let Some(mode) = std::env::var_os("ASL_ISABELLE_PROOF_MODE") else {
        return Ok(());
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let output = std::env::var_os("ASL_PROOF_OUTPUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target/packed-join-proof"));
    if !output.is_absolute() {
        return Err("ASL_PROOF_OUTPUT must be an absolute path".into());
    }
    std::fs::create_dir_all(&output)?;
    let user_home = output.join("isabelle-user");
    let settings_dir = user_home.join(".isabelle/Isabelle2026/etc");
    std::fs::create_dir_all(&settings_dir)?;
    std::fs::write(
        settings_dir.join("settings"),
        concat!(
            "ISABELLE_TOOL_JAVA_OPTIONS=\"-Djava.awt.headless=true -Xms256m -Xmx1g -Xss16m\"\n",
            "ML_OPTIONS=\"--minheap 500 --maxheap 4096 --enablegcsharing\"\n",
        ),
    )?;
    let mut command = Command::new(executable());
    command
        .current_dir(&root)
        .env("USER_HOME", &user_home)
        .args([
            "build",
            "-j",
            "1",
            "-o",
            "threads=4",
            "-o",
            "quick_and_dirty=false",
            "-o",
            "skip_proofs=false",
            "-v",
            "-d",
        ])
        .arg(root.join("proofs/packed_join"));
    let phase = match mode.to_str() {
        Some("source") => {
            command.arg("-D").arg(output.join("source-session"));
            "source-build"
        }
        Some("separator") => {
            command
                .arg("-d")
                .arg(output.join("source-session"))
                .arg("-D")
                .arg(output.join("separator-session"));
            "separator-build"
        }
        Some("typed") => {
            command
                .arg("-d")
                .arg(output.join("source-session"))
                .arg("-d")
                .arg(output.join("separator-session"))
                .arg("-D")
                .arg(output.join("typed-session"));
            "typed-build"
        }
        _ => return Err("ASL_ISABELLE_PROOF_MODE must be source, separator, or typed".into()),
    };
    let proof_command = format!(
        "{:?} {:?}",
        command.get_program(),
        command.get_args().collect::<Vec<_>>()
    );
    let started = Instant::now();
    let result = process::run_isabelle(
        &mut command,
        &output,
        phase,
        Duration::from_secs(300),
        16 * 1024 * 1024,
    );
    let outcome = match &result {
        Ok(result) => format!("status={}\n", result.status),
        Err(error) => format!("error={error}\n"),
    };
    let summary = format!(
        "mode={}\ncommand={proof_command}\nthreads=4\njobs=1\njava_max_heap_mib=1024\npoly_max_heap_mib=4096\ndeadline_seconds=300\nelapsed_ms={}\n{outcome}",
        mode.to_string_lossy(),
        started.elapsed().as_millis()
    );
    std::fs::write(output.join(format!("{phase}.status")), &summary)?;
    eprintln!(
        "{summary}stdout={}\nstderr={}",
        output.join(format!("{phase}.stdout")).display(),
        output.join(format!("{phase}.stderr")).display()
    );
    let result = result?;
    if !result.status.success() {
        return Err("Isabelle build failed; inspect the bounded logs".into());
    }
    Ok(())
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
    if cfg!(target_os = "macos") {
        let resolved = std::fs::canonicalize(&request.program)?;
        if resolved.file_name().and_then(|name| name.to_str()) != Some("future_measure") {
            return Err(
                "Darwin supervision admits the non-detaching benchmark executable only".into(),
            );
        }
    }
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
    let result = process::run(
        &mut command,
        &request.output_directory,
        "supervised",
        Duration::from_millis(request.timeout_millis),
        request.stdout_limit,
    );
    let summary = match &result {
        Ok(output) => {
            serde_json::json!({"status": output.status.code(), "success": output.status.success()})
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
            let _ = self.0.kill();
            let _ = self.0.wait();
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
        process::run_isabelle(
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
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o700))?;
    let home = Path::new("/Applications/Isabelle2026.app");
    let contrib = home.join("contrib");
    let helper = std::fs::read_dir(contrib)?
        .filter_map(Result::ok)
        .map(|entry| entry.path().join("arm64-darwin/bash_process"))
        .find(|path| path.is_file())
        .ok_or("Isabelle Bash.Process helper missing")?;
    let job = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/support/darwin_isabelle_job.sh");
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
            .env("NC_FAKE_HOME", home)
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
        let result = process::run_isabelle(&mut command, &root, mode, timeout, 4096);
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
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/test_support/compiled_c/isabelle_registration.rs");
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
    let error = process::run_isabelle(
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
