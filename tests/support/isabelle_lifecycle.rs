//! Run-owned Isabelle scratch and durable outcome records.
use super::{DONORS, Result};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Read;
use std::path::Path;
use std::process::Command;
#[cfg(test)]
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
pub(super) struct ProofTermination(signal_hook::SigId);

#[cfg(unix)]
impl ProofTermination {
    pub(super) fn install() -> Result<Self> {
        let flag = termination_flag();
        flag.store(false, std::sync::atomic::Ordering::Relaxed);
        Ok(Self(signal_hook::flag::register(
            signal_hook::consts::SIGTERM,
            flag,
        )?))
    }
}

#[cfg(unix)]
impl Drop for ProofTermination {
    fn drop(&mut self) {
        signal_hook::low_level::unregister(self.0);
        termination_flag().store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(unix)]
fn termination_flag() -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    std::sync::Arc::clone(
        crate::process::PROOF_TERMINATION
            .get_or_init(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))),
    )
}

#[cfg(unix)]
pub(super) fn termination_requested() -> bool {
    termination_flag().load(std::sync::atomic::Ordering::Relaxed)
}

pub(super) fn process_start_token() -> Result<String> {
    #[cfg(unix)]
    {
        let output = Command::new("ps")
            .args(["-o", "lstart=", "-p", &std::process::id().to_string()])
            .output()?;
        if !output.status.success() {
            return Err("could not identify proof owner process".into());
        }
        let token = String::from_utf8(output.stdout)?.trim().to_owned();
        if token.is_empty() {
            return Err("empty proof owner process start token".into());
        }
        Ok(token)
    }
    #[cfg(not(unix))]
    {
        // Recovery must treat this as unknown, not as proof of owner death.
        Ok("unknown".to_owned())
    }
}

pub(super) fn git_identity(root: &Path) -> (Option<String>, Option<String>) {
    let git = |argument: &str| -> Option<String> {
        let result = Command::new("git")
            .current_dir(root)
            .args(["rev-parse", argument])
            .output()
            .ok()?;
        if !result.status.success() {
            return None;
        }
        Some(String::from_utf8(result.stdout).ok()?.trim().to_owned())
    };
    let Some(top) = git("--show-toplevel") else {
        return (None, None);
    };
    if fs::canonicalize(top).ok() != fs::canonicalize(root).ok() {
        return (None, None);
    }
    (git("HEAD"), git("HEAD^{tree}"))
}

pub(super) fn scratch_fingerprint(root: &Path) -> std::io::Result<String> {
    let mut pending = vec![root.to_path_buf()];
    let mut entries = Vec::new();
    while let Some(path) = pending.pop() {
        let metadata = fs::symlink_metadata(&path)?;
        let relative = path.strip_prefix(root).map_err(std::io::Error::other)?;
        let name = relative
            .to_str()
            .ok_or_else(|| std::io::Error::other("non-UTF8 scratch path"))?
            .to_owned();
        if metadata.is_dir() {
            entries.push((name, None));
            for entry in fs::read_dir(&path)? {
                pending.push(entry?.path());
            }
        } else if metadata.is_file() {
            let mut file = fs::File::open(&path)?;
            let mut hash = Sha256::new();
            let mut buffer = [0_u8; 65536];
            loop {
                let read = file.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                hash.update(&buffer[..read]);
            }
            entries.push((name, Some(hex_digest(&hash.finalize()))));
        } else {
            return Err(std::io::Error::other("unsupported scratch entry"));
        }
    }
    entries.sort();
    let bytes = serde_json::to_vec(&entries).map_err(std::io::Error::other)?;
    Ok(hex_digest(&Sha256::digest(bytes)))
}

pub(super) fn recover_closed_runs(parent: &Path) -> std::io::Result<()> {
    for entry in fs::read_dir(parent)? {
        let entry = entry?;
        if !entry.file_name().to_string_lossy().starts_with("run-") || !entry.file_type()?.is_dir()
        {
            continue;
        }
        // A malformed, live, changed or otherwise uncertain run is left alone.
        let _ = recover_closed_run(&entry.path());
    }
    Ok(())
}

fn recover_closed_run(run: &Path) -> Result<()> {
    let owner_path = run.join("owner.lock");
    if !fs::symlink_metadata(&owner_path)?.file_type().is_file() {
        return Ok(());
    }
    let owner = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(owner_path)?;
    if owner.try_lock().is_err() {
        return Ok(());
    }
    let receipt_path = run.join("receipt.json");
    if !fs::symlink_metadata(&receipt_path)?.file_type().is_file() {
        return Ok(());
    }
    let receipt: serde_json::Value = serde_json::from_slice(&fs::read(receipt_path)?)?;
    let identity: serde_json::Value = serde_json::from_reader(&owner)?;
    if receipt["version"] != 2
        || receipt["owner"] != identity
        || identity["runNonce"].as_str().is_none_or(str::is_empty)
        || receipt["run"].as_str() != run.file_name().and_then(|name| name.to_str())
        || run.join("receipt.pending").try_exists()?
        || receipt["keepScratch"] != false
        || receipt["retirementConfirmed"] != true
        || receipt["sourceIdentityStable"] != true
        || receipt["donorsVerified"] != true
    {
        return Ok(());
    }
    let Some(expected) = receipt["scratchFingerprint"].as_str() else {
        return Ok(());
    };
    let scratch = run.join("scratch");
    if !fs::symlink_metadata(&scratch)?.file_type().is_dir() {
        return Ok(());
    }
    if scratch_fingerprint(&scratch)? == expected {
        fs::remove_dir_all(scratch)?;
    }
    Ok(())
}

pub(super) fn publish_receipt(
    root: &Path,
    output: &Path,
    scratch: &Path,
    mode: &str,
    invocation: &str,
    outcome: &str,
    metadata: &serde_json::Value,
) -> Result<()> {
    use std::io::Write as _;
    let mut donors = std::collections::BTreeMap::new();
    for donor in DONORS {
        let (name, relative) = (donor.alias, donor.path);
        let digest = Sha256::digest(fs::read(scratch.join("typed-session/sources").join(name))?);
        donors.insert(relative, hex_digest(&digest));
    }
    let mut staged = std::collections::BTreeMap::new();
    for entry in fs::read_dir(scratch.join("typed-session"))? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let digest = Sha256::digest(fs::read(entry.path())?);
            staged.insert(
                entry.file_name().to_string_lossy().into_owned(),
                hex_digest(&digest),
            );
        }
    }
    let mut logs = std::collections::BTreeMap::new();
    for suffix in ["stdout", "stderr", "status"] {
        let name = format!("{mode}-build.{suffix}");
        let path = output.join(&name);
        if path.is_file() {
            logs.insert(name, hex_digest(&Sha256::digest(fs::read(path)?)));
        }
    }
    let cargo_lock = hex_digest(&Sha256::digest(fs::read(root.join("Cargo.lock"))?));
    let rustc = Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .filter(|result| result.status.success())
        .and_then(|result| String::from_utf8(result.stdout).ok());
    let receipt = serde_json::json!({
        "version": 2,
        "pid": std::process::id(),
        "run": output.file_name().ok_or("missing run identity")?.to_string_lossy(),
        "owner": metadata["owner"],
        "sourceCommit": metadata["sourceCommit"],
        "sourceTree": metadata["sourceTree"],
        "sourceIdentityStable": metadata["sourceIdentityStable"],
        "mode": mode,
        "isabelleInvocation": invocation,
        "watchdogOutcome": outcome,
        "donorCount": donors.len(),
        "donorSha256": donors,
        "stagedFileSha256": staged,
        "logSha256": logs,
        "cargoLockSha256": cargo_lock,
        "rustc": rustc.as_deref().map(str::trim),
        "donorsVerified": metadata["donorsVerified"],
        "retirementConfirmed": metadata["retirementConfirmed"],
        "keepScratch": metadata["keepScratch"],
        "scratchFingerprint": metadata["scratchFingerprint"],
    });
    let pending = output.join("receipt.pending");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&pending)?;
    serde_json::to_writer(&mut file, &receipt)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    drop(file);
    fs::rename(pending, output.join("receipt.json"))?;
    sync_directory(output)?;
    Ok(())
}

pub(super) fn sync_directory(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        fs::File::open(path)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

pub(super) fn remove_empty_log(path: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() && metadata.len() == 0 => {
            fs::remove_file(path)
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

#[test]
fn empty_proof_log_cleanup_preserves_nonempty_and_missing_paths() -> Result<()> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let directory =
        std::env::temp_dir().join(format!("asl-proof-log-{}-{nonce}", std::process::id()));
    fs::create_dir(&directory)?;
    let empty = directory.join("empty");
    let evidence = directory.join("evidence");
    fs::write(&empty, [])?;
    fs::write(&evidence, b"proof failure")?;
    remove_empty_log(&empty)?;
    remove_empty_log(&empty)?;
    remove_empty_log(&evidence)?;
    assert!(!empty.exists());
    assert_eq!(fs::read(&evidence)?, b"proof failure");
    #[cfg(unix)]
    {
        let link = directory.join("link");
        std::os::unix::fs::symlink(&evidence, &link)?;
        remove_empty_log(&link)?;
        assert!(fs::symlink_metadata(&link)?.file_type().is_symlink());
    }
    fs::remove_dir_all(directory)?;
    Ok(())
}

#[test]
fn proof_receipt_records_inputs_before_scratch_retirement() -> Result<()> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let output =
        std::env::temp_dir().join(format!("asl-proof-receipt-{}-{nonce}", std::process::id()));
    let scratch = output.join("scratch");
    let sources = scratch.join("typed-session/sources");
    fs::create_dir_all(&sources)?;
    for donor in DONORS {
        let name = donor.alias;
        fs::write(sources.join(name), b"source")?;
    }
    fs::write(scratch.join("typed-session/ROOT"), b"session")?;
    fs::write(output.join("typed-build.stdout"), b"proof output")?;
    publish_receipt(
        &std::env::current_dir()?,
        &output,
        &scratch,
        "typed",
        "test fixture",
        "status=0",
        &serde_json::json!({"donorsVerified": true}),
    )?;
    let receipt: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("receipt.json"))?)?;
    assert_eq!(receipt["donorCount"].as_u64(), Some(DONORS.len() as u64));
    assert_eq!(receipt["donorsVerified"], true);
    assert!(
        receipt["logSha256"]["typed-build.stdout"]
            .as_str()
            .is_some()
    );
    assert!(!output.join("receipt.pending").exists());
    assert!(scratch.exists());
    let archive = output.join("archive");
    fs::create_dir(&archive)?;
    fs::write(archive.join("Cargo.lock"), b"archived lock")?;
    let archive_output = output.join("archive-result");
    fs::create_dir(&archive_output)?;
    publish_receipt(
        &archive,
        &archive_output,
        &scratch,
        "typed",
        "fixture",
        "status=0",
        &serde_json::json!({"donorsVerified": true}),
    )?;
    let archive_receipt: serde_json::Value =
        serde_json::from_slice(&fs::read(archive_output.join("receipt.json"))?)?;
    assert!(archive_receipt["sourceCommit"].is_null());
    fs::remove_dir_all(output)?;
    Ok(())
}

#[test]
fn recovery_requires_closed_unchanged_and_unprotected_scratch() -> Result<()> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let parent =
        std::env::temp_dir().join(format!("asl-proof-recovery-{}-{nonce}", std::process::id()));
    let run = parent.join("run-test");
    let scratch = run.join("scratch");
    fs::create_dir_all(&scratch)?;
    fs::write(scratch.join("owned"), b"original")?;
    let identity = serde_json::json!({"runNonce":"test"});
    fs::write(run.join("owner.lock"), serde_json::to_vec(&identity)?)?;
    let owner = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(run.join("owner.lock"))?;
    owner.try_lock()?;
    let fingerprint = scratch_fingerprint(&scratch)?;
    let receipt = serde_json::json!({"version":2,"owner":identity,"run":"run-test","keepScratch":false,"retirementConfirmed":true,"sourceIdentityStable":true,"donorsVerified":true,"scratchFingerprint":fingerprint});
    fs::write(run.join("receipt.json"), serde_json::to_vec(&receipt)?)?;
    recover_closed_runs(&parent)?;
    assert!(scratch.exists());
    // Other parallel watchdog tests can fork while this descriptor is open.
    // Release the lock explicitly before testing the abandoned-owner path.
    owner.unlock()?;
    drop(owner);
    fs::write(scratch.join("owned"), b"changed")?;
    recover_closed_runs(&parent)?;
    assert!(scratch.exists());
    fs::write(scratch.join("owned"), b"original")?;
    let mut protected = receipt.clone();
    protected["keepScratch"] = true.into();
    fs::write(run.join("receipt.json"), serde_json::to_vec(&protected)?)?;
    recover_closed_runs(&parent)?;
    assert!(scratch.exists());
    fs::write(run.join("receipt.json"), serde_json::to_vec(&receipt)?)?;
    recover_closed_runs(&parent)?;
    assert!(!scratch.exists());
    fs::remove_dir_all(parent)?;
    Ok(())
}

#[cfg(unix)]
#[test]
fn proof_sigterm_retires_child_before_return() -> Result<()> {
    const CHILD: &str = "ASL_PROOF_SIGTERM_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let result = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "isabelle_proof::lifecycle::proof_sigterm_retires_child_before_return",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(
            String::from_utf8_lossy(&result.stdout).contains("1 passed"),
            "child selector did not execute the test"
        );
        return Ok(());
    }
    let _guard = ProofTermination::install()?;
    let directory = std::env::temp_dir().join(format!("asl-proof-signal-{}", std::process::id()));
    fs::create_dir(&directory)?;
    let sender = std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_millis(200));
        nix::sys::signal::kill(nix::unistd::Pid::this(), nix::sys::signal::Signal::SIGTERM)
    });
    let result = crate::process::run(
        Command::new("sleep").arg("30"),
        &directory,
        "signal-test",
        std::time::Duration::from_secs(10),
        1024,
        #[cfg(target_os = "macos")]
        false,
    );
    sender.join().map_err(|_| "signal thread panicked")??;
    assert!(matches!(
        result,
        Err(crate::process::ProcessFailure::Interrupted { .. })
    ));
    fs::remove_dir_all(directory)?;
    Ok(())
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for byte in bytes {
        text.push(char::from(HEX[usize::from(byte >> 4)]));
        text.push(char::from(HEX[usize::from(byte & 15)]));
    }
    text
}
