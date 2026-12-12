//! Public QFT board workflow. Device-backed tests require ASL_QFT_DEVKIT.
use std::{
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "asl-qft-headless-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).expect("create isolated fixture directory");
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn app() -> Command {
    Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
}
fn ok(result: &Output) {
    assert!(
        result.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}
fn build(devkit: &Path, output: &Path, input: &str, extra: &[&str]) -> Output {
    app()
        .args(["--headless", "--bf-qft", ",+.", "--qft-devkit"])
        .arg(devkit)
        .args(["--qft-input", input, "--export-binary"])
        .arg(output)
        .args(extra)
        .output()
        .expect("run QFT CLI")
}
fn load_export(input: &Path, output: &Path, extra: &[&str]) -> Output {
    app()
        .args(["--headless", "--load"])
        .arg(input)
        .arg("--export-binary")
        .arg(output)
        .args(extra)
        .output()
        .expect("run snapshot CLI")
}
fn devkit() -> Option<PathBuf> {
    let value = std::env::var_os("ASL_QFT_DEVKIT").filter(|s| !s.is_empty());
    if value.is_none() {
        eprintln!("ASL_QFT_DEVKIT unset: skipping native device workflow");
    }
    value.map(PathBuf::from)
}

#[test]
fn malformed_qft_requests_keep_existing_output() {
    let f = Fixture::new();
    let old = b"existing output must survive";
    let output = f.path("old.hldb");
    let missing = f.path("missing-devkit");
    let invalid_assets = f.path("invalid-devkit");
    fs::create_dir(&invalid_assets).expect("invalid device directory");
    for (device, input) in [
        (&missing, "254"),
        (&invalid_assets, "254"),
        (&invalid_assets, "256"),
        (&invalid_assets, "not-a-byte"),
    ] {
        fs::write(&output, old).expect("sentinel");
        let result = build(device, &output, input, &[]);
        assert!(
            !result.status.success(),
            "invalid request unexpectedly succeeded"
        );
        assert_eq!(fs::read(&output).expect("retained output"), old);
    }
    for flag in ["--bf-qft", "--qft-devkit", "--qft-input"] {
        fs::write(&output, old).expect("sentinel");
        let result = app()
            .args(["--headless", "--export-binary"])
            .arg(&output)
            .arg(flag)
            .output()
            .expect("missing argument");
        assert!(!result.status.success(), "{flag} unexpectedly succeeded");
        assert_eq!(fs::read(&output).expect("retained output"), old);
    }
}

#[test]
fn native_qft_snapshot_reload_and_one_tick_match() {
    let Some(devkit) = devkit() else { return };
    let f = Fixture::new();
    let initial = f.path("initial.hldb");
    let roundtrip = f.path("roundtrip.hldb");
    let direct = f.path("direct-one.hldb");
    let replay = f.path("replay-one.hldb");
    ok(&build(
        &devkit,
        &initial,
        "254",
        &["--hashlife-memory-mib", "896"],
    ));
    let read = Command::new(env!("CARGO_BIN_EXE_bf_life"))
        .arg("--read-qft-ram")
        .arg(&initial)
        .output()
        .expect("native RAM read");
    ok(&read);
    let text = String::from_utf8_lossy(&read.stdout);
    assert!(
        text.contains("generation=0") && text.contains("input=254") && text.contains("ready=0"),
        "{text}"
    );
    ok(&load_export(
        &initial,
        &roundtrip,
        &["--hashlife-memory-mib", "896"],
    ));
    assert_eq!(
        fs::read(&initial).expect("initial"),
        fs::read(&roundtrip).expect("roundtrip")
    );
    ok(&build(
        &devkit,
        &direct,
        "254",
        &["--target-generation", "1", "--hashlife-memory-mib", "896"],
    ));
    ok(&load_export(
        &initial,
        &replay,
        &["--target-generation", "1", "--hashlife-memory-mib", "896"],
    ));
    assert_eq!(
        fs::read(&direct).expect("direct"),
        fs::read(&replay).expect("replay")
    );
}

#[test]
fn native_qft_memory_denial_preserves_existing_output() {
    let Some(devkit) = devkit() else { return };
    let f = Fixture::new();
    let output = f.path("limited.hldb");
    let old = b"previous output";
    fs::write(&output, old).expect("sentinel");
    let result = build(&devkit, &output, "254", &["--hashlife-memory-mib", "1"]);
    assert!(
        !result.status.success(),
        "one MiB must not build the device"
    );
    assert_eq!(fs::read(output).expect("old output"), old);
}

#[test]
fn optional_reference_snapshots_normalize_without_dense_export() {
    let Some(dir) = std::env::var_os("ASL_QFT_REFERENCE_DIR").filter(|v| v != OsStr::new(""))
    else {
        return;
    };
    let f = Fixture::new();
    for name in ["small-254.mc", "small-0.mc", "reference.mc"] {
        let source = Path::new(&dir).join(name);
        let first = f.path(&format!("{name}.hldb"));
        let second = f.path(&format!("{name}.again.hldb"));
        ok(&load_export(
            &source,
            &first,
            &["--hashlife-memory-mib", "896"],
        ));
        ok(&load_export(
            &first,
            &second,
            &["--hashlife-memory-mib", "896"],
        ));
        assert_eq!(
            fs::read(first).expect("first"),
            fs::read(second).expect("second"),
            "{name}"
        );
    }
}
