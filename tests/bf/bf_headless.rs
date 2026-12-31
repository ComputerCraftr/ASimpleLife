//! Public QFT board workflow. Device-backed tests require ASL_QFT_DEVKIT.
use a_simple_life::RequiredExt;
use std::{
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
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
        fs::create_dir(&path).or_invariant("create isolated fixture directory");
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            a_simple_life::cli::report_error(format_args!("fixture cleanup failed: {error}"));
        }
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
    compile(devkit, output, ",+.", input, extra)
}
fn compile(devkit: &Path, output: &Path, program: &str, input: &str, extra: &[&str]) -> Output {
    app()
        .args(["--headless", "--bf-qft", program, "--qft-devkit"])
        .arg(devkit)
        .args(["--qft-input", input, "--export-binary"])
        .arg(output)
        .args(extra)
        .output()
        .or_invariant("run QFT CLI")
}
fn load_export(input: &Path, output: &Path, extra: &[&str]) -> Output {
    app()
        .args(["--headless", "--load"])
        .arg(input)
        .arg("--export-binary")
        .arg(output)
        .args(extra)
        .output()
        .or_invariant("run snapshot CLI")
}
fn devkit() -> Option<PathBuf> {
    let value = std::env::var_os("ASL_QFT_DEVKIT").filter(|s| !s.is_empty());
    value.map(PathBuf::from)
}

fn check_initial_ram(snapshot: &Path, input: &str) {
    let read = Command::new(env!("CARGO_BIN_EXE_bf_life"))
        .arg("--read-qft-ram")
        .arg(snapshot)
        .output()
        .or_invariant("native RAM read");
    ok(&read);
    assert_eq!(
        String::from_utf8_lossy(&read.stdout).trim(),
        format!("generation=0 cycles=0 pc=0 input={input} output=0 ready=0 halted=false")
    );
}

#[test]
#[ignore = "non-release exhaustive sweep: build and read all 256 input bytes with the pinned QFT devkit"]
fn native_qft_initial_registers_cover_every_byte() {
    let devkit = devkit().or_invariant("ASL_QFT_DEVKIT required");
    let f = Fixture::new();
    let snapshot = f.path("input.hldb");
    for byte in u8::MIN..=u8::MAX {
        let input = byte.to_string();
        ok(&build(&devkit, &snapshot, &input, &[]));
        check_initial_ram(&snapshot, &input);
    }
}

#[test]
fn malformed_qft_requests_keep_existing_output() {
    let f = Fixture::new();
    let old = b"existing output must survive";
    let output = f.path("old.hldb");
    let missing = f.path("missing-devkit");
    let invalid_assets = f.path("invalid-devkit");
    fs::create_dir(&invalid_assets).or_invariant("invalid device directory");
    for (device, input) in [
        (&missing, "254"),
        (&invalid_assets, "254"),
        (&invalid_assets, "256"),
        (&invalid_assets, "not-a-byte"),
    ] {
        fs::write(&output, old).or_invariant("sentinel");
        let result = build(device, &output, input, &[]);
        assert!(
            !result.status.success(),
            "invalid request unexpectedly succeeded"
        );
        assert_eq!(fs::read(&output).or_invariant("retained output"), old);
    }
    for flag in ["--bf-qft", "--qft-devkit", "--qft-input"] {
        fs::write(&output, old).or_invariant("sentinel");
        let result = app()
            .args(["--headless", "--export-binary"])
            .arg(&output)
            .arg(flag)
            .output()
            .or_invariant("missing argument");
        assert!(!result.status.success(), "{flag} unexpectedly succeeded");
        assert_eq!(fs::read(&output).or_invariant("retained output"), old);
    }
}

#[test]
#[ignore = "non-release benchmark: native CPU construction, one tick and reload with external devkit"]
fn native_qft_snapshot_reload_and_one_tick_match() {
    let devkit = devkit().or_invariant("set ASL_QFT_DEVKIT for physical workflow tests");
    let f = Fixture::new();
    let initial = f.path("initial.hldb");
    let roundtrip = f.path("roundtrip.hldb");
    let direct = f.path("direct-one.hldb");
    let replay = f.path("replay-one.hldb");
    let start = Instant::now();
    ok(&build(
        &devkit,
        &initial,
        "254",
        &["--hashlife-memory-mib", "896"],
    ));
    let build_time = start.elapsed();
    let bytes = fs::metadata(&initial)
        .or_invariant("size of CPU snapshot")
        .len();
    check_initial_ram(&initial, "254");
    ok(&load_export(
        &initial,
        &roundtrip,
        &["--hashlife-memory-mib", "896"],
    ));
    assert!(
        fs::read(&initial).or_invariant("initial")
            == fs::read(&roundtrip).or_invariant("roundtrip")
    );
    let start = Instant::now();
    ok(&build(
        &devkit,
        &direct,
        "254",
        &["--target-generation", "1", "--hashlife-memory-mib", "896"],
    ));
    let direct_time = start.elapsed();
    let start = Instant::now();
    ok(&load_export(
        &initial,
        &replay,
        &["--target-generation", "1", "--hashlife-memory-mib", "896"],
    ));
    let replay_time = start.elapsed();
    eprintln!(
        "snapshot_bytes={bytes} build={build_time:?} build_and_step={direct_time:?} reload_and_step={replay_time:?}"
    );
    assert!(fs::read(&direct).or_invariant("direct") == fs::read(&replay).or_invariant("replay"));
}

#[test]
#[ignore = "non-release benchmark: measure failed import latency under a one MiB cap with external devkit"]
fn native_qft_memory_denial_preserves_existing_output() {
    let devkit = devkit().or_invariant("set ASL_QFT_DEVKIT for physical workflow tests");
    let f = Fixture::new();
    let output = f.path("limited.hldb");
    let old = b"previous output";
    fs::write(&output, old).or_invariant("sentinel");
    let start = Instant::now();
    let result = build(&devkit, &output, "254", &["--hashlife-memory-mib", "1"]);
    eprintln!("one_mib_denial={:?}", start.elapsed());
    assert!(
        !result.status.success(),
        "one MiB must not build the device"
    );
    assert_eq!(fs::read(output).or_invariant("old output"), old);
}

#[test]
#[ignore = "non-release benchmark: compare native CPU build and independent Golly import with external assets"]
fn optional_reference_snapshots_normalize_without_dense_export() {
    let dir = std::env::var_os("ASL_QFT_REFERENCE_DIR")
        .filter(|v| v != OsStr::new(""))
        .or_invariant("set ASL_QFT_REFERENCE_DIR for Golly comparisons");
    let f = Fixture::new();
    let devkit = devkit().or_invariant("ASL_QFT_REFERENCE_DIR needs ASL_QFT_DEVKIT");
    for (name, program, input) in [
        ("small-254.mc", ",+.", "254"),
        ("small-0.mc", ",+.", "0"),
        ("reference.mc", ",>++++[<+>-]<.", "254"),
    ] {
        let source = Path::new(&dir).join(name);
        let first = f.path(&format!("{name}.hldb"));
        let second = f.path(&format!("{name}.again.hldb"));
        let start = Instant::now();
        ok(&load_export(
            &source,
            &first,
            &["--hashlife-memory-mib", "896"],
        ));
        let import = start.elapsed();
        let start = Instant::now();
        ok(&compile(&devkit, &second, program, input, &[]));
        let native = start.elapsed();
        let expected = fs::read(first).or_invariant("reference DAG");
        let actual = fs::read(second).or_invariant("compiled DAG");
        eprintln!(
            "{name} import={import:?} native={native:?} snapshot_bytes={}",
            actual.len()
        );
        assert!(
            expected == actual,
            "{name}: independent and native snapshots differ, {} vs {} bytes",
            expected.len(),
            actual.len()
        );
    }
}

#[test]
fn generated_c_fixture_uses_public_polynomial_emitters() {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/bf/fixtures/polynomial.bf"
    );
    let run = |mode: &str| {
        Command::new(env!("CARGO_BIN_EXE_bf_life"))
            .args([
                mode,
                "--cell-bits",
                "63",
                "--signed-cells",
                "true",
                "--io",
                "number",
                fixture,
            ])
            .output()
            .or_invariant("run public BF emitter")
    };
    let ir = run("--emit-ir");
    ok(&ir);
    let text = String::from_utf8(ir.stdout).or_invariant("UTF-8 IR");
    assert!(text.contains("Square {"), "{text}");
    assert!(text.contains("MulAdd {"), "{text}");
    for mode in ["--emit-c", "--emit-c-super"] {
        let first = run(mode);
        let second = run(mode);
        ok(&first);
        ok(&second);
        assert_eq!(first.stdout, second.stdout, "nondeterministic {mode}");
        assert!(
            String::from_utf8(first.stdout)
                .or_invariant("UTF-8 C")
                .contains("bf_polynomial")
        );
    }
}
