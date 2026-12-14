use a_simple_life::RequiredExt;
use std::{fs, process::Command};

#[test]
fn cli_binary_roundtrip_and_rejection() {
    let dir = std::env::temp_dir().join(format!("asimplelife-binary-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).or_invariant("fixture directory");
    let input = dir.join("input.rle");
    let binary = dir.join("state.hldb");
    let output = dir.join("output.rle");
    let text = dir.join("state.hls");
    fs::write(
        &input,
        "#CXRLE Pos=-3,4 Gen=17\nx=3,y=3,rule=B3/S23\nbob$2bo$3o!\n",
    )
    .or_invariant("fixture");
    let exe = env!("CARGO_BIN_EXE_a_simple_life");
    let first = Command::new(exe)
        .arg("--headless")
        .arg("--load")
        .arg(&input)
        .arg("--export-binary")
        .arg(&binary)
        .output()
        .or_invariant("binary export");
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let second = Command::new(exe)
        .arg("--headless")
        .arg("--load")
        .arg(&binary)
        .arg("--export-rle")
        .arg(&output)
        .output()
        .or_invariant("binary import");
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(
        fs::read_to_string(&output).or_invariant("XRLE"),
        "#CXRLE Pos=-3,4 Gen=17\nx = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n"
    );
    let text_export = Command::new(exe)
        .arg("--headless")
        .arg("--load")
        .arg(&binary)
        .arg("--export-snapshot")
        .arg(&text)
        .output()
        .or_invariant("retired text DAG export");
    assert!(!text_export.status.success());
    assert!(String::from_utf8_lossy(&text_export.stderr).contains("use --export-binary"));
    assert!(!text.exists());
    fs::write(&binary, b"# hashlife-binary v2\n").or_invariant("unsupported version");
    let bad = Command::new(exe)
        .arg("--headless")
        .arg("--load")
        .arg(&binary)
        .arg("--export-rle")
        .arg(&output)
        .output()
        .or_invariant("bad import");
    assert!(!bad.status.success());
    assert_eq!(
        fs::read_to_string(&output).or_invariant("retained XRLE"),
        "#CXRLE Pos=-3,4 Gen=17\nx = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n"
    );
    fs::remove_dir_all(dir).or_invariant("cleanup");
}

#[test]
fn legacy_text_snapshot_loads_and_saves_as_binary() {
    let dir =
        std::env::temp_dir().join(format!("asimplelife-legacy-native-{}", std::process::id()));
    fs::create_dir_all(&dir).or_invariant("fixture directory");
    let legacy = dir.join("old.hls");
    let binary = dir.join("new.hldb");
    let output = dir.join("new.rle");
    fs::write(&legacy, "# hashlife-snapshot v1\ngeneration 17\norigin -4 4\nroot N0@0\nnodes 1\nnode 1 L@0 L@0 L@0 L@0\n").or_invariant("legacy fixture");
    let exe = env!("CARGO_BIN_EXE_a_simple_life");
    let result = Command::new(exe)
        .arg("--headless")
        .arg("--load")
        .arg(&legacy)
        .arg("--export-binary")
        .arg(&binary)
        .output()
        .or_invariant("save binary");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        fs::read(&binary)
            .or_invariant("binary")
            .starts_with(b"# hashlife-binary v1\n")
    );
    let result = Command::new(exe)
        .arg("--headless")
        .arg("--load")
        .arg(&binary)
        .arg("--export-rle")
        .arg(&output)
        .output()
        .or_invariant("read binary");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = fs::read_to_string(&output).or_invariant("XRLE");
    assert!(text.starts_with("#CXRLE Pos=-4,4 Gen=17\n"));
    assert!(text.ends_with("2o$2o!\n"));
    fs::remove_dir_all(dir).or_invariant("cleanup");
}
