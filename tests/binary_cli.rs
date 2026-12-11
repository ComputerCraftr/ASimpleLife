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
        .or_invariant("text DAG export");
    assert!(
        text_export.status.success(),
        "{}",
        String::from_utf8_lossy(&text_export.stderr)
    );
    assert!(
        fs::read(&text)
            .or_invariant("text DAG")
            .starts_with(b"# hashlife-snapshot v1\n")
    );
    let text_read = Command::new(exe)
        .arg("--headless")
        .arg("--load")
        .arg(&text)
        .arg("--export-rle")
        .arg(&output)
        .output()
        .or_invariant("text DAG import");
    assert!(
        text_read.status.success(),
        "{}",
        String::from_utf8_lossy(&text_read.stderr)
    );
    assert_eq!(
        fs::read_to_string(&output).or_invariant("text roundtrip"),
        "#CXRLE Pos=-3,4 Gen=17\nx = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n"
    );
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
