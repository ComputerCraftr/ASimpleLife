use a_simple_life::RequiredExt;
use std::{fs, process::Command};

#[test]
fn public_cli_import_export_and_reject_foreign_rule() {
    let directory =
        std::env::temp_dir().join(format!("asimplelife-rle-cli-{}", std::process::id()));
    fs::create_dir_all(&directory).or_invariant("create fixture directory");
    let input = directory.join("input.rle");
    let output = directory.join("output.rle");
    fs::write(
        &input,
        "\n  #CXRLE Pos=-3,4 Gen=17\nX = 3, y = 3, rule = B3/S23\nbob$2bo$3o!\n",
    )
    .or_invariant("write input");
    let result = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .arg("--headless")
        .arg("--load")
        .arg(&input)
        .arg("--export-rle")
        .arg(&output)
        .output()
        .or_invariant("run export");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = fs::read_to_string(&output).or_invariant("read export");
    assert_eq!(
        text,
        "#CXRLE Pos=-3,4 Gen=17\nx = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n"
    );
    fs::write(&input, "#r B36/S23\nx=1,y=1\no!\n").or_invariant("write foreign rule");
    let result = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .arg("--headless")
        .arg("--load")
        .arg(&input)
        .arg("--export-rle")
        .arg(&output)
        .output()
        .or_invariant("run rejection");
    assert!(!result.status.success());
    assert_eq!(
        fs::read_to_string(&output).or_invariant("unchanged output"),
        text
    );
    fs::remove_dir_all(directory).or_invariant("remove fixture directory");
}
