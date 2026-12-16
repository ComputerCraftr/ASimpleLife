use std::{fs, process::Command};

#[test]
fn public_headless_near_max_generation_refuses_the_whole_request()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("asl-short-overflow-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let source = dir.join("boundary.rle");
    fs::write(
        &source,
        "#CXRLE Pos=0,0 Gen=18446744073709551614\nx = 2, y = 2, rule = B3/S23\n2o$2o!\n",
    )?;
    let result = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args(["--headless", "--load"])
        .arg(&source)
        .args([
            "--steps",
            "2",
            "--step-generations",
            "3",
            "--delay-ms",
            "0",
            "--hashlife-memory-mib",
            "32",
        ])
        .output()?;
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stdout).contains("generation=18446744073709551614"));
    assert!(String::from_utf8_lossy(&result.stderr).contains("GenerationOverflow"));
    fs::remove_dir_all(dir)?;
    Ok(())
}
