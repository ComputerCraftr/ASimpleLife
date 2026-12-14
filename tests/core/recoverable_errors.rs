use a_simple_life::app::initial_grid;
use a_simple_life::bf::{BfIr, CellSign, CodegenOpts, IoMode, emit_c, emit_c_super};
use a_simple_life::cli::Config;
use a_simple_life::tui::prepare_config_source;
use std::process::Command;

fn opts() -> CodegenOpts {
    CodegenOpts {
        io_mode: IoMode::Char,
        cell_bits: 8,
        input_bits: None,
        output_bits: None,
        cell_sign: CellSign::Unsigned,
    }
}

#[test]
fn public_emitters_return_errors_for_invalid_options_and_ir() -> Result<(), String> {
    let invalid = [BfIr::MulAdd {
        lhs: 1,
        rhs: 1,
        dst: 2,
        preserve_lhs: true,
        preserve_rhs: false,
        set_dst: true,
    }];
    for emit in [emit_c, emit_c_super] {
        assert!(emit(&[BfIr::Add(1)], opts())?.contains("main("));
        assert!(emit(&invalid, opts()).is_err());
        assert!(
            emit(
                &[BfIr::Add(1)],
                CodegenOpts {
                    cell_bits: 64,
                    ..opts()
                }
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn public_source_preparation_rejects_invalid_config() -> Result<(), String> {
    assert!(initial_grid(&Config::default())?.population() > 0);
    let config = Config {
        pattern: "not_a_seed".into(),
        ..Config::default()
    };
    assert!(initial_grid(&config).is_err());
    assert!(prepare_config_source(&config).is_err());
    #[cfg(target_pointer_width = "64")]
    {
        let config = Config {
            pattern: "random".into(),
            width: usize::MAX,
            ..Config::default()
        };
        assert!(initial_grid(&config).is_err());
        assert!(prepare_config_source(&config).is_err());
    }
    Ok(())
}

#[test]
fn public_cli_rejects_bad_seed_and_invalid_backend_options()
-> Result<(), Box<dyn std::error::Error>> {
    let output = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args(["--headless", "--pattern", "not_a_seed", "--steps", "1"])
        .output()?;
    assert!(output.status.code().is_some_and(|code| code != 0));
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown pattern"));
    for mode in ["--emit-c", "--emit-c-super"] {
        let output = Command::new(env!("CARGO_BIN_EXE_bf_life"))
            .args([mode, "--cell-bits", "64", "--", "+."])
            .output()?;
        assert!(output.status.code().is_some_and(|code| code != 0));
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("unsupported --cell-bits"));
    }
    Ok(())
}

#[test]
fn oversized_random_source_fails_before_generation() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = Config {
        pattern: "random".into(),
        width: 1_000_000,
        height: 1_000_000,
        ..Config::default()
    };
    assert!(initial_grid(&config).is_err());
    assert!(prepare_config_source(&config).is_err());
    let output = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args([
            "--headless",
            "--pattern",
            "random",
            "--width",
            "1000000",
            "--height",
            "1000000",
            "--steps",
            "1",
        ])
        .output()?;
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("random source exceeds"));
    config.width = 49;
    config.height = 29;
    let expected = a_simple_life::generators::random_soup(32, 29, 37, config.seed);
    assert_eq!(initial_grid(&config)?, expected);
    Ok(())
}

#[test]
fn public_bf_source_reads_are_bounded_and_missing_files_fail()
-> Result<(), Box<dyn std::error::Error>> {
    use std::fs::{self, OpenOptions};
    use std::time::{SystemTime, UNIX_EPOCH};

    let name = format!(
        "asl-bf-source-{}-{}.bf",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    );
    let path = std::env::temp_dir().join(name);
    let missing = Command::new(env!("CARGO_BIN_EXE_bf_life"))
        .arg("--emit-c")
        .arg(&path)
        .output()?;
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("failed to open"));
    assert!(missing.stdout.is_empty());
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    file.set_len(16 * 1024 * 1024 + 1)?;
    drop(file);
    let oversized = Command::new(env!("CARGO_BIN_EXE_bf_life"))
        .arg("--emit-c")
        .arg(&path)
        .output()?;
    let input = fs::File::open(&path)?;
    let oversized_stdin = Command::new(env!("CARGO_BIN_EXE_bf_life"))
        .arg("--emit-c")
        .stdin(input)
        .output()?;
    assert!(!oversized_stdin.status.success());
    assert!(String::from_utf8_lossy(&oversized_stdin.stderr).contains("exceeds 16777216 bytes"));
    fs::write(&path, b"+++.")?;
    let valid_file = Command::new(env!("CARGO_BIN_EXE_bf_life"))
        .arg("--emit-c")
        .arg(&path)
        .output()?;
    fs::remove_file(&path)?;
    assert!(valid_file.status.success());
    assert!(String::from_utf8_lossy(&valid_file.stdout).contains("main("));
    assert!(!oversized.status.success());
    assert!(String::from_utf8_lossy(&oversized.stderr).contains("exceeds 16777216 bytes"));
    assert!(oversized.stdout.is_empty());
    let literal = Command::new(env!("CARGO_BIN_EXE_bf_life"))
        .args(["--emit-c", "--", "comment/path.bf +++."])
        .output()?;
    assert!(literal.status.success());
    assert!(String::from_utf8_lossy(&literal.stdout).contains("main("));
    Ok(())
}

#[test]
fn bf_cli_reports_closed_stdout_without_panicking() -> Result<(), Box<dyn std::error::Error>> {
    use std::process::Stdio;
    let usage = Command::new(env!("CARGO_BIN_EXE_bf_life"))
        .arg("--read-qft-ram")
        .output()?;
    assert_eq!(usage.status.code(), Some(2));
    for mode in ["--emit-c", "--emit-c-super", "--emit-ir"] {
        let good = Command::new(env!("CARGO_BIN_EXE_bf_life"))
            .args([mode, "--", "+."])
            .output()?;
        assert!(good.status.success());
        assert!(!good.stdout.is_empty());
        let (reader, writer) = std::io::pipe()?;
        drop(reader);
        let bad = Command::new(env!("CARGO_BIN_EXE_bf_life"))
            .args([mode, "--", "+."])
            .stdout(Stdio::from(writer))
            .output()?;
        assert!(!bad.status.success());
        let stderr = String::from_utf8_lossy(&bad.stderr);
        assert!(stderr.contains("output error:"), "{stderr}");
        assert!(!stderr.contains("panicked"), "{stderr}");
    }
    Ok(())
}
