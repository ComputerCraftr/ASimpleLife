//! The supervised smoke launches this test binary's watchdog entry point.
use super::cli_benchmark_guard::{
    cli_benchmark_grammar, sha256_file, validate_cli_benchmark, versioned_split_path,
};

#[test]
fn darwin_cli_benchmark_grammar_is_fail_closed() {
    let target = std::path::Path::new("/tmp/target");
    let prefix = "/tmp/target/d4-split-v3/0123456789abcdef0123456789abcdef01234567";
    assert!(versioned_split_path(
        std::path::Path::new(&format!("{prefix}/candidate/a_simple_life")),
        target
    ));
    for variant in [
        "d4-only-v1",
        "d4-task-reuse-v1",
        "d4-task-flat-v1",
        "d4-task-flat-node-v1",
    ] {
        assert!(versioned_split_path(
            std::path::Path::new(&format!("{prefix}/candidate/{variant}/a_simple_life")),
            target
        ));
    }
    for path in [
        format!("{prefix}/candidate/other/a_simple_life"),
        format!("{prefix}/reference/d4-only-v1/a_simple_life"),
        format!("{prefix}/candidate/d4-only-v1/not-a-simple-life"),
        format!("{prefix}/candidate/d4-only-v1/extra/a_simple_life"),
    ] {
        assert!(!versioned_split_path(std::path::Path::new(&path), target));
    }
    assert!(!versioned_split_path(
        std::path::Path::new(&format!("{prefix}/other/a_simple_life")),
        target
    ));
    assert!(!versioned_split_path(
        std::path::Path::new("/tmp/target/d4-split-v3/short/candidate/a_simple_life"),
        target
    ));
    let split = [
        "--headless",
        "--pattern",
        "random",
        "--width",
        "120",
        "--height",
        "60",
        "--seed",
        "42",
        "--target-generation",
        "256",
        "--hashlife-memory-mib",
        "32",
        "--export-rle",
        "/tmp/out",
    ]
    .map(str::to_owned);
    assert!(cli_benchmark_grammar(&split));
    let mut invalid = split.clone();
    invalid[12] = "4096".into();
    assert!(!cli_benchmark_grammar(&invalid));
    invalid = split.clone();
    invalid[14] = "relative".into();
    assert!(!cli_benchmark_grammar(&invalid));
    let good = [
        "--headless",
        "--load",
        "/tmp/in",
        "--export-binary",
        "/tmp/out",
    ]
    .map(str::to_owned);
    assert!(cli_benchmark_grammar(&good));
    for args in [
        vec!["--tui", "--load", "/tmp/in", "--export-binary", "/tmp/out"],
        vec![
            "--headless",
            "--load",
            "/tmp/in",
            "--export-binary",
            "/tmp/out",
            "--bf",
            "+",
        ],
        vec![
            "--headless",
            "--load",
            "relative",
            "--export-binary",
            "/tmp/out",
        ],
        vec![
            "--headless",
            "--load",
            "/tmp/in",
            "--export-unknown",
            "/tmp/out",
        ],
    ] {
        assert!(!cli_benchmark_grammar(
            &args.into_iter().map(str::to_owned).collect::<Vec<_>>()
        ));
    }
}

#[test]
fn darwin_cli_supervised_smoke() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var_os("ASL_CLI_SUPERVISOR_SMOKE").is_none() {
        return Ok(());
    }
    let checkout = std::fs::canonicalize(env!("CARGO_MANIFEST_DIR"))?;
    let program = std::fs::canonicalize(checkout.join("target/release/a_simple_life"))?;
    let dir = checkout
        .join("target")
        .join(format!("cli-watchdog-smoke-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let source = dir.join("source.grid");
    let output = dir.join("result.hldb");
    std::fs::write(&source, b"# life-grid v1\n0 0\n")?;
    let args = vec![
        "--headless".to_owned(),
        "--load".to_owned(),
        source.to_string_lossy().into_owned(),
        "--export-binary".to_owned(),
        output.to_string_lossy().into_owned(),
    ];
    let digest = sha256_file(&program)?;
    assert!(
        validate_cli_benchmark(
            &program,
            &args,
            &checkout,
            &dir,
            Some(&digest),
            10_000,
            4096
        )
        .is_ok()
    );
    assert!(
        validate_cli_benchmark(
            std::path::Path::new("/bin/sh"),
            &args,
            &checkout,
            &dir,
            Some(&digest),
            10_000,
            4096
        )
        .is_err()
    );
    assert!(
        validate_cli_benchmark(
            &program,
            &args,
            &checkout,
            &dir,
            Some("wrong"),
            10_000,
            4096
        )
        .is_err()
    );
    let rejects = |args: &[String], output_dir: &std::path::Path| {
        validate_cli_benchmark(
            &program,
            args,
            &checkout,
            output_dir,
            Some(&digest),
            10_000,
            4096,
        )
        .is_err()
    };
    let mut outside_input = args.clone();
    outside_input[2] = checkout.join("README.md").to_string_lossy().into_owned();
    assert!(rejects(&outside_input, &dir));
    let mut outside_output = args.clone();
    outside_output[4] = checkout.join("blocked.hldb").to_string_lossy().into_owned();
    assert!(rejects(&outside_output, &dir));
    assert!(rejects(&args, &checkout));
    let request = dir.join("request.json");
    std::fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "program": program, "programSha256": digest, "args": args, "cwd": checkout,
            "outputDirectory": dir, "timeoutMillis": 10_000, "stdoutLimit": 4096
        }))?,
    )?;
    let mut command = std::process::Command::new(std::env::current_exe()?);
    command
        .args(["--exact", "supervise_requested_command", "--nocapture"])
        .env("ASL_WATCHDOG_REQUEST", &request);
    let result = super::process::run(
        &mut command,
        &dir,
        "cli-smoke",
        std::time::Duration::from_secs(15),
        4096,
        false,
    )?;
    assert!(result.status.success());
    assert!(std::fs::read(&output)?.starts_with(b"# hashlife-binary v1\n"));
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
