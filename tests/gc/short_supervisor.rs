#[path = "../support/cli_benchmark_guard.rs"]
mod cli_benchmark_guard;
#[path = "../../src/test_support/compiled_c/process_core.rs"]
mod process;

#[test]
fn short_supervisor_checks_real_paths_digests_and_output_directory()
-> Result<(), Box<dyn std::error::Error>> {
    use sha2::{Digest, Sha256};
    let checkout = std::fs::canonicalize(env!("CARGO_MANIFEST_DIR"))?;
    let root = checkout
        .join("target/short-continuation-v1")
        .join(format!("{:040x}", std::process::id()));
    std::fs::create_dir_all(root.parent().ok_or("missing parent")?)?;
    std::fs::create_dir(&root)?;
    let stock = root.join("stock");
    let run = root.join("run");
    std::fs::create_dir(&stock)?;
    std::fs::create_dir(&run)?;
    let binary = stock.join("a_simple_life");
    std::fs::write(&binary, b"controlled test artifact")?;
    let binary = std::fs::canonicalize(binary)?;
    let digest: String = Sha256::digest(b"controlled test artifact")
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let mut args = [
        "--headless",
        "--pattern",
        "random",
        "--width",
        "1728",
        "--height",
        "128",
        "--seed",
        "42",
        "--target-generation",
        "3",
        "--hashlife-memory-mib",
        "32",
        "--export-rle",
        "",
    ]
    .map(str::to_owned);
    args[14] = run.join("result.rle").to_string_lossy().into_owned();
    let checked = cli_benchmark_guard::validate_cli_benchmark(
        &binary,
        &args,
        &checkout,
        &run,
        Some(&digest),
        300_000,
        4 * 1024 * 1024,
    )?;
    assert_eq!(checked.program, binary);
    assert_eq!(checked.args, args);
    assert_eq!(checked.cwd, checkout);
    assert_eq!(checked.output_directory, run);
    assert!(
        cli_benchmark_guard::validate_cli_benchmark(
            &binary,
            &args,
            &checkout,
            &run,
            Some("wrong"),
            300_000,
            4 * 1024 * 1024
        )
        .is_err()
    );
    args[14] = root.join("other.rle").to_string_lossy().into_owned();
    assert!(
        cli_benchmark_guard::validate_cli_benchmark(
            &binary,
            &args,
            &checkout,
            &run,
            Some(&digest),
            300_000,
            4 * 1024 * 1024
        )
        .is_err()
    );
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn short_supervisor_accepts_only_registered_shapes_and_versioned_roles() {
    let target = std::path::Path::new("/tmp/target");
    let prefix = "/tmp/target/short-continuation-v1/0123456789abcdef0123456789abcdef01234567";
    for version in ["short-continuation-v1", "short-continuation-v2"] {
        for role in ["stock", "candidate", "stock-audit", "candidate-audit"] {
            let path = format!(
                "/tmp/target/{version}/0123456789abcdef0123456789abcdef01234567/{role}/a_simple_life"
            );
            assert!(cli_benchmark_guard::versioned_short_path(
                std::path::Path::new(&path),
                target,
            ));
        }
    }
    for path in [
        "/tmp/target/short-continuation-v3/0123456789abcdef0123456789abcdef01234567/candidate/a_simple_life".into(),
        format!("{prefix}/other/a_simple_life"),
        format!("{prefix}/candidate/extra/a_simple_life"),
        format!("{prefix}/candidate/other"),
        "/tmp/target/short-continuation-v1/short/candidate/a_simple_life".into(),
    ] {
        assert!(!cli_benchmark_guard::versioned_short_path(
            std::path::Path::new(&path),
            target
        ));
    }
    let mut args = [
        "--headless",
        "--pattern",
        "random",
        "--width",
        "1728",
        "--height",
        "128",
        "--seed",
        "42",
        "--target-generation",
        "3",
        "--hashlife-memory-mib",
        "32",
        "--export-rle",
        "/tmp/out",
    ]
    .map(str::to_owned);
    assert!(cli_benchmark_guard::short_continuation_grammar(&args));
    for (index, bad) in [
        (4, "1729"),
        (6, "129"),
        (8, "-1"),
        (10, "4"),
        (12, "33"),
        (14, "relative"),
    ] {
        let original = std::mem::replace(&mut args[index], bad.into());
        assert!(!cli_benchmark_guard::short_continuation_grammar(&args));
        args[index] = original;
    }
}
