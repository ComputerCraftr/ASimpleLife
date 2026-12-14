use a_simple_life::RequiredExt;
use std::{fs, process::Command};

#[test]
fn legacy_cli_round_trips_and_keeps_destination_on_failure() {
    let directory = std::env::temp_dir().join(format!("asl-legacy-cli-{}", std::process::id()));
    fs::create_dir_all(&directory).or_invariant("create fixtures");
    let input = directory.join("input.cells");
    let output = directory.join("output.lif");
    fs::write(&input, "\n!Name: offset\n.O\n\nO.\n").or_invariant("write input");
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
            .args(args)
            .output()
            .or_invariant("run CLI")
    };
    let input_name = input.to_str().or_invariant("input path");
    let output_name = output.to_str().or_invariant("output path");
    let result = run(&["--load", input_name, "--export-life106", output_name]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        fs::read_to_string(&output).or_invariant("read output"),
        "#Life 1.06\n1 0\n0 2\n"
    );
    let result = run(&[
        "--load",
        output_name,
        "--target-generation",
        "1",
        "--export-plaintext",
        input_name,
    ]);
    assert!(!result.status.success());
    assert_eq!(
        fs::read_to_string(&input).or_invariant("unchanged source"),
        "\n!Name: offset\n.O\n\nO.\n"
    );
    fs::write(&input, "\n#Life 1.06\n-3 4\n9 -5\n").or_invariant("write coordinate pattern");
    let result = run(&["--load", input_name, "--export-life106", output_name]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let restored = a_simple_life::persistence::deserialize_grid(
        &fs::read_to_string(&output).or_invariant("read coordinates"),
    )
    .or_invariant("parse coordinates");
    assert!(restored.get(-3, 4));
    assert!(restored.get(9, -5));
    let previous = fs::read(&output).or_invariant("existing destination");
    fs::write(
        &input,
        "#Life 1.06\n-9223372036854775808 0\n9223372036854775807 0\n",
    )
    .or_invariant("write extreme coordinates");
    let result = run(&["--load", input_name, "--export-life106", output_name]);
    assert!(!result.status.success());
    assert_eq!(
        fs::read(&output).or_invariant("destination unchanged"),
        previous
    );
    fs::remove_dir_all(directory).or_invariant("remove fixtures");
}

#[test]
fn golly_independent_legacy_readback_when_available() {
    let Some(golly) = std::env::var_os("ASL_GOLLY") else {
        return;
    };
    let directory = std::env::temp_dir().join(format!("asl-legacy-golly-{}", std::process::id()));
    fs::create_dir_all(&directory).or_invariant("create fixtures");
    let input = directory.join("input.cells");
    fs::write(&input, "!Name: offset\n.\n.\n...O\n....\n.OO.\n").or_invariant("fixture");
    for (flag, suffix) in [("--export-life106", "lif"), ("--export-plaintext", "cells")] {
        let output = directory.join(format!("export.{suffix}"));
        let macrocell = directory.join(format!("readback-{suffix}.mc"));
        let result = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
            .arg("--load")
            .arg(&input)
            .arg(flag)
            .arg(&output)
            .output()
            .or_invariant("export legacy");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let result = Command::new(&golly)
            .args(["-h", "-m", "0", "-M", "0", "-o"])
            .arg(&macrocell)
            .arg(&output)
            .output()
            .or_invariant("Golly readback");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let mut session = a_simple_life::hashlife::HashLifeSession::new();
        session
            .load_macrocell_reader(fs::File::open(&macrocell).or_invariant("open Golly output"))
            .or_invariant("load Golly output");
        assert_eq!(session.sample_cell(3, 2), Some(true));
        assert_eq!(session.sample_cell(1, 4), Some(true));
        assert_eq!(session.sample_cell(2, 4), Some(true));
        assert_eq!(
            session.population_count(),
            Some(a_simple_life::hashlife::PopulationCount::Exact(3))
        );
    }
    let negative = directory.join("negative.lif");
    let exported = directory.join("negative-export.lif");
    let readback = directory.join("negative-readback.mc");
    fs::write(&negative, "#Life 1.06\n-3 4\n9 -5\n").or_invariant("negative fixture");
    let result = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .arg("--load")
        .arg(&negative)
        .arg("--export-life106")
        .arg(&exported)
        .output()
        .or_invariant("export negative Life");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let result = Command::new(&golly)
        .args(["-h", "-m", "0", "-M", "0", "-o"])
        .arg(&readback)
        .arg(&exported)
        .output()
        .or_invariant("Golly negative readback");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mut session = a_simple_life::hashlife::HashLifeSession::new();
    session
        .load_macrocell_reader(fs::File::open(&readback).or_invariant("open Golly negative output"))
        .or_invariant("load Golly negative output");
    assert_eq!(session.sample_cell(-3, 4), Some(true));
    assert_eq!(session.sample_cell(9, -5), Some(true));
    assert_eq!(
        session.population_count(),
        Some(a_simple_life::hashlife::PopulationCount::Exact(2))
    );
    fs::remove_dir_all(directory).or_invariant("remove fixtures");
}
