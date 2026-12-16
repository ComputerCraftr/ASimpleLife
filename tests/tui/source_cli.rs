use a_simple_life::RequiredExt;
use std::{fs, process::Command};

#[path = "../support/scalar_life.rs"]
mod scalar_life;

#[path = "../support/gc_macrocell_fixture.rs"]
mod gc_macrocell_fixture;

#[cfg(feature = "future-memory-audit")]
#[test]
fn public_pressure_receipt_is_versioned_and_legacy_remains_separate()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("asimplelife-receipt-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let run = |receipt: bool| {
        Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
            .args([
                "--headless",
                "--pattern",
                "glider",
                "--target-generation",
                "4",
                "--steps",
                "1",
                "--delay-ms",
                "0",
            ])
            .arg("--export-rle")
            .arg(dir.join(if receipt { "typed.rle" } else { "legacy.rle" }))
            .env_remove("ASL_TRACE_HASHLIFE_MEMORY")
            .env_remove("ASL_TRACE_HASHLIFE_RECEIPT")
            .env(
                if receipt {
                    "ASL_TRACE_HASHLIFE_RECEIPT"
                } else {
                    "ASL_TRACE_HASHLIFE_MEMORY"
                },
                "1",
            )
            .output()
    };
    let output = run(true)?;
    assert!(output.status.success());
    let text = std::str::from_utf8(&output.stderr)?;
    let records: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|line| line.strip_prefix("hashlife_receipt "))
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let targets: Vec<_> = records
        .iter()
        .filter(|r| r["kind"] == "snapshot" && r["phase"] == "target")
        .collect();
    let [target] = targets.as_slice() else {
        return Err("expected one target receipt".into());
    };
    assert_eq!(target["version"], 1);
    assert_eq!(target["generation"], 4);
    assert!(target["hard_bytes"].as_u64().is_some());
    assert!(target["authoritative"].as_bool().is_some());
    assert!(
        !text
            .lines()
            .any(|line| line.starts_with("hashlife_memory "))
    );
    let legacy = run(false)?;
    assert!(legacy.status.success());
    let text = std::str::from_utf8(&legacy.stderr)?;
    assert!(
        text.lines()
            .any(|line| line.starts_with("hashlife_memory phase=target "))
    );
    assert!(
        !text
            .lines()
            .any(|line| line.starts_with("hashlife_receipt "))
    );
    assert_eq!(
        fs::read(dir.join("typed.rle"))?,
        fs::read(dir.join("legacy.rle"))?
    );
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn load_files_and_explain_pattern_path_error() {
    let dir = std::env::temp_dir().join(format!("asimplelife-source-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).or_invariant("fixture directory");
    let rle = dir.join("seed.rle");
    let grid = dir.join("seed.grid");
    fs::write(&rle, "#CXRLE Pos=-2,5 Gen=7\nx=2,y=2,rule=B3/S23\n2o$2o!\n")
        .or_invariant("XRLE fixture");
    fs::write(&grid, "# life-grid v1\n-2 5\n-1 5\n-2 6\n-1 6\n").or_invariant("grid fixture");
    let exe = env!("CARGO_BIN_EXE_a_simple_life");
    for (path, generation) in [(&rle, 7), (&grid, 0)] {
        let result = Command::new(exe)
            .arg("--headless")
            .arg("--load")
            .arg(path)
            .args(["--steps", "1", "--delay-ms", "0"])
            .output()
            .or_invariant("load");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(
            String::from_utf8_lossy(&result.stdout)
                .contains(&format!("generation={generation} population=4"))
        );
    }
    let result = Command::new(exe)
        .arg("--headless")
        .arg("--pattern")
        .arg(&rle)
        .args(["--steps", "1", "--delay-ms", "0"])
        .output()
        .or_invariant("invalid pattern");
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("use --load"));
    fs::remove_dir_all(dir).or_invariant("cleanup");
}

#[test]
fn load_golly_macrocell_at_its_world_origin_and_generation() {
    let dir = std::env::temp_dir().join(format!("asimplelife-macrocell-{}", std::process::id()));
    fs::create_dir_all(&dir).or_invariant("Macrocell fixture directory");
    let source = dir.join("golly.mc");
    let xrle = dir.join("readback.rle");
    fs::write(
        &source,
        "[M2] (golly 5.1)\n#R B3/S23\n#G 17\n$$$......*$.......*$.....***$\n4 0 0 1 0\n",
    )
    .or_invariant("original Golly DAG");
    let output = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args(["--headless", "--load"])
        .arg(source)
        .arg("--export-rle")
        .arg(&xrle)
        .output()
        .or_invariant("public Macrocell load");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let exported = fs::read_to_string(xrle).or_invariant("exported cells");
    assert!(exported.starts_with("#CXRLE Pos=-3,4 Gen=17\n"));
    assert!(exported.ends_with("bo$2bo$3o!\n"));
    fs::remove_dir_all(dir).or_invariant("cleanup");
}

#[test]
fn macrocell_export_preserves_center_and_rejects_unaligned_atomically() {
    let dir = std::env::temp_dir().join(format!("asimplelife-macro-export-{}", std::process::id()));
    fs::create_dir_all(&dir).or_invariant("fixture directory");
    let input = dir.join("source.mc");
    let output = dir.join("output.mc");
    let xrle = dir.join("readback.rle");
    fs::write(
        &input,
        "[M2]\n#R B3/S23\n#G 17\n$$$......*$.......*$.....***$\n4 0 0 1 0\n",
    )
    .or_invariant("source");
    let exe = env!("CARGO_BIN_EXE_a_simple_life");
    let result = Command::new(exe)
        .args(["--headless", "--load"])
        .arg(&input)
        .arg("--export-macrocell")
        .arg(&output)
        .output()
        .or_invariant("macro export");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let result = Command::new(exe)
        .args(["--headless", "--load"])
        .arg(&output)
        .arg("--export-rle")
        .arg(&xrle)
        .output()
        .or_invariant("macro reload");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = fs::read_to_string(&xrle).or_invariant("XRLE");
    assert!(text.starts_with("#CXRLE Pos=-3,4 Gen=17\n"));
    assert!(text.ends_with("bo$2bo$3o!\n"));
    fs::write(
        &input,
        "#CXRLE Pos=-3,4 Gen=17\nx=3,y=3,rule=B3/S23\nbob$2bo$3o!\n",
    )
    .or_invariant("unaligned source");
    let previous = fs::read(&output).or_invariant("previous output");
    let result = Command::new(exe)
        .args(["--headless", "--load"])
        .arg(&input)
        .arg("--export-macrocell")
        .arg(&output)
        .output()
        .or_invariant("unaligned export");
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("whole-quadrant padding"));
    assert_eq!(fs::read(&output).or_invariant("unchanged output"), previous);
    fs::remove_dir_all(dir).or_invariant("cleanup");
}

#[test]
fn hashlife_budget_rejects_unaddressable_or_missing_limits() {
    let exe = env!("CARGO_BIN_EXE_a_simple_life");
    for value in [
        None,
        Some("0"),
        Some("-1"),
        Some("0.5"),
        Some("17592186044416"),
        Some("18446744073709551616"),
    ] {
        let mut cli = Command::new(exe);
        cli.args(["--headless", "--steps", "1", "--hashlife-memory-mib"]);
        if let Some(value) = value {
            cli.arg(value);
        }
        let output = cli.output().or_invariant("invalid memory limit");
        assert_eq!(output.status.code(), Some(2), "{value:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("--hashlife-memory-mib"));
    }
}

#[test]
fn hashlife_budget_applies_during_macrocell_import_and_both_advances() {
    let path = std::env::temp_dir().join(format!("asl-limits-{}.mc", std::process::id()));
    fs::write(
        &path,
        "[M2]\n#R B3/S23\n#G 17\n$$$......*$.......*$.....***$\n4 0 0 1 0\n",
    )
    .or_invariant("Macrocell seed");
    let run = |budget: Option<&str>| {
        let mut cli = Command::new(env!("CARGO_BIN_EXE_a_simple_life"));
        cli.args(["--headless", "--load"])
            .arg(&path)
            .args([
                "--steps",
                "2",
                "--target-generation",
                "21",
                "--step-generations",
                "4",
                "--delay-ms",
                "0",
            ])
            .env("ASL_TRACE_HASHLIFE_MEMORY", "1");
        if let Some(limit) = budget {
            cli.args(["--hashlife-memory-mib", limit]);
        }
        cli.output().or_invariant("run with memory limit")
    };
    let baseline = run(None);
    assert!(
        baseline.status.success(),
        "{}",
        String::from_utf8_lossy(&baseline.stderr)
    );
    let large = if usize::BITS > 32 { "4096" } else { "2048" };
    for limit in [None, Some("896"), Some("2048"), Some(large)] {
        let explicit = limit.map(|mib| run(Some(mib)));
        let result = explicit.as_ref().unwrap_or(&baseline);
        let trace = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{trace}");
        assert_eq!(baseline.stdout, result.stdout);
        assert!(String::from_utf8_lossy(&result.stdout).contains("generation=25 population=5"));
        #[cfg(feature = "future-memory-audit")]
        {
            let mib = limit
                .unwrap_or("2048")
                .parse::<u64>()
                .or_invariant("test limit");
            let bytes = mib * 1024 * 1024;
            for (phase, tick) in [("loaded", 17), ("target", 21), ("advance", 25)] {
                assert!(
                    trace
                        .lines()
                        .any(|s| s.contains(&format!("phase={phase} generation={tick} "))
                            && s.contains(&format!(
                                "hard_bytes={bytes} soft_bytes={} ",
                                bytes * 1600 / 2048
                            ))),
                    "{trace}"
                );
            }
        }
    }
    let soup = a_simple_life::generators::random_soup(512, 512, 37, 41);
    gc_macrocell_fixture::write_macrocell(&soup, 512, path.to_str().or_invariant("fixture path"))
        .or_invariant("soup fixture");
    let load = |mib: &str| {
        Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
            .args(["--headless", "--load"])
            .arg(&path)
            .args([
                "--steps",
                "1",
                "--delay-ms",
                "0",
                "--hashlife-memory-mib",
                mib,
            ])
            .env("ASL_TRACE_HASHLIFE_MEMORY", "1")
            .output()
            .or_invariant("load soup with a fixed limit")
    };
    let allowed = load("896");
    assert!(
        allowed.status.success(),
        "{}",
        String::from_utf8_lossy(&allowed.stderr)
    );
    assert!(
        String::from_utf8_lossy(&allowed.stdout)
            .contains(&format!("generation=0 population={} ", soup.population()))
    );
    let refused = load("1");
    let err = String::from_utf8_lossy(&refused.stderr);
    assert_eq!(refused.status.code(), Some(1), "{err}");
    assert!(
        err.contains("failed to load") && !err.contains("phase=loaded"),
        "{err}"
    );
    fs::remove_file(path).or_invariant("remove fixture");
}

#[test]
fn compressed_round_trip_preserves_more_than_the_text_cell_limit() {
    let dir = std::env::temp_dir().join(format!("asl-shared-{}", std::process::id()));
    fs::create_dir_all(&dir).or_invariant("shared DAG directory");
    let source = dir.join("shared.mc");
    let first = dir.join("first.hldb");
    let exported = dir.join("exported.mc");
    let second = dir.join("second.hldb");
    // Five asymmetric cells per tile, shared through eleven parent levels.
    let mut wire = String::from("[M2]\n#R B3/S23\n#G 17\n.*$..*$***$\n");
    for level in 4..=14 {
        let child = level - 3;
        wire.push_str(&format!("{level} {child} {child} {child} {child}\n"));
    }
    fs::write(&source, wire).or_invariant("shared DAG");
    for (input, flag, output) in [
        (&source, "--export-binary", &first),
        (&first, "--export-macrocell", &exported),
        (&exported, "--export-binary", &second),
    ] {
        let run = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
            .args(["--headless", "--load"])
            .arg(input)
            .arg(flag)
            .arg(output)
            .output()
            .or_invariant("compressed round trip");
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(fs::metadata(output).or_invariant("compressed output").len() < 4096);
    }
    assert_eq!(
        fs::read(first).or_invariant("original"),
        fs::read(&second).or_invariant("restored")
    );
    let check = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args(["--headless", "--load"])
        .arg(second)
        .args(["--steps", "1", "--delay-ms", "0"])
        .output()
        .or_invariant("verify population");
    assert!(check.status.success());
    assert!(String::from_utf8_lossy(&check.stdout).contains("generation=17 population=20971520 "));
    fs::remove_dir_all(dir).or_invariant("cleanup");
}

#[test]
fn hashlife_default_memory_ceiling_is_two_gib() {
    let limits = a_simple_life::hashlife::HashLifeLimits::default();
    assert_eq!(limits.hard_memory_bytes, 2 * 1024 * 1024 * 1024);
    assert_eq!(limits.soft_memory_bytes, 1600 * 1024 * 1024);

    let help = std::process::Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .arg("--help")
        .output()
        .or_invariant("CLI help");
    assert!(help.status.success());
    assert!(
        String::from_utf8_lossy(&help.stdout).lines().any(|line| {
            line.contains("--hashlife-memory-mib") && line.contains("(default 2048)")
        })
    );
}

#[cfg(feature = "future-memory-audit")]
#[test]
fn audited_constraint_switch_is_public_and_preserves_the_full_board() {
    let dir = std::env::temp_dir().join(format!("asl-constraint-audit-{}", std::process::id()));
    fs::create_dir_all(&dir).or_invariant("fixture directory");
    let input = dir.join("source.mc");
    let grid = a_simple_life::generators::random_soup(32, 32, 37, 0x5341_5421);
    gc_macrocell_fixture::write_macrocell(&grid, 32, input.to_str().or_invariant("fixture path"))
        .or_invariant("fixture macrocell");
    let execute = |enabled: bool| {
        let out = dir.join(if enabled { "on.rle" } else { "off.rle" });
        let result = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
            .args(["--headless", "--load"])
            .arg(&input)
            .args(["--target-generation", "16", "--export-rle"])
            .arg(&out)
            .env("ASL_TRACE_HASHLIFE_MEMORY", "1")
            .env(
                "ASL_AUDIT_CONSTRAINT_SEPARATOR",
                if enabled { "1" } else { "0" },
            )
            .output()
            .or_invariant("run audited headless session");
        let trace = String::from_utf8_lossy(&result.stderr).into_owned();
        assert!(result.status.success(), "{trace}");
        for prefix in [
            "hashlife_presence_levels phase=target ",
            "hashlife_cache_work phase=target ",
            "hashlife_join_work phase=target ",
            "hashlife_kernel_work phase=target ",
            "hashlife_gc_work phase=target ",
        ] {
            assert!(
                trace.lines().any(|line| line.starts_with(prefix)),
                "{trace}"
            );
        }
        let line = trace
            .lines()
            .find(|line| line.starts_with("hashlife_constraint phase=target "))
            .or_invariant("target constraint trace")
            .to_string();
        (fs::read(out).or_invariant("exported board"), line)
    };
    let (baseline, off) = execute(false);
    let (enabled, on) = execute(true);
    assert_eq!(baseline, enabled);
    // Golly M2 places the top-left of the 32-cell square at (-16, -15).
    let mut oracle = grid
        .live_cells()
        .into_iter()
        .map(|(x, y)| (x - 16, y - 15))
        .collect();
    for _ in 0..16 {
        oracle = scalar_life::scalar_tick(&oracle);
    }
    let board =
        a_simple_life::rle::parse_rle(std::str::from_utf8(&enabled).or_invariant("XRLE text"))
            .or_invariant("complete board");
    assert_eq!(board.generation, 16);
    assert_eq!(
        board
            .cells
            .into_iter()
            .collect::<std::collections::HashSet<_>>(),
        oracle
    );
    assert!(off.contains(" enabled=false "), "{off}");
    assert!(on.contains(" enabled=true "), "{on}");
    let attempts = on
        .split_whitespace()
        .find_map(|part| part.strip_prefix("attempts="))
        .or_invariant("attempt counter")
        .parse::<usize>()
        .or_invariant("valid counter");
    let deep = on
        .split_whitespace()
        .find_map(|part| part.strip_prefix("deep_attempts="))
        .or_invariant("deep attempt counter")
        .parse::<usize>()
        .or_invariant("valid deep counter");
    assert!(
        attempts + deep > 0,
        "constraint path must actually run: {on}"
    );
    fs::remove_dir_all(dir).or_invariant("cleanup");
}

#[test]
fn fixed_macrocell_frames_distinguish_touching_and_separated_seams() -> Result<(), String> {
    use a_simple_life::{bitgrid::BitGrid, hashlife::HashLifeSession};
    use std::collections::HashSet;
    let path = std::env::temp_dir().join(format!("asl-framed-seam-{}.mc", std::process::id()));
    let mut session = HashLifeSession::new();
    for rotation in 0..4 {
        for reflect in [false, true] {
            for (start, population) in [(6, 3), (0, 0)] {
                // The two west cells have the same orbit in both parents.
                // Only one placement touches the single east cell.
                let cells = [start, start + 1, 8].map(|x| {
                    let (mut x, mut y) = (if reflect { 15 - x } else { x }, 6);
                    for _ in 0..rotation {
                        (x, y) = (15 - y, x);
                    }
                    (x, y)
                });
                let input = BitGrid::from_cells(&cells);
                gc_macrocell_fixture::write_macrocell(
                    &input,
                    16,
                    path.to_str().ok_or("fixture path")?,
                )
                .map_err(|e| e.to_string())?;
                session
                    .load_macrocell_reader(fs::File::open(&path).map_err(|e| e.to_string())?)
                    .map_err(|e| format!("{e:?}"))?;
                let world = cells.map(|(x, y)| (x - 8, y - 7)).into_iter().collect();
                let expected = scalar_life::scalar_tick(&world);
                assert_eq!(expected.len(), population);
                session.advance_root(1).map_err(|e| format!("{e:?}"))?;
                let grid = session.sample_grid().map_err(|e| format!("{e:?}"))?;
                assert_eq!(
                    grid.live_cells().into_iter().collect::<HashSet<_>>(),
                    expected
                );
            }
        }
    }
    fs::remove_file(path).map_err(|e| e.to_string())
}

#[test]
fn headless_terminal_failures_return_an_error() -> Result<(), Box<dyn std::error::Error>> {
    let exe = env!("CARGO_BIN_EXE_a_simple_life");
    let args = [
        "--headless",
        "--pattern",
        "block",
        "--steps",
        "1",
        "--delay-ms",
        "0",
    ];
    let normal = Command::new(exe).args(args).output()?;
    assert!(normal.status.success());
    assert!(normal.stdout.ends_with(b"\x1b[?25h\n"));
    let oversized = Command::new(exe)
        .args(args)
        .env("COLUMNS", "999999999")
        .output()?;
    assert_eq!(oversized.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&oversized.stderr).contains("viewport too large"));
    for options in [&args[..], &["--help"][..]] {
        let (reader, writer) = std::io::pipe()?;
        drop(reader);
        let failed = Command::new(exe).args(options).stdout(writer).output()?;
        assert_eq!(failed.status.code(), Some(1));
        assert!(!failed.stderr.is_empty());
        assert!(!String::from_utf8_lossy(&failed.stderr).contains("panicked"));
    }
    Ok(())
}

#[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
#[test]
fn headless_small_grid_routes_exactly_and_preserves_nonzero_generation()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("asl-cli-bounded-small-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let input = dir.join("input.rle");
    let output = dir.join("output.hldb");
    fs::write(
        &input,
        "#CXRLE Pos=-3,4 Gen=0\nx = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n",
    )?;
    let result = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args(["--headless", "--load"])
        .arg(&input)
        .args([
            "--hashlife-memory-mib",
            "32",
            "--target-generation",
            "2",
            "--export-binary",
        ])
        .arg(&output)
        .env("ASL_TRACE_HASHLIFE_RECEIPT", "1")
        .output()?;
    let trace = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{trace}");
    assert!(
        trace.contains("\"kind\":\"bounded_loader_small_exact\""),
        "{trace}"
    );
    assert!(
        !trace.contains("\"kind\":\"bounded_loader_started\""),
        "{trace}"
    );
    let initial = [(-2, 4), (-1, 5), (-3, 6), (-2, 6), (-1, 6)]
        .into_iter()
        .collect();
    let expected = scalar_life::scalar_tick(&scalar_life::scalar_tick(&initial));
    let mut session = a_simple_life::hashlife::HashLifeSession::new();
    session
        .load_binary_snapshot_reader(fs::File::open(&output)?)
        .map_err(|error| format!("binary snapshot reload: {error:?}"))?;
    assert_eq!(session.generation(), 2);
    for y in 0..11 {
        for x in -7..4 {
            assert_eq!(
                session.sample_cell(x, y),
                Some(expected.contains(&(x, y))),
                "at {x},{y}"
            );
        }
    }
    fs::write(
        &input,
        "#CXRLE Pos=-3,4 Gen=17\nx = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n",
    )?;
    let legacy = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args(["--headless", "--load"])
        .arg(&input)
        .arg("--export-binary")
        .arg(&output)
        .env("ASL_TRACE_HASHLIFE_RECEIPT", "1")
        .output()?;
    let trace = String::from_utf8_lossy(&legacy.stderr);
    assert!(legacy.status.success(), "{trace}");
    assert!(
        !trace.contains("\"kind\":\"bounded_loader_started\""),
        "{trace}"
    );
    let mut session = a_simple_life::hashlife::HashLifeSession::new();
    session
        .load_binary_snapshot_reader(fs::File::open(&output)?)
        .map_err(|error| format!("binary snapshot reload: {error:?}"))?;
    assert_eq!(session.generation(), 17);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
#[test]
fn headless_loader_refusal_preserves_existing_output_without_replay()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("asl-cli-bounded-refusal-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let input = dir.join("input.grid");
    let output = dir.join("output.hldb");
    let grid = a_simple_life::generators::random_soup(512, 512, 37, 0x9ac1);
    let mut file = fs::File::create(&input)?;
    a_simple_life::persistence::serialize_life_grid_to_writer(&grid, &mut file)?;
    drop(file);
    fs::write(&output, b"existing output")?;
    let original_input = fs::read(&input)?;
    let result = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args(["--headless", "--load"])
        .arg(&input)
        .args([
            "--hashlife-memory-mib",
            "1",
            "--target-generation",
            "1",
            "--export-binary",
        ])
        .arg(&output)
        .env("ASL_TRACE_HASHLIFE_RECEIPT", "1")
        .output()?;
    let trace = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success(), "{trace}");
    assert!(
        trace.contains("\"kind\":\"bounded_loader_started\""),
        "{trace}"
    );
    assert!(
        trace.contains("\"kind\":\"bounded_loader_refused\""),
        "{trace}"
    );
    assert!(
        !trace.contains("\"kind\":\"bounded_loader_fallback\""),
        "{trace}"
    );
    assert_eq!(fs::read(output)?, b"existing output");
    assert_eq!(fs::read(input)?, original_input);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
#[ignore = "non-release exhaustive sweep: compare every cell over two 32 MiB pressure ticks"]
fn headless_edited_pressure_grid_matches_two_scalar_ticks_and_snapshot()
-> Result<(), Box<dyn std::error::Error>> {
    let side = 1728_i64;
    let mut expected =
        a_simple_life::generators::random_soup(side, side, 37, 0xc487_03ab_952e_61fd);
    for i in 0_u64..4096 {
        let x = (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) % side.cast_unsigned()).cast_signed();
        let y =
            ((i.wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 17) % side.cast_unsigned()).cast_signed();
        expected.set(x, y, !expected.get(x, y));
    }
    let dir = std::env::temp_dir().join(format!("asl-cli-bounded-pressure-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let input = dir.join("source.grid");
    let output = dir.join("result.hldb");
    let mut file = fs::File::create(&input)?;
    a_simple_life::persistence::serialize_life_grid_to_writer(&expected, &mut file)?;
    drop(file);
    let result = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args(["--headless", "--load"])
        .arg(&input)
        .args([
            "--hashlife-memory-mib",
            "32",
            "--target-generation",
            "2",
            "--export-binary",
        ])
        .arg(&output)
        .env("ASL_TRACE_HASHLIFE_RECEIPT", "1")
        .env("ASL_AUDIT_HEADLESS_ADVANCE", "1")
        .output()?;
    let trace = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{trace}");
    #[cfg(feature = "future-memory-audit")]
    {
        let records: Vec<serde_json::Value> = trace
            .lines()
            .filter_map(|line| line.strip_prefix("hashlife_receipt "))
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let loader_events: Vec<_> = records
            .iter()
            .filter_map(|r| r["kind"].as_str())
            .filter(|kind| kind.starts_with("bounded_loader_") && *kind != "bounded_loader_growth")
            .collect();
        assert_eq!(
            loader_events,
            ["bounded_loader_started", "bounded_loader_complete"],
            "{trace}"
        );
        let mut audits = records.iter().filter(|r| r["kind"] == "advance_allocator");
        let audit = audits.next().ok_or("missing allocator receipt")?;
        assert!(audits.next().is_none());
        println!("public_cli_allocator_receipt={audit}");
        assert_eq!(audit["valid"], true);
        for field in ["alloc", "alloc_zeroed", "realloc"] {
            assert_eq!(audit[field], 0, "{audit}");
        }
        let target = records
            .iter()
            .find(|record| record["kind"] == "snapshot" && record["phase"] == "target")
            .ok_or("missing target receipt")?;
        assert_eq!(target["generation"], 2);
        assert_eq!(target["hard_bytes"], 32 * 1024 * 1024);
        assert!(
            target["sampled_peak_bytes"]
                .as_u64()
                .is_some_and(|bytes| bytes <= 32 * 1024 * 1024)
        );
        let loaded = records
            .iter()
            .find(|r| r["kind"] == "snapshot" && r["phase"] == "loaded")
            .ok_or("missing loaded receipt")?;
        let mut windows = records.iter().filter(|r| r["kind"] == "advance_window");
        let window = windows.next().ok_or("missing advance window")?;
        assert!(windows.next().is_none());
        println!("public_cli_window={window} loaded={loaded} target={target}");
        assert_eq!(loaded["hard_bytes"], target["hard_bytes"]);
        assert_eq!(loaded["generation"], 0);
        assert!(
            target["reclaimed_slot_reuses"]
                .as_u64()
                .ok_or("missing final reuses")?
                > loaded["reclaimed_slot_reuses"]
                    .as_u64()
                    .ok_or("missing initial reuses")?
        );
        assert!(
            window["gc_max_units"]
                .as_u64()
                .is_some_and(|units| (1..=4096).contains(&units))
        );
        assert!(window["shape_reuses"].as_u64().is_some_and(|n| n > 0));
        for field in ["sync_fallbacks", "join_restarts", "mark_restarts"] {
            assert_eq!(window[field], 0, "{field}: {window}");
        }
        for field in [
            "node_slots_marked_free",
            "node_slots_reused",
            "shape_rows_published",
            "shape_rows_reused",
            "node_tombstones_cleared",
        ] {
            assert!(
                window[field].as_u64().is_some_and(|count| count > 0),
                "{field}: {window}"
            );
        }
        assert!(
            window["shape_tombstones_cleared"]
                .as_u64()
                .is_some_and(|count| count > 0),
            "shape_tombstones_cleared: {window}"
        );
        assert_eq!(window["ordinary_polls"], 0);
        assert!(window["stream_polls"].as_u64().is_some_and(|n| n > 0));
        for field in ["staging_peak", "engine_scoped_peak"] {
            assert!(
                window[field]
                    .as_u64()
                    .is_some_and(|n| (1..=32 * 1024 * 1024).contains(&n)),
                "{field} {window}"
            );
        }
    }
    for generation in 1..=2 {
        let mut next = a_simple_life::bitgrid::BitGrid::empty();
        for y in -generation..side + generation {
            for x in -generation..side + generation {
                let mut neighbors = 0_u8;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx != 0 || dy != 0 {
                            neighbors += u8::from(expected.get(x + dx, y + dy));
                        }
                    }
                }
                if neighbors == 3 || (neighbors == 2 && expected.get(x, y)) {
                    next.set(x, y, true);
                }
            }
        }
        expected = next;
    }
    let mut session = a_simple_life::hashlife::HashLifeSession::new();
    session
        .load_binary_snapshot_reader(fs::File::open(&output)?)
        .map_err(|error| format!("binary snapshot reload: {error:?}"))?;
    assert_eq!(session.generation(), 2);
    let actual = session
        .extract_grid(
            a_simple_life::hashlife::GridExtractionPolicy::FullGridIfUnder {
                max_population: 3_000_000,
                max_chunks: 100_000,
                max_bounds_span: 10_000,
            },
        )
        .map_err(|error| format!("extract snapshot: {error:?}"))?;
    assert_eq!(actual, expected);

    fs::remove_dir_all(dir)?;
    Ok(())
}
