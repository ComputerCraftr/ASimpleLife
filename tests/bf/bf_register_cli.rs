use a_simple_life::RequiredExt;
use a_simple_life::bf::{
    BfIr, CellSign, CodegenOpts, IoMode, compile_life_register, read_life_register,
};
use a_simple_life::bitgrid::BitGrid;
use a_simple_life::cli::report_error;
use a_simple_life::engine::SimulationSession;
use std::collections::HashSet;
use std::path::Path;
use std::process::{Command, Output};
use std::time::Duration;

#[path = "../../src/test_support/compiled_c/process_core.rs"]
mod process;

fn run_project_cli(
    directory: &Path,
    executable: &str,
    configure: impl FnOnce(&mut Command),
) -> Output {
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = Command::new("/usr/bin/sandbox-exec");
        command.args(["-p", "(version 1) (allow default) (deny process-fork)"]);
        command.arg(executable);
        command
    };
    #[cfg(not(target_os = "macos"))]
    let mut command = Command::new(executable);
    configure(&mut command);
    process::run(
        &mut command,
        directory,
        "bf-register",
        Duration::from_secs(10),
        64 * 1024,
        #[cfg(target_os = "macos")]
        false,
    )
    .or_invariant("bounded physical register subprocess")
}

#[path = "../support/scalar_life.rs"]
mod scalar_life;
use scalar_life::scalar_tick;

#[test]
fn public_emission_evolves_through_life_and_public_decoder_reads_the_byte() {
    let directory = std::env::temp_dir().join(format!("life-register-{}", std::process::id()));
    std::fs::create_dir_all(&directory).or_invariant("temporary fixture directory");
    for (source, expected) in [(".", 0), ("+.", 1), ("++.", 2), ("+++.", 3)] {
        let output = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
            command.args(["--emit-life-register", "--", source]);
        });
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let xrle = String::from_utf8(output.stdout).or_invariant("UTF-8 XRLE");
        assert!(xrle.starts_with("#C asimplelife/bf-life-register/v2"));
        let pattern = a_simple_life::rle::parse_rle(&xrle).or_invariant("public XRLE");
        let initial = BitGrid::from_cells(&pattern.cells);
        assert_eq!(read_life_register(&initial, 0), Ok(None));
        let mut session = SimulationSession::new();
        session
            .try_load_hashlife_state(&initial)
            .or_invariant("public Life loads");
        session
            .advance_hashlife_root(3)
            .or_invariant("public Life evolves");
        let actual = session
            .sample_hashlife_state_region(-20, -20, 190, 30)
            .or_invariant("register viewport");
        let mut scalar: HashSet<_> = pattern.cells.into_iter().collect();
        for _ in 0..3 {
            scalar = scalar_tick(&scalar);
        }
        let expected_board = BitGrid::from_cells(&scalar.iter().copied().collect::<Vec<_>>());
        assert_eq!(actual, expected_board);
        assert_eq!(read_life_register(&actual, 3), Ok(Some(expected)));
        let output_path = directory.join(format!("generation-{expected}.rle"));
        let initial_path = directory.join(format!("initial-{expected}.rle"));
        std::fs::write(&initial_path, xrle).or_invariant("write emitted board");
        let waiting = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
            command.arg("--read-life-register").arg(&initial_path);
        });
        assert!(waiting.status.success());
        assert_eq!(String::from_utf8_lossy(&waiting.stdout).trim(), "waiting");

        let advanced =
            run_project_cli(&directory, env!("CARGO_BIN_EXE_a_simple_life"), |command| {
                command
                    .args(["--headless", "--load"])
                    .arg(&initial_path)
                    .args([
                        "--hashlife-memory-mib",
                        "64",
                        "--target-generation",
                        "3",
                        "--export-rle",
                    ])
                    .arg(&output_path);
            });
        assert!(
            advanced.status.success(),
            "{}",
            String::from_utf8_lossy(&advanced.stderr)
        );
        let actual_text = std::fs::read_to_string(&output_path).or_invariant("evolved XRLE");
        let actual = a_simple_life::rle::parse_rle(&actual_text).or_invariant("parse evolved XRLE");
        assert_eq!(actual.generation, 3);
        assert_eq!(actual.cells.into_iter().collect::<HashSet<_>>(), scalar);
        let decoded = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
            command.arg("--read-life-register").arg(&output_path);
        });
        assert!(
            decoded.status.success(),
            "{}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&decoded.stdout).trim(),
            expected.to_string()
        );
    }
    let refused = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
        command.args(["--emit-life-register", "--", "++++."]);
    });
    assert!(!refused.status.success());
    assert!(refused.stdout.is_empty());
    let too_large = directory.join("oversized.rle");
    std::fs::write(&too_large, vec![b'+'; 16_385]).or_invariant("oversized input");
    for mode in ["--emit-life-register", "--read-life-register"] {
        let rejected = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
            command.arg(mode).arg(&too_large);
        });
        assert!(!rejected.status.success());
        assert!(String::from_utf8_lossy(&rejected.stderr).contains("exceeds 16384 bytes"));
    }
    let expanded = directory.join("expanded.rle");
    std::fs::write(&expanded, "x = 5000, y = 1, rule = B3/S23\n5000o!\n")
        .or_invariant("compressed oversized input");
    let rejected = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
        command.arg("--read-life-register").arg(&expanded);
    });
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("live-cell count exceeds 4096"));
    std::fs::remove_dir_all(directory).or_invariant("remove fixtures");
}

#[test]
fn all_lane_assignments_match_the_scalar_oracle_through_the_ready_pulse() {
    let opts = CodegenOpts {
        io_mode: IoMode::Char,
        cell_bits: 8,
        cell_sign: CellSign::Unsigned,
        input_bits: None,
        output_bits: None,
    };
    let blank = compile_life_register(&[BfIr::Output], opts).or_invariant("empty");
    for mask in 0_u8..8 {
        let mut initial = blank.clone();
        for i in 0_u8..3 {
            if mask & (1 << i) != 0 {
                for offset in [0, 32] {
                    initial.set(offset + 2 + i64::from(i), 1, true);
                }
            }
        }
        let mut scalar: HashSet<_> = initial.live_cells().into_iter().collect();
        for generation in 0..=9 {
            let grid = BitGrid::from_cells(&scalar.iter().copied().collect::<Vec<_>>());
            assert_eq!(
                grid.get(74, -1),
                (3..=5).contains(&generation),
                "mask {mask} generation {generation}"
            );
            if generation < 3 {
                assert_eq!(read_life_register(&grid, generation), Ok(None));
            } else if generation <= 5 {
                let expected = u8::try_from(mask.count_ones()).or_invariant("three inputs");
                assert_eq!(read_life_register(&grid, generation), Ok(Some(expected)));
            } else {
                assert!(read_life_register(&grid, generation).is_err());
            }
            scalar = scalar_tick(&scalar);
        }
    }
}

#[test]
fn persistent_slot_rails_support_both_initial_states_and_repeated_pulses() {
    use a_simple_life::bf::{build_life_slots, read_life_slots};
    for (initial, pulses) in [
        ([false, true], vec![]),
        ([false, true], vec![0]),
        ([true, false], vec![1]),
        ([false, false], vec![0, 1, 0]),
        ([true, false], vec![1, 0, 1, 0]),
    ] {
        let board = build_life_slots(initial, &pulses, 0).or_invariant("physical slots");
        assert_eq!(read_life_slots(&board), Ok(None));
        let mut scalar: HashSet<_> = board.live_cells().into_iter().collect();
        let ready = pulses.len() * 32 + 12;
        for generation in 0..ready {
            let current = BitGrid::from_cells(&scalar.iter().copied().collect::<Vec<_>>());
            assert_eq!(
                read_life_slots(&current),
                Ok(None),
                "early ready at {generation}"
            );
            scalar = scalar_tick(&scalar);
        }
        let at_ready = BitGrid::from_cells(&scalar.iter().copied().collect::<Vec<_>>());
        let mut expected = initial;
        for &slot in &pulses {
            expected[slot] = !expected[slot];
        }
        let readout = read_life_slots(&at_ready)
            .or_invariant("valid dual rails")
            .or_invariant("ready flag");
        assert_eq!(readout.tape, expected);
        assert_eq!(readout.zero, expected.map(|bit| !bit));
        assert_eq!(readout.output, u8::from(expected[0]));
        for _ in 0..100 {
            scalar = scalar_tick(&scalar);
        }
        assert_eq!(
            BitGrid::from_cells(&scalar.into_iter().collect::<Vec<_>>()),
            at_ready
        );
    }
}

#[test]
fn public_two_slot_programs_compute_on_the_emitted_life_board() {
    use a_simple_life::bf::read_life_slots;
    let directory = std::env::temp_dir().join(format!("life-slots-{}", std::process::id()));
    std::fs::create_dir_all(&directory).or_invariant("slot fixtures");
    for (source, value, events) in [
        (".", 0, 0),
        ("+.", 1, 1),
        ("+-.", 0, 2),
        ("+>+.", 1, 2),
        ("+>+<.", 1, 2),
        ("+>+-.", 0, 3),
        ("+>+<-.", 0, 3),
        ("+>+-<.", 1, 3),
    ] {
        let emitted = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
            command.args(["--emit-life-slots", "--", source]);
        });
        assert!(
            emitted.status.success(),
            "{}",
            String::from_utf8_lossy(&emitted.stderr)
        );
        let text = String::from_utf8(emitted.stdout).or_invariant("XRLE");
        assert!(text.starts_with("#C asimplelife/bf-life-slots/v3"));
        let pattern = a_simple_life::rle::parse_rle(&text).or_invariant("source board");
        let initial = BitGrid::from_cells(&pattern.cells);
        assert_eq!(read_life_slots(&initial), Ok(None));
        let source_path = directory.join(format!("input-{events}-{value}.rle"));
        std::fs::write(&source_path, &text).or_invariant("write input board");
        let mut scalar: HashSet<_> = pattern.cells.into_iter().collect();
        let ready = events * 32 + 12;
        for _ in 0..ready {
            scalar = scalar_tick(&scalar);
        }
        let expected = BitGrid::from_cells(&scalar.into_iter().collect::<Vec<_>>());
        let mut session = SimulationSession::new();
        session
            .try_load_hashlife_state(&initial)
            .or_invariant("Life load");
        session
            .advance_hashlife_root(u64::try_from(ready).or_invariant("generation"))
            .or_invariant("Life evolution");
        let actual = session
            .sample_hashlife_state_region(-80, -80, 2800, 100)
            .or_invariant("full physical board");
        assert_eq!(actual, expected);
        let cli_path = directory.join(format!("cli-{events}-{value}.rle"));
        let evolved = run_project_cli(&directory, env!("CARGO_BIN_EXE_a_simple_life"), |command| {
            command
                .arg("--headless")
                .arg("--load")
                .arg(&source_path)
                .arg("--target-generation")
                .arg(ready.to_string())
                .arg("--export-rle")
                .arg(&cli_path);
        });
        assert!(
            evolved.status.success(),
            "{}",
            String::from_utf8_lossy(&evolved.stderr)
        );
        let cli_text = std::fs::read_to_string(&cli_path).or_invariant("read evolved board");
        let cli_pattern = a_simple_life::rle::parse_rle(&cli_text).or_invariant("evolved XRLE");
        assert_eq!(
            cli_pattern.generation,
            u64::try_from(ready).or_invariant("generation")
        );
        assert_eq!(BitGrid::from_cells(&cli_pattern.cells), expected);
        assert_eq!(
            read_life_slots(&actual)
                .or_invariant("settled")
                .or_invariant("ready")
                .output,
            value
        );
        let path = directory.join(format!("out-{events}-{value}.rle"));
        std::fs::write(
            &path,
            a_simple_life::rle::encode(&actual, u64::try_from(ready).or_invariant("generation"))
                .or_invariant("XRLE"),
        )
        .or_invariant("write board");
        let decoded = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
            command.arg("--read-life-slots").arg(&path);
        });
        assert!(
            decoded.status.success(),
            "{}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&decoded.stdout).trim(),
            value.to_string()
        );
    }
    for source in ["++.", "-.", ">-.", ">>.", "+>+<+.", "+[.]", ".,"] {
        let refused = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
            command.args(["--emit-life-slots", "--", source]);
        });
        assert!(!refused.status.success(), "unexpectedly admitted {source}");
    }
    std::fs::remove_dir_all(directory).or_invariant("remove slot fixtures");
}

#[test]
fn public_qftasm_emission_is_bounded_and_rejects_unsupported_options() {
    let directory = std::env::temp_dir().join(format!("bf-qftasm-{}", std::process::id()));
    std::fs::create_dir_all(&directory).or_invariant("temporary fixture directory");
    let emitted = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
        command.args(["--emit-qftasm", "--", ",>++++[<+>-]<."]);
    });
    assert!(emitted.status.success());
    let text = String::from_utf8(emitted.stdout).or_invariant("QFTASM UTF-8");
    assert!(text.contains("MNZ 128 1 5"));
    assert!(text.contains("MNZ 128 65534 0"));
    let rejected = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
        command.args(["--emit-qftasm", "--cell-bits", "16", "--", ",."]);
    });
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("unsigned 8-bit"));
    std::fs::remove_dir_all(directory).or_invariant("temporary fixture cleanup");
}

#[test]
fn qft_probe_uses_centered_sparse_macrocell_coordinates() {
    // A synthetic marker-only readback test, not an evolved CPU.
    fn node(points: &[(u32, u32)], level: u32, wire: &mut Vec<String>) -> usize {
        if points.is_empty() {
            return 0;
        }
        if level == 3 {
            let mut leaf = String::new();
            for y in 0..8 {
                for x in 0..8 {
                    leaf.push(if points.contains(&(x, y)) { '*' } else { '.' });
                }
                leaf.push('$');
            }
            wire.push(leaf);
        } else {
            let side = 1 << (level - 1);
            let mut row = level.to_string();
            for q in 0..4 {
                let child = points
                    .iter()
                    .filter(|&&(x, y)| x / side + 2 * (y / side) == q)
                    .map(|&(x, y)| (x % side, y % side))
                    .collect::<Vec<_>>();
                row.push_str(&format!(" {}", node(&child, level - 1, wire)));
            }
            wire.push(row);
        }
        wire.len()
    }
    let directory = std::env::temp_dir().join(format!("qft-read-{}", std::process::id()));
    std::fs::create_dir_all(&directory).or_invariant("marker directory");
    let file = directory.join("fixture.mc");
    let mut points = Vec::new();
    for (address, word) in [(0, 65535), (3, 254), (4, 2), (5, 1)] {
        for i in 0..16 {
            if word & (0x8000 >> i) == 0 {
                for dx in 0..2 {
                    points.push((
                        (713 + 16 * i + dx) * 2048 + 530,
                        (775 + 16 * address) * 2048 + 104,
                    ));
                }
            }
        }
    }
    let probe = |generation: u64, markers: &[(u32, u32)]| {
        let mut wire = Vec::new();
        node(markers, 23, &mut wire);
        std::fs::write(
            &file,
            format!("[M2]\n#R B3/S23\n#G {generation}\n{}\n", wire.join("\n")),
        )
        .or_invariant("write marker DAG");
        run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |cmd| {
            cmd.arg("--read-qft-ram").arg(&file);
        })
    };
    let read = probe(35328, &points);
    assert!(
        read.status.success(),
        "{}",
        String::from_utf8_lossy(&read.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&read.stdout).trim(),
        "generation=35328 cycles=1 pc=65535 input=254 output=2 ready=1 halted=true"
    );
    let binary = directory.join("fixture.hldb");
    let native_probe = || {
        let converted = run_project_cli(&directory, env!("CARGO_BIN_EXE_a_simple_life"), |cmd| {
            cmd.arg("--headless")
                .arg("--load")
                .arg(&file)
                .arg("--export-binary")
                .arg(&binary);
        });
        assert!(
            converted.status.success(),
            "{}",
            String::from_utf8_lossy(&converted.stderr)
        );
        run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |cmd| {
            cmd.arg("--read-qft-ram").arg(&binary);
        })
    };
    let binary_read = native_probe();
    assert!(
        binary_read.status.success(),
        "{}",
        String::from_utf8_lossy(&binary_read.stderr)
    );
    assert_eq!(binary_read.stdout, read.stdout);
    assert!(!probe(35329, &points).status.success());
    // Toggle only the second member. PC bits start with both markers dead.
    for address in [0, 3, 4, 5] {
        for bit in [0, 7, 15] {
            let mut broken = points.clone();
            let second = (
                (713 + 16 * bit + 1) * 2048 + 530,
                (775 + 16 * address) * 2048 + 104,
            );
            if let Some(index) = broken.iter().position(|point| *point == second) {
                broken.swap_remove(index);
            } else {
                broken.push(second);
            }
            let expected = format!("inconsistent QFT marker pair at address {address}, bit {bit}");
            for rejected in [probe(35328, &broken), native_probe()] {
                assert!(!rejected.status.success());
                assert!(String::from_utf8_lossy(&rejected.stderr).contains(&expected));
                assert!(rejected.stdout.is_empty());
            }
        }
    }
    // Valid paired markers still refuse words outside the bounded register domain.
    for (address, word) in [(3, 256_u16), (4, 256), (5, 2)] {
        let mut invalid = points.clone();
        for bit in 0..16 {
            for dx in 0..2 {
                let marker = (
                    (713 + 16 * bit + dx) * 2048 + 530,
                    (775 + 16 * address) * 2048 + 104,
                );
                invalid.retain(|point| *point != marker);
                if word & (0x8000 >> bit) == 0 {
                    invalid.push(marker);
                }
            }
        }
        for rejected in [probe(35328, &invalid), native_probe()] {
            assert!(!rejected.status.success(), "address {address}, word {word}");
            assert!(
                String::from_utf8_lossy(&rejected.stderr)
                    .contains("invalid byte, READY or halt marker")
            );
            assert!(rejected.stdout.is_empty());
        }
    }
    // Both markers agree, but READY=0 contradicts the halted PC.
    for dx in 0..2 {
        points.push((
            (713 + 16 * 15 + dx) * 2048 + 530,
            (775 + 16 * 5) * 2048 + 104,
        ));
    }
    for rejected in [probe(35328, &points), native_probe()] {
        assert!(!rejected.status.success());
        assert!(
            String::from_utf8_lossy(&rejected.stderr)
                .contains("invalid byte, READY or halt marker")
        );
    }
    let wrong_format = directory.join("wrong.rle");
    std::fs::write(&wrong_format, "x = 1, y = 1, rule = B3/S23\no!\n")
        .or_invariant("write non-QFT input");
    let wrong = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |cmd| {
        cmd.arg("--read-qft-ram").arg(&wrong_format);
    });
    assert!(!wrong.status.success());
    assert!(
        String::from_utf8_lossy(&wrong.stderr).contains("requires a Macrocell or native binary")
    );
    let truncated = directory.join("truncated.mc");
    std::fs::write(&truncated, "[M2]\n#R B3/S23\n4 1 0 0 0\n")
        .or_invariant("write truncated marker DAG");
    let refused = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |cmd| {
        cmd.arg("--read-qft-ram").arg(&truncated);
    });
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("cannot open QFT snapshot"));
    std::fs::remove_dir_all(directory).or_invariant("remove marker DAG");
}

#[test]
fn public_legacy_emitters_refuse_with_supported_migration() {
    let directory = std::env::temp_dir().join(format!("life-retired-{}", std::process::id()));
    std::fs::create_dir_all(&directory).or_invariant("temporary fixture directory");
    for mode in ["--emit-life", "--emit-life-hashlife"] {
        let out = run_project_cli(&directory, env!("CARGO_BIN_EXE_bf_life"), |command| {
            command.args([mode, "--", "+."]);
        });
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(error.contains("retired"));
        assert!(error.contains("--emit-life-slots"));
        assert!(error.contains("--bf-qft"));
    }
    let out = run_project_cli(&directory, env!("CARGO_BIN_EXE_a_simple_life"), |command| {
        command.args(["--headless", "--bf", "+."]);
    });
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--bf-qft"));
    std::fs::remove_dir_all(directory).or_invariant("remove fixtures");
}
