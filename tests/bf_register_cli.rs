use a_simple_life::RequiredExt;
use a_simple_life::bf::{
    BfIr, CellSign, CodegenOpts, IoMode, compile_life_register, read_life_register,
};
use a_simple_life::bitgrid::BitGrid;
use a_simple_life::engine::SimulationSession;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::{Command, Output};
use std::time::Duration;

#[path = "../src/test_support/compiled_c/process_core.rs"]
mod process;

fn run_register_cli(directory: &Path, configure: impl FnOnce(&mut Command)) -> Output {
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = Command::new("/usr/bin/sandbox-exec");
        command.args(["-p", "(version 1) (allow default) (deny process-fork)"]);
        command.arg(env!("CARGO_BIN_EXE_bf_life"));
        command
    };
    #[cfg(not(target_os = "macos"))]
    let mut command = Command::new(env!("CARGO_BIN_EXE_bf_life"));
    configure(&mut command);
    process::run(
        &mut command,
        directory,
        "bf-register",
        Duration::from_secs(10),
        64 * 1024,
    )
    .or_invariant("bounded physical register subprocess")
}

fn scalar_tick(cells: &HashSet<(i64, i64)>) -> HashSet<(i64, i64)> {
    let mut neighbors = HashMap::new();
    for &(x, y) in cells {
        for dx in -1..=1 {
            for dy in -1..=1 {
                if dx != 0 || dy != 0 {
                    *neighbors.entry((x + dx, y + dy)).or_insert(0_u8) += 1;
                }
            }
        }
    }
    neighbors
        .into_iter()
        .filter_map(|(cell, count)| {
            (count == 3 || count == 2 && cells.contains(&cell)).then_some(cell)
        })
        .collect()
}

#[test]
fn public_emission_evolves_through_life_and_public_decoder_reads_the_byte() {
    let directory = std::env::temp_dir().join(format!("life-register-{}", std::process::id()));
    std::fs::create_dir_all(&directory).or_invariant("temporary fixture directory");
    for (source, expected) in [(".", 0), ("+.", 1), ("++.", 2), ("+++.", 3)] {
        let output = run_register_cli(&directory, |command| {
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
        let expected_board = BitGrid::from_cells(&scalar.into_iter().collect::<Vec<_>>());
        assert_eq!(actual, expected_board);
        assert_eq!(read_life_register(&actual, 3), Ok(Some(expected)));
        let output_path = directory.join(format!("generation-{expected}.rle"));
        std::fs::write(
            &output_path,
            a_simple_life::rle::encode(&actual, 3).or_invariant("XRLE"),
        )
        .or_invariant("save evolved state");
        let decoded = run_register_cli(&directory, |command| {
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
    let refused = run_register_cli(&directory, |command| {
        command.args(["--emit-life-register", "--", "++++."]);
    });
    assert!(!refused.status.success());
    assert!(refused.stdout.is_empty());
    let too_large = directory.join("oversized.rle");
    std::fs::write(&too_large, vec![b'+'; 16_385]).or_invariant("oversized input");
    for mode in ["--emit-life-register", "--read-life-register"] {
        let rejected = run_register_cli(&directory, |command| {
            command.arg(mode).arg(&too_large);
        });
        assert!(!rejected.status.success());
        assert!(String::from_utf8_lossy(&rejected.stderr).contains("exceeds 16384 bytes"));
    }
    let expanded = directory.join("expanded.rle");
    std::fs::write(&expanded, "x = 5000, y = 1, rule = B3/S23\n5000o!\n")
        .or_invariant("compressed oversized input");
    let rejected = run_register_cli(&directory, |command| {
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
