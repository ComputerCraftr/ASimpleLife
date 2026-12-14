use super::{BitGrid, Cursor, HashLifeEngine, HashLifeSession, RequiredExt};

// Opt-in comparison; measures actual text DAG and binary DAG codecs, not RLE.
#[test]
#[ignore = "non-release benchmark: repeated paired measurements of binary and text DAG codecs"]
fn binary_benchmark_against_text_dag() {
    for family in ["uniform", "shared", "dense", "sparse"] {
        let mut measurements = Vec::new();
        for iteration in 0..8 {
            for binary in if iteration % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let mut engine = HashLifeEngine::default();
                engine.begin_allocation_transaction(
                    super::super::super::session_types::DEFAULT_HARD_MEMORY_BYTES,
                );
                let (root, x, y) = match family {
                    "uniform" => {
                        let mut root = engine.intern_leaf(true);
                        for _ in 0..32 {
                            root = engine.join(root, root, root, root);
                        }
                        (root, 0, 0)
                    }
                    "shared" => {
                        let live = engine.intern_leaf(true);
                        let dead = engine.intern_leaf(false);
                        let mut root = engine.join(live, dead, dead, dead);
                        for _ in 0..20 {
                            root = engine.join(root, root, root, root);
                        }
                        (root, 0, 0)
                    }
                    _ => {
                        let cells: Vec<_> = if family == "dense" {
                            (0..128_i64)
                                .flat_map(|y| {
                                    (0..128_i64)
                                        .filter(move |x| (x * 13 + y * 17) % 7 < 3)
                                        .map(move |x| (x, y))
                                })
                                .collect()
                        } else {
                            vec![(-1_000_000, -2), (1_000_000, 4), (-4, -3), (-3, -3)]
                        };
                        engine
                            .try_embed_grid_state(&BitGrid::from_cells(&cells))
                            .or_invariant("benchmark fixture")
                    }
                };
                engine.allocation_lifetime = Default::default();
                let mut bytes = Vec::new();
                let started = std::time::Instant::now();
                if binary {
                    engine
                        .write_binary_snapshot(root, x, y, 37, &mut bytes)
                        .or_invariant("binary benchmark write");
                } else {
                    crate::hashlife::snapshot::write_legacy_snapshot_fixture(
                        &mut engine,
                        root,
                        x,
                        y,
                        37,
                        &mut bytes,
                    )
                    .or_invariant("text benchmark write");
                }
                let write_ns = started.elapsed().as_nanos();
                let peak = engine.sample_allocation_lifetime().scoped_total_peak_bytes;
                let mut session = HashLifeSession::new();
                let started = std::time::Instant::now();
                if binary {
                    session
                        .load_binary_snapshot_reader(Cursor::new(&bytes))
                        .or_invariant("binary benchmark read");
                } else {
                    session
                        .load_snapshot_reader(Cursor::new(&bytes))
                        .or_invariant("text benchmark read");
                }
                let read_ns = started.elapsed().as_nanos();
                assert_eq!(session.generation(), 37);
                if iteration > 0 {
                    measurements.push((
                        binary,
                        bytes.len(),
                        write_ns,
                        read_ns,
                        peak,
                        session.allocated_bytes(),
                    ));
                }
            }
        }
        for binary in [false, true] {
            let mut values: Vec<_> = measurements
                .iter()
                .filter(|v| v.0 == binary)
                .copied()
                .collect();
            values.sort_by_key(|v| v.2);
            let write = values[3].2;
            values.sort_by_key(|v| v.3);
            let read = values[3].3;
            let v = values[0];
            let peak = values
                .iter()
                .map(|value| value.4)
                .max()
                .or_invariant("benchmark samples");
            eprintln!(
                "family={family} format={} bytes={} median_write_ns={write} median_read_ns={read} scoped_peak={} retained_read={} output_buffer_not_accounted=true",
                if binary { "binary" } else { "text" },
                v.1,
                peak,
                v.5
            );
        }
    }
}
