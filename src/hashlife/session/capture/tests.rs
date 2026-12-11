use super::*;
use crate::bitgrid::BitGrid;
use crate::hashlife::GridExtractionPolicy;

fn limits() -> CaptureLimits {
    CaptureLimits {
        residency: Duration::from_secs(5),
        ..CaptureLimits::default()
    }
}
fn extract(session: &mut HashLifeSession) -> BitGrid {
    session
        .extract_grid(GridExtractionPolicy::FullGridIfUnder {
            max_population: 1000,
            max_chunks: 1000,
            max_bounds_span: 10000,
        })
        .or_invariant("bounded captured state")
}

#[test]
fn owned_capture_preserves_exact_occurrence_and_survives_source_mutation() {
    let grid = BitGrid::from_cells(&[
        (-17, 12),
        (-16, 12),
        (-15, 12),
        (105, -27),
        (105, -26),
        (106, -27),
        (106, -26),
    ]);
    let mut source = HashLifeSession::new();
    source.try_load_grid(&grid).or_invariant("source");
    let cancelled = AtomicBool::new(false);
    let capture = source
        .capture_analysis(None, limits(), &cancelled)
        .or_invariant("capture");
    source
        .advance_root(5)
        .or_invariant("advance source independently");
    source.unload();
    let mut independent = capture
        .into_analysis_session(128 * 1024 * 1024, &cancelled)
        .or_invariant("independent session");
    assert_eq!(
        extract(&mut independent),
        grid,
        "capture changed world orientation, coordinates, or cells"
    );
}

#[test]
fn exact_crop_has_dead_infinite_exterior_not_wrapped_or_clipped_evolution() {
    let mut source = HashLifeSession::new();
    source
        .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (2, 0), (3, 0)]))
        .or_invariant("source");
    let cancelled = AtomicBool::new(false);
    let capture = source
        .capture_analysis(Some((0, 0, 2, 0)), limits(), &cancelled)
        .or_invariant("exact crop");
    let mut independent = capture
        .into_analysis_session(128 * 1024 * 1024, &cancelled)
        .or_invariant("independent crop");
    assert_eq!(
        extract(&mut independent),
        BitGrid::from_cells(&[(0, 0), (1, 0), (2, 0)])
    );
    independent.advance_root(1).or_invariant("crop evolution");
    assert_eq!(
        extract(&mut independent),
        BitGrid::from_cells(&[(1, -1), (1, 0), (1, 1)]),
        "births outside capture rectangle must survive"
    );
}

#[test]
fn capture_limits_and_cancellation_preserve_authoritative_state() {
    let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (2, 0)]);
    let mut source = HashLifeSession::new();
    source.try_load_grid(&grid).or_invariant("source");
    for (limit, cancel, expected) in [
        (
            CaptureLimits {
                bytes: 1,
                ..limits()
            },
            false,
            CaptureError::TooLarge,
        ),
        (
            CaptureLimits {
                visits: 0,
                ..limits()
            },
            false,
            CaptureError::TooLarge,
        ),
        (
            CaptureLimits {
                residency: Duration::ZERO,
                ..limits()
            },
            false,
            CaptureError::Deadline,
        ),
        (limits(), true, CaptureError::Cancelled),
    ] {
        let result = source.capture_analysis(None, limit, &AtomicBool::new(cancel));
        assert_eq!(result.err(), Some(expected));
        assert_eq!(source.generation(), 0);
        assert_eq!(
            extract(&mut source),
            grid,
            "failed capture changed authoritative cells"
        );
    }
    assert!(
        source
            .capture_analysis(None, limits(), &AtomicBool::new(false))
            .is_ok(),
        "denied capture must remain retryable"
    );
}
#[test]
fn public_session_advance_solves_poisoned_deep_occurrence() {
    use crate::hashlife::future::runtime::ExecutionProfile;
    use crate::hashlife::future::{DEEP_TARGET_SOLVED, POISON_DEEP_KEY};

    const WORDS: [u64; 16] = [
        0x0000_0038_0000_0000,
        0x0000_1010_1000_0000,
        0x0000_0038_0000_0000,
        0x0000_1010_1000_0000,
        0,
        0xc000_0000_0000_0000,
        0x0100_0000_0000_0000,
        0,
        0x0000_0038_0000_0000,
        0x0000_1010_1000_0000,
        0x0000_0038_0000_0000,
        0x0000_1010_1000_0000,
        0,
        0,
        0,
        0,
    ];
    struct PoisonGuard;
    impl Drop for PoisonGuard {
        fn drop(&mut self) {
            POISON_DEEP_KEY.with(|slot| slot.set(None));
        }
    }
    let mut cells = Vec::new();
    for y in 0..64 {
        for x in 0..64 {
            let xx = x % 32;
            let yy = y % 32;
            let word = WORDS[(yy / 8) * 4 + xx / 8];
            if word & (1_u64 << ((yy % 8) * 8 + xx % 8)) != 0 {
                cells.push((
                    i64::try_from(x).or_invariant("x"),
                    i64::try_from(y).or_invariant("y"),
                ));
            }
        }
    }
    // Force a complete physical 64×64 extent while retaining the other copies.
    cells.extend([(0, 0), (63, 63)]);
    let source_grid = BitGrid::from_cells(&cells);
    let mut expected = source_grid.clone();
    for _ in 0..32 {
        expected = crate::life::step_grid(&expected);
    }
    let mut session = HashLifeSession::new();
    session.future_profile(ExecutionProfile::ComposedParentH2);
    session.set_h2_empty_guard(false);
    session.future_cutover_controls(false, false, false, false, false, false);
    session.set_constraint_separator(true);
    session
        .try_load_grid(&source_grid)
        .or_invariant("public source load");
    let root = session.current_root.or_invariant("loaded root");
    assert_eq!(session.engine.node_columns.level(root), 6);
    assert_eq!((session.current_origin_x, session.current_origin_y), (0, 0));
    let target = session
        .engine
        .node_columns
        .quadrants(root)
        .into_iter()
        .find(|&node| {
            (0..32).all(|y| {
                (0..32).all(|x| {
                    let word = WORDS[(y / 8) * 4 + x / 8];
                    let expected = word & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
                    session.engine.node_cell_alive(
                        node,
                        0,
                        0,
                        i64::try_from(x).or_invariant("x"),
                        i64::try_from(y).or_invariant("y"),
                    ) == expected
                })
            })
        })
        .or_invariant("loaded state contains the unmodified 32×32 target");
    let key = session.engine.canonical_jump_probe((target, 2)).key;
    let guard = PoisonGuard;
    DEEP_TARGET_SOLVED.with(|slot| slot.set(false));
    POISON_DEEP_KEY.with(|slot| slot.set(Some(key)));
    session
        .advance_root(32)
        .or_invariant("public exact 32-tick advance");
    drop(guard);
    assert!(
        DEEP_TARGET_SOLVED.with(|slot| slot.get()),
        "exact poisoned target must be solved"
    );
    assert_eq!(extract(&mut session), expected);
}
#[test]
fn public_session_normalizes_only_actual_guarded_target() {
    use crate::hashlife::future::runtime::ExecutionProfile;
    use crate::hashlife::future::{DEEP_TARGET_NORMALIZED, DEEP_TARGET_SOLVED, POISON_DEEP_KEY};

    struct PoisonGuard;
    impl Drop for PoisonGuard {
        fn drop(&mut self) {
            POISON_DEEP_KEY.with(|slot| slot.set(None));
        }
    }
    for valid_halo in [true, false] {
        let mut words = [0_u64; 16];
        for i in [0_usize, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
            let x = 11 + i % 9;
            let y = 11 + i / 9;
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        if !valid_halo {
            // Real common exterior to the donor 9×9; violates the left N2 guard.
            for (x, y) in [(10_usize, 11_usize), (10, 12)] {
                words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
            }
        }
        let mut cells = Vec::new();
        for y in 0..64 {
            for x in 0..64 {
                let xx = x % 32;
                let yy = y % 32;
                let word = words[(yy / 8) * 4 + xx / 8];
                if word & (1_u64 << ((yy % 8) * 8 + xx % 8)) != 0 {
                    cells.push((
                        i64::try_from(x).or_invariant("x"),
                        i64::try_from(y).or_invariant("y"),
                    ));
                }
            }
        }
        cells.extend([(0, 0), (63, 63)]);
        let source = BitGrid::from_cells(&cells);
        let mut expected = source.clone();
        for _ in 0..32 {
            expected = crate::life::step_grid(&expected);
        }
        let mut session = HashLifeSession::new();
        // The fixed-corner guard is physical. A key-only poison must not
        // capture a distinct rotated occurrence of the same D4 orbit.
        session.engine.symmetry_gate_override = Some((0, 0));
        session.future_profile(ExecutionProfile::ComposedParentH2);
        session.set_h2_empty_guard(false);
        session.future_cutover_controls(false, false, false, false, false, false);
        session.set_constraint_separator(true);
        session
            .try_load_grid(&source)
            .or_invariant("public source load");
        let root = session.current_root.or_invariant("loaded root");
        assert_eq!(session.engine.node_columns.level(root), 6);
        assert_eq!((session.current_origin_x, session.current_origin_y), (0, 0));
        let target = session
            .engine
            .node_columns
            .quadrants(root)
            .into_iter()
            .find(|&node| {
                (0..32).all(|y| {
                    (0..32).all(|x| {
                        let expected =
                            words[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
                        session.engine.node_cell_alive(
                            node,
                            0,
                            0,
                            i64::try_from(x).or_invariant("x"),
                            i64::try_from(y).or_invariant("y"),
                        ) == expected
                    })
                })
            })
            .or_invariant("target occurs in loaded grid");
        let key = session.engine.canonical_jump_probe((target, 2)).key;
        let guard = PoisonGuard;
        DEEP_TARGET_SOLVED.with(|slot| slot.set(false));
        DEEP_TARGET_NORMALIZED.with(|slot| slot.set(false));
        POISON_DEEP_KEY.with(|slot| slot.set(Some(key)));
        session
            .advance_root(32)
            .or_invariant("public exact advance");
        drop(guard);
        assert!(DEEP_TARGET_SOLVED.with(|slot| slot.get()));
        assert_eq!(DEEP_TARGET_NORMALIZED.with(|slot| slot.get()), valid_halo);
        assert_eq!(extract(&mut session), expected);
    }
}
