use super::{AtomicBool, CaptureError, CaptureLimits, Duration, HashLifeSession};
use crate::RequiredExt;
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
fn analysis_capture_rejects_budget_below_initial_engine_ownership() {
    let mut source = HashLifeSession::new();
    // Load a valid level-zero root through the public snapshot entry point.
    // Reconstruction can reuse its live leaf without allocating a parent.
    source
        .load_snapshot_string(
            "# hashlife-snapshot v1\ngeneration 0\norigin 0 0\nroot L@0\nnodes 0\n",
        )
        .or_invariant("load live-leaf snapshot");
    let cancelled = AtomicBool::new(false);
    let limits = CaptureLimits {
        visits: 1,
        bytes: 384,
        residency: Duration::from_secs(5),
    };
    let capture = source
        .capture_analysis(None, limits, &cancelled)
        .or_invariant("capture live leaf");
    let map_bytes = capture.rows.len() as u128 * std::mem::size_of::<super::NodeId>() as u128;
    let budget = capture.allocated_bytes() + map_bytes;
    assert_eq!(
        capture.into_analysis_session(budget, &cancelled).err(),
        Some(CaptureError::TooLarge),
        "the initial engine owns memory even when no map or node growth is needed"
    );
    assert_eq!(source.sample_cell(0, 0), Some(true));
    let restored = source
        .capture_analysis(None, limits, &cancelled)
        .or_invariant("capture again")
        .into_analysis_session(128 * 1024 * 1024, &cancelled)
        .or_invariant("a sufficient budget must remain usable");
    assert_eq!(restored.sample_cell(0, 0), Some(true));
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
    assert_public_deep_target(WORDS, None, false);
}

#[test]
fn public_session_normalizes_only_actual_guarded_target() {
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
        assert_public_deep_target(words, Some(valid_halo), false);
    }
}

#[test]
fn public_session_uses_authenticated_four_glider_sector() {
    let mut words = [0_u64; 16];
    for (px, py) in [(8_usize, 8_usize), (19, 8), (19, 19), (8, 19)] {
        for (dx, dy) in [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)] {
            let x = px + dx;
            let y = py + dy;
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
    }
    assert_public_deep_target(words, None, true);
}

#[test]
fn public_session_rejects_nonchannel_sector_and_falls_back() {
    use crate::hashlife::future::runtime::ExecutionProfile;
    for cells in [
        vec![(1, 0), (3, 1), (0, 2), (1, 2), (4, 2), (5, 2), (6, 2)],
        vec![(1, 0), (2, 0), (0, 1), (1, 1), (1, 2)],
    ] {
        let grid = BitGrid::from_cells(&cells);
        let mut expected = grid.clone();
        for _ in 0..4 {
            expected = crate::life::step_grid(&expected);
        }
        let mut session = HashLifeSession::new();
        session.future_profile(ExecutionProfile::ComposedParentH2);
        session.set_h2_empty_guard(false);
        session.set_constraint_separator(true);
        session.set_through_sector(true);
        session
            .try_load_grid(&grid)
            .or_invariant("public source load");
        session.advance_root(4).or_invariant("ordinary fallback");
        assert_eq!(
            session
                .engine
                .stats
                .scheduler
                .constraint_separator
                .through_sector_hits,
            0
        );
        assert_eq!(extract(&mut session), expected);
    }
}

fn assert_public_deep_target(
    words: [u64; 16],
    expected_normalization: Option<bool>,
    through: bool,
) {
    use crate::hashlife::future::runtime::ExecutionProfile;
    use crate::hashlife::future::{
        DEEP_TARGET_NORMALIZED, DEEP_TARGET_SOLVED, DEEP_TARGET_THROUGH, POISON_DEEP_KEY,
    };
    use crate::hashlife::scheduler::packed_parent::deep_constraint::{
        POISON_WATCHED_OPEN, WATCH_DEEP_WORDS,
    };

    struct PoisonGuard;
    impl Drop for PoisonGuard {
        fn drop(&mut self) {
            POISON_DEEP_KEY.with(|slot| slot.set(None));
            POISON_WATCHED_OPEN.with(|slot| slot.set(false));
            WATCH_DEEP_WORDS.with(|slot| slot.set(None));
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
    // Force a complete physical 64×64 extent while retaining the other copies.
    cells.extend([(0, 0), (63, 63)]);
    let source_grid = BitGrid::from_cells(&cells);
    let mut expected = source_grid.clone();
    for _ in 0..32 {
        expected = crate::life::step_grid(&expected);
    }
    let mut session = HashLifeSession::new();
    if expected_normalization.is_some() || through {
        // The physical guard fixture must poison only the selected frame.
        session.engine.symmetry_gate_override = Some((0, 0));
    }
    session.future_profile(ExecutionProfile::ComposedParentH2);
    session.set_h2_empty_guard(false);
    session.future_cutover_controls(false, false, false, false, false, false);
    session.set_constraint_separator(true);
    session.set_through_sector(through);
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
                    let word = words[(y / 8) * 4 + x / 8];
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
    DEEP_TARGET_THROUGH.with(|slot| slot.set(false));
    DEEP_TARGET_NORMALIZED.with(|slot| slot.set(false));
    POISON_DEEP_KEY.with(|slot| slot.set(Some(key)));
    if through {
        WATCH_DEEP_WORDS.with(|slot| slot.set(Some(words)));
        POISON_WATCHED_OPEN.with(|slot| slot.set(true));
    }
    session
        .advance_root(32)
        .or_invariant("public exact 32-tick advance");
    drop(guard);
    assert!(
        DEEP_TARGET_SOLVED.with(|slot| slot.get()),
        "exact poisoned target must be solved"
    );
    assert_eq!(DEEP_TARGET_THROUGH.with(|slot| slot.get()), through);
    if let Some(normalized) = expected_normalization {
        assert_eq!(DEEP_TARGET_NORMALIZED.with(|slot| slot.get()), normalized);
    }
    assert_eq!(extract(&mut session), expected);
}
#[test]
fn public_mixed_donor_memo_hit_avoids_opening() {
    use crate::hashlife::future::POISON_DEEP_KEY;
    use crate::hashlife::future::runtime::ExecutionProfile;
    use crate::hashlife::scheduler::packed_parent::deep_constraint::{
        POISON_WATCHED_OPEN, WATCH_DEEP_HITS, WATCH_DEEP_MISSES, WATCH_DEEP_WORDS,
    };
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            POISON_DEEP_KEY.with(|v| v.set(None));
            WATCH_DEEP_WORDS.with(|v| v.set(None));
            POISON_WATCHED_OPEN.with(|v| v.set(false));
        }
    }
    let mut a = [0_u64; 16];
    for i in [0_usize, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
        let x = 11 + i % 9;
        let y = 11 + i / 9;
        a[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
    }
    let mut b = a;
    for (x, y) in [(11_usize, 11_usize), (19, 11)] {
        b[(y / 8) * 4 + x / 8] &= !(1_u64 << ((y % 8) * 8 + x % 8));
    }
    for watched in [a, b] {
        let mut cells = Vec::new();
        for y in 0..64_usize {
            for x in 0..64_usize {
                let words = if x / 32 == 0 { b } else { a };
                let (xx, yy) = (x % 32, y % 32);
                if words[(yy / 8) * 4 + xx / 8] & (1_u64 << ((yy % 8) * 8 + xx % 8)) != 0 {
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
        session.engine.symmetry_gate_override = Some((0, 0));
        session.future_profile(ExecutionProfile::ComposedParentH2);
        session.set_h2_empty_guard(false);
        session.future_cutover_controls(false, false, false, false, false, false);
        session.set_constraint_separator(true);
        session.try_load_grid(&source).or_invariant("load");
        let epoch = session.engine.arena_epoch;
        let root = session.current_root.or_invariant("root");
        let quadrants = session.engine.node_columns.quadrants(root);
        let matches = |session: &HashLifeSession, node, words: [u64; 16]| {
            (0..32_usize).all(|y| {
                (0..32_usize).all(|x| {
                    let live = words[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
                    session.engine.node_cell_alive(
                        node,
                        0,
                        0,
                        i64::try_from(x).or_invariant("x"),
                        i64::try_from(y).or_invariant("y"),
                    ) == live
                })
            })
        };
        let source_a = quadrants
            .into_iter()
            .find(|&node| matches(&session, node, a))
            .or_invariant("intact A");
        let source_b = quadrants
            .into_iter()
            .find(|&node| matches(&session, node, b))
            .or_invariant("intact B");
        assert_ne!(source_a, source_b);
        let _reset = Reset;
        if watched == b {
            let key = session.engine.canonical_jump_probe((source_b, 2)).key;
            POISON_DEEP_KEY.with(|v| v.set(Some(key)));
            POISON_WATCHED_OPEN.with(|v| v.set(true));
        }
        WATCH_DEEP_WORDS.with(|v| v.set(Some(watched)));
        WATCH_DEEP_HITS.with(|v| v.set(0));
        WATCH_DEEP_MISSES.with(|v| v.set(0));
        session.advance_root(32).or_invariant("advance");
        WATCH_DEEP_WORDS.with(|v| v.set(None));
        assert_eq!(WATCH_DEEP_HITS.with(|v| v.get()), usize::from(watched == b));
        assert_eq!(
            WATCH_DEEP_MISSES.with(|v| v.get()),
            usize::from(watched == a)
        );
        assert_eq!(session.engine.arena_epoch, epoch);
        assert!(matches(&session, source_a, a));
        assert!(matches(&session, source_b, b));
        assert_eq!(extract(&mut session), expected);
    }
}

#[test]
fn public_transposed_memo_hit_avoids_opening() {
    use crate::hashlife::future::POISON_DEEP_KEY;
    use crate::hashlife::future::runtime::ExecutionProfile;
    use crate::hashlife::scheduler::packed_parent::deep_constraint::{
        POISON_WATCHED_OPEN, WATCH_DEEP_HITS, WATCH_DEEP_MISSES, WATCH_DEEP_TRANSPOSE_HITS,
        WATCH_DEEP_WORDS,
    };
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            POISON_DEEP_KEY.with(|v| v.set(None));
            POISON_WATCHED_OPEN.with(|v| v.set(false));
            WATCH_DEEP_WORDS.with(|v| v.set(None));
        }
    }
    let mut a = [0_u64; 16];
    for i in [0_usize, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
        let (x, y) = (11 + i % 9, 11 + i / 9);
        a[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
    }
    let mut b = a;
    for (x, y) in [(11_usize, 11_usize), (19, 11)] {
        b[(y / 8) * 4 + x / 8] &= !(1_u64 << ((y % 8) * 8 + x % 8));
    }
    let mut transpose = [0_u64; 16];
    for y in 0..32_usize {
        for x in 0..32_usize {
            if b[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0 {
                transpose[(x / 8) * 4 + y / 8] |= 1_u64 << ((x % 8) * 8 + y % 8);
            }
        }
    }
    assert_ne!(transpose, b);
    let mut cells = Vec::new();
    for y in 0..64_usize {
        for x in 0..64_usize {
            let words = if x / 32 == 0 { transpose } else { a };
            let (xx, yy) = (x % 32, y % 32);
            if words[(yy / 8) * 4 + xx / 8] & (1_u64 << ((yy % 8) * 8 + xx % 8)) != 0 {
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
    session.engine.symmetry_gate_override = Some((0, 0));
    session.future_profile(ExecutionProfile::ComposedParentH2);
    session.set_h2_empty_guard(false);
    session.future_cutover_controls(false, false, false, false, false, false);
    session.set_constraint_separator(true);
    session.try_load_grid(&source).or_invariant("load");
    let epoch = session.engine.arena_epoch;
    let root = session.current_root.or_invariant("root");
    let target = session
        .engine
        .node_columns
        .quadrants(root)
        .into_iter()
        .find(|&node| {
            (0..32_usize).all(|y| {
                (0..32_usize).all(|x| {
                    let alive =
                        transpose[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
                    session.engine.node_cell_alive(
                        node,
                        0,
                        0,
                        i64::try_from(x).or_invariant("x"),
                        i64::try_from(y).or_invariant("y"),
                    ) == alive
                })
            })
        })
        .or_invariant("loaded transposed target");
    let key = session.engine.canonical_jump_probe((target, 2)).key;
    let _reset = Reset;
    POISON_DEEP_KEY.with(|v| v.set(Some(key)));
    POISON_WATCHED_OPEN.with(|v| v.set(true));
    WATCH_DEEP_WORDS.with(|v| v.set(Some(transpose)));
    WATCH_DEEP_HITS.with(|v| v.set(0));
    WATCH_DEEP_MISSES.with(|v| v.set(0));
    WATCH_DEEP_TRANSPOSE_HITS.with(|v| v.set(0));
    session.advance_root(32).or_invariant("advance");
    WATCH_DEEP_WORDS.with(|v| v.set(None));
    assert_eq!(WATCH_DEEP_HITS.with(|v| v.get()), 1);
    assert_eq!(WATCH_DEEP_TRANSPOSE_HITS.with(|v| v.get()), 1);
    assert_eq!(WATCH_DEEP_MISSES.with(|v| v.get()), 0);
    assert_eq!(session.engine.arena_epoch, epoch);
    assert_eq!(extract(&mut session), expected);
}

#[test]
fn public_distinct_guarded_aliases_reuse_memo() {
    use crate::hashlife::future::POISON_DEEP_KEY;
    use crate::hashlife::future::runtime::ExecutionProfile;
    use crate::hashlife::scheduler::packed_parent::deep_constraint::{
        POISON_WATCHED_OPEN, WATCH_ALIAS_HITS, WATCH_ALIAS_TRANSPOSE_HITS, WATCH_ALIAS_WORDS,
        WATCH_DEEP_HITS, WATCH_DEEP_MISSES, WATCH_DEEP_WORDS,
    };
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            WATCH_ALIAS_WORDS.with(|v| v.set(None));
            WATCH_DEEP_WORDS.with(|v| v.set(None));
            POISON_WATCHED_OPEN.with(|v| v.set(false));
            POISON_DEEP_KEY.with(|v| v.set(None));
        }
    }
    let mut a = [0_u64; 16];
    for i in [0_usize, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
        let (x, y) = (11 + i % 9, 11 + i / 9);
        a[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
    }
    let mut cells = Vec::new();
    let mut target = [0_u64; 16];
    let mut aliases = [[0_u64; 16]; 16];
    for ty in 0..4_usize {
        for tx in 0..4_usize {
            let alias = 4 * ty + tx;
            let mut words = a;
            for (i, (x, y)) in [(11_usize, 11_usize), (19, 11), (11, 19), (19, 19)]
                .into_iter()
                .enumerate()
            {
                let bit = 1_u64 << ((y % 8) * 8 + x % 8);
                if alias & (1 << i) == 0 {
                    words[(y / 8) * 4 + x / 8] &= !bit;
                } else {
                    words[(y / 8) * 4 + x / 8] |= bit;
                }
            }
            if alias == 6 {
                let mut reflected = [0_u64; 16];
                for y in 0..32_usize {
                    for x in 0..32_usize {
                        if words[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0 {
                            reflected[(x / 8) * 4 + y / 8] |= 1_u64 << ((x % 8) * 8 + y % 8);
                        }
                    }
                }
                assert_ne!(reflected, words);
                words = reflected;
            }
            aliases[alias] = words;
            if alias == 2 {
                target = words;
            }
            for y in 0..32_usize {
                for x in 0..32_usize {
                    if words[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0 {
                        cells.push((
                            i64::try_from(tx * 32 + x).or_invariant("x"),
                            i64::try_from(ty * 32 + y).or_invariant("y"),
                        ));
                    }
                }
            }
        }
    }
    cells.extend([(0, 0), (127, 127)]);
    let source = BitGrid::from_cells(&cells);
    let mut expected = source.clone();
    for _ in 0..64 {
        expected = crate::life::step_grid(&expected);
    }
    let mut session = HashLifeSession::new();
    session.engine.symmetry_gate_override = Some((0, 0));
    session.future_profile(ExecutionProfile::ComposedParentH2);
    session.set_h2_empty_guard(false);
    session.future_cutover_controls(false, false, false, false, false, false);
    session.set_constraint_separator(true);
    session.try_load_grid(&source).or_invariant("load");
    let root = session.current_root.or_invariant("root");
    assert_eq!(session.engine.node_columns.level(root), 7);
    let epoch = session.engine.arena_epoch;
    let mut nodes = Vec::new();
    for parent in session.engine.node_columns.quadrants(root) {
        nodes.extend(session.engine.node_columns.quadrants(parent));
    }
    let matches = |session: &HashLifeSession, node, words: [u64; 16]| {
        (0..32_usize).all(|y| {
            (0..32_usize).all(|x| {
                let alive = words[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
                session.engine.node_cell_alive(
                    node,
                    0,
                    0,
                    i64::try_from(x).or_invariant("x"),
                    i64::try_from(y).or_invariant("y"),
                ) == alive
            })
        })
    };
    let mut captured = Vec::new();
    for (i, words) in aliases.into_iter().enumerate() {
        if i == 0 || i == 15 {
            continue;
        }
        let node = nodes
            .iter()
            .copied()
            .find(|&node| matches(&session, node, words))
            .or_invariant("loaded guarded alias");
        assert!(!captured.contains(&node));
        captured.push(node);
    }
    assert_eq!(captured.len(), 14);
    let target_node = nodes
        .iter()
        .copied()
        .find(|&node| matches(&session, node, target))
        .or_invariant("target alias");
    let key = session.engine.canonical_jump_probe((target_node, 2)).key;
    let _reset = Reset;
    POISON_DEEP_KEY.with(|v| v.set(Some(key)));
    POISON_WATCHED_OPEN.with(|v| v.set(true));
    WATCH_ALIAS_WORDS.with(|v| v.set(Some(aliases)));
    WATCH_ALIAS_HITS.with(|v| v.set(0));
    WATCH_ALIAS_TRANSPOSE_HITS.with(|v| v.set(0));
    WATCH_DEEP_WORDS.with(|v| v.set(Some(target)));
    WATCH_DEEP_HITS.with(|v| v.set(0));
    WATCH_DEEP_MISSES.with(|v| v.set(0));
    session.advance_root(64).or_invariant("advance");
    WATCH_DEEP_WORDS.with(|v| v.set(None));
    WATCH_ALIAS_WORDS.with(|v| v.set(None));
    assert!(WATCH_ALIAS_HITS.with(|v| v.get()).count_ones() >= 6);
    assert_ne!(WATCH_ALIAS_TRANSPOSE_HITS.with(|v| v.get()) & (1 << 6), 0);
    assert_eq!(WATCH_DEEP_HITS.with(|v| v.get()), 1);
    assert_eq!(WATCH_DEEP_MISSES.with(|v| v.get()), 0);
    assert_eq!(session.engine.arena_epoch, epoch);
    for (node, words) in captured
        .into_iter()
        .zip(aliases.into_iter().skip(1).take(14))
    {
        assert!(matches(&session, node, words));
    }
    assert_eq!(extract(&mut session), expected);
}
