use super::{
    GridPreparationError, GridPreparationPoll, HashLifeGridPreparation, HashLifeSession, Phase,
};
use crate::RequiredExt;
use crate::bitgrid::BitGrid;
use crate::hashlife::HashLifeLimits;

fn prepared(mut owner: HashLifeGridPreparation) -> HashLifeGridPreparation {
    for _ in 0..100_000 {
        match owner.poll(false).or_invariant("preparation succeeds") {
            GridPreparationPoll::Pending { work } => assert!(work <= 4096),
            GridPreparationPoll::Prepared { work } => {
                assert!(work <= 4096);
                return owner;
            }
        }
    }
    crate::invariant_failure!("preparation did not finish")
}

#[test]
fn preparation_orders_tiles_and_preserves_prior_session() {
    let mut session = HashLifeSession::new();
    let previous = BitGrid::from_cells(&[(9, 9), (10, 9), (9, 10), (10, 10)]);
    session.try_load_grid(&previous).or_invariant("prior root");
    let mut grid = BitGrid::new();
    for y in 0..128 {
        for x in 0..128 {
            if (x * 17 + y * 31) % 5 == 0 || (x == 127 && y == 127) {
                grid.set(x, y, true);
            }
        }
    }
    let expected_chunks: Vec<_> = grid.occupied_chunks().collect();
    let owner = prepared(session.into_grid_preparation(grid.clone()));
    assert_eq!(owner.prepared_tile_count(), Some(expected_chunks.len()));
    let actual: Vec<_> = owner.prepared_tiles().or_invariant("tiles ready").collect();
    assert!(actual.windows(2).all(|pair| pair[0].0 < pair[1].0));
    let mut expected = Vec::new();
    for ((cx, cy), bits) in expected_chunks {
        let mut xs = [0; crate::simd_layout::SIMD_BATCH_LANES];
        let mut ys = [0; crate::simd_layout::SIMD_BATCH_LANES];
        xs[0] = u64::try_from(cx * 8).or_invariant("aligned x");
        ys[0] = u64::try_from(cy * 8).or_invariant("aligned y");
        expected.push((crate::hashing::morton_interleave_u64_batch(xs, ys)[0], bits));
    }
    expected.sort_unstable_by_key(|entry| entry.0);
    assert_eq!(actual, expected);
    let (mut session, returned) = owner.into_parts();
    assert_eq!(returned, grid);
    assert_eq!(session.generation(), 0);
    assert_eq!(
        session.sample_grid().or_invariant("previous state"),
        previous
    );
}

#[test]
fn cancellation_preserves_owned_inputs() {
    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let grid = crate::generators::random_soup(512, 512, 35, 17);
    for target in 0..3 {
        let mut session = HashLifeSession::new();
        session.try_load_grid(&previous).or_invariant("prior root");
        let mut owner = session.into_grid_preparation(grid.clone());
        let mut reached = false;
        for _ in 0..100_000 {
            reached = match target {
                0 => matches!(owner.phase, Phase::Scan) && owner.cursor != 0,
                1 => matches!(owner.phase, Phase::Keys) && owner.key_cursor != 0,
                _ => matches!(owner.phase, Phase::Sort),
            };
            if reached {
                break;
            }
            assert!(matches!(
                owner.poll(false),
                Ok(GridPreparationPoll::Pending { .. })
            ));
        }
        assert!(reached, "requested cancellation phase was reached");
        assert_eq!(owner.poll(true), Err(GridPreparationError::Cancelled));
        assert_eq!(owner.poll(false), Err(GridPreparationError::Cancelled));
        let (mut session, returned) = owner.into_parts();
        assert_eq!(returned, grid);
        assert_eq!(
            session.sample_grid().or_invariant("previous state"),
            previous
        );
    }
}

#[test]
fn insufficient_capacity_refuses_before_source_replacement() {
    let grid = BitGrid::from_cells(&[(0, 0), (127, 127)]);
    let session = HashLifeSession::with_limits(HashLifeLimits {
        soft_memory_bytes: 1,
        hard_memory_bytes: 1,
    });
    let mut owner = session.into_grid_preparation(grid.clone());
    assert_eq!(
        owner.poll(false),
        Err(GridPreparationError::MemoryBudgetExceeded)
    );
    let (session, returned) = owner.into_parts();
    assert_eq!(returned, grid);
    assert_eq!(session.generation(), 0);
}

#[test]
fn same_level_alignment_preserves_bounds_and_refuses_impossible_origins() {
    assert_eq!(super::aligned_axis(0, 681, -171, 1024), Some(-176));
    assert_eq!(super::aligned_axis(0, 1023, 0, 1024), Some(0));
    assert_eq!(super::aligned_axis(-23, -8, -23, 16), None);
    assert_eq!(
        super::aligned_axis(i64::MIN, i64::MIN + 7, i64::MIN, 8),
        Some(i64::MIN)
    );
    assert_eq!(
        super::aligned_axis(i64::MAX - 7, i64::MAX, i64::MAX - 7, 8),
        Some(i64::MAX - 7)
    );
    let grid = BitGrid::from_cells(&[(0, 0), (681, 0), (0, 1023), (681, 1023)]);
    let owner = prepared(HashLifeSession::new().into_grid_preparation(grid.clone()));
    let geometry = owner.geometry.or_invariant("aligned geometry");
    assert_eq!((geometry.origin_x, geometry.origin_y), (-176, 0));
    assert_eq!(owner.into_parts().1, grid);
}

#[test]
fn unaligned_input_is_returned_for_exact_fallback() {
    // A root spanning the entire supported width cannot grow another
    // level to align the left edge. The ordinary loader accepts that edge.
    let span = 1_i64 << crate::hashlife::MAX_COORD_ROOT_LEVEL;
    let grid = BitGrid::from_cells(&[(1, 40), (span, 40), (1, 55)]);
    let mut owner = HashLifeSession::new().into_grid_preparation(grid.clone());
    let mut rejected = false;
    for _ in 0..1000 {
        match owner.poll(false) {
            Ok(GridPreparationPoll::Pending { .. }) => {}
            Err(GridPreparationError::UnsupportedGeometry) => {
                rejected = true;
                break;
            }
            _ => crate::invariant_failure!("expected exact fallback"),
        }
    }
    assert!(rejected);
    let (mut session, returned) = owner.into_parts();
    assert_eq!(returned, grid);
    session
        .try_load_grid(&returned)
        .or_invariant("existing exact loader");
    assert_eq!(session.sample_grid().or_invariant("loaded fallback"), grid);
}

#[cfg(feature = "reserved-gc-step")]
#[test]
fn reservation_cancellation_keeps_prior_root_and_source() {
    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let grid = crate::generators::random_soup(128, 128, 35, 17);
    let mut session = HashLifeSession::with_limits(HashLifeLimits {
        soft_memory_bytes: 20 * 1024 * 1024,
        hard_memory_bytes: 32 * 1024 * 1024,
    });
    session.try_load_grid(&previous).or_invariant("prior root");
    let mut owner = prepared(session.into_grid_preparation(grid.clone()));
    assert!(owner.begin_reserved_admission());
    let mut active = false;
    for _ in 0..100_000 {
        if owner
            .admission
            .as_ref()
            .is_some_and(|admission| admission.has_active_batch())
        {
            active = true;
            break;
        }
        assert_eq!(owner.poll_reserved_admission(false), None);
    }
    assert!(active);
    assert_eq!(
        owner.poll_reserved_admission(true),
        Some(Err(GridPreparationError::Cancelled))
    );
    assert!(owner.begin_reserved_admission());
    let mut retried = None;
    for _ in 0..100_000 {
        if let Some(done) = owner.poll_reserved_admission(false) {
            retried = Some(done);
            break;
        }
    }
    assert_eq!(retried, Some(Ok(true)));
    assert!(!owner.begin_reserved_admission());
    assert!(owner.peak_owned_bytes() <= 32 * 1024 * 1024);
    let (mut session, returned) = owner.into_parts();
    assert_eq!(returned, grid);
    assert_eq!(
        session.sample_grid().or_invariant("previous state"),
        previous
    );
}

#[cfg(feature = "reserved-gc-step")]
#[test]
fn reservation_publishes_capacity_without_changing_prior_root() {
    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let grid = crate::generators::random_soup(128, 128, 35, 17);
    let mut session = HashLifeSession::with_limits(HashLifeLimits {
        soft_memory_bytes: 20 * 1024 * 1024,
        hard_memory_bytes: 32 * 1024 * 1024,
    });
    session.try_load_grid(&previous).or_invariant("prior root");
    let mut owner = prepared(session.into_grid_preparation(grid.clone()));
    assert!(owner.begin_reserved_admission());
    let mut result = None;
    for _ in 0..100_000 {
        if let Some(done) = owner.poll_reserved_admission(false) {
            result = Some(done);
            break;
        }
    }
    assert_eq!(result, Some(Ok(true)));
    assert!(owner.peak_owned_bytes() <= 32 * 1024 * 1024);
    let (mut session, returned) = owner.into_parts();
    assert_eq!(returned, grid);
    assert_eq!(
        session.sample_grid().or_invariant("previous state"),
        previous
    );
}

#[cfg(feature = "reserved-gc-step")]
#[test]
fn bounded_build_publishes_exact_grid_and_preserves_cancelled_root() {
    use std::sync::atomic::AtomicBool;

    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let grid = crate::generators::random_soup(64, 64, 35, 17);
    for cancel in [false, true] {
        let mut session = HashLifeSession::with_limits(HashLifeLimits {
            soft_memory_bytes: 20 * 1024 * 1024,
            hard_memory_bytes: 32 * 1024 * 1024,
        });
        session.try_load_grid(&previous).or_invariant("prior root");
        let mut owner = prepared(session.into_grid_preparation(grid.clone()));
        assert!(owner.begin_reserved_admission());
        let mut admitted = None;
        for _ in 0..100_000 {
            if let Some(done) = owner.poll_reserved_admission(false) {
                admitted = Some(done);
                break;
            }
        }
        assert_eq!(admitted, Some(Ok(true)));
        assert!(!owner.begin_reserved_admission());
        assert!(owner.begin_bounded_build());
        let flag = AtomicBool::new(false);
        let mut result = None;
        for poll in 0..100_000 {
            if cancel && poll == 3 {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(done) = owner.poll_bounded_build(&flag) {
                result = Some(done);
                break;
            }
            assert!(owner.last_build_work() <= 4096);
        }
        assert_eq!(
            result,
            Some(if cancel {
                Err(GridPreparationError::Cancelled)
            } else {
                Ok(true)
            })
        );
        if cancel {
            assert_eq!(
                owner.session.sample_grid().or_invariant("previous state"),
                previous
            );
            flag.store(false, std::sync::atomic::Ordering::Relaxed);
            assert!(owner.begin_bounded_build());
            let mut retried = None;
            for _ in 0..100_000 {
                if let Some(done) = owner.poll_bounded_build(&flag) {
                    retried = Some(done);
                    break;
                }
            }
            assert_eq!(retried, Some(Ok(true)));
        }
        let (mut session, returned) = owner.into_parts();
        assert_eq!(returned, grid);
        assert_eq!(
            &session.sample_grid().or_invariant("published state"),
            &grid
        );
        assert_eq!(session.generation(), 0);
    }
}

#[cfg(feature = "reserved-gc-step")]
#[test]
fn cancellation_during_tile_and_tree_build_keeps_the_prior_root() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let grid = crate::generators::random_soup(128, 128, 35, 17);
    for target in [1, 2] {
        let mut session = HashLifeSession::with_limits(HashLifeLimits {
            soft_memory_bytes: 20 * 1024 * 1024,
            hard_memory_bytes: 32 * 1024 * 1024,
        });
        session.try_load_grid(&previous).or_invariant("prior root");
        let mut owner = prepared(session.into_grid_preparation(grid.clone()));
        assert!(owner.begin_reserved_admission());
        for _ in 0..100_000 {
            if let Some(done) = owner.poll_reserved_admission(false) {
                assert_eq!(done, Ok(true));
                break;
            }
        }
        let before_tiles: Vec<_> = owner
            .prepared_tiles()
            .or_invariant("prepared tiles")
            .collect();
        assert!(owner.begin_bounded_build());
        let flag = AtomicBool::new(false);
        let mut reached = false;
        for _ in 0..100_000 {
            if owner
                .build
                .as_ref()
                .is_some_and(|build| build.test_stage() == target)
            {
                reached = true;
                break;
            }
            assert_eq!(owner.poll_bounded_build(&flag), None);
        }
        assert!(reached);
        flag.store(true, Ordering::Relaxed);
        assert_eq!(
            owner.poll_bounded_build(&flag),
            Some(Err(GridPreparationError::Cancelled))
        );
        let recovered: Vec<_> = owner
            .prepared_tiles()
            .or_invariant("restored tiles")
            .collect();
        assert_eq!(recovered, before_tiles);
        assert_eq!(
            owner.session.sample_grid().or_invariant("prior root"),
            previous
        );
        flag.store(false, Ordering::Relaxed);
        assert!(owner.begin_bounded_build());
        let mut retried = None;
        for _ in 0..100_000 {
            if let Some(done) = owner.poll_bounded_build(&flag) {
                retried = Some(done);
                break;
            }
        }
        assert_eq!(retried, Some(Ok(true)));
        assert_eq!(
            owner
                .prepared_tiles()
                .or_invariant("published tiles")
                .collect::<Vec<_>>(),
            before_tiles
        );
        let (mut session, returned) = owner.into_parts();
        assert_eq!(returned, grid);
        assert_eq!(session.sample_grid().or_invariant("retried root"), grid);
    }
}

#[cfg(feature = "reserved-gc-step")]
#[test]
fn bounded_load_preserves_all_d4_frames_and_snapshot() {
    use crate::hashlife::Symmetry;
    use std::sync::atomic::AtomicBool;

    let points = [
        (0_usize, 0_usize),
        (15, 0),
        (0, 15),
        (15, 15),
        (2, 3),
        (4, 9),
        (11, 6),
    ];
    for frame in Symmetry::ALL {
        let cells: Vec<_> = points
            .into_iter()
            .map(|(x, y)| {
                let (x, y) = frame.transform_coords(x, y, 15);
                (
                    i64::try_from(x).or_invariant("x") - 24,
                    i64::try_from(y).or_invariant("y") + 40,
                )
            })
            .collect();
        let grid = BitGrid::from_cells(&cells);
        let session = HashLifeSession::with_limits(HashLifeLimits {
            soft_memory_bytes: 20 * 1024 * 1024,
            hard_memory_bytes: 32 * 1024 * 1024,
        });
        let mut owner = prepared(session.into_grid_preparation(grid.clone()));
        assert!(owner.begin_reserved_admission());
        let mut admitted = None;
        for _ in 0..100_000 {
            if let Some(result) = owner.poll_reserved_admission(false) {
                admitted = Some(result);
                break;
            }
        }
        assert_eq!(admitted, Some(Ok(true)));
        assert!(owner.begin_bounded_build());
        let cancelled = AtomicBool::new(false);
        let mut result = None;
        for _ in 0..100_000 {
            let next = owner.poll_bounded_build(&cancelled);
            assert!(owner.last_build_work() <= 4096);
            if let Some(done) = next {
                result = Some(done);
                break;
            }
        }
        assert_eq!(result, Some(Ok(true)));
        let (mut session, returned) = owner.into_parts();
        assert_eq!(returned, grid);
        assert_eq!(session.sample_grid().or_invariant("D4 load"), grid);
        let mut bytes = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut bytes)
                .or_invariant("snapshot write")
        );
        let mut restored = HashLifeSession::with_limits(HashLifeLimits {
            soft_memory_bytes: 20 * 1024 * 1024,
            hard_memory_bytes: 32 * 1024 * 1024,
        });
        restored
            .load_binary_snapshot_reader(bytes.as_slice())
            .or_invariant("snapshot load");
        assert_eq!(restored.sample_grid().or_invariant("snapshot cells"), grid);
        assert_eq!(restored.generation(), 0);
    }
}

#[test]
fn tile_scratch_fits_one_compact_record() {
    assert_eq!(std::mem::size_of::<super::Tile>(), 24);
}

#[test]
fn compact_chunk_coordinates_preserve_signed_extremes() {
    for x in [i64::MIN, -1, 0, 1, i64::MAX] {
        for y in [i64::MIN, -1, 0, 1, i64::MAX] {
            assert_eq!(
                super::Tile::unpack_coordinates(super::Tile::pack_coordinates(x, y)),
                (x, y)
            );
        }
    }
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn loader_scratch_keeps_one_owner_through_cancel_and_retry() {
    use std::sync::atomic::AtomicBool;

    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let grid = crate::generators::random_soup(320, 320, 35, 31);
    let mut session = HashLifeSession::with_limits(HashLifeLimits {
        soft_memory_bytes: 20 * 1024 * 1024,
        hard_memory_bytes: 32 * 1024 * 1024,
    });
    session.try_load_grid(&previous).or_invariant("prior root");
    let owner = prepared(session.into_grid_preparation(grid.clone()));
    let pointer = owner.tiles.as_ptr();
    let (mut session, returned) = owner.into_parts();
    assert_eq!(returned, grid);
    assert_eq!(session.sample_grid().or_invariant("prior"), previous);
    assert_eq!(session.engine.node_columns.loader_pool_ptr(), pointer);
    let mut cancelled = session.into_grid_preparation(grid.clone());
    assert_eq!(cancelled.tiles.as_ptr(), pointer);
    assert_eq!(cancelled.poll(true), Err(GridPreparationError::Cancelled));
    let (mut session, returned) = cancelled.into_parts();
    assert_eq!(returned, grid);
    assert_eq!(
        session.sample_grid().or_invariant("cancelled root"),
        previous
    );
    assert_eq!(session.engine.node_columns.loader_pool_ptr(), pointer);
    let mut owner = prepared(session.into_grid_preparation(grid.clone()));
    assert_eq!(owner.tiles.as_ptr(), pointer);
    assert!(owner.begin_reserved_admission());
    loop {
        match owner.poll_reserved_admission(false) {
            None => {}
            Some(Ok(true)) => break,
            other => crate::invariant_failure!("admission: {other:?}"),
        }
    }
    assert!(owner.begin_bounded_build());
    let stop = AtomicBool::new(false);
    loop {
        match owner.poll_bounded_build(&stop) {
            None => {}
            Some(Ok(true)) => break,
            other => crate::invariant_failure!("build: {other:?}"),
        }
    }
    let (mut session, returned) = owner.into_parts();
    assert_eq!(returned, grid);
    assert_eq!(session.sample_grid().or_invariant("loaded root"), grid);
    assert_eq!(session.engine.node_columns.loader_pool_ptr(), pointer);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn pooled_shape_bitmap_returns_claim_after_abort_and_marks_exactly() {
    use crate::hashlife::HashLifeShapeMarkPoll;

    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let grid = crate::generators::random_soup(320, 320, 35, 31);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&previous).or_invariant("prior root");
    let owner = prepared(session.into_grid_preparation(grid));
    let (mut session, _) = owner.into_parts();
    let staged = session
        .engine
        .stage_shape_mark_workspace(1_000, u128::MAX)
        .or_invariant("shape staging")
        .or_invariant("new shape workspace");
    assert!(session.engine.node_columns.claim_shape_pool(1).is_none());
    session.engine.discard_shape_mark_cursor(staged);
    let claim = session
        .engine
        .node_columns
        .claim_shape_pool(1)
        .or_invariant("released claim");
    assert!(session.engine.node_columns.release_shape_pool(claim));

    assert!(session.reserve_gc_shape_workspace(1_000));
    while session.poll_gc_mark().is_none() {}
    loop {
        match session.poll_gc_shape_mark() {
            HashLifeShapeMarkPoll::Pending => {}
            HashLifeShapeMarkPoll::Complete { live, total } => {
                assert!(live > 0 && live <= total);
                break;
            }
            HashLifeShapeMarkPoll::Unavailable => {
                crate::invariant_failure!("pooled shape mark unavailable")
            }
        }
    }
    assert_eq!(
        session.sample_grid().or_invariant("unchanged root"),
        previous
    );
    session.engine.release_optional_cache_storage();
    assert!(session.engine.node_columns.loader_pool_capacity() > 0);
    session.engine.retire_shape_mark();
    session.engine.release_optional_cache_storage();
    assert_eq!(session.engine.node_columns.loader_pool_capacity(), 0);
    assert_eq!(
        session.sample_grid().or_invariant("reclaimed root"),
        previous
    );
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn empty_grid_preparation_finishes_without_allocating_a_join_block() {
    let mut session = HashLifeSession::new();
    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    session.try_load_grid(&previous).or_invariant("prior root");
    let owner = prepared(session.into_grid_preparation(BitGrid::new()));
    assert_eq!(owner.prepared_tile_count(), Some(0));
    assert_eq!(owner.tiles.reserved_bytes(), 0);
    let (mut session, grid) = owner.into_parts();
    assert_eq!(grid, BitGrid::new());
    assert_eq!(session.sample_grid().or_invariant("prior root"), previous);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn tight_cap_uses_tile_only_scratch_and_preserves_prior_root() {
    let mut session = HashLifeSession::new();
    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    session.try_load_grid(&previous).or_invariant("prior root");
    let grid = BitGrid::from_cells(&[(8, 8), (15, 15)]);
    let hard = session.allocated_bytes()
        + grid.allocated_bytes() as u128
        + std::mem::size_of::<HashLifeGridPreparation>() as u128
        + std::mem::size_of::<super::Tile>() as u128;
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: hard,
        hard_memory_bytes: hard,
    });
    // ProbeTable::clone sizes for occupied chunks. Move the exact allocation
    // charged above so spare capacity cannot accidentally fund a join block.
    let expected = grid.clone();
    let owner = prepared(session.into_grid_preparation(grid));
    assert_eq!(owner.peak_owned_bytes(), hard);
    assert!(owner.tiles.is_legacy());
    assert_eq!(owner.prepared_tile_count(), Some(1));
    assert!(!owner.tiles.has_join());
    let (mut session, returned) = owner.into_parts();
    assert_eq!(returned, expected);
    assert_eq!(session.sample_grid().or_invariant("prior root"), previous);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn prepared_loader_grows_in_place_and_cancellation_preserves_root() {
    use std::sync::atomic::AtomicBool;

    let previous = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let grid = crate::generators::random_soup(256, 256, 37, 814);
    for cancel_stage in 0..=2 {
        let mut session = HashLifeSession::with_limits(HashLifeLimits {
            soft_memory_bytes: 20 * 1024 * 1024,
            hard_memory_bytes: 32 * 1024 * 1024,
        });
        session.try_load_grid(&previous).or_invariant("prior root");
        let mut owner = prepared(session.into_grid_preparation(grid.clone()));
        assert!(owner.begin_admission_up_to(4));
        for _ in 0..100_000 {
            match owner.poll_reserved_admission(false) {
                None => {}
                Some(Ok(true)) => break,
                result => crate::invariant_failure!("admission: {result:?}"),
            }
        }
        assert!(owner.begin_bounded_build());
        let cancelled = AtomicBool::new(false);
        let mut saw_growth = false;
        let mut completed = false;
        for _ in 0..1_000_000 {
            if let Some(admission) = owner.admission.as_ref() {
                saw_growth = true;
                if cancel_stage == 1 || (cancel_stage == 2 && admission.has_active_batch()) {
                    cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            match owner.poll_bounded_build(&cancelled) {
                None => assert!(owner.last_build_work() <= 4096),
                Some(Ok(true)) if cancel_stage == 0 => {
                    completed = true;
                    break;
                }
                Some(Err(GridPreparationError::Cancelled)) if cancel_stage != 0 => {
                    completed = true;
                    break;
                }
                result => crate::invariant_failure!("build: {result:?}"),
            }
        }
        assert!(saw_growth && completed, "must actually grow and finish");
        let (mut session, returned) = owner.into_parts();
        assert!(!session.engine.allocation_transaction_active);
        assert_eq!(returned, grid);
        assert_eq!(
            session.sample_grid().or_invariant("committed root"),
            if cancel_stage != 0 {
                previous.clone()
            } else {
                grid.clone()
            }
        );
    }
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn bounded_grid_enlarges_root_for_chunk_alignment() {
    check_enlarged_root(BitGrid::from_cells(&[(-23, 40), (-8, 40), (-23, 55)]));
    check_enlarged_root(BitGrid::from_cells(&[
        (1, 1),
        (8, 1),
        (16, 1),
        (1, 8),
        (1, 16),
        (16, 16),
    ]));
}

#[cfg(feature = "pooled-loader-scratch")]
fn check_enlarged_root(grid: BitGrid) {
    use std::sync::atomic::AtomicBool;

    let mut owner = prepared(HashLifeSession::new().into_grid_preparation(grid.clone()));
    assert_eq!(
        owner.geometry.or_invariant("aligned geometry").level.get(),
        5
    );
    assert!(owner.begin_reserved_admission());
    let mut admitted = false;
    for _ in 0..100_000 {
        match owner.poll_reserved_admission(false) {
            None => {}
            Some(Ok(true)) => {
                admitted = true;
                break;
            }
            result => crate::invariant_failure!("admission: {result:?}"),
        }
    }
    assert!(admitted);
    assert!(owner.begin_bounded_build());
    let cancelled = AtomicBool::new(false);
    let mut finished = false;
    for _ in 0..100_000 {
        match owner.poll_bounded_build(&cancelled) {
            None => {}
            Some(Ok(true)) => {
                finished = true;
                break;
            }
            result => crate::invariant_failure!("build: {result:?}"),
        }
    }
    assert!(finished);
    let (mut session, original) = owner.into_parts();
    assert_eq!(original, grid);
    assert_eq!(session.sample_grid().or_invariant("loaded grid"), grid);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn loader_growth_selects_a_smaller_admissible_batch() {
    let mut session = HashLifeSession::new();
    session.engine.scheduler_active = true;
    session.engine.id_capacity.canonical_count = session.engine.canonical_caches.shapes.len() + 1;
    let limit = session.limits.hard_memory_bytes;
    let mut admission = super::admission::GridAdmission::growth(limit);
    session.engine.begin_allocation_transaction(limit);
    let mut finished = false;
    for _ in 0..100_000 {
        let mut budget = 4096;
        match admission.poll_growth(&mut session, &mut budget) {
            Ok(false) => {}
            Ok(true) => {
                finished = true;
                break;
            }
            Err(error) => crate::invariant_failure!("adaptive growth: {error:?}"),
        }
    }
    assert!(finished);
    assert_eq!(admission.selected_growth_quota(), 1);
    assert!(session.engine.take_allocation_failure().is_none());
    session.engine.scheduler_active = false;
}
