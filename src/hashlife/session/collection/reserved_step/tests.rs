use super::{
    super::HashLifeAdvancePoll, super::HashLifeTailPoll, Arc, AtomicBool, BitGrid,
    HashLifeAdvanceError, HashLifeEngine, HashLifeLimits, HashLifeOwnedAdvance, HashLifeSession,
    JoinWorkspace, RequiredExt, Stream, crop_nibbles,
};
use crate::generators::random_soup;
use crate::life::step_grid;
use std::sync::atomic::Ordering;

#[test]
fn every_crop_preserves_each_physical_quadrant() {
    for bits in 0..=u16::MAX {
        let mut expected = [0_usize; 4];
        for y in 0..4 {
            for x in 0..4 {
                let cell = usize::from((bits >> (4 * y + x)) & 1);
                expected[(y / 2) * 2 + x / 2] |= cell << (2 * (y % 2) + x % 2);
            }
        }
        assert_eq!(crop_nibbles(bits), expected, "crop {bits:#06x}");
    }
}

#[test]
fn zero_block_checks_diagonal_halo_and_skips_empty_region() {
    let mut engine = HashLifeEngine::default();
    let live = engine.live_leaf;
    let dead = engine.dead_leaf;
    let single = engine.join(live, dead, dead, dead);
    let empty1 = engine.empty(1);
    let tile = engine.join(single, empty1, empty1, empty1);
    let empty2 = engine.empty(2);
    let quadrant = engine.join(empty2, empty2, empty2, tile);
    let empty3 = engine.empty(3);
    let half = engine.join(quadrant, empty3, empty3, empty3);
    let empty4 = engine.empty(4);
    let root = engine.join(half, empty4, empty4, empty4);
    assert_eq!(engine.node_columns.level(root), 5);
    assert!(!Stream::zero_block(&engine, root, 5, 2, 2, 1));
    assert!(Stream::zero_block(&engine, root, 5, 4, 4, 1));
    assert!(!Stream::zero_block(&engine, root, 5, 0, 0, 3));
}

#[test]
fn cancellation_before_completed_stream_publication_keeps_the_old_root() {
    let mut session = HashLifeSession::new();
    let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (8, 9)]);
    session.try_load_grid(&grid).or_invariant("load");
    assert!(session.reserve_step_rows(4096));
    let root = session.current_root;
    let origin = (session.current_origin_x, session.current_origin_y);
    let mut stream = Stream::new(&session).or_invariant("stream");
    let stop = Arc::new(AtomicBool::new(true));
    let tokens = [Arc::clone(&stop), Arc::new(AtomicBool::new(false))];
    let total = 1_u32 << (2 * (stream.level - 1));
    for _ in 0..100_000 {
        assert!(stream.poll(&mut session, Some(&tokens)).is_none());
        if stream.next == total
            && matches!(stream.phase, super::BuildPhase::Carry { depth, .. } if depth == stream.level - 2)
        {
            // Poll the final carry too: it must not publish while cancelled.
            for _ in 0..1_000 {
                assert!(stream.poll(&mut session, Some(&tokens)).is_none());
            }
            assert_eq!(session.current_root, root);
            assert_eq!((session.current_origin_x, session.current_origin_y), origin);
            assert_eq!(session.current_generation, 0);
            assert!(session.engine.scheduler_active);
            return;
        }
    }
    crate::invariant_failure!("stream did not reach its final carry");
}

#[test]
fn failed_stream_defers_cleanup_and_preserves_exact_error() {
    let mut session = HashLifeSession::new();
    let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (8, 9)]);
    session.try_load_grid(&grid).or_invariant("load");
    assert!(session.reserve_step_rows(4096));
    let mut stream = Stream::new(&session).or_invariant("stream");
    let root = session.current_root.or_invariant("root");
    session.engine.result_caches.bounds.insert(
        root,
        crate::hashlife::RelativeBounds {
            min_x: 0,
            min_y: 0,
            max_x: 1,
            max_y: 1,
        },
    );
    session.engine.scheduler_active = true;
    session
        .engine
        .begin_allocation_transaction(session.limits.hard_memory_bytes);
    session.engine.reject_allocation(19);
    let saved = (
        session.current_root,
        session.current_origin_x,
        session.current_origin_y,
        session.current_generation,
        session.root_is_centered,
    );
    let error = session
        .take_reserved_segment_allocation_error(saved, 0, 1)
        .or_invariant("failure");
    assert!(matches!(
        error,
        HashLifeAdvanceError::AllocationFailed {
            requested_bytes: 19,
            ..
        }
    ));
    assert!(session.engine.scheduler_active);
    assert!(session.engine.result_caches.bounds.get(&root).is_some());
    stream.started = true;
    stream.pending_failure = Some(error);
    assert_eq!(stream.poll(&mut session, None), Some(Err(error)));
    assert!(session.engine.at_gc_safepoint());
    assert!(session.engine.result_caches.bounds.get(&root).is_none());
    assert_eq!(session.generation(), 0);
    assert_eq!(session.sample_grid().or_invariant("retained board"), grid);
}

#[test]
fn interrupted_stream_keeps_published_root_and_can_retry() {
    let mut session = HashLifeSession::new();
    let grid = random_soup(95, 107, 37, 0x8192);
    session.try_load_grid(&grid).or_invariant("loaded");
    session.shift_origin(-401, 257).or_invariant("shift");
    let initial = session.sample_grid().or_invariant("read source");
    let expected = step_grid(&initial);
    let mut initial_snapshot = Vec::new();
    assert!(
        session
            .write_binary_snapshot(&mut initial_snapshot)
            .or_invariant("snapshot")
    );
    assert!(session.reserve_step_rows(16_384));
    #[cfg(feature = "resumable-gc")]
    assert!(!session.engine.node_columns.has_free_slots());
    let pause = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let mut op = session.into_reserved_step(pause.clone(), stop.clone());
    let mut count = 0;
    loop {
        assert_eq!(op.poll(), HashLifeAdvancePoll::Pending);
        if op.stream_progress() > 100 {
            break;
        }
        count += 1;
        assert!(count < 100_000);
    }
    assert!(op.stream_gc_guard_active());
    pause.store(true, Ordering::Relaxed);
    assert!(matches!(
        op.poll(),
        HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
            completed_generations: 0,
            ..
        }))
    ));
    let mut session = op.into_session();
    assert!(session.engine.at_gc_safepoint());
    assert_eq!(session.generation(), 0);
    assert_eq!(
        session.sample_grid().or_invariant("after cancellation"),
        initial
    );
    // The abandoned stream held unpublished node IDs. Once it is dropped,
    // mark and reclaim those nodes before retrying from the published root.
    #[cfg(feature = "resumable-gc")]
    {
        let mut mark_polls = 0;
        while session.poll_gc_dead_tail_segments().is_none() {
            mark_polls += 1;
            assert!(mark_polls < 100_000);
        }
        let mut reclaim = super::super::tail::begin_scattered_owned(session);
        let mut slices = 0;
        loop {
            let status = reclaim.poll();
            if matches!(status, HashLifeTailPoll::Complete) {
                break;
            }
            assert!(
                matches!(status, HashLifeTailPoll::Pending),
                "abandoned nodes must be reclaimable"
            );
            slices += 1;
            assert!(slices < 100_000);
        }
        assert!(slices > 0);
        session = reclaim.into_session();
        assert!(session.engine.node_columns.has_free_slots());
        assert_eq!(
            session.sample_grid().or_invariant("reclaimed root"),
            initial
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(initial_snapshot.as_slice())
            .or_invariant("restore prior snapshot");
        assert_eq!(
            restored.sample_grid().or_invariant("snapshot cells"),
            initial
        );
    }
    pause.store(false, Ordering::Relaxed);
    for (generation, board) in [(1, expected.clone()), (2, step_grid(&expected))] {
        let mut op = session.into_reserved_step(pause.clone(), stop.clone());
        loop {
            match op.poll() {
                HashLifeAdvancePoll::Complete(result) => {
                    assert!(result.is_ok(), "{result:?}");
                    break;
                }
                HashLifeAdvancePoll::Pending => {
                    count += 1;
                    assert!(count < 200_000);
                }
            }
        }
        assert!(op.stream_progress() > 0);
        session = op.into_session();
        assert_eq!(session.generation(), generation);
        assert_eq!(session.sample_grid().or_invariant("stream result"), board);
        let mut bytes = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut bytes)
                .or_invariant("write snapshot")
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(bytes.as_slice())
            .or_invariant("reload");
        assert_eq!(restored.generation(), generation);
        assert_eq!(restored.sample_grid().or_invariant("restored"), board);
    }
}
#[test]
fn reserved_step_refuses_underfunded_rows_without_replacing_cells() {
    let grid = random_soup(64, 64, 43, 782);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("loaded");
    let before = session.allocated_bytes();
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: before,
        hard_memory_bytes: before,
    });
    assert!(!session.reserve_step_rows(16384));
    assert_eq!(session.allocated_bytes(), before);
    assert_eq!(session.generation(), 0);
    session.set_limits(HashLifeLimits::default());
    assert_eq!(session.sample_grid().or_invariant("still loaded"), grid);
}

#[test]
fn denied_row_preparation_discards_unpublished_join_workspace() {
    let grid = random_soup(64, 64, 43, 782);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("loaded");
    assert_eq!(session.engine.node_columns.join_workspace.capacity(), 0);
    let before = session.allocated_bytes();
    let limit =
        before + size_of::<HashLifeOwnedAdvance>() as u128 + size_of::<JoinWorkspace>() as u128;
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: limit,
        hard_memory_bytes: limit,
    });
    assert!(!session.reserve_step_rows(16384));
    assert_eq!(session.engine.node_columns.join_workspace.capacity(), 0);
    assert_eq!(session.engine.allocation_transient_reserved, 0);
    assert_eq!(session.generation(), 0);
    session.set_limits(HashLifeLimits::default());
    assert_eq!(session.sample_grid().or_invariant("still loaded"), grid);
}

#[test]
fn prepared_ordinary_advance_commits_two_ticks_and_matches_scalar() {
    let initial = random_soup(32, 35, 37, 0x6a21);
    let expected = step_grid(&step_grid(&initial));
    let mut session = HashLifeSession::new();
    session.try_load_grid(&initial).or_invariant("initial load");
    assert!(session.reserve_step_rows(16_384));
    assert!(session.reserve_gc_shape_workspace(20_000));
    let mut advance = session.into_polled_advance(2);
    assert!(advance.has_prepared_stream());
    let result = loop {
        match advance.poll() {
            HashLifeAdvancePoll::Pending => {}
            HashLifeAdvancePoll::Complete(result) => break result.or_invariant("advance"),
        }
    };
    assert_eq!(
        (result.starting_generation, result.reached_generation),
        (0, 2)
    );
    assert_eq!(
        (result.requested_generations, result.completed_generations),
        (2, 2)
    );
    let mut session = advance.into_session();
    assert_eq!(session.sample_grid().or_invariant("result"), expected);
}

#[test]
fn cancellation_after_one_prepared_tick_preserves_committed_state() {
    let initial = random_soup(32, 35, 37, 0x6a22);
    let expected = step_grid(&initial);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&initial).or_invariant("initial load");
    assert!(session.reserve_step_rows(16_384));
    assert!(session.reserve_gc_shape_workspace(20_000));
    let pause = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let mut advance = session.into_polled_advance_interruptible(2, pause.clone(), stop);
    assert!(advance.has_prepared_stream());
    while advance.committed_generation() == 0 {
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
    }
    pause.store(true, Ordering::Relaxed);
    assert_eq!(
        advance.poll(),
        HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
            starting_generation: 0,
            requested_delta: 2,
            completed_generations: 1,
            reached_generation: 1,
        }))
    );
    let session = advance.into_session();
    assert_eq!(session.generation(), 1);
    let retry = session.into_polled_advance(1);
    assert!(retry.has_prepared_stream());
    let mut session = retry.into_session();
    assert_eq!(
        session.sample_grid().or_invariant("committed result"),
        expected
    );
}

#[test]
fn ordinary_retry_rechecks_the_current_cap_after_each_commit() {
    let mut expected = random_soup(32, 35, 37, 0x6a23);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&expected)
        .or_invariant("initial load");
    assert!(session.reserve_step_rows(16_384));
    assert!(session.reserve_gc_shape_workspace(20_000));
    for generation in 1..=2 {
        let mut advance = session.into_polled_advance(1);
        assert!(advance.has_prepared_stream());
        while let HashLifeAdvancePoll::Pending = advance.poll() {}
        session = advance.into_session();
        assert_eq!(session.generation(), generation);
        expected = step_grid(&expected);
    }
    let cap = session.allocated_bytes();
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: cap,
        hard_memory_bytes: cap,
    });
    let refused = session.into_polled_advance(1);
    assert!(!refused.has_prepared_stream());
    let mut session = refused.into_session();
    session.set_limits(HashLifeLimits::default());
    assert_eq!(session.sample_grid().or_invariant("last commit"), expected);
}

#[test]
fn changed_root_invalidates_prepared_admission() {
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&BitGrid::from_cells(&[(0, 0)]))
        .or_invariant("first load");
    assert!(session.reserve_step_rows(16_384));
    assert!(session.reserve_gc_shape_workspace(20_000));
    session
        .try_load_grid(&BitGrid::from_cells(&[(1, 1), (2, 2), (3, 3)]))
        .or_invariant("replacement");
    let advance = session.into_polled_advance(1);
    assert!(!advance.has_prepared_stream());
}
#[test]
fn final_carry_cancel_then_clear_does_not_rebuild_the_result() {
    let mut session = HashLifeSession::new();
    let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (8, 9)]);
    session.try_load_grid(&grid).or_invariant("load");
    assert!(session.reserve_step_rows(4096));
    let root = session.current_root.or_invariant("root");
    let mut stream = Stream::new(&session).or_invariant("stream");
    let child = session
        .engine
        .node_columns
        .quadrants(root)
        .into_iter()
        .find(|&node| session.engine.node_columns.population(node) != 0)
        .or_invariant("nonempty child");
    // Construct the reachable final-carry shape directly, avoiding unrelated
    // tile acquisition and ensuring the nonempty path performs its join.
    let depth = stream.level - 2;
    stream.siblings[depth as usize] = [child; 3];
    stream.phase = super::BuildPhase::Carry {
        node: child,
        depth,
        path: 3,
    };
    let token = Arc::new(AtomicBool::new(true));
    let tokens = [Arc::clone(&token), Arc::new(AtomicBool::new(false))];
    let mut completed = None;
    for _ in 0..1000 {
        let observed = stream.poll(&mut session, Some(&tokens));
        assert!(
            observed.is_none(),
            "unexpected intermediate result: {observed:?}"
        );
        if let super::BuildPhase::Carry { node, depth, .. } = stream.phase
            && depth == stream.level - 2
            && session.engine.node_columns.level(node) == stream.level
        {
            completed = Some(node);
            break;
        }
    }
    let completed = completed.or_invariant("fixture reached completed final join");
    assert_eq!(session.current_root, Some(root));
    assert_eq!(session.current_generation, 0);
    token.store(false, Ordering::Relaxed);
    let result = stream
        .poll(&mut session, Some(&tokens))
        .or_invariant("retry must finish");
    result.or_invariant("retry succeeds");
    assert_eq!(session.current_root, Some(completed));
    assert_eq!(session.current_generation, 1);
}
