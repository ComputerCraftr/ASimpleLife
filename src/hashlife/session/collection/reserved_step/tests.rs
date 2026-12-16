use super::{
    super::HashLifeAdvancePoll, super::HashLifeTailPoll, Arc, AtomicBool, BitGrid,
    HashLifeAdvanceError, HashLifeEngine, HashLifeLimits, HashLifeOwnedAdvance, HashLifeSession,
    JoinWorkspace, RequiredExt, Stream, crop_nibbles,
};
use crate::generators::random_soup;
use crate::life::step_grid;
use std::sync::atomic::Ordering;

#[cfg(feature = "bounded-stream-continuation")]
#[test]
fn short_continuation_bounds_work_and_rejects_overflow() {
    let mut grid = BitGrid::empty();
    grid.set(0, 0, true);
    grid.set(1151, 1023, true);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("load");
    let root = session.current_root.or_invariant("root");
    assert_eq!(session.engine.node_columns.level(root), 11);
    assert!(!Stream::supports_horizon(&session, 3));
    assert!(Stream::supports_requested_horizon(&session, 3));
    assert!(!Stream::supports_requested_horizon(&session, 0));
    assert!(!Stream::supports_requested_horizon(&session, 5));
    session.current_generation = u64::MAX - 1;
    assert!(!Stream::supports_requested_horizon(&session, 3));
    let mut overflow = session.into_jump_polled_advance(3);
    assert!(!overflow.has_prepared_stream());
    let failure = loop {
        if let HashLifeAdvancePoll::Complete(result) = overflow.poll() {
            break result;
        }
    };
    assert!(matches!(
        failure,
        Err(HashLifeAdvanceError::GenerationOverflow { .. })
    ));
    let mut session = overflow.into_session();
    assert_eq!(session.generation(), u64::MAX - 1);
    session.current_generation = u64::MAX;
    assert!(!Stream::supports_requested_horizon(&session, 3));
}

#[cfg(feature = "bounded-stream-continuation")]
#[test]
fn short_continuation_rechecks_origin_after_each_commit() {
    let mut grid = BitGrid::empty();
    grid.set(0, 0, true);
    grid.set(1151, 1023, true);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("load");
    let delta = (i64::MIN + 3)
        .checked_sub(session.current_origin_x)
        .or_invariant("representable shift");
    session.shift_origin(delta, 0).or_invariant("shift");
    assert!(Stream::supports_requested_horizon(&session, 3));
    assert!(session.reserve_step_rows(16_384));
    assert!(session.reserve_gc_shape_workspace(20_000));
    let mut advance = session.into_polled_advance(1);
    assert!(advance.has_prepared_stream());
    let result = loop {
        if let HashLifeAdvancePoll::Complete(result) = advance.poll() {
            break result;
        }
    };
    result.or_invariant("first tick");
    let mut session = advance.into_session();
    assert_eq!(session.current_origin_x, i64::MIN + 1);
    assert!(Stream::new(&session).is_none());
    let before = session.sample_grid().or_invariant("committed grid");
    let mut next = session.into_polled_advance(2);
    assert!(!next.has_prepared_stream());
    let result = loop {
        if let HashLifeAdvancePoll::Complete(result) = next.poll() {
            break result;
        }
    };
    let mut session = next.into_session();
    match result {
        Ok(_) => assert_eq!(
            session.sample_grid().or_invariant("result"),
            step_grid(&step_grid(&before))
        ),
        Err(HashLifeAdvanceError::CoordinateRangeExceeded {
            completed_generations: 0,
            ..
        }) => {
            assert_eq!(session.sample_grid().or_invariant("retained"), before);
        }
        other => crate::invariant_failure!("unexpected boundary result: {other:?}"),
    }
}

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
    stream.deferred = Some(Err(error));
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
fn interrupted_join_growth_releases_staged_storage_and_keeps_root() {
    let grid = random_soup(32, 32, 37, 0x42);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("load");
    let root = session.current_root;
    let rows = session.engine.node_count() + 256;
    assert!(session.reserve_step_rows(rows));
    let mut stream = Stream::new(&session).or_invariant("stream");
    session.engine.scheduler_active = true;
    session
        .engine
        .node_columns
        .join_workspace
        .push(JoinWorkspace::default());
    session
        .engine
        .begin_allocation_transaction(session.limits.hard_memory_bytes);
    assert!(
        !stream
            .poll_growth(&mut session.engine)
            .or_invariant("staged")
    );
    assert!(stream.has_active_growth(&session.engine));
    stream.abort_growth(&mut session.engine);
    session.engine.scheduler_active = false;
    session.engine.allocation_hard_limit = session.limits.hard_memory_bytes;
    assert_eq!(session.engine.allocation_transient_reserved, 0);
    assert_eq!(session.current_root, root);
    assert_eq!(session.sample_grid().or_invariant("unchanged"), grid);
}

#[test]
fn public_growth_cancellation_restores_root_and_retries() {
    let grid = random_soup(128, 128, 37, 0x6123);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("load");
    let used = session.allocated_bytes();
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: 0,
        hard_memory_bytes: used * 3 / 2,
    });
    let pause = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let mut advance = session.into_polled_advance_interruptible(1, Arc::clone(&pause), stop);
    for _ in 0..1_000_000 {
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        if advance.growth_is_pending() {
            break;
        }
    }
    assert!(
        advance.growth_is_pending(),
        "fixture must reach a live staged growth"
    );
    pause.store(true, Ordering::Relaxed);
    assert!(matches!(
        advance.poll(),
        HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
            reached_generation: 0,
            ..
        }))
    ));
    let mut session = advance.into_session();
    assert_eq!(session.engine.allocation_transient_reserved, 0);
    assert_eq!(session.generation(), 0);
    assert_eq!(session.sample_grid().or_invariant("root preserved"), grid);
    pause.store(false, Ordering::Relaxed);
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: 0,
        hard_memory_bytes: used * 4,
    });
    let mut retry = session.into_polled_advance(1);
    let mut result = None;
    for _ in 0..1_000_000 {
        if let HashLifeAdvancePoll::Complete(done) = retry.poll() {
            result = Some(done);
            break;
        }
    }
    assert_eq!(
        result
            .or_invariant("bounded retry")
            .or_invariant("retry")
            .reached_generation,
        1
    );
    assert_eq!(
        retry.into_session().sample_grid().or_invariant("exact"),
        step_grid(&grid)
    );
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
    let mut workspace = JoinWorkspace {
        siblings: [[root; 3]; 11],
        ..JoinWorkspace::default()
    };
    workspace.siblings[depth as usize] = [child; 3];
    session.engine.node_columns.join_workspace.push(workspace);
    stream.workspace_started = true;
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

#[cfg(feature = "future-memory-audit")]
#[test]
fn relocation_plan_maps_live_and_pending_without_publishing() {
    let grid = random_soup(64, 64, 37, 0x72a9);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("load");
    assert!(session.reserve_step_rows(session.engine.node_count() + 16384));
    let root = session.current_root;
    let mut stream = Stream::new(&session).or_invariant("stream");
    assert!(stream.poll(&mut session, None).is_none());
    assert!(stream.begin_relocation_plan(&mut session.engine));
    let mut live = 0;
    for _ in 0..100_000 {
        match stream.poll_relocation_plan(&mut session.engine) {
            Some((true, count, spare)) => {
                live = count;
                assert_eq!(spare, session.engine.node_columns.capacity() - live);
                break;
            }
            Some((false, 0, 0)) => {}
            _ => crate::invariant_failure!("relocation plan refused"),
        }
    }
    assert!(live > 0);
    #[cfg(feature = "pooled-loader-scratch")]
    let plan = session
        .engine
        .node_columns
        .relocation_first()
        .or_invariant("ready plan");
    #[cfg(not(feature = "pooled-loader-scratch"))]
    let plan = session
        .engine
        .node_columns
        .join_first()
        .and_then(|workspace| workspace.relocation.as_ref())
        .or_invariant("ready plan");
    let workspace = session
        .engine
        .node_columns
        .join_first()
        .or_invariant("join workspace");
    for node in workspace
        .nibbles
        .iter()
        .chain(workspace.empty_levels.iter())
        .flatten()
    {
        assert!(session.engine.node_columns.is_marked(node.index()));
    }
    for node in workspace.siblings.iter().flatten() {
        assert!(session.engine.node_columns.is_marked(node.index()));
    }
    if let Some(join) = &workspace.join {
        for node in join.pending_children() {
            assert!(session.engine.node_columns.is_marked(node.index()));
        }
    }
    match &stream.phase {
        super::BuildPhase::Tile { .. } => {}
        super::BuildPhase::Empty { node, .. } | super::BuildPhase::Carry { node, .. } => {
            assert!(session.engine.node_columns.is_marked(node.index()));
        }
        super::BuildPhase::Crop { children, .. } => {
            for node in children {
                assert!(session.engine.node_columns.is_marked(node.index()));
            }
        }
    }
    if let Some(Ok(node)) = stream.deferred {
        assert!(session.engine.node_columns.is_marked(node.index()));
    }
    assert!(session.engine.stats.gc.gc_engine_slice_max_units <= 4096);
    let mut rank = 0;
    for index in 0..session.engine.node_count() {
        if session.engine.node_columns.is_marked(index) {
            let node = super::NodeId::try_from(index).or_invariant("node");
            let mut budget = 64;
            let mapped = plan
                .mapped(&session.engine, node, &mut budget)
                .or_invariant("mapped");
            assert_eq!(mapped.index(), rank);
            rank += 1;
        }
    }
    assert_eq!(rank, live);
    assert!(stream.begin_relocation_stage(&mut session.engine));
    let mut staged = None;
    for _ in 0..100_000 {
        match stream.poll_relocation_stage(&mut session.engine) {
            Some((true, fixed, required, available, copied, tail_segments, last_live)) => {
                staged = Some((fixed, required, available, copied, tail_segments, last_live));
                break;
            }
            Some((false, _, _, _, _, _, _)) => {}
            _ => crate::invariant_failure!("staging refused"),
        }
    }
    let (fixed, required, available, copied, tail_segments, last_live) =
        staged.or_invariant("stage completed");
    assert_eq!(fixed + required, live);
    assert!(copied <= required && copied <= available);
    assert!(last_live <= live);
    assert!(
        tail_segments
            <= session
                .engine
                .node_count()
                .div_ceil(crate::hashlife::arena::NODE_SEGMENT_LEN)
    );
    assert_eq!(session.current_root, root);
    assert_eq!(session.current_generation, 0);
    stream.abort_growth(&mut session.engine);
    let mut completed = None;
    for _ in 0..1_000_000 {
        if let Some(result) = stream.poll(&mut session, None) {
            completed = Some(result);
            break;
        }
    }
    assert_eq!(
        completed
            .or_invariant("completed")
            .or_invariant("tick")
            .reached_generation,
        1
    );
    assert_eq!(
        session.sample_grid().or_invariant("exact"),
        step_grid(&grid)
    );
}

#[cfg(feature = "future-memory-audit")]
#[test]
fn relocation_plan_cancellation_returns_the_unmodified_session() {
    let grid = random_soup(64, 64, 37, 0x971);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("load");
    assert!(session.reserve_step_rows(session.engine.node_count() + 16384));
    let pause = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let mut advance = session.into_polled_advance_interruptible(1, Arc::clone(&pause), stop);
    let mut began = false;
    for _ in 0..100_000 {
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        if advance.audit_begin_relocation_plan() {
            began = true;
            break;
        }
    }
    assert!(began);
    assert_eq!(advance.audit_poll_relocation_plan(), Some((false, 0, 0)));
    pause.store(true, Ordering::Relaxed);
    assert_eq!(advance.audit_poll_relocation_plan(), None);
    assert!(matches!(
        advance.poll(),
        HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
            reached_generation: 0,
            ..
        }))
    ));
    let mut restored = advance.into_session();
    assert_eq!(restored.generation(), 0);
    assert_eq!(restored.sample_grid().or_invariant("preserved"), grid);
    #[cfg(feature = "pooled-loader-scratch")]
    assert!(restored.engine.node_columns.relocation_first().is_none());
    #[cfg(not(feature = "pooled-loader-scratch"))]
    assert!(
        restored
            .engine
            .node_columns
            .join_first()
            .is_some_and(|workspace| workspace.relocation.is_none())
    );
}

#[cfg(feature = "future-memory-audit")]
#[test]
fn partial_relocation_stage_cancels_into_the_original_session() {
    let mut session = HashLifeSession::new();
    let leaves = [session.engine.dead_leaf, session.engine.live_leaf];
    let mut first = Vec::new();
    for bits in 0..16 {
        first.push(session.engine.join(
            leaves[bits & 1],
            leaves[(bits >> 1) & 1],
            leaves[(bits >> 2) & 1],
            leaves[(bits >> 3) & 1],
        ));
    }
    let mut second = Vec::new();
    for i in 0..256 {
        second.push(
            session
                .engine
                .join(first[i & 15], first[i >> 4], first[0], first[0]),
        );
    }
    let mut third = Vec::new();
    for i in 0..4096 {
        third.push(
            session
                .engine
                .join(second[i & 255], second[i >> 8], second[0], second[0]),
        );
    }
    let mut frontier = third[3840..].to_vec();
    while frontier.len() > 4 {
        let (groups, remainder) = frontier.as_chunks::<4>();
        assert!(remainder.is_empty());
        frontier = groups
            .iter()
            .map(|q| session.engine.join(q[0], q[1], q[2], q[3]))
            .collect();
    }
    let root = session
        .engine
        .join(frontier[0], frontier[1], frontier[2], frontier[3]);
    session.current_root = Some(root);
    session.engine.record_retained_root(root);
    let expected = session.sample_grid().or_invariant("original grid");
    while session.engine.poll_incremental_mark().is_none() {}
    let mut reclaim = super::super::tail::begin_scattered_owned(session);
    loop {
        match reclaim.poll() {
            HashLifeTailPoll::Pending => {}
            HashLifeTailPoll::Complete => break,
            HashLifeTailPoll::Unavailable => crate::invariant_failure!("scattered fixture"),
        }
    }
    let mut session = reclaim.into_session();
    assert!(session.reserve_step_rows(session.engine.node_count() + 16384));
    let pause = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let mut advance = session.into_polled_advance_interruptible(1, Arc::clone(&pause), stop);
    let mut began = false;
    for _ in 0..100_000 {
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        if advance.audit_begin_relocation_plan() {
            began = true;
            break;
        }
    }
    assert!(began);
    for _ in 0..100_000 {
        match advance.audit_poll_relocation_plan() {
            Some((true, _, _)) => break,
            Some((false, 0, 0)) => {}
            _ => crate::invariant_failure!("plan refused"),
        }
    }
    assert!(advance.audit_begin_relocation_stage());
    let mut partial = false;
    for _ in 0..100_000 {
        match advance.audit_poll_relocation_stage() {
            Some((false, _, _, _, copied, _, _)) if copied > 0 => {
                partial = true;
                break;
            }
            Some((false, _, _, _, _, _, _)) => {}
            _ => break,
        }
    }
    assert!(
        partial,
        "fixture must stop after physical copies and before staging completes"
    );
    pause.store(true, Ordering::Relaxed);
    assert_eq!(advance.audit_poll_relocation_stage(), None);
    assert!(matches!(
        advance.poll(),
        HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
            reached_generation: 0,
            ..
        }))
    ));
    let mut restored = advance.into_session();
    assert_eq!(restored.generation(), 0);
    assert_eq!(
        restored.sample_grid().or_invariant("restored grid"),
        expected
    );
    pause.store(false, Ordering::Relaxed);
    let mut retry = restored.into_polled_advance(1);
    let mut result = None;
    for _ in 0..1_000_000 {
        if let HashLifeAdvancePoll::Complete(done) = retry.poll() {
            result = Some(done);
            break;
        }
    }
    assert!(result.or_invariant("retry completed").is_ok());
    assert_eq!(
        retry
            .into_session()
            .sample_grid()
            .or_invariant("retry grid"),
        step_grid(&expected)
    );
}

impl Stream {
    pub(in super::super) fn growth_is_pending(&self, engine: &HashLifeEngine) -> bool {
        self.has_active_growth(engine)
    }
}
