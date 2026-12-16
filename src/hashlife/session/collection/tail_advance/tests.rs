#[cfg(feature = "gc-between-jumps")]
use super::Owner;
use super::{
    Arc, AtomicBool, BitGrid, HashLifeAdvanceError, HashLifeAdvancePoll, HashLifeLimits,
    HashLifeSession, Ordering, Phase, RequiredExt,
};
use crate::generators::random_soup;

#[cfg(feature = "gc-between-jumps")]
#[cfg(feature = "reserved-gc-step")]
#[test]
fn jump_boundaries_preserve_reserved_preparation_below_soft_limit() {
    let grid = random_soup(24, 24, 37, 0xa923);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("load");
    assert!(session.allocated_bytes() < session.limits().soft_memory_bytes);
    let mut advance = session.into_jump_polled_advance(1);
    assert!(matches!(advance.phase, Phase::Prepare));
    assert!(advance.reserved.preparation().is_some());
    assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
    assert!(matches!(advance.phase, Phase::Prepare));
    let mut session = advance.into_session();
    assert_eq!(session.generation(), 0);
    assert_eq!(session.sample_grid().or_invariant("retained source"), grid);
}

#[cfg(feature = "gc-between-jumps")]
#[cfg(feature = "reserved-gc-step")]
#[test]
fn refused_automatic_preparation_preserves_the_pending_mark_phase() {
    let grid = random_soup(24, 24, 37, 0x9d);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("load");
    let before = session.allocated_bytes();
    let cap = before + size_of::<super::HashLifeOwnedAdvance>() as u128 + 1;
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: before,
        hard_memory_bytes: cap,
    });
    let mut advance = session.into_polled_advance(1);
    assert!(matches!(advance.phase, Phase::Prepare));
    for _ in 0..100 {
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        if !matches!(advance.phase, Phase::Prepare) {
            break;
        }
    }
    assert!(matches!(advance.phase, Phase::Mark));
    let mut session = advance.into_session();
    assert_eq!(session.generation(), 0);
    assert_eq!(session.sample_grid().or_invariant("unchanged"), grid);
}

#[cfg(feature = "gc-between-jumps")]
#[test]
fn committed_jump_boundaries_preserve_progress_and_cancellation() {
    let grid = random_soup(24, 24, 37, 0x7132);
    let mut expected = HashLifeSession::new();
    expected.try_load_grid(&grid).or_invariant("reference root");
    expected.advance_root(3).or_invariant("reference advance");
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("root");
    let mut advance = session.into_jump_polled_advance(3);
    assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
    let mut session = advance.into_session();
    assert_eq!(session.generation(), 1);
    let mut resumed = session.into_jump_polled_advance(2);
    let result = loop {
        match resumed.poll() {
            HashLifeAdvancePoll::Pending => {}
            HashLifeAdvancePoll::Complete(result) => break result,
        }
    };
    assert_eq!(
        result.or_invariant("remaining advance").reached_generation,
        3
    );
    session = resumed.into_session();
    assert_eq!(
        session.sample_grid().or_invariant("result"),
        expected.sample_grid().or_invariant("reference")
    );
}

#[cfg(feature = "gc-between-jumps")]
#[test]
fn committed_jump_publishes_root_and_enters_bounded_mark() {
    let mut session = HashLifeSession::new();
    let grid = random_soup(48, 48, 37, 0x9532);
    session.try_load_grid(&grid).or_invariant("root");
    let hard = session.allocated_bytes() * 8;
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: 0,
        hard_memory_bytes: hard,
    });
    let mut advance = session.into_jump_polled_advance(3);
    let mut polls = 0;
    let mut before_jump = None;
    loop {
        if advance.phase == Phase::Advance
            && let Owner::Session(session) = &advance.owner
            && session.current_generation == 0
        {
            before_jump = Some(session.engine.stats.gc.gc_runs);
        }
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        polls += 1;
        assert!(polls < 100_000);
        if let Owner::Session(session) = &advance.owner
            && session.current_generation == 1
        {
            assert_eq!(Some(session.engine.stats.gc.gc_runs), before_jump);
            assert_eq!(advance.phase, Phase::Mark);
            assert!(session.engine.at_gc_safepoint());
            assert_eq!(
                session.engine.retained_roots.first().copied(),
                session.current_root
            );
            break;
        }
    }
    assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
    let mut session = advance.into_session();
    assert_eq!(session.current_generation, 1);
    let mut expected = HashLifeSession::new();
    expected.try_load_grid(&grid).or_invariant("reference root");
    expected.advance_root(1).or_invariant("reference step");
    assert_eq!(
        session.sample_grid().or_invariant("result"),
        expected.sample_grid().or_invariant("reference")
    );
}

#[cfg(feature = "gc-between-jumps")]
#[test]
fn committed_jump_boundary_rejects_whole_request_overflow() {
    let mut session = HashLifeSession::new();
    session
        .try_load_grid_at_generation(&BitGrid::from_cells(&[(0, 0)]), u64::MAX - 1)
        .or_invariant("root");
    let mut advance = session.into_jump_polled_advance(3);
    assert!(matches!(
        advance.poll(),
        HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::GenerationOverflow {
            completed_generations: 0,
            ..
        }))
    ));
    assert_eq!(advance.into_session().generation(), u64::MAX - 1);
}

#[cfg(feature = "gc-between-jumps")]
#[test]
fn internal_segment_returns_only_after_first_committed_jump() {
    let grid = random_soup(24, 24, 37, 0x8a72);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("root");
    let first = session
        .advance_root_impl(3, true, true)
        .or_invariant("first jump");
    assert_eq!(first.requested_generations, 3);
    assert_eq!(first.completed_generations, 1);
    assert_eq!(session.generation(), 1);
    session.advance_root(2).or_invariant("remaining jumps");
    let mut expected = HashLifeSession::new();
    expected.try_load_grid(&grid).or_invariant("reference root");
    expected.advance_root(3).or_invariant("reference advance");
    assert_eq!(
        session.sample_grid().or_invariant("result"),
        expected.sample_grid().or_invariant("reference")
    );
}

#[test]
fn scattered_shape_reclaim_yields_and_cancels_without_losing_cells() {
    let mut session = HashLifeSession::new();
    let mut grid = random_soup(96, 96, 37, 0x2398_1827);
    session.try_load_grid(&grid).or_invariant("first root");
    grid.set(47, 47, !grid.get(47, 47));
    session.try_load_grid(&grid).or_invariant("second root");
    let hard = session.allocated_bytes() * 6 / 5;
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: 0,
        hard_memory_bytes: hard,
    });
    let pause = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let mut advance = session.into_polled_advance_interruptible(1, pause.clone(), stop);
    let mut polls = 0;
    while advance.phase != Phase::ShapeReclaim {
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        polls += 1;
        assert!(polls < 100_000);
    }
    assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
    pause.store(true, Ordering::Relaxed);
    assert!(matches!(
        advance.poll(),
        HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled { .. }))
    ));
    let mut session = advance.into_session();
    assert_eq!(session.generation(), 0);
    assert_eq!(session.sample_grid().or_invariant("same cells"), grid);
    pause.store(false, Ordering::Relaxed);
    let mut retry = session.into_polled_advance(1);
    let mut polls = 0;
    while retry.phase != Phase::ShapeReclaim {
        assert_eq!(retry.poll(), HashLifeAdvancePoll::Pending);
        polls += 1;
        assert!(polls < 100_000);
    }
    let mut session = retry.into_session();
    assert_eq!(session.sample_grid().or_invariant("retry cells"), grid);
}

#[test]
fn polled_advance_yields_reclaims_and_preserves_exact_state() {
    let mut session = HashLifeSession::new();
    let small = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let large = random_soup(512, 512, 37, 0x1f12_4312_8821_aa03);
    session.try_load_grid(&small).or_invariant("small loads");
    session.try_load_grid(&large).or_invariant("large loads");
    session.try_load_grid(&small).or_invariant("small reloads");
    let hard = session.allocated_bytes() * 2;
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: 0,
        hard_memory_bytes: hard,
    });
    let pause = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let mut advance = session.into_polled_advance_interruptible(1, pause.clone(), stop);
    while advance.phase != Phase::Reclaim {
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
    }
    assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
    assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
    pause.store(true, Ordering::Relaxed);
    assert_eq!(
        advance.poll(),
        HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
            starting_generation: 0,
            requested_delta: 1,
            completed_generations: 0,
            reached_generation: 0,
        }))
    );
    let mut session = advance.into_session();
    assert_eq!(session.current_generation, 0);
    assert_eq!(session.sample_grid().or_invariant("cancelled cells"), small);
    let mut advance = session.into_polled_advance(1);
    let mut polls = 0;
    let result = loop {
        match advance.poll() {
            HashLifeAdvancePoll::Pending => {
                polls += 1;
                assert!(polls < 10_000);
            }
            HashLifeAdvancePoll::Complete(result) => break result,
        }
    };
    assert!(polls > 1);
    assert!(advance.released_bytes() > 0);
    assert_eq!(
        result.or_invariant("advance completes").reached_generation,
        1
    );
    let mut session = advance.into_session();
    assert_eq!(session.sample_grid().or_invariant("exact cells"), small);
}

#[test]
fn urgent_pressure_uses_the_same_synchronous_fallback() {
    fn fixture() -> HashLifeSession {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]))
            .or_invariant("root loads");
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: 0,
            hard_memory_bytes: 1,
        });
        session
    }
    let expected = fixture().advance_root(1);
    let mut advance = fixture().into_polled_advance(1);
    assert_eq!(advance.poll(), HashLifeAdvancePoll::Complete(expected));
}
