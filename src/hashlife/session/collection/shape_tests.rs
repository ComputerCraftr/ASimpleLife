use super::{BitGrid, HashLifeLimits, HashLifeSession, HashLifeShapeMarkPoll, NodeId};
use crate::RequiredExt;
use crate::generators::random_soup;
use std::collections::HashSet;

fn reference_live_shapes(session: &HashLifeSession) -> usize {
    let engine = &session.engine;
    let mut pending = vec![0_usize, 1];
    for index in 0..engine.node_count() {
        if engine.node_columns.is_marked(index) {
            let node = NodeId::try_from(index).or_invariant("fixture index");
            pending.push(engine.node_columns.identity_ref(node).index());
        }
    }
    let mut seen = HashSet::new();
    while let Some(shape) = pending.pop() {
        if !seen.insert(shape) {
            continue;
        }
        let key = engine.canonical_caches.shapes[shape].key;
        if key.level != 0 {
            pending.extend(key.children.map(|child| child.index()));
        }
    }
    seen.len()
}

#[test]
fn shape_mark_matches_live_closure_and_restarts_after_mutation() {
    let mut session = HashLifeSession::new();
    let mut grid = random_soup(96, 96, 37, 0x3829_8732_b214_e5d7);
    session.try_load_grid(&grid).or_invariant("fixture loads");
    while session.poll_gc_mark().is_none() {}
    let expected = reference_live_shapes(&session);
    let before = session.allocated_bytes();
    let mut polls = 0;
    let live = loop {
        polls += 1;
        assert!(polls < 100_000);
        match session.poll_gc_shape_mark() {
            HashLifeShapeMarkPoll::Pending => {}
            HashLifeShapeMarkPoll::Complete { live, total } => {
                assert_eq!(total, session.engine.canonical_caches.shapes.len());
                break live;
            }
            HashLifeShapeMarkPoll::Unavailable => crate::invariant_failure!("shape pass admitted"),
        }
    };
    assert!(polls > 1);
    assert_eq!(live, expected);
    assert!(session.allocated_bytes() > before);
    assert!(
        session.engine.stats.gc.gc_engine_slice_max_units <= crate::hashlife::gc::GC_SLICE_UNITS
    );
    grid.set(47, 47, !grid.get(47, 47));
    session
        .try_load_grid(&grid)
        .or_invariant("edited fixture loads");
    while session.poll_gc_mark().is_none() {}
    let expected_after = reference_live_shapes(&session);
    let mut polls = 0;
    loop {
        polls += 1;
        assert!(polls < 100_000);
        match session.poll_gc_shape_mark() {
            HashLifeShapeMarkPoll::Pending => {}
            HashLifeShapeMarkPoll::Complete { live, .. } => {
                assert_eq!(live, expected_after);
                break;
            }
            HashLifeShapeMarkPoll::Unavailable => crate::invariant_failure!("new pass admitted"),
        }
    }
    assert_eq!(
        session.sample_grid().or_invariant("exact edited grid"),
        grid
    );
}

#[test]
fn shape_mark_refuses_unfunded_scratch_without_poisoning_engine() {
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1)]))
        .or_invariant("fixture loads");
    while session.poll_gc_mark().is_none() {}
    let before = session.allocated_bytes();
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: before,
        hard_memory_bytes: before,
    });
    assert_eq!(
        session.poll_gc_shape_mark(),
        HashLifeShapeMarkPoll::Unavailable
    );
    assert_eq!(session.allocated_bytes(), before);
    assert!(!session.engine.allocation_failed());
    session.set_limits(HashLifeLimits::default());
    assert_eq!(session.sample_cell(0, 0), Some(true));
}

#[test]
fn cancelling_partial_shape_mark_releases_scratch_and_restarts() {
    let mut session = HashLifeSession::new();
    let mut grid = random_soup(96, 96, 37, 0x3829_8732_b214_e5d7);
    session.try_load_grid(&grid).or_invariant("fixture loads");
    while session.poll_gc_mark().is_none() {}
    let before = session.allocated_bytes();
    assert_eq!(session.poll_gc_shape_mark(), HashLifeShapeMarkPoll::Pending);
    assert!(session.allocated_bytes() > before);
    grid.set(47, 47, !grid.get(47, 47));
    session
        .try_load_grid(&grid)
        .or_invariant("edited fixture loads");
    assert!(session.engine.last_collection.pending_shape_mark.is_none());
    while session.poll_gc_mark().is_none() {}
    let expected = reference_live_shapes(&session);
    loop {
        match session.poll_gc_shape_mark() {
            HashLifeShapeMarkPoll::Pending => {}
            HashLifeShapeMarkPoll::Complete { live, .. } => {
                assert_eq!(live, expected);
                break;
            }
            HashLifeShapeMarkPoll::Unavailable => {
                crate::invariant_failure!("restarted pass admitted")
            }
        }
    }
    assert_eq!(session.sample_grid().or_invariant("edited root"), grid);
}

#[test]
fn reserved_shape_mark_workspace_survives_cancellation_and_restart() {
    let mut session = HashLifeSession::new();
    let grid = random_soup(96, 96, 37, 0x3829_8732_b214_e5d7);
    session.try_load_grid(&grid).or_invariant("fixture loads");
    while session.poll_gc_mark().is_none() {}
    let expected = reference_live_shapes(&session);
    assert!(session.reserve_gc_shape_workspace(200_000));
    let reserved = session.allocated_bytes();
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: reserved,
        hard_memory_bytes: reserved,
    });
    assert_eq!(session.poll_gc_shape_mark(), HashLifeShapeMarkPoll::Pending);
    assert_eq!(session.allocated_bytes(), reserved);
    session.engine.retire_shape_mark();
    assert_eq!(session.allocated_bytes(), reserved);
    let live = loop {
        match session.poll_gc_shape_mark() {
            HashLifeShapeMarkPoll::Pending => {}
            HashLifeShapeMarkPoll::Complete { live, .. } => break live,
            HashLifeShapeMarkPoll::Unavailable => {
                crate::invariant_failure!("reserved pass admitted")
            }
        }
    };
    assert_eq!(live, expected);
    assert_eq!(session.allocated_bytes(), reserved);
    assert!(
        session.engine.stats.gc.gc_engine_slice_max_units <= crate::hashlife::gc::GC_SLICE_UNITS
    );
}

#[test]
fn shape_workspace_preflight_refuses_without_mutating_state() {
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0)]))
        .or_invariant("fixture loads");
    let before = session.allocated_bytes();
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: before,
        hard_memory_bytes: before,
    });
    assert!(!session.reserve_gc_shape_workspace(200_000));
    assert_eq!(session.allocated_bytes(), before);
    assert!(!session.engine.allocation_failed());
    assert_eq!(session.sample_cell(0, 0), Some(true));
}

#[test]
fn staged_shape_workspace_preserves_existing_mark_and_rejects_stale_root() {
    let mut session = HashLifeSession::new();
    let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1)]);
    session.try_load_grid(&grid).or_invariant("fixture loads");
    let before = session.allocated_bytes();
    let staged = session
        .engine
        .stage_shape_mark_workspace(200_000, u128::MAX)
        .or_invariant("workspace staged")
        .or_invariant("replacement needed");
    assert!(staged.allocated_bytes() > 0);
    assert!(session.engine.staged_shape_mark_is_current(&staged));
    assert_eq!(session.allocated_bytes(), before);
    let changed = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (22, 19)]);
    session
        .try_load_grid(&changed)
        .or_invariant("edited fixture loads");
    assert!(!session.engine.staged_shape_mark_is_current(&staged));
    drop(staged);
    assert_eq!(session.sample_grid().or_invariant("edited root"), changed);
}
