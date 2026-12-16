use super::{BitGrid, HashLifeLimits, HashLifeSession, HashLifeShapeMarkPoll, NodeId};
use crate::RequiredExt;
use crate::generators::random_soup;
use std::collections::HashSet;

fn reference_live_shapes(session: &HashLifeSession) -> HashSet<usize> {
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
    seen
}

fn marked_shapes(session: &HashLifeSession) -> HashSet<usize> {
    let mark = session
        .engine
        .last_collection
        .pending_shape_mark
        .as_ref()
        .or_invariant("completed shape mark");
    (0..session.engine.canonical_caches.shapes.len())
        .filter(|&index| mark.contains(&session.engine.node_columns, index))
        .collect()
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
    assert_eq!(live, expected.len());
    assert_eq!(marked_shapes(&session), expected);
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
                assert_eq!(live, expected_after.len());
                assert_eq!(marked_shapes(&session), expected_after);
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
                assert_eq!(live, expected.len());
                assert_eq!(marked_shapes(&session), expected);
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
    assert_eq!(live, expected.len());
    assert_eq!(marked_shapes(&session), expected);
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

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn shape_mark_geometric_slack_is_charged_and_exact_fallback_remains_available() {
    use crate::hashlife::gc::shape_mark::shape_workspace_reservation_bytes;

    let rows = 8_192;
    let preferred = rows * 2;
    let mut roomy = HashLifeSession::new();
    let workspace = roomy
        .engine
        .stage_shape_mark_workspace(rows, u128::MAX)
        .or_invariant("workspace admission")
        .or_invariant("new workspace");
    assert!(roomy.engine.staged_shape_mark_is_current(&workspace));
    roomy.engine.publish_staged_shape_mark(workspace);
    assert!(roomy.engine.reserved_shape_mark_covers(preferred));

    let mut exact = HashLifeSession::new();
    let before = exact.allocated_bytes();
    let exact_bytes = shape_workspace_reservation_bytes(rows).or_invariant("workspace size");
    let workspace = exact
        .engine
        .stage_shape_mark_workspace(rows, before + exact_bytes)
        .or_invariant("exact admission")
        .or_invariant("new workspace");
    assert_eq!(exact.allocated_bytes(), before);
    exact.engine.publish_staged_shape_mark(workspace);
    assert!(exact.engine.reserved_shape_mark_covers(rows));
    assert!(!exact.engine.reserved_shape_mark_covers(preferred));
    assert!(exact.allocated_bytes() <= before + exact_bytes);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn pooled_shape_stack_matches_reference_after_restart_and_reclaim() {
    use crate::hashlife::{GridPreparationPoll, HashLifeShapeReclaimPoll};

    let grid = random_soup(96, 96, 37, 0x3829_8732_b214_e5d7);
    let donor = random_soup(640, 640, 35, 31);
    let mut session = HashLifeSession::new();
    session.try_load_grid(&grid).or_invariant("load");
    let mut preparation = session.into_grid_preparation(donor);
    while let GridPreparationPoll::Pending { .. } = preparation.poll(false).or_invariant("prepare")
    {
    }
    let (mut session, _) = preparation.into_parts();
    while session.poll_gc_mark().is_none() {}
    let expected = reference_live_shapes(&session);
    let retained = session.allocated_bytes();
    let staged = session
        .engine
        .stage_shape_mark_workspace(20_000, retained)
        .or_invariant("already charged pool fits the exact cap")
        .or_invariant("new pooled workspace");
    assert_eq!(staged.allocated_bytes(), 0);
    session.engine.publish_staged_shape_mark(staged);
    assert_eq!(session.allocated_bytes(), retained);
    assert!(session.engine.node_columns.claim_shape_pool(1).is_none());
    assert_eq!(session.poll_gc_shape_mark(), HashLifeShapeMarkPoll::Pending);
    session.engine.retire_shape_mark();
    let live = loop {
        match session.poll_gc_shape_mark() {
            HashLifeShapeMarkPoll::Pending => {}
            HashLifeShapeMarkPoll::Complete { live, .. } => break live,
            HashLifeShapeMarkPoll::Unavailable => crate::invariant_failure!("pooled mark"),
        }
    };
    assert_eq!(live, expected.len());
    assert_eq!(marked_shapes(&session), expected);
    {
        let mut reclaim = session.begin_gc_shape_reclamation().or_invariant("reclaim");
        loop {
            match reclaim.poll() {
                HashLifeShapeReclaimPoll::Pending => {}
                HashLifeShapeReclaimPoll::Complete { .. } => break,
                HashLifeShapeReclaimPoll::Unavailable => {
                    crate::invariant_failure!("pooled reclaim")
                }
            }
        }
    }
    assert_eq!(session.sample_grid().or_invariant("unchanged"), grid);
}
