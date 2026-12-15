//! Public planar controls and current twelve-chart admission boundary.
use a_simple_life::bitgrid::BitGrid;
use a_simple_life::hashlife::{HashLifeSession, MarkedParentRequest};

fn fixture() -> (BitGrid, [(i64, i64); 12]) {
    let mut grid = BitGrid::empty();
    let marks = std::array::from_fn(|i| {
        let x = 3 + i64::try_from(i % 4).unwrap_or_default() * 7;
        let y = 3 + i64::try_from(i / 4).unwrap_or_default() * 7;
        let shapes: [&[(i64, i64)]; 4] = [
            &[(-1, 0), (0, 0), (1, 0)],
            &[(0, -1), (0, 0), (0, 1)],
            &[(0, 0), (1, 0), (0, 1), (1, 1)],
            &[(0, 0)],
        ];
        for &(dx, dy) in shapes[i % shapes.len()] {
            grid.set(x + dx, y + dy, true);
        }
        (x, y)
    });
    (grid, marks)
}

fn literal_next(grid: &BitGrid, (x, y): (i64, i64)) -> bool {
    let mut neighbors = 0;
    for dy in -1..=1 {
        for dx in -1..=1 {
            if dx != 0 || dy != 0 {
                neighbors += usize::from(grid.get(x + dx, y + dy));
            }
        }
    }
    neighbors == 3 || (neighbors == 2 && grid.get(x, y))
}

#[test]
fn public_planar_marks_match_literal_and_disconnected_parent_join_refuses() -> Result<(), String> {
    let (grid, marks) = fixture();
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    // The four synthetic ports are deliberately outside every dependency cone.
    // The public query is an exact one-tick marked observation, not an atlas hit.
    let ports = [(100, 100), (102, 100), (104, 100), (106, 100)];
    for &(x, y) in &marks {
        for offset in -3..=3 {
            assert!(!grid.get(x + offset, y - 3));
            assert!(!grid.get(x + offset, y + 3));
            assert!(!grid.get(x - 3, y + offset));
            assert!(!grid.get(x + 3, y + offset));
        }
    }
    for group in marks.as_chunks::<4>().0 {
        let group = [group[0], group[1], group[2], group[3]];
        let response = session
            .planar_tick_one(ports, group, [None; 4], 1_000_000)
            .ok_or("planar marked query")?;
        for (lane, mark) in group.into_iter().enumerate() {
            assert_eq!(
                response.marks[lane],
                if literal_next(&grid, mark) {
                    u16::MAX
                } else {
                    0
                }
            );
        }
    }
    assert_eq!(session.generation(), 0);

    // The existing parent owner binds eight open six-tick actions. It neither
    // owns twelve actions nor treats disjoint charts as a shared physical seam.
    let mut parent = session.marked_parent().ok_or("parent context")?;
    let mut handles = Vec::new();
    for i in 0..8_i64 {
        handles.push(parent.bind((i * 16, 0), 0, 100_000).ok_or("parent bind")?);
    }
    assert!(parent.bind((128, 0), 0, 100_000).is_none());
    let request = MarkedParentRequest {
        private: [0, 0],
        outer: [false, false],
        shared: false,
        weights: [[1, 1], [1, 1]],
        prior: [1, 2],
    };
    assert!(
        parent
            .join(handles[0], handles[1], request, 100_000)
            .is_none()
    );
    Ok(())
}

fn trace(marks: &[bool; 12], weights: &[u8; 12], prior: u8, reverse: bool) -> (Option<u8>, u8) {
    let mut state = prior;
    let mut first = None;
    for step in 0..12 {
        let i = if reverse { 11 - step } else { step };
        state = (state + if marks[i] { weights[i] } else { 0 }) % 8;
        if state != 0 && first.is_none() {
            first = u8::try_from(step + 1).ok();
        }
    }
    (first, state)
}

#[test]
fn disconnected_context_binds_once_and_transports_marked_orders() -> Result<(), String> {
    let (mut grid, marks) = fixture();
    // The exterior is not assumed dead; its nearest cell is outside the
    // one-tick dependency cone of every marked center.
    grid.set(-1, 3, true);
    let expected = marks.map(|mark| literal_next(&grid, mark));
    assert!(expected.contains(&true) && expected.contains(&false));
    let weights = [0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 7];
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    let polls = std::cell::Cell::new(0);
    let cancel_during_read = || {
        polls.set(polls.get() + 1);
        polls.get() == 5
    };
    assert!(
        session
            .disconnected_atlas_cancellable((0, 0), 1_000_000, &cancel_during_read)
            .is_none()
    );
    assert_eq!(polls.get(), 5);
    assert!(session.disconnected_atlas((0, 0), 0).is_none());
    assert!(
        session
            .disconnected_atlas((i64::MAX, 0), 1_000_000)
            .is_none()
    );
    {
        let mut atlas = session
            .disconnected_atlas((0, 0), 1_000_000)
            .ok_or("atlas")?;
        for shift in 0_u8..12 {
            let result = atlas.readout(shift, weights, 7).ok_or("readout")?;
            let mut moved = [false; 12];
            let mut moved_weights = [0; 12];
            for i in 0..12 {
                let dest = (i + usize::from(shift)) % 12;
                moved[dest] = expected[i];
                moved_weights[dest] = weights[i];
            }
            assert_eq!((result.marks, result.weights), (moved, moved_weights));
            assert_eq!(
                (result.forward_first, result.forward_final),
                trace(&moved, &moved_weights, 7, false)
            );
            assert_eq!(
                (result.reverse_first, result.reverse_final),
                trace(&moved, &moved_weights, 7, true)
            );
            assert_eq!(
                (result.admission_source_reads, result.reuse_source_reads),
                (588, 0)
            );
        }
        assert!(atlas.readout(12, weights, 7).is_none());
        assert!(atlas.readout(0, weights, 8).is_none());
        for lane in 0..12 {
            let mut bad = weights;
            bad[lane] = 8;
            assert!(atlas.readout(0, bad, 7).is_none());
        }
        let mut changed = weights;
        changed[0] = (changed[0] + 1) % 8;
        let updated = atlas.readout(1, changed, 7).ok_or("updated observer")?;
        let mut moved_weights = [0; 12];
        for (i, &weight) in changed.iter().enumerate() {
            moved_weights[(i + 1) % 12] = weight;
        }
        assert_eq!(updated.weights, moved_weights);
        assert_eq!(
            (updated.forward_first, updated.forward_final),
            trace(&updated.marks, &moved_weights, 7, false)
        );
        assert!(atlas.readout(0, weights, 7).is_some());
    }
    let cancelled = std::cell::Cell::new(false);
    let check = || cancelled.get();
    {
        let mut atlas = session
            .disconnected_atlas_cancellable((0, 0), 1_000_000, &check)
            .ok_or("cancellable atlas")?;
        cancelled.set(true);
        assert!(atlas.readout(0, weights, 7).is_none());
        cancelled.set(false);
        assert!(atlas.readout(0, weights, 7).is_some());
    }
    // Force cancellation at the final readout check, then retry the same
    // borrowed context. No partial observation may escape.
    let armed = std::cell::Cell::new(false);
    let reads = std::cell::Cell::new(0);
    let late_cancel = || {
        if armed.get() {
            reads.set(reads.get() + 1);
            reads.get() == 2
        } else {
            false
        }
    };
    {
        let mut atlas = session
            .disconnected_atlas_cancellable((0, 0), 1_000_000, &late_cancel)
            .ok_or("late-cancel atlas")?;
        armed.set(true);
        assert!(atlas.readout(1, weights, 7).is_none());
        assert_eq!(reads.get(), 2);
        armed.set(false);
        assert!(atlas.readout(1, weights, 7).is_some());
    }
    assert_eq!(session.generation(), 0);
    // A new context must bind the changed owner rather than reuse old marks.
    grid.set(2, 3, false);
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load changed source: {e:?}"))?;
    {
        let mut atlas = session
            .disconnected_atlas((0, 0), 1_000_000)
            .ok_or("changed source")?;
        let rebound = atlas.readout(0, weights, 7).ok_or("changed readout")?;
        assert_eq!(rebound.marks, marks.map(|mark| literal_next(&grid, mark)));
        assert_ne!(rebound.marks[0], expected[0]);
    }
    grid.set(0, 0, true);
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("reload: {e:?}"))?;
    assert!(session.disconnected_atlas((0, 0), 1_000_000).is_none());
    assert_eq!(session.sample_cell(0, 0), Some(true));
    Ok(())
}

#[test]
fn composed_chart_shifts_match_rebuilt_physical_sources_and_both_event_orders() -> Result<(), String>
{
    let (mut original, centers) = fixture();
    // Break the four-chart repetition and use a birth in an asymmetric patch.
    original.set(centers[0].0, centers[0].1, false);
    let (x, y) = centers[7];
    original.set(x, y, false);
    for (dx, dy) in [(-1, -1), (1, 0), (0, 1)] {
        original.set(x + dx, y + dy, true);
    }
    let weights = [0, 1, 5, 7, 3, 4, 2, 6, 3, 6, 5, 1];
    let mut owner = HashLifeSession::new();
    owner
        .try_load_grid(&original)
        .map_err(|e| format!("{e:?}"))?;
    let mut bound = owner
        .disconnected_atlas((0, 0), 1_000_000)
        .ok_or("source")?;
    let mut chronology_changes = 0;
    let mut fixed_weight_errors = 0;
    for a in 0_u8..12 {
        let mut moved = BitGrid::empty();
        let mut carried = weights;
        for (i, &(sx, sy)) in centers.iter().enumerate() {
            let target = (i + usize::from(a)) % 12;
            let (dx, dy) = centers[target];
            carried[target] = weights[i];
            for v in -2..=2 {
                for u in -2..=2 {
                    // Distinct local frames preserve the center and its neighbors.
                    let (p, q) = match i % 4 {
                        0 => (u, v),
                        1 => (-v, u),
                        2 => (u, -v),
                        _ => (v, u),
                    };
                    if original.get(sx + u, sy + v) {
                        moved.set(dx + p, dy + q, true);
                    }
                }
            }
        }
        let mut second = HashLifeSession::new();
        second.try_load_grid(&moved).map_err(|e| format!("{e:?}"))?;
        let mut rebound = second
            .disconnected_atlas((0, 0), 1_000_000)
            .ok_or("moved")?;
        let physical = centers.map(|p| literal_next(&moved, p));
        for b in 0_u8..12 {
            let mut expected = physical;
            let mut observer = carried;
            expected.rotate_right(usize::from(b));
            observer.rotate_right(usize::from(b));
            for prior in 0..8 {
                let answer = bound
                    .readout((a + b) % 12, weights, prior)
                    .ok_or("combined")?;
                assert_eq!(Some(answer), rebound.readout(b, carried, prior));
                assert_eq!((answer.marks, answer.weights), (expected, observer));
                assert_eq!(answer.reuse_source_reads, 0);
                let forward = trace(&expected, &observer, prior, false);
                let reverse = trace(&expected, &observer, prior, true);
                assert_eq!((answer.forward_first, answer.forward_final), forward);
                assert_eq!((answer.reverse_first, answer.reverse_final), reverse);
                chronology_changes += usize::from(forward.0 != reverse.0);
                fixed_weight_errors +=
                    usize::from(forward != trace(&expected, &weights, prior, false));
            }
        }
    }
    assert!(chronology_changes > 0 && fixed_weight_errors > 0);
    Ok(())
}
