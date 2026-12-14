use a_simple_life::{bitgrid::BitGrid, hashlife::HashLifeSession};

const PORTS: [(i64, i64); 4] = [(-1, -1), (1, -1), (1, 1), (-1, 1)];
const MARKS: [(i64, i64); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
const FIXED: [(i64, i64); 8] = [
    (0, -2),
    (1, -2),
    (2, 0),
    (2, 1),
    (0, 2),
    (-1, 2),
    (-2, 0),
    (-2, -1),
];

fn frame((x, y): (i64, i64), f: u8) -> (i64, i64) {
    let (x, y) = if f >= 4 { (-x, y) } else { (x, y) };
    match f % 4 {
        0 => (x, y),
        1 => (-y, x),
        2 => (-x, -y),
        _ => (y, -x),
    }
}

#[test]
fn physical_joint_seam_rejects_impossible_combination_in_all_frames() -> Result<(), String> {
    for f in 0..8 {
        let ports = PORTS.map(|p| frame(p, f));
        let marks = MARKS.map(|p| frame(p, f));
        let mut grid = BitGrid::empty();
        for point in FIXED {
            let (x, y) = frame(point, f);
            grid.set(x, y, true);
        }
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        assert!(
            session
                .planar_tick_one(ports, marks, [None; 4], 0)
                .is_none()
        );
        let response = session
            .planar_tick_one(ports, marks, [None; 4], 100_000)
            .ok_or("query")?;
        for assignment in 0..16 {
            let mut input = grid.clone();
            for (i, &(x, y)) in ports.iter().enumerate() {
                input.set(x, y, assignment & (1 << i) != 0);
            }
            for (i, &(x, y)) in marks.iter().enumerate() {
                let mut count = 0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if (dx, dy) != (0, 0) && input.get(x + dx, y + dy) {
                            count += 1;
                        }
                    }
                }
                let alive = count == 3 || (count == 2 && input.get(x, y));
                assert_eq!((response.marks[i] >> assignment) & 1, u16::from(alive));
            }
        }
        let impossible = [Some(true), Some(false), Some(false), Some(false)];
        assert_eq!(
            session
                .planar_tick_one(ports, marks, impossible, 100_000)
                .ok_or("impossible")?
                .assignments,
            0
        );
        for omitted in 0..4 {
            let mut subset = impossible;
            subset[omitted] = None;
            assert_ne!(
                session
                    .planar_tick_one(ports, marks, subset, 100_000)
                    .ok_or("subset")?
                    .assignments,
                0
            );
        }
        assert_eq!(
            session
                .planar_tick_one(ports, marks, [Some(false); 4], 100_000)
                .ok_or("zero")?
                .assignments
                .count_ones(),
            2
        );
        assert!(
            session
                .planar_tick_one([ports[0]; 4], marks, [None; 4], 100_000)
                .is_none()
        );
        let first = {
            let mut context = session.planar_tick_context(ports).ok_or("context")?;
            assert!(context.bind(marks, 0).is_none());
            let first = context.bind(marks, 100_000).ok_or("first factor")?;
            let second = context
                .bind([marks[3], marks[2], marks[1], marks[0]], 100_000)
                .ok_or("second factor")?;
            assert_eq!(
                context.join(&[
                    (first, [Some(true), Some(false), None, None]),
                    (second, [Some(false), Some(false), None, None])
                ]),
                Some(0)
            );
            assert_eq!(
                context
                    .join(&[(first, [Some(false); 4])])
                    .map(u16::count_ones),
                Some(2)
            );
            for _ in 0..6 {
                assert!(context.bind(marks, 100_000).is_some());
            }
            assert!(context.bind(marks, 100_000).is_none());
            first
        };
        let mut next_context = session.planar_tick_context(ports).ok_or("next context")?;
        let _ = next_context.bind(marks, 100_000).ok_or("next factor")?;
        assert_eq!(next_context.join(&[(first, [None; 4])]), None);
    }
    Ok(())
}

fn literal_next(grid: &BitGrid, (x, y): (i64, i64)) -> bool {
    let mut neighbors = 0;
    for dy in -1..=1 {
        for dx in -1..=1 {
            if (dx, dy) != (0, 0) && grid.get(x + dx, y + dy) {
                neighbors += 1;
            }
        }
    }
    neighbors == 3 || (neighbors == 2 && grid.get(x, y))
}

#[test]
fn mixed_factors_project_shared_ports_without_treating_live_inputs_as_fixed() -> Result<(), String>
{
    for f in 0..8 {
        let ports = PORTS.map(|p| frame(p, f));
        let marks = MARKS.map(|p| frame(p, f));
        let extra = frame((0, -3), f);
        let other_ports = [ports[0], ports[1], ports[2], extra];
        let other_marks = [(0, -2), (1, -2), (0, -3), (2, -2)].map(|p| frame(p, f));
        let mut grid = BitGrid::empty();
        for point in FIXED {
            let (x, y) = frame(point, f);
            grid.set(x, y, true);
        }
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        let mut context = session.planar_tick_context(ports).ok_or("context")?;
        let first = context.bind(marks, 100_000).ok_or("first factor")?;
        let second = context
            .bind_ports(other_ports, other_marks, 100_000)
            .ok_or("second factor")?;
        let demand = [
            (first, [Some(false); 4]),
            (second, [Some(true), None, None, None]),
        ];
        let actual = context
            .project(&demand, &ports)
            .ok_or("bounded projection")?;
        let mut expected = 0_u16;
        for assignment in 0..16 {
            for extra_alive in [false, true] {
                let mut world = grid.clone();
                for (i, &(x, y)) in ports.iter().enumerate() {
                    world.set(x, y, assignment & (1 << i) != 0);
                }
                world.set(extra.0, extra.1, extra_alive);
                if marks.iter().all(|&p| !literal_next(&world, p))
                    && literal_next(&world, other_marks[0])
                {
                    expected |= 1 << assignment;
                }
            }
        }
        assert_eq!(
            expected, 0x8001,
            "scalar fixture must exercise two witnesses"
        );
        assert_eq!(actual, expected, "physical frame {f}");
        let unsafe_factor = context
            .bind_ports(other_ports, marks, 100_000)
            .ok_or("unsafe factor")?;
        assert!(
            context
                .project(&[(first, [None; 4]), (unsafe_factor, [None; 4])], &ports)
                .is_none()
        );
        assert!(context.project(&demand, &[ports[0], ports[0]]).is_none());
        assert!(context.project(&demand, &[frame((0, -2), f)]).is_none());
        // Five mutually overlapping 4-port scopes have no width-four bucket.
        // The bounded planner must refuse instead of returning an empty result.
        let all = [ports[0], ports[1], ports[2], ports[3], frame((100, 100), f)];
        let distant_marks = [(1000, 1000), (1001, 1000), (1000, 1001), (1001, 1001)];
        let mut wide = Vec::new();
        for omit in 0..5 {
            let mut local = [(0, 0); 4];
            let mut n = 0;
            for (i, &point) in all.iter().enumerate() {
                if i != omit {
                    local[n] = point;
                    n += 1;
                }
            }
            wide.push((
                context
                    .bind_ports(local, distant_marks, 100_000)
                    .ok_or("wide bind")?,
                [None; 4],
            ));
        }
        assert!(context.project(&wide, &[]).is_none());
    }
    Ok(())
}
