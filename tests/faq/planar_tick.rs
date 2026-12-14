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
