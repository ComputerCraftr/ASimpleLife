use a_simple_life::RequiredExt;
use a_simple_life::bitgrid::BitGrid;
use a_simple_life::hashlife::{HashLifeSession, MarkedFourTickDemand};

#[test]
fn marked_query_uses_default_build_fast_path_and_exact_fallback() -> Result<(), String> {
    let grid = BitGrid::from_cells(&[
        (3, 3),
        (6, 4),
        (7, 4),
        (8, 4),
        (4, 6),
        (6, 7),
        (8, 7),
        (9, 8),
    ]);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    let demand = MarkedFourTickDemand {
        frame: 0,
        seam: [0, 1, 2, 3, 4, 5],
        marks: [(6, 7), (8, 7)],
        weights: [2, 5],
    };
    let first = {
        let mut query = session.marked_four_tick();
        let first = query.query((0, 0), demand, 10_000).ok_or("fast query")?;
        assert!(!first.cache_hit);
        assert_eq!(first.source_reads, 93);
        let warm = query.query((0, 0), demand, 10_000).ok_or("warm query")?;
        assert!(warm.cache_hit);
        assert_eq!(
            (warm.source_reads, warm.factors, warm.work_bound),
            (0, 0, 1)
        );
        let exact = query.query((0, 0), demand, 0).ok_or("literal fallback")?;
        assert!(!exact.cache_hit);
        assert_eq!(
            (first.coefficients, first.forward, first.reverse),
            (exact.coefficients, exact.forward, exact.reverse)
        );
        let mut bad = demand;
        bad.seam.swap(0, 1);
        assert!(query.query((0, 0), bad, 10_000).is_none());
        bad = demand;
        bad.marks.swap(0, 1);
        assert!(query.query((0, 0), bad, 10_000).is_none());
        assert!(query.query((i64::MAX, 0), demand, 10_000).is_none());
        bad = demand;
        bad.frame = 8;
        assert!(query.query((0, 0), bad, 10_000).is_none());
        first
    };
    let mut bytes = Vec::new();
    assert!(
        session
            .write_binary_snapshot(&mut bytes)
            .map_err(|e| format!("save: {e:?}"))?
    );
    let mut restored = HashLifeSession::new();
    restored
        .load_binary_snapshot_reader(bytes.as_slice())
        .map_err(|e| format!("load: {e:?}"))?;
    let reread = restored
        .marked_four_tick()
        .query((0, 0), demand, 10_000)
        .ok_or("restored query")?;
    assert!(!reread.cache_hit);
    assert_eq!(
        (first.coefficients, first.forward, first.reverse),
        (reread.coefficients, reread.forward, reread.reverse)
    );
    session
        .advance_root(1)
        .map_err(|e| format!("advance: {e:?}"))?;
    assert_eq!(session.generation(), 1);
    Ok(())
}

#[path = "../support/scalar_life.rs"]
mod scalar_life;
use scalar_life::scalar_tick;

fn physical_point(frame: u8, (mut x, mut y): (u8, u8)) -> (u8, u8) {
    if frame & 1 != 0 {
        x = 15 - x;
    }
    for _ in 0..frame / 2 {
        (x, y) = (15 - y, x);
    }
    (x, y)
}

fn ordered_hit(coefficients: [u8; 2]) -> u8 {
    let (mut a, mut b) = (1_u16, 2_u16);
    for (index, coefficient) in coefficients.into_iter().enumerate() {
        (a, b) = ((a * u16::from(coefficient) + b) % 25, a);
        if a == 3 {
            return if index == 0 { 1 } else { 2 };
        }
    }
    0
}

fn scalar_marked_lane(
    source: &std::collections::HashSet<(i64, i64)>,
    frame: u8,
    weights: [u8; 2],
    assignment: u8,
) -> ([u8; 2], u8, u8) {
    if !(2..=4).contains(&assignment.count_ones()) {
        return ([0, 0], 255, 255);
    }
    let mut cells = source.clone();
    for (index, point) in [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)]
        .into_iter()
        .enumerate()
    {
        let (x, y) = physical_point(frame, point);
        let point = (i64::from(x), i64::from(y));
        cells.remove(&point);
        if assignment & (1 << index) != 0 {
            cells.insert(point);
        }
    }
    let marks = [(6, 7), (8, 7)].map(|point| physical_point(frame, point));
    let mut coefficients = [0_u8; 2];
    for tick in 1..=4 {
        cells = scalar_tick(&cells);
        if tick == 2 || tick == 4 {
            let sum: u16 = marks
                .into_iter()
                .zip(weights)
                .map(|((x, y), weight)| {
                    if cells.contains(&(i64::from(x), i64::from(y))) {
                        u16::from(weight)
                    } else {
                        0
                    }
                })
                .sum();
            let coefficient = sum * sum.saturating_sub(1) / 2 % 25;
            coefficients[tick / 2 - 1] =
                u8::try_from(coefficient).or_invariant("coefficient modulo 25 fits u8");
        }
    }
    (
        coefficients,
        ordered_hit(coefficients),
        ordered_hit([coefficients[1], coefficients[0]]),
    )
}

#[test]
fn public_marked_queries_match_independent_life_for_all_frames_and_budgets() -> Result<(), String> {
    let interacting: &[(u8, u8)] = &[(3, 5), (7, 7), (4, 9), (3, 8), (4, 7), (8, 7), (3, 9)];
    let other: &[(u8, u8)] = &[
        (3, 3),
        (6, 4),
        (7, 4),
        (8, 4),
        (4, 6),
        (6, 7),
        (8, 7),
        (9, 8),
    ];
    for (live, weights) in [
        (other, [2, 5]),
        (interacting, [2, 5]),
        (interacting, [5, 7]),
    ] {
        for frame in 0..8 {
            let source: std::collections::HashSet<(i64, i64)> = live
                .iter()
                .copied()
                .map(|point| physical_point(frame, point))
                .map(|(x, y)| (i64::from(x), i64::from(y)))
                .collect();
            let grid = BitGrid::from_cells(&source.iter().copied().collect::<Vec<_>>());
            let mut session = HashLifeSession::new();
            session
                .try_load_grid(&grid)
                .map_err(|error| format!("load: {error:?}"))?;
            let demand = MarkedFourTickDemand {
                frame,
                seam: [0, 1, 2, 3, 4, 5],
                marks: [(6, 7), (8, 7)].map(|point| physical_point(frame, point)),
                weights,
            };
            let mut query = session.marked_four_tick();
            let fast = query
                .query((0, 0), demand, 20_000)
                .ok_or("admitted query")?;
            assert!(!fast.cache_hit);
            assert_eq!(fast.source_reads, 93);
            let warm = query.query((0, 0), demand, 1).ok_or("memoized query")?;
            assert!(warm.cache_hit);
            assert_eq!(
                (warm.source_reads, warm.factors, warm.work_bound),
                (0, 0, 1)
            );
            // Zero budget deliberately selects the exact fallback; it is not a
            // claim that fallback execution is bounded by this budget.
            let fallback = query
                .query((0, 0), demand, 0)
                .ok_or("zero-budget fallback")?;
            assert!(!fallback.cache_hit);
            for lane in 0_u8..64 {
                let (coefficients, forward, reverse) =
                    scalar_marked_lane(&source, frame, weights, lane);
                let i = usize::from(lane);
                for response in [&fast, &warm, &fallback] {
                    assert_eq!(
                        (
                            response.coefficients[i],
                            response.forward[i],
                            response.reverse[i]
                        ),
                        (coefficients, forward, reverse),
                        "frame {frame} lane {lane}"
                    );
                }
            }
            if live == interacting && weights == [2, 5] {
                assert_eq!(
                    (fast.coefficients[12], fast.forward[12], fast.reverse[12]),
                    ([10, 21], 2, 0)
                );
            }
            let mut wrong = demand;
            wrong.seam.swap(0, 1);
            assert!(query.query((0, 0), wrong, 20_000).is_none());
            wrong = demand;
            wrong.marks.swap(0, 1);
            assert!(query.query((0, 0), wrong, 20_000).is_none());
            wrong = demand;
            wrong.frame = 8;
            assert!(query.query((0, 0), wrong, 20_000).is_none());
            assert!(query.query((i64::MAX, 0), demand, 20_000).is_none());
        }
    }
    Ok(())
}

#[test]
fn nonisometric_six_port_sources_match_without_reusing_an_unchecked_owner() -> Result<(), String> {
    // A and B have different populations, so no rotation or reflection maps
    // them. The third source is a checked distinguishing control.
    let sources: [&[i64]; 3] = [
        &[0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76],
        &[13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76],
        &[0, 1, 7, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76],
    ];
    let demand = MarkedFourTickDemand {
        frame: 0,
        seam: [0, 1, 2, 3, 4, 5],
        marks: [(6, 7), (8, 7)],
        weights: [3, 3],
    };
    let mut results = Vec::new();
    for source in sources {
        let mut grid = BitGrid::empty();
        for &i in source {
            grid.set(3 + i % 9, 3 + i / 9, true);
        }
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        let mut query = session.marked_four_tick();
        let cold = query.query((0, 0), demand, 10_000).ok_or("cold response")?;
        assert!(
            !cold.cache_hit,
            "a different session must not reuse an unchecked owner"
        );
        let repeat = query
            .query((0, 0), demand, 10_000)
            .ok_or("repeat response")?;
        assert!(repeat.cache_hit);
        assert_eq!(
            (repeat.source_reads, repeat.factors, repeat.work_bound),
            (0, 0, 1)
        );
        assert_eq!(
            (cold.coefficients, cold.forward, cold.reverse),
            (repeat.coefficients, repeat.forward, repeat.reverse)
        );
        let mut wrong = demand;
        wrong.marks.swap(0, 1);
        assert!(query.query((0, 0), wrong, 10_000).is_none());
        results.push(cold);
    }
    assert_eq!(
        (
            results[0].coefficients,
            results[0].forward,
            results[0].reverse
        ),
        (
            results[1].coefficients,
            results[1].forward,
            results[1].reverse
        )
    );
    assert_ne!(
        (
            results[0].coefficients,
            results[0].forward,
            results[0].reverse
        ),
        (
            results[2].coefficients,
            results[2].forward,
            results[2].reverse
        )
    );
    Ok(())
}

#[test]
fn certified_placements_share_only_the_guarded_marked_action() -> Result<(), String> {
    let demand = MarkedFourTickDemand {
        frame: 0,
        seam: [0, 1, 2, 3, 4, 5],
        marks: [(6, 7), (8, 7)],
        weights: [3, 3],
    };
    for frame in 0..8 {
        let rotated = MarkedFourTickDemand {
            frame,
            marks: demand.marks.map(|p| physical_point(frame, p)),
            ..demand
        };
        let mut grid = BitGrid::empty();
        let mut second = std::collections::HashSet::new();
        for i in [13_u8, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
            let p = (3 + i % 9, 3 + i / 9);
            let (x, y) = physical_point(frame, p);
            second.insert((i64::from(x), i64::from(y)));
            grid.set(32 + i64::from(x), i64::from(y), true);
            for offset in [0, 64] {
                grid.set(offset + i64::from(p.0), i64::from(p.1), true);
            }
        }
        for x in [3, 11, 67, 68, 74, 75] {
            grid.set(x, 3, true);
        }
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        let mut q = session.marked_four_tick();
        assert!(q.bind_equivalent((32, 0), rotated, 20_000).is_none());
        let first = q.query((0, 0), demand, 20_000).ok_or("first")?;
        assert!(q.bind_equivalent((32, 0), rotated, 256).is_none());
        // Both placements use the same root. A fresh contraction pays the
        // same tree debit, then compares two coefficients and two hits per lane.
        assert!(!first.cache_hit);
        let exact = first.work_bound + 4 * 64;
        assert!(q.bind_equivalent((32, 0), rotated, exact - 1).is_none());
        let refused = q
            .query((32, 0), rotated, 1)
            .ok_or("literal after refusal")?;
        assert!(!refused.cache_hit);
        assert_eq!(
            (refused.coefficients, refused.forward, refused.reverse),
            (first.coefficients, first.forward, first.reverse)
        );
        assert!(
            q.query((0, 0), demand, 1)
                .ok_or("retained primary")?
                .cache_hit
        );
        assert_eq!(q.bind_equivalent((32, 0), rotated, exact), Some(exact));
        assert_eq!(q.bind_equivalent((32, 0), rotated, usize::MAX), Some(exact));
        assert!(q.bind_equivalent((32, 0), rotated, exact - 1).is_none());
        let mut wrong = rotated;
        wrong.seam.swap(0, 1);
        assert!(q.bind_equivalent((32, 0), wrong, 20_000).is_none());
        assert!(
            q.bind_equivalent(
                (32, 0),
                MarkedFourTickDemand {
                    weights: [2, 5],
                    ..rotated
                },
                20_000
            )
            .is_none()
        );
        assert!(q.bind_equivalent((64, 0), demand, 20_000).is_none());
        let alias = q.query((32, 0), rotated, 1).ok_or("alias")?;
        for lane in 0_u8..64 {
            let i = usize::from(lane);
            assert_eq!(
                (alias.coefficients[i], alias.forward[i], alias.reverse[i]),
                scalar_marked_lane(&second, frame, demand.weights, lane)
            );
        }
        for r in [alias, q.query((0, 0), demand, 1).ok_or("primary")?] {
            assert!(r.cache_hit);
            assert_eq!((r.source_reads, r.factors, r.work_bound), (0, 0, 1));
        }
        let fallback = q.query((32, 0), rotated, 0).ok_or("literal")?;
        assert!(!fallback.cache_hit);
        assert_eq!(fallback.coefficients, alias.coefficients);
        let different = q.query((64, 0), demand, 20_000).ok_or("different")?;
        assert_ne!(different.coefficients, alias.coefficients);
        for (origin, request) in [((0, 0), demand), ((32, 0), rotated)] {
            let reread = q.query(origin, request, 20_000).ok_or("invalidated")?;
            assert!(!reread.cache_hit);
            assert_eq!(reread.coefficients, first.coefficients);
        }
    }
    Ok(())
}
