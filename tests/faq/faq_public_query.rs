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

#[cfg(feature = "experimental-future")]
#[test]
fn twelve_port_public_query_matches_full_packed_route_and_sparse_life() -> Result<(), String> {
    use a_simple_life::hashlife::MarkedSixTickDemand;
    use std::collections::HashSet;
    let ports = [
        (10_i64, 10_i64),
        (11, 11),
        (12, 12),
        (10, 12),
        (11, 10),
        (12, 10),
        (15, 10),
        (15, 11),
        (16, 10),
        (16, 11),
        (16, 12),
        (17, 11),
    ];
    let marks = [(10_i64, 11_i64), (12, 11)];
    let mut seed = 89127_u32;
    let mut source = HashSet::new();
    for _ in 0..2 {
        source.clear();
        for y in 0..24_i64 {
            for x in 0..24_i64 {
                let alive = if (14..=22).contains(&x) && (4..=19).contains(&y) {
                    true
                } else {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 5) % 10 < 2
                };
                if alive {
                    source.insert((x, y));
                }
            }
        }
    }
    let grid = BitGrid::from_cells(&source.iter().copied().collect::<Vec<_>>());
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    let demand = MarkedSixTickDemand {
        frame: 0,
        seam: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        marks: [(10, 11), (12, 11)],
        weights: [3, 7],
        prior: [1, 2],
    };
    let reduced = session
        .marked_six_tick((0, 0), demand, 10_000_000, true)
        .ok_or("reduced query")?;
    let full = session
        .marked_six_tick((0, 0), demand, 10_000_000, false)
        .ok_or("full query")?;
    assert!(reduced.outcomes().eq(full.outcomes()));
    assert!((2..12).contains(&reduced.active_ports.count_ones()));
    assert!(reduced.lane_gates < full.lane_gates);
    assert_eq!(reduced.source_reads, full.source_reads);
    for assignment in [0_usize, 1, 7, 37, 1023, 2047, 4095] {
        let mut world = source.clone();
        for (bit, &port) in ports.iter().enumerate() {
            world.remove(&port);
            if assignment & (1 << bit) != 0 {
                world.insert(port);
            }
        }
        let mut expected = [[false; 2]; 3];
        for tick in 1..=6 {
            world = scalar_tick(&world);
            if tick % 2 == 0 {
                expected[tick / 2 - 1] = marks.map(|mark| world.contains(&mark));
            }
        }
        let observed = reduced.outcome(assignment).ok_or("missing assignment")?;
        assert_eq!(observed.cells, expected);
        let coefficients = expected.map(|row| {
            let weight = u32::from(row[0]) * 3 + u32::from(row[1]) * 7;
            u8::try_from((weight * weight.saturating_sub(1) / 2) % 25).unwrap_or(0)
        });
        assert_eq!(observed.coefficients, coefficients);
        let first_hit = |reversed: bool| {
            let (mut a, mut b) = (1_u16, 2_u16);
            for i in 0..3 {
                let coefficient = coefficients[if reversed { 2 - i } else { i }];
                (a, b) = ((u16::from(coefficient) * a + b) % 25, a);
                if a == 3 {
                    return Some([2, 4, 6][i]);
                }
            }
            None
        };
        assert_eq!(observed.forward, first_hit(false));
        assert_eq!(observed.reverse, first_hit(true));
    }
    // Frame 4 is the engine's MirrorX, not the 16×16 chart's legacy order.
    let mirrored_cells: Vec<_> = source.iter().map(|&(x, y)| (23 - x, y)).collect();
    let mut mirrored = HashLifeSession::new();
    mirrored
        .try_load_grid(&BitGrid::from_cells(&mirrored_cells))
        .map_err(|e| format!("mirrored load: {e:?}"))?;
    let reflected = MarkedSixTickDemand {
        frame: 4,
        marks: [(13, 11), (11, 11)],
        ..demand
    };
    let transported = mirrored
        .marked_six_tick((0, 0), reflected, 10_000_000, true)
        .ok_or("mirrored query")?;
    assert!(transported.outcomes().eq(reduced.outcomes()));
    let wrong_marks = MarkedSixTickDemand { frame: 4, ..demand };
    assert!(
        mirrored
            .marked_six_tick((0, 0), wrong_marks, 10_000_000, true)
            .is_none()
    );
    let mut bad = demand;
    bad.seam.swap(0, 1);
    assert!(
        session
            .marked_six_tick((0, 0), bad, 10_000_000, true)
            .is_none()
    );
    assert!(session.marked_six_tick((0, 0), demand, 1, true).is_none());
    assert_eq!(session.generation(), 0);
    let low = session
        .marked_six_tick((i64::MIN, i64::MIN), demand, 10_000_000, true)
        .ok_or("minimum origin")?;
    let high = session
        .marked_six_tick((i64::MAX - 23, i64::MAX - 23), demand, 10_000_000, true)
        .ok_or("maximum origin")?;
    assert!(low.outcomes().eq(high.outcomes()));
    assert!(
        session
            .marked_six_tick((i64::MAX - 22, 0), demand, 10_000_000, true)
            .is_none()
    );
    let old_limits = session.limits();
    let tight = session.allocated_bytes() + 1024;
    session.set_limits(a_simple_life::hashlife::HashLifeLimits {
        soft_memory_bytes: tight,
        hard_memory_bytes: tight,
    });
    assert!(
        session
            .marked_six_tick((0, 0), demand, 10_000_000, true)
            .is_none()
    );
    assert_eq!(session.generation(), 0);
    session.set_limits(old_limits);
    let recovered = session
        .marked_six_tick((0, 0), demand, 10_000_000, true)
        .ok_or("retry after memory refusal")?;
    assert!(recovered.outcomes().eq(reduced.outcomes()));
    Ok(())
}

/// Diagnostic only: run in fresh processes with ASL_MARKED12_CASE and
/// ASL_MARKED12_REDUCE set before registration. It is not a promotion gate.
#[cfg(feature = "experimental-future")]
#[test]
#[ignore = "non-release benchmark: fresh-process marked query diagnostic"]
fn twelve_port_public_measurement() -> Result<(), String> {
    use a_simple_life::hashlife::MarkedSixTickDemand;
    use std::time::Instant;
    let case = std::env::var("ASL_MARKED12_CASE").map_err(|e| e.to_string())?;
    let reduced = match std::env::var("ASL_MARKED12_REDUCE").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => return Err("ASL_MARKED12_REDUCE must be 0 or 1".into()),
    };
    let (initial_seed, density, wall) = match case.as_str() {
        "mixed-a" => (89127_u32, 2_u32, true),
        "mixed-b" => (54127_u32, 2_u32, true),
        "dense" => (98127_u32, 4_u32, false),
        "saturated" => (0_u32, 10_u32, false),
        _ => return Err("unknown frozen case".into()),
    };
    let started = Instant::now();
    let mut seed = initial_seed;
    let mut cells = Vec::new();
    for _ in 0..2 {
        cells.clear();
        for y in 0..24_i64 {
            for x in 0..24_i64 {
                let occupied = if wall && (14..=22).contains(&x) && (4..=19).contains(&y) {
                    true
                } else {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 5) % 10 < density
                };
                if occupied {
                    cells.push((x, y));
                }
            }
        }
    }
    let grid = BitGrid::from_cells(&cells);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    let demand = MarkedSixTickDemand {
        frame: 0,
        seam: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        marks: [(10, 11), (12, 11)],
        weights: [3, 7],
        prior: [1, 2],
    };
    let answer = session
        .marked_six_tick((0, 0), demand, 10_000_000, reduced)
        .ok_or("query refused")?;
    let elapsed = started.elapsed().as_nanos();
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    for outcome in answer.outcomes() {
        for byte in outcome
            .cells
            .into_iter()
            .flatten()
            .map(u8::from)
            .chain(outcome.coefficients)
            .chain([
                outcome.forward.unwrap_or(255),
                outcome.reverse.unwrap_or(255),
            ])
        {
            digest = (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    let consumed_elapsed = started.elapsed().as_nanos();
    let warm_started = Instant::now();
    let repeat = session
        .marked_six_tick((0, 0), demand, 10_000_000, reduced)
        .ok_or("repeat refused")?;
    let repeat_elapsed = warm_started.elapsed().as_nanos();
    assert!(answer.outcomes().eq(repeat.outcomes()));
    println!(
        "MARKED12 {}",
        serde_json::json!({"case":case,"reduced":reduced,
        "elapsedNanos":elapsed,"consumedNanos":consumed_elapsed,"repeatNanos":repeat_elapsed,"digest":digest,"sourceReads":answer.source_reads,
        "activePorts":answer.active_ports.count_ones(),"abstractUpdates":answer.abstract_updates,
        "laneGates":answer.lane_gates,"bufferBytes":answer.buffer_bytes,
        "retainedBytes":session.allocated_bytes(),"workBound":answer.work_bound})
    );
    Ok(())
}

#[cfg(feature = "experimental-future")]
mod marked_grid;
#[cfg(feature = "experimental-future")]
mod marked_parent_polynomial;
#[cfg(feature = "experimental-future")]
mod marked_parent_support;

#[cfg(feature = "experimental-future")]
#[test]
fn parent_join_matches_literal_and_reacquired_actions() -> Result<(), String> {
    use a_simple_life::hashlife::MarkedParentRequest;
    use marked_parent_support::{board, expected};

    let private = [0, 0];
    let outer = [false, true];
    let weights = [[3, 2], [2, 4]];
    let prior = [1, 2];
    let grid = board(private, outer, false);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    let mut query = session.marked_parent().ok_or("parent context")?;
    assert!(query.bind((0, 0), 8, 100_000).is_none());
    assert!(query.bind((i64::MAX, 0), 0, 100_000).is_none());
    assert!(query.bind((0, 0), 0, 1).is_none());
    let left = query.bind((0, 0), 0, 100_000).ok_or("left bind")?;
    let right = query.bind((14, 0), 0, 100_000).ok_or("right bind")?;
    let misaligned = query.bind((15, 0), 0, 100_000).ok_or("negative bind")?;
    for shared in [false, true] {
        let request = MarkedParentRequest {
            private,
            outer,
            shared,
            weights,
            prior,
        };
        let literal = expected(&board(private, outer, shared), weights, prior);
        let joined = query
            .join(left, right, request, 100_000)
            .ok_or("parent join")?;
        assert_eq!(joined.cells, literal.cells);
        assert_eq!(joined.coefficients, literal.coefficients);
        assert_eq!(
            (joined.forward, joined.reverse),
            (literal.forward, literal.reverse)
        );
        assert_eq!(
            (joined.forward_final, joined.reverse_final),
            (literal.forward_final, literal.reverse_final)
        );
        assert!(joined.bind_source_reads > 0);
        assert_eq!(joined.join_source_reads, 0);
        assert_eq!(joined.reuses, 2);
        let direct = query
            .direct((0, 0), 0, (14, 0), 0, request, 100_000)
            .ok_or("direct contraction")?;
        assert_eq!(
            (
                joined.cells,
                joined.coefficients,
                joined.forward,
                joined.reverse,
                joined.forward_final,
                joined.reverse_final
            ),
            (
                direct.cells,
                direct.coefficients,
                direct.forward,
                direct.reverse,
                direct.forward_final,
                direct.reverse_final
            )
        );
        assert!(direct.join_source_reads > 0);
        assert_eq!(direct.reuses, 0);
        assert!(query.join(left, misaligned, request, 100_000).is_none());
        assert!(query.join(left, right, request, 95).is_none());
        let mut invalid = request;
        invalid.private[0] = 16;
        assert!(query.join(left, right, invalid, 100_000).is_none());
        invalid = request;
        invalid.prior[0] = 25;
        assert!(query.join(left, right, invalid, 100_000).is_none());
    }
    Ok(())
}

#[cfg(feature = "experimental-future")]
#[test]
fn parent_join_transports_reflection_and_rotation_without_reopening_source() -> Result<(), String> {
    use a_simple_life::hashlife::MarkedParentRequest;
    use marked_parent_support::{board, expected, transformed};
    let request = MarkedParentRequest {
        private: [0, 0],
        outer: [false, true],
        shared: true,
        weights: [[3, 2], [2, 4]],
        prior: [1, 2],
    };
    let original = board(request.private, request.outer, request.shared);
    let literal = expected(&original, request.weights, request.prior);
    for (frame, left_origin, right_origin) in [(1, (16, 0), (16, 14)), (4, (14, 0), (0, 0))] {
        let grid = transformed(&original, frame).ok_or("fixture frame")?;
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        let mut query = session.marked_parent().ok_or("parent context")?;
        let left = query.bind(left_origin, frame, 100_000).ok_or("left bind")?;
        let right = query
            .bind(right_origin, frame, 100_000)
            .ok_or("right bind")?;
        let wrong = query
            .bind(right_origin, 0, 100_000)
            .ok_or("wrong-frame bind")?;
        let actual = query
            .join(left, right, request, 100_000)
            .ok_or("framed join")?;
        assert_eq!(actual.cells, literal.cells, "frame {frame}");
        assert_eq!(actual.coefficients, literal.coefficients, "frame {frame}");
        assert_eq!(
            (
                actual.forward,
                actual.reverse,
                actual.forward_final,
                actual.reverse_final
            ),
            (
                literal.forward,
                literal.reverse,
                literal.forward_final,
                literal.reverse_final
            ),
            "frame {frame}"
        );
        assert_eq!(actual.join_source_reads, 0);
        assert!(query.join(left, wrong, request, 100_000).is_none());
        let direct = query
            .direct(left_origin, frame, right_origin, frame, request, 100_000)
            .ok_or("direct frame")?;
        assert_eq!(
            (
                actual.cells,
                actual.coefficients,
                actual.forward,
                actual.reverse
            ),
            (
                direct.cells,
                direct.coefficients,
                direct.forward,
                direct.reverse
            )
        );
    }
    Ok(())
}

#[cfg(feature = "experimental-future")]
#[test]
fn heterogeneous_parent_frames_match_infinite_life_with_exterior() -> Result<(), String> {
    use a_simple_life::hashlife::MarkedParentRequest;
    use marked_parent_support::{expected_world, placement, point};
    use std::collections::HashSet;

    let mut original = HashSet::new();
    for y in 0..13_i64 {
        for x in 0..29_i64 {
            if (x * 13 + y * 19 + x * y * 7 + 2) % 31 < 8 {
                original.insert((x, y));
            }
        }
    }
    // Nonempty arbitrary exterior lies just outside each six-tick dependency halo.
    original.extend([(-1, 6), (29, 6), (6, -1), (6, 13), (22, -1), (22, 13)]);
    let mut seam_changes = [false; 2];
    for global_frame in 0..8_u8 {
        let world: HashSet<_> = original
            .iter()
            .map(|&p| point(global_frame, p, (29, 13)).ok_or("global frame"))
            .collect::<Result<_, _>>()?;
        let grid = BitGrid::from_cells(&world.iter().copied().collect::<Vec<_>>());
        for transverse_flip in [false, true] {
            let placements = [
                placement(global_frame, 0, false).ok_or("left frame")?,
                placement(global_frame, 14, transverse_flip).ok_or("right frame")?,
            ];
            let mut session = HashLifeSession::new();
            session
                .try_load_grid(&grid)
                .map_err(|e| format!("load: {e:?}"))?;
            let mut context = session.marked_parent().ok_or("context")?;
            let left = context
                .bind(placements[0].0, placements[0].1, 100_000)
                .ok_or("left")?;
            let right = context
                .bind(placements[1].0, placements[1].1, 100_000)
                .ok_or("right")?;
            for sample in 0_u8..8 {
                let mut request = MarkedParentRequest {
                    private: [sample * 2, 15 - sample],
                    outer: [sample & 1 != 0, sample & 2 != 0],
                    shared: false,
                    weights: [[3, 7], [255, 2]],
                    prior: [1, 2],
                };
                let mut sides = [[[false; 2]; 3]; 2];
                for shared in [false, true] {
                    request.shared = shared;
                    let expected =
                        expected_world(world.clone(), placements, request).ok_or("literal")?;
                    let actual = context.join(left, right, request, 1_000).ok_or("join")?;
                    assert_eq!(
                        actual.cells, expected.cells,
                        "frame {global_frame} flip {transverse_flip}"
                    );
                    assert_eq!(actual.coefficients, expected.coefficients);
                    assert_eq!(
                        (
                            actual.forward,
                            actual.reverse,
                            actual.forward_final,
                            actual.reverse_final
                        ),
                        (
                            expected.forward,
                            expected.reverse,
                            expected.forward_final,
                            expected.reverse_final
                        )
                    );
                    assert_eq!((actual.join_source_reads, actual.reuses), (0, 2));
                    if !shared {
                        sides = actual.cells;
                    } else {
                        for side in 0..2 {
                            seam_changes[side] |= sides[side] != actual.cells[side];
                        }
                    }
                    if sample == 0 {
                        let direct = context
                            .direct(
                                placements[0].0,
                                placements[0].1,
                                placements[1].0,
                                placements[1].1,
                                request,
                                200_000,
                            )
                            .ok_or("direct")?;
                        assert_eq!(
                            (actual.cells, actual.coefficients),
                            (direct.cells, direct.coefficients)
                        );
                    }
                }
            }
        }
    }
    assert_eq!(
        seam_changes,
        [true, true],
        "the shared inlet must physically affect each receiver"
    );
    Ok(())
}

#[cfg(feature = "experimental-future")]
#[test]
fn parent_cancel_during_bind_and_projection_is_retryable() -> Result<(), String> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let grid = marked_parent_support::board([0, 0], [false, false], false);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    let enabled = AtomicBool::new(true);
    let polls = AtomicUsize::new(0);
    let threshold = AtomicUsize::new(10);
    let cancelled = || {
        enabled.load(Ordering::Relaxed)
            && polls.fetch_add(1, Ordering::Relaxed) + 1 >= threshold.load(Ordering::Relaxed)
    };
    let mut context = session
        .marked_parent_cancellable(&cancelled)
        .ok_or("context")?;
    assert!(context.bind((0, 0), 0, 100_000).is_none());
    assert!(
        polls.load(Ordering::Relaxed) >= 10,
        "cancellation must happen after binding starts"
    );
    enabled.store(false, Ordering::Relaxed);
    let mut handles = Vec::new();
    for slot in 0..8 {
        let origin = if slot % 2 == 0 { (0, 0) } else { (14, 0) };
        handles.push(
            context
                .bind(origin, 0, 100_000)
                .ok_or("slot after cancelled bind")?,
        );
    }
    assert!(context.bind((0, 0), 0, 100_000).is_none());
    polls.store(0, Ordering::Relaxed);
    threshold.store(5, Ordering::Relaxed);
    enabled.store(true, Ordering::Relaxed);
    assert!(
        context
            .repeated_pair_coefficient([handles[0], handles[1]], 128, 128, true)
            .is_none()
    );
    assert!(
        polls.load(Ordering::Relaxed) >= 5,
        "projection must poll cancellation"
    );
    enabled.store(false, Ordering::Relaxed);
    assert!(
        context
            .repeated_pair_coefficient([handles[0], handles[1]], 128, 128, true)
            .is_some()
    );
    Ok(())
}

#[cfg(feature = "experimental-future")]
mod planar_tick;

#[cfg(feature = "experimental-future")]
mod sat_simd_public;
