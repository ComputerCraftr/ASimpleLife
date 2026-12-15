//! Physical labelled seam controls for the session minimum API.
use a_simple_life::bitgrid::BitGrid;
use a_simple_life::hashlife::{CostChart, CostSector, HashLifeSession};

type Cell = (i64, i64);
const ORIGIN: Cell = (-31, 18);
const PORTS: [Cell; 6] = [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)];

fn world(frame: u8, (x, y): Cell) -> Cell {
    let (a, b) = match frame {
        0 => (x, y),
        1 => (15 - x, y),
        2 => (15 - y, x),
        3 => (15 - y, 15 - x),
        4 => (15 - x, 15 - y),
        5 => (x, 15 - y),
        6 => (y, 15 - x),
        _ => (y, x),
    };
    (ORIGIN.0 + a, ORIGIN.1 + b)
}

fn chart(frame: u8, sector: CostSector, weights: [u8; 2]) -> CostChart {
    CostChart {
        origin: ORIGIN,
        ports: PORTS.map(|p| world(frame, p)),
        marks: [world(frame, (6, 7)), world(frame, (8, 7))],
        weights,
        sector,
    }
}

#[test]
fn physical_cost_transports_all_ties_and_rejects_broken_seams() -> Result<(), String> {
    let live = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
    for frame in 0..8 {
        let board = BitGrid::from_cells(&live.map(|i| world(frame, (3 + i % 9, 3 + i / 9))));
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&board)
            .map_err(|e| format!("{e:?}"))?;
        for (rows, columns, certified, minima) in [
            ([1, 0, 2, 3], [1, 3, 2, 0], true, [1, 1, 1, 2]),
            ([0, 1, 2, 3], [0, 1, 2, 3], false, [0, 1, 0, 0]),
        ] {
            let demand = chart(frame, CostSector::Latent { rows, columns }, [3, 5]);
            let mut bad = demand;
            bad.ports.swap(0, 1);
            assert!(session.four_tick_cost(bad, 10_000).is_none());
            let mut bad = demand;
            bad.marks.swap(0, 1);
            assert!(session.four_tick_cost(bad, 10_000).is_none());
            assert!(session.four_tick_cost(demand, 1).is_none());
            compare_bound(&mut session, demand)?;
            let result = session.four_tick_cost(demand, 10_000).ok_or("valid seam")?;
            assert_eq!(result.certified, certified);
            assert_eq!(result.witnesses, 0x9eed_beba);
            assert_eq!(result.minimum, 0);
            assert_eq!(result.row_minima, Some(minima));
            assert_eq!(result.source_reads, 92);
            assert_eq!(result.carry_minors, None);
            assert_eq!(
                session.four_tick_cost(demand, result.work_bound),
                Some(result)
            );
            assert!(
                session
                    .four_tick_cost(demand, result.work_bound - 1)
                    .is_none()
            );
            assert_eq!(session.generation(), 0);
        }
    }
    Ok(())
}

#[test]
fn physical_cost_switches_schedule_with_real_carry() -> Result<(), String> {
    let live = [
        (8, 6),
        (4, 6),
        (3, 6),
        (5, 5),
        (8, 8),
        (9, 9),
        (8, 7),
        (6, 6),
        (9, 6),
    ];
    for frame in 0..8 {
        let mut session = HashLifeSession::new();
        let demand = chart(frame, CostSector::Carry, [2, 5]);
        for carry in [false, true, false] {
            let mut board = BitGrid::from_cells(&live.map(|p| world(frame, p)));
            let (x, y) = world(frame, (6, 8));
            board.set(x, y, carry);
            session
                .try_load_grid(&board)
                .map_err(|e| format!("{e:?}"))?;
            compare_bound(&mut session, demand)?;
            let result = session.four_tick_cost(demand, 10_000).ok_or("carry")?;
            assert_eq!(result.certified, carry);
            assert_eq!(result.carry_minors, Some([0, if carry { -5 } else { 5 }]));
            assert_eq!(result.minimum, if carry { 2 } else { 0 });
            assert_eq!(result.witnesses, if carry { 8 } else { 4 });
            assert_eq!(result.row_minima, None);
            assert_eq!(result.source_reads, 93);
        }
    }
    Ok(())
}

fn compare_bound(session: &mut HashLifeSession, chart: CostChart) -> Result<(), String> {
    let direct = session.four_tick_cost(chart, 10000).ok_or("direct")?;
    let scan = session
        .four_tick_cost_direct(chart, 10000)
        .ok_or("direct scan")?;
    assert_eq!(
        scan,
        a_simple_life::hashlife::FourTickCost {
            certified: false,
            ..direct
        }
    );
    let mut context = session.cost_parent();
    assert!(context.query(chart, 1, false).is_none());
    for (guarded, cold) in [(false, true), (false, false), (true, false)] {
        let value = context
            .query(chart, if cold { 10000 } else { 0 }, guarded)
            .ok_or("bound")?;
        assert_eq!(
            value.source_reads,
            if cold { direct.source_reads } else { 0 }
        );
        assert_eq!(value.certified, guarded && direct.certified);
        assert_eq!(
            (
                value.minimum,
                value.witnesses,
                value.row_minima,
                value.carry_minors
            ),
            (
                direct.minimum,
                direct.witnesses,
                direct.row_minima,
                direct.carry_minors
            )
        );
    }
    let mut bad = chart;
    bad.ports.swap(2, 3);
    assert!(context.query(bad, 10000, true).is_none());
    let mut shifted = chart;
    shifted.origin.0 += 1;
    for p in shifted.ports.iter_mut().chain(&mut shifted.marks) {
        p.0 += 1;
    }
    assert!(context.query(shifted, 10000, true).is_none());
    let mut zero = chart;
    zero.weights = [0, 0];
    let tied = context.query(zero, 0, true).ok_or("zero weight ties")?;
    assert_eq!(
        tied.witnesses,
        if matches!(chart.sector, CostSector::Carry) {
            15
        } else {
            u32::MAX
        }
    );
    Ok(())
}

#[test]
#[ignore = "non-release benchmark: paired release timing for direct acquisition, retained exact and guarded parent costs"]
fn parent_cost_pairs() -> Result<(), String> {
    use std::{hint::black_box, time::Instant};
    let live = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
    println!(
        "cost-parent-bytes {}",
        std::mem::size_of::<a_simple_life::hashlife::CostParent>()
    );
    for (case, rows, columns) in [
        ("ordered", [1, 0, 2, 3], [1, 3, 2, 0]),
        ("fallback", [0, 1, 2, 3], [0, 1, 2, 3]),
    ] {
        let demand = chart(3, CostSector::Latent { rows, columns }, [3, 5]);
        let board = BitGrid::from_cells(&live.map(|i| world(3, (3 + i % 9, 3 + i / 9))));
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&board)
            .map_err(|e| format!("{e:?}"))?;
        compare_bound(&mut session, demand)?;
        for warm in [false, true] {
            for trial in 0..3 {
                for pair in 0..=21 {
                    let mut times = [0_u128; 3];
                    for slot in 0..3 {
                        let arm = (if pair % 2 == 0 { slot } else { 2 - slot } + pair + trial) % 3;
                        let iterations = if warm { 4096 } else { 1024 };
                        let start;
                        if arm == 0 {
                            start = Instant::now();
                            for _ in 0..iterations {
                                black_box(
                                    session
                                        .four_tick_cost_direct(black_box(demand), 10000)
                                        .ok_or("direct")?,
                                );
                            }
                        } else if warm {
                            let mut parent = session.cost_parent();
                            black_box(parent.query(demand, 10000, arm == 2).ok_or("prime")?);
                            start = Instant::now();
                            for _ in 0..iterations {
                                black_box(
                                    parent
                                        .query(black_box(demand), 10000, arm == 2)
                                        .ok_or("hit")?,
                                );
                            }
                        } else {
                            start = Instant::now();
                            for _ in 0..iterations {
                                black_box(
                                    session
                                        .cost_parent()
                                        .query(black_box(demand), 10000, arm == 2)
                                        .ok_or("miss")?,
                                );
                            }
                        }
                        times[arm] = start.elapsed().as_nanos() / iterations;
                    }
                    if pair != 0 {
                        println!(
                            "cost-pair {case} {warm} {trial} {pair} {} {} {}",
                            times[0], times[1], times[2]
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn parent_reweights_all_binary_mark_costs_after_latent_elimination() -> Result<(), String> {
    let live = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
    let board = BitGrid::from_cells(&live.map(|i| world(5, (3 + i % 9, 3 + i / 9))));
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&board)
        .map_err(|e| format!("{e:?}"))?;
    let mut parent = session.cost_parent();
    for (rows, columns) in [([1, 0, 2, 3], [1, 3, 2, 0]), ([0, 1, 2, 3], [0, 1, 2, 3])] {
        let mut demand = chart(5, CostSector::Latent { rows, columns }, [3, 5]);
        parent.query(demand, 10000, false).ok_or("acquisition")?;
        for a in 0..=u8::MAX {
            for b in 0..=u8::MAX {
                demand.weights = [a, b];
                let mut direct = parent.query(demand, 0, false).ok_or("scan")?;
                let guarded = parent.query(demand, 0, true).ok_or("reuse")?;
                // Independent adjacent inequalities on the two literal tick-four words.
                let cell = |r: usize, c: usize| {
                    let lane = 2 * (4 * rows[r] + columns[c]);
                    let cost = |i: u8| {
                        u16::from(a) * u16::from((0xcc12_0345_u32 >> i) & 1 != 0)
                            + u16::from(b) * u16::from((0x6112_4105_u32 >> i) & 1 != 0)
                    };
                    cost(lane).min(cost(lane + 1))
                };
                direct.certified = (0..3).all(|r| {
                    (0..3)
                        .all(|c| cell(r, c) + cell(r + 1, c + 1) <= cell(r + 1, c) + cell(r, c + 1))
                });
                assert_eq!(guarded, direct, "weights {a},{b}");
            }
        }
        demand.sector = CostSector::Latent {
            rows: [0; 4],
            columns,
        };
        assert!(parent.query(demand, 0, true).is_none());
    }
    Ok(())
}
