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
