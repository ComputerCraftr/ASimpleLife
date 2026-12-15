#![cfg(feature = "experimental-future")]

use a_simple_life::bitgrid::BitGrid;
use a_simple_life::hashlife::{HashLifeSession, ThroughSeamDemand};

const PORTS: [(usize, usize); 4] = [(8, 8), (19, 8), (19, 19), (8, 19)];
const GLIDER: [(usize, usize); 5] = [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)];
type Board = [[bool; 32]; 32];

fn point(mut x: usize, mut y: usize, action: usize) -> (usize, usize) {
    if action >= 4 {
        x = 31 - x;
    }
    for _ in 0..action % 4 {
        (x, y) = (31 - y, x);
    }
    (x, y)
}

fn seam(action: usize) -> ([u8; 4], [usize; 4]) {
    let centers = PORTS.map(|(x, y)| (x + 2, y + 2));
    let mut permutation = [0; 4];
    let mut inverse = [0; 4];
    for (source, &(x, y)) in centers.iter().enumerate() {
        let destination = centers
            .iter()
            .position(|&p| p == point(x, y, action))
            .unwrap_or(4);
        permutation[source] = u8::try_from(destination).unwrap_or(u8::MAX);
        if destination < 4 {
            inverse[destination] = source;
        }
    }
    (permutation, inverse)
}

fn initial(mask: u8) -> Board {
    let mut board = [[false; 32]; 32];
    for (p, (x, y)) in PORTS.into_iter().enumerate() {
        if mask & (1 << p) != 0 {
            for (dx, dy) in GLIDER {
                board[y + dy][x + dx] = true;
            }
        }
    }
    board
}

fn tick(board: &Board) -> Board {
    let mut next = [[false; 32]; 32];
    for (y, row) in next.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            let mut count = 0_u8;
            for (ny, source_row) in board
                .iter()
                .enumerate()
                .take((y + 1).min(31) + 1)
                .skip(y.saturating_sub(1))
            {
                for (nx, &alive) in source_row
                    .iter()
                    .enumerate()
                    .take((x + 1).min(31) + 1)
                    .skip(x.saturating_sub(1))
                {
                    if (nx != x || ny != y) && alive {
                        count += 1;
                    }
                }
            }
            *cell = count == 3 || (count == 2 && board[y][x]);
        }
    }
    next
}

fn transformed(board: &Board, action: usize) -> Board {
    let mut out = [[false; 32]; 32];
    for (y, row) in board.iter().enumerate() {
        for (x, &cell) in row.iter().enumerate() {
            let (tx, ty) = point(x, y, action);
            out[ty][tx] = cell;
        }
    }
    out
}

fn literal(
    mask: u8,
    action: usize,
    frames: [[usize; 4]; 2],
    covector: [i16; 4],
    modulus: u16,
    prior: u16,
) -> ([u16; 2], [u64; 4]) {
    let (_, inverse) = seam(action);
    let mut board = initial(mask);
    let mut values = [0; 2];
    let mut state = i32::from(prior);
    for (interval, residue) in values.iter_mut().enumerate() {
        for _ in 0..4 {
            board = tick(&board);
        }
        let physical: [i32; 4] = std::array::from_fn(|destination| {
            let source = if interval == 0 {
                destination
            } else {
                inverse[destination]
            };
            let (px, py) = PORTS[source];
            i32::from(GLIDER.into_iter().all(|(dx, dy)| {
                let p = (px + dx + interval + 1, py + dy + interval + 1);
                let (x, y) = if interval == 0 {
                    p
                } else {
                    point(p.0, p.1, action)
                };
                board[y][x]
            }))
        });
        let mut labels = physical;
        for frame in frames.iter().take(interval + 1) {
            let before = labels;
            labels = std::array::from_fn(|i| before[frame[i]]);
        }
        let observation: i32 = labels
            .iter()
            .zip(covector)
            .map(|(v, w)| *v * i32::from(w))
            .sum();
        state = (state + observation).rem_euclid(i32::from(modulus));
        *residue = u16::try_from(state).unwrap_or(u16::MAX);
        if interval == 0 {
            board = transformed(&board, action);
        }
    }
    let mut crop = [0_u64; 4];
    for (y, row) in board.iter().enumerate().skip(8).take(16) {
        for (x, &alive) in row.iter().enumerate().skip(8).take(16) {
            if alive {
                let (cx, cy) = (x - 8, y - 8);
                crop[(cy / 8) * 2 + cx / 8] |= 1_u64 << ((cy % 8) * 8 + cx % 8);
            }
        }
    }
    (values, crop)
}

fn source(mask: u8, origin: (i64, i64)) -> BitGrid {
    let mut grid = BitGrid::empty();
    for (y, row) in initial(mask).iter().enumerate() {
        for (x, &cell) in row.iter().enumerate() {
            if cell {
                grid.set(
                    origin.0 + i64::try_from(x).unwrap_or(-1),
                    origin.1 + i64::try_from(y).unwrap_or(-1),
                    true,
                );
            }
        }
    }
    grid
}

#[test]
fn public_session_composed_physical_seams_match_literal_life() -> Result<(), String> {
    let origin = (-41, 27);
    let labels = [[17, 8, 22, 3], [0, 20, 13, 17]];
    let charts = [[3, 0, 1, 2], [0, 1, 2, 3]];
    for action in 0..8 {
        let (physical_seam, _) = seam(action);
        for reverse in [false, true] {
            let frames = if reverse {
                [labels[1], labels[0]]
            } else {
                labels
            };
            let charts = if reverse {
                [charts[1], charts[0]]
            } else {
                charts
            };
            let demand = ThroughSeamDemand {
                frames,
                covector: [1, -1, 0, 0],
                modulus: 4,
                prior: 1,
                physical_seam,
            };
            let mut all = [([0_u16; 2], [0_u64; 4]); 16];
            let mut masks = [0_u16; 2];
            for (mask, result) in all.iter_mut().enumerate() {
                *result = literal(
                    u8::try_from(mask).map_err(|e| e.to_string())?,
                    action,
                    charts,
                    demand.covector,
                    demand.modulus,
                    demand.prior,
                );
                if result.0[0] == 0 {
                    masks[0] |= 1 << mask;
                    if result.0[1] == 0 {
                        masks[1] |= 1 << mask;
                    }
                }
            }
            for mask in [1_u8, 5, 15] {
                let mut session = HashLifeSession::new();
                session
                    .try_load_grid(&source(mask, origin))
                    .map_err(|e| format!("load: {e:?}"))?;
                let before = session.generation();
                let hit = session
                    .through_seam_query(origin, demand, 1_000_000)
                    .ok_or("valid public seam refused")?;
                assert_eq!(hit.source_mask, mask);
                assert_eq!(
                    hit.values,
                    all[usize::from(mask)].0,
                    "action {action}, reverse {reverse}"
                );
                assert_eq!(hit.no_hit_masks, masks);
                assert_eq!(
                    hit.crop,
                    all[usize::from(mask)].1,
                    "crop action {action}, reverse {reverse}"
                );
                assert_eq!(
                    hit.first_hit,
                    hit.values
                        .iter()
                        .position(|&v| v != 0)
                        .and_then(|v| u8::try_from(v).ok())
                );
                assert_eq!(
                    hit.encoded_powers,
                    Some(if reverse { [0, 3, 3] } else { [3, 0, 3] })
                );
                assert_eq!(hit.source_reads, 1024);
                assert_eq!(session.generation(), before);
                assert!(
                    session
                        .through_seam_query(origin, demand, hit.work_bound - 1)
                        .is_none()
                );
                assert!(
                    session
                        .through_seam_query_cancellable(origin, demand, hit.work_bound, || true)
                        .is_none()
                );
                let mut polls = 0;
                assert!(
                    session
                        .through_seam_query_cancellable(origin, demand, hit.work_bound, || {
                            polls += 1;
                            polls == 4
                        })
                        .is_none()
                );
                assert_eq!(polls, 4);
                assert_eq!(
                    session.through_seam_query(origin, demand, hit.work_bound),
                    Some(hit)
                );
            }
        }
    }
    Ok(())
}

#[test]
fn public_session_refuses_bad_sources_and_wrong_seams_without_mutation() -> Result<(), String> {
    let origin = (0, 0);
    let mut session = HashLifeSession::new();
    let mut board = source(1, origin);
    session
        .try_load_grid(&board)
        .map_err(|e| format!("load: {e:?}"))?;
    let mut demand = ThroughSeamDemand {
        frames: [[17, 8, 22, 3], [0, 20, 13, 17]],
        covector: [1, -1, 0, 0],
        modulus: 4,
        prior: 1,
        physical_seam: [1, 2, 3, 0],
    };
    let original = session
        .through_seam_query(origin, demand, 1_000_000)
        .ok_or("baseline")?;
    board.set(-1, -1, true);
    session
        .try_load_grid(&board)
        .map_err(|e| format!("load exterior: {e:?}"))?;
    let exterior = session
        .through_seam_query(origin, demand, 1_000_000)
        .ok_or("exterior")?;
    assert_eq!(
        (original.values, original.no_hit_masks, original.crop),
        (exterior.values, exterior.no_hit_masks, exterior.crop)
    );
    demand.physical_seam = [1, 0, 2, 3];
    assert!(
        session
            .through_seam_query(origin, demand, 1_000_000)
            .is_none()
    );
    demand.physical_seam = [1, 2, 3, 0];
    demand.frames[1] = [0, 1, 2, 3];
    assert!(
        session
            .through_seam_query(origin, demand, 1_000_000)
            .is_none()
    );
    demand.frames[1] = [0, 20, 13, 17];
    assert!(
        session
            .through_seam_query((i64::MAX, 0), demand, 1_000_000)
            .is_none()
    );
    board.set(2, 2, true);
    session
        .try_load_grid(&board)
        .map_err(|e| format!("reload: {e:?}"))?;
    assert!(
        session
            .through_seam_query(origin, demand, 1_000_000)
            .is_none()
    );
    assert_eq!(session.generation(), 0);
    assert_eq!(session.sample_cell(2, 2), Some(true));

    // A complete glider sector at the wrong location is not the same source
    // as the sector authenticated at `origin`.
    let displaced = source(1, (1, 0));
    session
        .try_load_grid(&displaced)
        .map_err(|e| format!("load displaced: {e:?}"))?;
    assert!(
        session
            .through_seam_query(origin, demand, 1_000_000)
            .is_none()
    );
    assert!(
        session
            .through_seam_query((1, 0), demand, 1_000_000)
            .is_some()
    );
    assert_eq!(session.generation(), 0);
    Ok(())
}

#[test]
fn public_reflected_charts_preserve_weighted_chronology_and_crop() -> Result<(), String> {
    let origin = (-73, -19);
    // Raw square charts, including a reflection. These are physical chart
    // permutations and are not the order-twelve encoded label action.
    let charts = [[0_u8, 3, 2, 1], [1, 2, 3, 0]];
    for action in 0..8 {
        let (physical_seam, _) = seam(action);
        for reverse in [false, true] {
            let frames = if reverse {
                [charts[1], charts[0]]
            } else {
                charts
            };
            let literal_frames = frames.map(|frame| frame.map(usize::from));
            for (covector, modulus, prior) in [
                ([3, -5, 7, -5], 16_u16, 7_u16),
                ([i16::MAX, i16::MIN, 1, 0], 256_u16, 255_u16),
            ] {
                let demand = ThroughSeamDemand {
                    frames,
                    covector,
                    modulus,
                    prior,
                    physical_seam,
                };
                let mut expected = [([0_u16; 2], [0_u64; 4]); 16];
                let mut no_hit = [0_u16; 2];
                for (mask, entry) in expected.iter_mut().enumerate() {
                    *entry = literal(
                        u8::try_from(mask).map_err(|e| e.to_string())?,
                        action,
                        literal_frames,
                        covector,
                        modulus,
                        prior,
                    );
                    if entry.0[0] == 0 {
                        no_hit[0] |= 1_u16 << mask;
                        if entry.0[1] == 0 {
                            no_hit[1] |= 1_u16 << mask;
                        }
                    }
                }
                for mask in [1_u8, 5, 10, 15] {
                    let mut session = HashLifeSession::new();
                    session
                        .try_load_grid(&source(mask, origin))
                        .map_err(|e| format!("load: {e:?}"))?;
                    let response = session
                        .through_seam_query(origin, demand, 1_000_000)
                        .ok_or("admitted reflected chart")?;
                    let (values, crop) = expected[usize::from(mask)];
                    assert_eq!(response.source_mask, mask);
                    assert_eq!(
                        response.values, values,
                        "action {action}, reverse {reverse}"
                    );
                    assert_eq!(response.no_hit_masks, no_hit);
                    assert_eq!(response.crop, crop);
                    assert_eq!(
                        response.first_hit,
                        values
                            .iter()
                            .position(|&value| value != 0)
                            .and_then(|index| u8::try_from(index).ok())
                    );
                    assert_eq!(response.encoded_powers, None);
                    assert_eq!(session.generation(), 0);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn public_seam_rejects_mixed_charts_and_bad_priors_before_reuse() -> Result<(), String> {
    let origin = (11, -37);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&source(5, origin))
        .map_err(|e| format!("load: {e:?}"))?;
    let base = ThroughSeamDemand {
        frames: [[0, 3, 2, 1], [1, 2, 3, 0]],
        covector: [3, -5, 7, -5],
        modulus: 16,
        prior: 7,
        physical_seam: [0, 3, 2, 1],
    };
    assert!(
        session
            .through_seam_query(origin, base, 1_000_000)
            .is_some()
    );
    for invalid in [
        ThroughSeamDemand { prior: 0, ..base },
        ThroughSeamDemand { prior: 16, ..base },
        ThroughSeamDemand {
            modulus: 12,
            ..base
        },
        ThroughSeamDemand {
            frames: [[0, 3, 2, 1], [0, 20, 13, 17]],
            ..base
        },
        ThroughSeamDemand {
            physical_seam: [1, 0, 2, 3],
            ..base
        },
    ] {
        assert!(
            session
                .through_seam_query(origin, invalid, 1_000_000)
                .is_none()
        );
    }
    assert_eq!(session.generation(), 0);
    assert!(
        session
            .through_seam_query(origin, base, 1_000_000)
            .is_some()
    );
    Ok(())
}

#[test]
fn boundary_read_order_changes_first_hit_and_unsupported_source_refuses() -> Result<(), String> {
    use std::collections::{BTreeMap, BTreeSet};
    type Cells = BTreeSet<(i64, i64)>;
    fn step(cells: &Cells) -> Cells {
        let mut counts = BTreeMap::new();
        for &(x, y) in cells {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx != 0 || dy != 0 {
                        *counts.entry((x + dx, y + dy)).or_insert(0_u8) += 1;
                    }
                }
            }
        }
        counts
            .into_iter()
            .filter_map(|(p, n)| (n == 3 || (n == 2 && cells.contains(&p))).then_some(p))
            .collect()
    }
    fn simulate(turn_before_read: bool) -> (Option<usize>, Cells) {
        let mut cells: Cells = [(-2, -3), (-1, -2), (-3, -1), (-2, -1), (-1, -1)].into();
        let mut first = None;
        for t in 1..=32 {
            cells = step(&cells);
            if t == 16 && turn_before_read {
                cells = cells.into_iter().map(|(x, y)| (27 - x, 20 - y)).collect();
            }
            if first.is_none() && cells.contains(&(24, 17)) {
                first = Some(t);
            }
            if t == 16 && !turn_before_read {
                cells = cells.into_iter().map(|(x, y)| (27 - x, 20 - y)).collect();
            }
        }
        (first, cells)
    }
    let (before_hit, before_end) = simulate(true);
    let (after_hit, after_end) = simulate(false);
    assert_eq!((before_hit, after_hit), (Some(16), Some(17)));
    assert_eq!(before_end, after_end);
    let mut grid = BitGrid::empty();
    for (x, y) in [(-2, -3), (-1, -2), (-3, -1), (-2, -1), (-1, -1)] {
        grid.set(x, y, true);
    }
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    let demand = ThroughSeamDemand {
        frames: [[0, 20, 13, 17], [0, 20, 13, 17]],
        covector: [1, -1, 0, 0],
        modulus: 4,
        prior: 1,
        physical_seam: seam(2).0,
    };
    // This API samples only its fixed two four-tick channels and cannot express
    // a tick-16 seam or single-cell mark. This source is outside that sector.
    assert!(
        session
            .through_seam_query((-16, -16), demand, 1_000_000)
            .is_none()
    );
    Ok(())
}

#[test]
fn admitted_four_tick_boundary_observes_before_half_turn() -> Result<(), String> {
    let origin = (-41, 27);
    let demand = ThroughSeamDemand {
        frames: [[0, 1, 2, 3], [0, 1, 2, 3]],
        covector: [-1, 1, 0, 0],
        modulus: 4,
        prior: 1,
        physical_seam: seam(2).0,
    };
    let mut board = initial(1);
    for _ in 0..4 {
        board = tick(&board);
    }
    let mut before = [0_i32; 4];
    let mut after = [0_i32; 4];
    let turned = transformed(&board, 2);
    for (source, (px, py)) in PORTS.into_iter().enumerate() {
        before[source] = i32::from(
            GLIDER
                .into_iter()
                .all(|(dx, dy)| board[py + dy + 1][px + dx + 1]),
        );
        let destination = usize::from(demand.physical_seam[source]);
        after[destination] = i32::from(GLIDER.into_iter().all(|(dx, dy)| {
            let (x, y) = point(px + dx + 1, py + dy + 1, 2);
            turned[y][x]
        }));
    }
    let observe = |channels: [i32; 4]| {
        (i32::from(demand.prior)
            + channels
                .into_iter()
                .zip(demand.covector)
                .map(|(v, weight)| v * i32::from(weight))
                .sum::<i32>())
        .rem_euclid(4)
    };
    assert_eq!((observe(before), observe(after)), (0, 1));
    let (values, crop) = literal(1, 2, [[0, 1, 2, 3]; 2], demand.covector, 4, 1);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&source(1, origin))
        .map_err(|e| format!("load: {e:?}"))?;
    let result = session
        .through_seam_query(origin, demand, 1_000_000)
        .ok_or("admission")?;
    assert_eq!(result.values, values);
    assert_eq!(result.values[0], 0);
    let literal_first_hit = values
        .iter()
        .position(|&value| value != 0)
        .and_then(|index| u8::try_from(index).ok());
    assert_eq!(literal_first_hit, None);
    assert_eq!(result.first_hit, literal_first_hit);
    assert_eq!(result.crop, crop);
    Ok(())
}
