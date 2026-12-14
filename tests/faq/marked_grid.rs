//! Independent physical-Life controls for the bounded 2×2 marked chart.
use super::scalar_life::scalar_tick;
use a_simple_life::bitgrid::BitGrid;
use a_simple_life::hashlife::{HashLifeSession, MarkedGridRequest};
use std::collections::HashSet;

const PRIVATE: [(i64, i64); 4] = [(6, 5), (6, 6), (7, 5), (8, 7)];
const MARKS: [(i64, i64); 2] = [(6, 6), (8, 6)];
const ORIGINS: [(i64, i64); 4] = [(0, 0), (14, 0), (0, 12), (14, 12)];

fn source() -> HashSet<(i64, i64)> {
    let mut cells: HashSet<_> = (0..25)
        .flat_map(|y| {
            (0..29).filter_map(move |x| {
                ((x * 13 + y * 19 + x * y * 7 + 13) % 31 < 8).then_some((x, y))
            })
        })
        .collect();
    cells.extend([(-1, 6), (29, 6), (6, -1), (6, 25), (22, -1), (22, 25)]);
    cells
}

fn trace(coefficients: &[u8; 12], prior: [u8; 2], reverse: bool) -> (Option<u8>, [u8; 2]) {
    let mut state = prior;
    let mut first = None;
    for i in 0..12 {
        let coefficient = coefficients[if reverse { 11 - i } else { i }];
        state = [
            u8::try_from((u16::from(coefficient) * u16::from(state[0]) + u16::from(state[1])) % 25)
                .unwrap_or(u8::MAX),
            state[0],
        ];
        if state[0] == 3 && first.is_none() {
            first = u8::try_from(i + 1).ok();
        }
    }
    (first, state)
}

fn literal(
    mut board: HashSet<(i64, i64)>,
    request: MarkedGridRequest,
    mirror_lower: bool,
) -> ([[[bool; 2]; 3]; 4], [u8; 12]) {
    let mut put = |point: (i64, i64), live: bool| {
        board.remove(&point);
        if live {
            board.insert(point);
        }
    };
    for (chart, &(ox, oy)) in ORIGINS.iter().enumerate() {
        for (bit, &(x, y)) in PRIVATE.iter().enumerate() {
            let x = if mirror_lower && chart >= 2 {
                14 - x
            } else {
                x
            };
            put((ox + x, oy + y), request.private[chart] & (1 << bit) != 0);
        }
    }
    for row in 0..2 {
        let y = i64::try_from(row * 12 + 6).unwrap_or(i64::MAX);
        for (x, live) in [
            (0, request.outer[row][0]),
            (14, request.horizontal[row]),
            (28, request.outer[row][1]),
        ] {
            put((x, y), live);
        }
    }
    for (column, seam) in request.vertical.into_iter().enumerate() {
        for (bit, live) in seam.into_iter().enumerate() {
            let x = i64::try_from(column * 14 + 6 + bit * 2).unwrap_or(i64::MAX);
            put((x, 12), live);
        }
    }
    let mut cells = [[[false; 2]; 3]; 4];
    for tick in 1..=6 {
        board = scalar_tick(&board);
        if tick % 2 == 0 {
            for (chart, &(ox, oy)) in ORIGINS.iter().enumerate() {
                cells[chart][tick / 2 - 1] = MARKS.map(|(x, y)| {
                    let x = if mirror_lower && chart >= 2 {
                        14 - x
                    } else {
                        x
                    };
                    board.contains(&(ox + x, oy + y))
                });
            }
        }
    }
    let coefficients = std::array::from_fn(|event| {
        let (tick, chart) = (event / 4, event % 4);
        let sum: u32 = (0..2)
            .map(|mark| {
                u32::from(cells[chart][tick][mark]) * u32::from(request.weights[chart][mark])
            })
            .sum();
        u8::try_from((sum * sum.saturating_sub(1) / 2) % 25).unwrap_or(u8::MAX)
    });
    (cells, coefficients)
}

#[test]
fn marked_grid_authenticates_shared_physical_seams_and_ordered_results() -> Result<(), String> {
    let source = source();
    let grid = BitGrid::from_cells(&source.iter().copied().collect::<Vec<_>>());
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    let top = |ox: i64| [source.contains(&(ox + 6, 0)), source.contains(&(ox + 8, 0))];
    let bottom = |ox: i64| {
        [
            source.contains(&(ox + 6, 24)),
            source.contains(&(ox + 8, 24)),
        ]
    };
    let vertical = [[true, false], [false, true]];
    let mut query = session.marked_parent().ok_or("context")?;
    let actions = [
        query
            .bind_vertical(ORIGINS[0], 0, [top(0), vertical[0]], 100_000)
            .ok_or("top left")?,
        query
            .bind_vertical(ORIGINS[1], 0, [top(14), vertical[1]], 100_000)
            .ok_or("top right")?,
        query
            .bind_vertical(ORIGINS[2], 0, [vertical[0], bottom(0)], 100_000)
            .ok_or("bottom left")?,
        query
            .bind_vertical(ORIGINS[3], 0, [vertical[1], bottom(14)], 100_000)
            .ok_or("bottom right")?,
    ];
    let mut request = MarkedGridRequest {
        private: [0; 4],
        outer: [[false, true], [true, false]],
        horizontal: [false, true],
        vertical,
        weights: [[3, 2], [2, 4], [255, 1], [5, 7]],
        prior: [1, 2],
    };
    for n in 0_u8..16 {
        request.private = [n, 15 - n, n ^ 5, n ^ 10];
        request.horizontal = [n & 1 != 0, n & 2 != 0];
        let got = query
            .join_grid(actions, request, 1_000)
            .ok_or("grid join")?;
        let (cells, coefficients) = literal(source.clone(), request, false);
        assert_eq!((got.cells, got.coefficients), (cells, coefficients));
        assert_eq!(
            (got.forward, got.forward_final),
            trace(&coefficients, request.prior, false)
        );
        assert_eq!(
            (got.reverse, got.reverse_final),
            trace(&coefficients, request.prior, true)
        );
        assert_eq!((got.join_source_reads, got.reuses), (0, 4));
        assert!(got.bind_source_reads > 0);
    }
    let mut wrong = request;
    wrong.vertical[0][0] = !wrong.vertical[0][0];
    assert!(query.join_grid(actions, wrong, 1_000).is_none());
    assert!(query.join_grid(actions, request, 1).is_none());

    // The lower row has opposite local x orientation. Its seam labels must
    // be reversed by physical position, while horizontal routing also flips.
    let flip = |values: [bool; 2]| [values[1], values[0]];
    let bottom_left = query
        .bind_vertical(ORIGINS[2], 4, [flip(vertical[0]), flip(bottom(0))], 100_000)
        .ok_or("opposite lower left")?;
    let bottom_right = query
        .bind_vertical(
            ORIGINS[3],
            4,
            [flip(vertical[1]), flip(bottom(14))],
            100_000,
        )
        .ok_or("opposite lower right")?;
    let inverted = query
        .join_grid(
            [actions[0], actions[1], bottom_left, bottom_right],
            request,
            1_000,
        )
        .ok_or("inverted lower seam")?;
    let (cells, coefficients) = literal(source.clone(), request, true);
    assert_eq!(
        (inverted.cells, inverted.coefficients),
        (cells, coefficients)
    );
    assert_eq!(
        (inverted.forward, inverted.forward_final),
        trace(&coefficients, request.prior, false)
    );
    assert_eq!(
        (inverted.reverse, inverted.reverse_final),
        trace(&coefficients, request.prior, true)
    );
    let wrong_bottom = query
        .bind_vertical(ORIGINS[2], 4, [vertical[0], flip(bottom(0))], 100_000)
        .ok_or("wrong inverted seam")?;
    assert!(
        query
            .join_grid(
                [actions[0], actions[1], wrong_bottom, bottom_right],
                request,
                1_000
            )
            .is_none()
    );

    let reflected_cells: Vec<_> = source.iter().map(|&(x, y)| (28 - x, y)).collect();
    let mut reflected_session = HashLifeSession::new();
    reflected_session
        .try_load_grid(&BitGrid::from_cells(&reflected_cells))
        .map_err(|e| format!("reflected load: {e:?}"))?;
    let mut reflected_query = reflected_session
        .marked_parent()
        .ok_or("reflected context")?;
    let reflected = [
        reflected_query
            .bind_vertical((14, 0), 4, [top(0), vertical[0]], 100_000)
            .ok_or("reflected tl")?,
        reflected_query
            .bind_vertical((0, 0), 4, [top(14), vertical[1]], 100_000)
            .ok_or("reflected tr")?,
        reflected_query
            .bind_vertical((14, 12), 4, [vertical[0], bottom(0)], 100_000)
            .ok_or("reflected bl")?,
        reflected_query
            .bind_vertical((0, 12), 4, [vertical[1], bottom(14)], 100_000)
            .ok_or("reflected br")?,
    ];
    let got = reflected_query
        .join_grid(reflected, request, 1_000)
        .ok_or("reflected grid")?;
    let (cells, coefficients) = literal(source.clone(), request, false);
    assert_eq!((got.cells, got.coefficients), (cells, coefficients));
    assert_eq!(
        (got.forward, got.forward_final),
        trace(&coefficients, request.prior, false)
    );
    assert_eq!(
        (got.reverse, got.reverse_final),
        trace(&coefficients, request.prior, true)
    );
    let displaced = reflected_query
        .bind_vertical((1, 12), 4, [vertical[1], bottom(14)], 100_000)
        .ok_or("displaced chart")?;
    assert!(
        reflected_query
            .join_grid(
                [reflected[0], reflected[1], reflected[2], displaced],
                request,
                1_000
            )
            .is_none()
    );
    Ok(())
}
