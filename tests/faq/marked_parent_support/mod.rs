//! Independent scalar reference for the adjacent 15×13 parent fixture.
use a_simple_life::bitgrid::BitGrid;

const WIDTH: usize = 29;
const HEIGHT: usize = 13;
const STRIDE: usize = 14;
const PRIVATE: [(usize, usize); 4] = [(6, 5), (6, 6), (7, 5), (8, 7)];
const MARKS: [(usize, usize); 2] = [(6, 6), (8, 6)];

fn coord(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}
fn byte(value: usize) -> u8 {
    u8::try_from(value).unwrap_or(u8::MAX)
}

pub struct Expected {
    pub cells: [[[bool; 2]; 3]; 2],
    pub coefficients: [u8; 6],
    pub forward: Option<u8>,
    pub reverse: Option<u8>,
    pub forward_final: [u8; 2],
    pub reverse_final: [u8; 2],
}

fn background(kind: usize, x: usize, y: usize) -> bool {
    if x == 0 || x == 14 {
        return [3, 9].contains(&y);
    }
    if kind == 0 {
        [
            (5, 6),
            (5, 7),
            (6, 7),
            (7, 6),
            (8, 5),
            (8, 6),
            (8, 8),
            (11, 7),
        ]
        .contains(&(x, y))
    } else {
        (x * 13 + y * 19 + x * y * 7 + 13) % 31 < 8
    }
}

pub fn board(private: [u8; 2], outer: [bool; 2], shared: bool) -> BitGrid {
    let mut grid = BitGrid::empty();
    for (chart, &chart_private) in private.iter().enumerate() {
        for y in 0..HEIGHT {
            for x in 0..15 {
                grid.set(coord(chart * STRIDE + x), coord(y), background(chart, x, y));
            }
        }
        for (bit, &(x, y)) in PRIVATE.iter().enumerate() {
            grid.set(
                coord(chart * STRIDE + x),
                coord(y),
                chart_private & (1 << bit) != 0,
            );
        }
    }
    for (x, value) in [(0, outer[0]), (STRIDE, shared), (2 * STRIDE, outer[1])] {
        grid.set(coord(x), 6, value);
    }
    grid
}

fn trace(coefficients: &[u8; 6], prior: [u8; 2]) -> (Option<u8>, [u8; 2]) {
    let mut state = prior;
    let mut first = None;
    for (index, &coefficient) in coefficients.iter().enumerate() {
        state = [
            u8::try_from((u16::from(coefficient) * u16::from(state[0]) + u16::from(state[1])) % 25)
                .unwrap_or(u8::MAX),
            state[0],
        ];
        if state[0] == 3 && first.is_none() {
            first = Some(byte(index + 1));
        }
    }
    (first, state)
}

pub fn expected(grid: &BitGrid, weights: [[u8; 2]; 2], prior: [u8; 2]) -> Expected {
    let mut current = [[false; WIDTH]; HEIGHT];
    for (y, row) in current.iter_mut().enumerate() {
        for (x, value) in row.iter_mut().enumerate() {
            *value = grid.get(coord(x), coord(y));
        }
    }
    let mut cells = [[[false; 2]; 3]; 2];
    for tick in 1..=6 {
        let mut next = [[false; WIDTH]; HEIGHT];
        for (y, row) in next.iter_mut().enumerate() {
            for (x, value) in row.iter_mut().enumerate() {
                let mut count = 0_u8;
                for (ny, neighbors) in current
                    .iter()
                    .enumerate()
                    .take((y + 1).min(HEIGHT - 1) + 1)
                    .skip(y.saturating_sub(1))
                {
                    for (nx, alive) in neighbors
                        .iter()
                        .enumerate()
                        .take((x + 1).min(WIDTH - 1) + 1)
                        .skip(x.saturating_sub(1))
                    {
                        if (nx, ny) != (x, y) && *alive {
                            count += 1;
                        }
                    }
                }
                *value = count == 3 || (count == 2 && current[y][x]);
            }
        }
        current = next;
        if tick % 2 == 0 {
            for chart in 0..2 {
                cells[chart][tick / 2 - 1] = MARKS.map(|(x, y)| current[y][chart * STRIDE + x]);
            }
        }
    }
    let coefficients = std::array::from_fn(|i| {
        let (tick, chart) = (i / 2, i % 2);
        let weighted: u32 = (0..2)
            .map(|mark| {
                if cells[chart][tick][mark] {
                    u32::from(weights[chart][mark])
                } else {
                    0
                }
            })
            .sum();
        u8::try_from((weighted * weighted.saturating_sub(1) / 2) % 25).unwrap_or(u8::MAX)
    });
    let (forward, forward_final) = trace(&coefficients, prior);
    let mut backwards = coefficients;
    backwards.reverse();
    let (reverse, reverse_final) = trace(&backwards, prior);
    Expected {
        cells,
        coefficients,
        forward,
        reverse,
        forward_final,
        reverse_final,
    }
}

/// Apply a whole-board square symmetry to the 29×13 fixture.
pub fn transformed(grid: &BitGrid, frame: u8) -> Option<BitGrid> {
    let mut out = BitGrid::empty();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            if grid.get(coord(x), coord(y)) {
                let (tx, ty) = match frame {
                    1 => (28 - y, x),
                    4 => (28 - x, y),
                    _ => return None,
                };
                out.set(coord(tx), coord(ty), true);
            }
        }
    }
    Some(out)
}

/// Physical point in a rectangular chart using the engine's D4 frame order.
pub fn point(frame: u8, (x, y): (i64, i64), (width, height): (i64, i64)) -> Option<(i64, i64)> {
    Some(match frame {
        0 => (x, y),
        1 => (height - 1 - y, x),
        2 => (width - 1 - x, height - 1 - y),
        3 => (y, width - 1 - x),
        4 => (width - 1 - x, y),
        5 => (height - 1 - y, width - 1 - x),
        6 => (x, height - 1 - y),
        7 => (y, x),
        _ => return None,
    })
}

/// Construct the physical placement for one local chart under a whole-board
/// frame, optionally reversing that chart's transverse local coordinates.
pub fn placement(global_frame: u8, offset: i64, reverse_y: bool) -> Option<((i64, i64), u8)> {
    let target = |x: i64, y: i64| {
        point(
            global_frame,
            (offset + x, if reverse_y { 12 - y } else { y }),
            (29, 13),
        )
    };
    let corners = [(0, 0), (14, 0), (0, 12), (14, 12)];
    let mapped: Vec<_> = corners
        .into_iter()
        .map(|(x, y)| target(x, y))
        .collect::<Option<_>>()?;
    let origin = (
        mapped.iter().map(|p| p.0).min()?,
        mapped.iter().map(|p| p.1).min()?,
    );
    let frame = (0_u8..8).find(|&candidate| {
        corners.into_iter().zip(&mapped).all(|(p, &expected)| {
            point(candidate, p, (15, 13))
                .is_some_and(|(x, y)| (origin.0 + x, origin.1 + y) == expected)
        })
    })?;
    Some((origin, frame))
}

/// Literal infinite-grid evolution, including every supplied exterior cell.
pub fn expected_world(
    mut cells: std::collections::HashSet<(i64, i64)>,
    placements: [((i64, i64), u8); 2],
    request: a_simple_life::hashlife::MarkedParentRequest,
) -> Option<Expected> {
    let at = |chart: usize, p: (i64, i64)| {
        let (origin, frame) = placements[chart];
        let (x, y) = point(frame, p, (15, 13))?;
        Some((origin.0.checked_add(x)?, origin.1.checked_add(y)?))
    };
    let mut write = |p, alive| {
        cells.remove(&p);
        if alive {
            cells.insert(p);
        }
    };
    for (chart, &private) in request.private.iter().enumerate() {
        for (bit, &(x, y)) in PRIVATE.iter().enumerate() {
            write(at(chart, (coord(x), coord(y)))?, private & (1 << bit) != 0);
        }
    }
    let shared = at(0, (14, 6))?;
    if shared != at(1, (0, 6))? {
        return None;
    }
    write(at(0, (0, 6))?, request.outer[0]);
    write(shared, request.shared);
    write(at(1, (14, 6))?, request.outer[1]);
    let marks = [
        [at(0, (6, 6))?, at(0, (8, 6))?],
        [at(1, (6, 6))?, at(1, (8, 6))?],
    ];
    let mut observed = [[[false; 2]; 3]; 2];
    for tick in 1..=6 {
        cells = super::scalar_life::scalar_tick(&cells);
        if tick % 2 == 0 {
            for chart in 0..2 {
                observed[chart][tick / 2 - 1] = marks[chart].map(|p| cells.contains(&p));
            }
        }
    }
    let coefficients = std::array::from_fn(|i| {
        let (tick, chart) = (i / 2, i % 2);
        let sum: u32 = (0..2)
            .map(|m| u32::from(observed[chart][tick][m]) * u32::from(request.weights[chart][m]))
            .sum();
        u8::try_from((sum * sum.saturating_sub(1) / 2) % 25).unwrap_or(u8::MAX)
    });
    let (forward, forward_final) = trace(&coefficients, request.prior);
    let mut backwards = coefficients;
    backwards.reverse();
    let (reverse, reverse_final) = trace(&backwards, request.prior);
    Some(Expected {
        cells: observed,
        coefficients,
        forward,
        reverse,
        forward_final,
        reverse_final,
    })
}
