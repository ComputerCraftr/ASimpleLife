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
