//! Independent finite chart-atlas control. This periodic graph is not a
//! planar HashLife parent and does not authorize production reuse.
const W: usize = 60;
const H: usize = 9;
const N: usize = W * H;
const CYCLES: [[u8; 12]; 2] = [
    [0, 20, 13, 17, 8, 22, 3, 19, 16, 15, 23, 1],
    [2, 7, 5, 18, 21, 11, 9, 14, 10, 12, 4, 6],
];
const MAP: [u8; 24] = [
    20, 0, 7, 19, 6, 18, 2, 5, 22, 14, 12, 9, 4, 17, 10, 23, 15, 8, 21, 16, 13, 11, 3, 1,
];
const FRAMES: [u8; 12] = [0, 2, 1, 3, 1, 0, 3, 2, 1, 3, 0, 2];
type Board = [bool; N];

fn index(x: usize, y: usize) -> usize {
    y * W + x
}

// A source cell is decoded from its chart's reflected local coordinates,
// shifted on the atlas, then encoded with the destination chart's frame.
fn transported(i: usize, shift: usize) -> usize {
    let x = i % W;
    let y = i / W;
    let chart = x / 5;
    let frame = FRAMES[chart];
    let local_x = if frame & 1 == 0 { x % 5 } else { 4 - x % 5 };
    let local_y = if frame & 2 == 0 { y } else { 8 - y };
    let canonical_x = if frame & 1 == 0 { local_x } else { 4 - local_x };
    let canonical_y = if frame & 2 == 0 { local_y } else { 8 - local_y };
    let destination = (chart + shift) % 12;
    let target_frame = FRAMES[destination];
    let target_x = if target_frame & 1 == 0 {
        canonical_x
    } else {
        4 - canonical_x
    };
    let target_y = if target_frame & 2 == 0 {
        canonical_y
    } else {
        8 - canonical_y
    };
    let global_x = if target_frame & 1 == 0 {
        target_x
    } else {
        4 - target_x
    };
    let global_y = if target_frame & 2 == 0 {
        target_y
    } else {
        8 - target_y
    };
    index(destination * 5 + global_x, global_y)
}

fn edges(broken: bool) -> Vec<Vec<usize>> {
    let mut result = vec![Vec::new(); N];
    for y in 0..H {
        for x in 0..W {
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let yy = i32::try_from(y).unwrap_or_default() + dy;
                    if !(0..9).contains(&yy) {
                        continue;
                    }
                    let xx = (i32::try_from(x).unwrap_or_default() + dx).rem_euclid(60);
                    let j = index(
                        usize::try_from(xx).unwrap_or_default(),
                        usize::try_from(yy).unwrap_or_default(),
                    );
                    let i = index(x, y);
                    if broken
                        && ((i == index(0, 0) && j == index(59, 0))
                            || (j == index(0, 0) && i == index(59, 0)))
                    {
                        continue;
                    }
                    result[i].push(j);
                }
            }
        }
    }
    result
}

fn preserves_edges(graph: &[Vec<usize>], shift: usize) -> bool {
    graph.iter().enumerate().all(|(i, neighbors)| {
        neighbors
            .iter()
            .all(|&j| graph[transported(i, shift)].contains(&transported(j, shift)))
    })
}

fn tick(board: &Board, graph: &[Vec<usize>]) -> Board {
    std::array::from_fn(|i| {
        let count = graph[i].iter().filter(|&&j| board[j]).count();
        count == 3 || (count == 2 && board[i])
    })
}

// Independent coordinate update for the intact strip.
fn literal(board: &Board) -> Board {
    std::array::from_fn(|i| {
        let x = i % W;
        let y = i / W;
        let mut count = 0;
        for yy in y.saturating_sub(1)..=(y + 1).min(H - 1) {
            for dx in [W - 1, 0, 1] {
                if yy == y && dx == 0 {
                    continue;
                }
                count += usize::from(board[index((x + dx) % W, yy)]);
            }
        }
        count == 3 || (count == 2 && board[i])
    })
}

#[test]
fn complete_atlas_transports_life_and_marked_chronology() {
    let graph = edges(false);
    let broken = edges(true);
    for shift in 0..12 {
        assert!(preserves_edges(&graph, shift));
        assert_eq!(preserves_edges(&broken, shift), shift == 0);
        for cycle in CYCLES {
            for i in 0..12 {
                let mut value = cycle[i];
                for _ in 0..shift {
                    value = MAP[usize::from(value)];
                }
                assert_eq!(value, cycle[(i + shift) % 12]);
                let square = MAP[usize::from(MAP[usize::from(cycle[i])])];
                assert_eq!(square, cycle[(i + 2) % 12]);
            }
        }
        let mut source = [false; N];
        for (x, y) in [(59, 0), (1, 0), (0, 1)] {
            source[index(x, y)] = true;
        }
        let mut moved = [false; N];
        for i in 0..N {
            moved[transported(i, shift)] = source[i];
        }
        let marks = [index(0, 0), index(1, 1), index(59, 1)];
        let weights = [1_u8, 3, 5];
        let mut prior = 7_u8;
        let mut moved_prior = prior;
        let mut first = None;
        let mut moved_first = None;
        let mut observations = Vec::new();
        let mut transported_observations = Vec::new();
        for time in 1..=6 {
            let reference = literal(&source);
            assert_eq!(tick(&source, &graph), reference);
            source = reference;
            moved = tick(&moved, &graph);
            for i in 0..N {
                assert_eq!(source[i], moved[transported(i, shift)]);
            }
            let value: u8 = marks
                .iter()
                .zip(weights)
                .map(|(&i, w)| u8::from(source[i]) * w)
                .sum();
            if shift == 1 && time == 1 {
                let fixed: u8 = marks
                    .iter()
                    .zip(weights)
                    .map(|(&i, w)| u8::from(moved[i]) * w)
                    .sum();
                assert_ne!(fixed % 8, value % 8);
            }
            let carried: u8 = marks
                .iter()
                .zip(weights)
                .map(|(&i, w)| u8::from(moved[transported(i, shift)]) * w)
                .sum();
            observations.push(value);
            transported_observations.push(carried);
            prior = (prior + value) % 8;
            moved_prior = (moved_prior + carried) % 8;
            if first.is_none() && prior != 0 {
                first = Some(time);
            }
            if moved_first.is_none() && moved_prior != 0 {
                moved_first = Some(time);
            }
            assert_eq!((moved_prior, moved_first), (prior, first));
        }
        let reverse = |values: &[u8]| {
            let mut state = 7_u8;
            let mut hit = None;
            for (time, &value) in values.iter().rev().enumerate() {
                state = (state + value) % 8;
                if hit.is_none() && state != 0 {
                    hit = Some(time + 1);
                }
            }
            (state, hit)
        };
        assert_eq!(first, None);
        assert_eq!(reverse(&observations), (0, Some(1)));
        assert_eq!(reverse(&observations), reverse(&transported_observations));
    }
}
