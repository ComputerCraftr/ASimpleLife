//! Independent scalar witnesses for a bounded four-glider chart classifier.
#[path = "../support/glider_stop_classifier.rs"]
mod classifier;

use classifier::{
    ACTIONS, action, classify, classify_with_masks, observe, packed, pullback, residue,
    subset_sum_mask,
};
use std::collections::{BTreeMap, BTreeSet};

const WEIGHTS: [i32; 4] = [1, -1, 0, 0];
const ANCHORS: [(usize, usize); 4] = [(8, 8), (19, 8), (19, 19), (8, 19)];
const GLIDER: [(usize, usize); 5] = [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)];
type Grid = [[bool; 32]; 32];

fn gliders(mask: u8, shift: usize) -> Grid {
    let mut result = [[false; 32]; 32];
    for (i, (x, y)) in ANCHORS.iter().copied().enumerate() {
        if mask & (1 << i) != 0 {
            for (dx, dy) in GLIDER {
                result[y + dy + shift][x + dx + shift] = true;
            }
        }
    }
    result
}

fn step(grid: &Grid) -> Grid {
    let mut out = [[false; 32]; 32];
    for (y, row) in out.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            let mut count = 0;
            for dy in -1_isize..=1 {
                for dx in -1_isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    if let (Some(nx), Some(ny)) =
                        (x.checked_add_signed(dx), y.checked_add_signed(dy))
                        && nx < 32
                        && ny < 32
                        && grid[ny][nx]
                    {
                        count += 1;
                    }
                }
            }
            *cell = count == 3 || grid[y][x] && count == 2;
        }
    }
    out
}

fn stop_signature(mask: u8, prior: u8) -> Vec<u8> {
    let mut result = Vec::with_capacity(72);
    for first in 0..ACTIONS {
        let first_mask = action(mask, first);
        let first_residue = residue(first_mask, prior, WEIGHTS);
        result.push(u8::from(first_residue == 0));
        for second in 0..ACTIONS {
            result.push(u8::from(
                first_residue == 0 && residue(action(first_mask, second), 0, WEIGHTS) == 0,
            ));
        }
    }
    result
}

fn residue_signature(mask: u8, prior: u8) -> Vec<u8> {
    let mut result = Vec::with_capacity(128);
    for first in 0..ACTIONS {
        let first_mask = action(mask, first);
        let first_residue = residue(first_mask, prior, WEIGHTS);
        for second in 0..ACTIONS {
            result.push(first_residue);
            result.push(residue(action(first_mask, second), first_residue, WEIGHTS));
        }
    }
    result
}

#[test]
fn four_glider_source_evolves_exactly_with_dead_exterior() {
    for mask in 0..16 {
        let mut grid = gliders(mask, 0);
        for tick in 1..=8 {
            grid = step(&grid);
            assert!(grid[0].iter().chain(grid[31].iter()).all(|cell| !cell));
            assert!(grid.iter().all(|row| !row[0] && !row[31]));
            if tick == 4 {
                assert_eq!(grid, gliders(mask, 1), "mask {mask}");
            }
            if tick == 8 {
                assert_eq!(grid, gliders(mask, 2), "mask {mask}");
            }
        }
    }
}

#[test]
fn stopping_classes_match_all_pairs_and_exact_subset_masks() {
    let states: Vec<_> = (0..16_u8)
        .flat_map(|mask| (0..8_u8).map(move |prior| (mask, prior)))
        .collect();
    let keys: Vec<_> = states
        .iter()
        .map(|&(mask, prior)| classify(mask, prior, WEIGHTS))
        .collect();
    let signatures: Vec<_> = states
        .iter()
        .map(|&(mask, prior)| stop_signature(mask, prior))
        .collect();
    assert_eq!(keys.iter().copied().collect::<BTreeSet<_>>().len(), 22);
    let mut checked = 0;
    for (i, &(mask, prior)) in states.iter().enumerate() {
        assert_eq!(keys[i], classify_with_masks(mask, prior, WEIGHTS));
        for first in 0..ACTIONS {
            let observation = observe(mask, prior, first, WEIGHTS);
            assert_eq!(observation.class, keys[i]);
            assert_eq!(
                observation.exact_residue,
                residue(action(mask, first), prior, WEIGHTS)
            );
            assert_eq!(observation.continues, keys[i].survives & (1 << first) != 0);
            let first_weights = pullback(WEIGHTS, first);
            let needed = (8 - prior) % 8;
            let surviving = subset_sum_mask(first_weights, needed);
            assert_eq!(
                (surviving & (1 << mask)) != 0,
                residue(action(mask, first), prior, WEIGHTS) == 0
            );
            for second in 0..ACTIONS {
                let mut twice = [0; 4];
                for (source, item) in twice.iter_mut().enumerate() {
                    let moved = usize::try_from(
                        action(action(1 << source, first), second).trailing_zeros(),
                    )
                    .unwrap_or_default();
                    *item = WEIGHTS[moved];
                }
                let second_zero = subset_sum_mask(twice, 0);
                let combined = surviving & second_zero;
                assert_eq!(
                    (combined & (1 << mask)) != 0,
                    signatures[i][first * 9 + 1 + second] != 0
                );
            }
        }
        for j in i + 1..states.len() {
            assert_eq!(
                keys[i] == keys[j],
                signatures[i] == signatures[j],
                "{:?} {:?}",
                states[i],
                states[j]
            );
            assert_eq!(keys[i] == keys[j], keys[i].survives == keys[j].survives);
            assert_eq!(keys[i] == keys[j], packed(keys[i]) == packed(keys[j]));
            checked += 1;
        }
    }
    assert_eq!(checked, 8128);
}

#[test]
fn hit_stream_and_residue_partitions_are_distinct() {
    let states: Vec<_> = (0..16_u8)
        .flat_map(|mask| (0..8_u8).map(move |prior| (mask, prior)))
        .collect();
    // A prior is input to the first edge. It is never itself observed.
    // Compare partitions at a fixed point, not just a finite prefix count.
    for (stop, exact, counts) in [
        (true, false, &[22, 22][..]),
        (false, false, &[22, 37, 51, 58, 58][..]),
        (false, true, &[120, 120][..]),
    ] {
        let mut partition = vec![0; states.len()];
        for (depth, &expected) in counts.iter().enumerate() {
            let mut ids = BTreeMap::new();
            let mut next = Vec::with_capacity(states.len());
            for &(mask, prior) in &states {
                let key = std::array::from_fn::<_, ACTIONS, _>(|symmetry| {
                    let moved = action(mask, symmetry);
                    let updated = residue(moved, prior, WEIGHTS);
                    let observed = if exact {
                        updated
                    } else {
                        u8::from(updated != 0)
                    };
                    let continuation = if stop && updated != 0 {
                        None
                    } else {
                        Some(partition[usize::from(moved) * 8 + usize::from(updated)])
                    };
                    (observed, continuation)
                });
                let candidate = ids.len();
                next.push(*ids.entry(key).or_insert(candidate));
            }
            assert_eq!(ids.len(), expected);
            if depth + 1 == counts.len() {
                assert_eq!(next, partition);
            }
            partition = next;
        }
    }
    let exact = states
        .iter()
        .map(|&(mask, prior)| residue_signature(mask, prior))
        .collect::<BTreeSet<_>>();
    assert_eq!(exact.len(), 120);
    let witness = states.iter().enumerate().find_map(|(i, &(a, pa))| {
        states.iter().skip(i + 1).find_map(|&(b, pb)| {
            (classify(a, pa, WEIGHTS) == classify(b, pb, WEIGHTS)
                && residue_signature(a, pa) != residue_signature(b, pb))
            .then_some(((a, pa), (b, pb)))
        })
    });
    assert!(
        witness.is_some(),
        "stopping class must not erase exact reported residues"
    );
    let first = observe(0, 1, 0, WEIGHTS);
    let second = observe(0, 2, 0, WEIGHTS);
    assert_eq!(first.class, second.class);
    assert_eq!((first.exact_residue, second.exact_residue), (1, 2));
    assert!(!first.continues && !second.continues);
}

#[test]
fn constant_weight_outside_guard_is_not_a_valid_reduction() {
    let weights = [1, 1, 1, 1];
    let first_a = residue(action(0, 0), 0, weights);
    let first_b = residue(action(15, 0), 4, weights);
    assert_eq!((first_a, first_b), (0, 0));
    let second_a = residue(action(action(0, 0), 0), first_a, weights);
    let second_b = residue(action(action(15, 0), 0), first_b, weights);
    assert_eq!((second_a, second_b), (0, 4));
}
