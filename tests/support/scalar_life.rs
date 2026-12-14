//! Independent sparse B3/S23 reference for physical board tests.
use std::collections::{HashMap, HashSet};

pub(super) fn scalar_tick(cells: &HashSet<(i64, i64)>) -> HashSet<(i64, i64)> {
    let mut neighbors = HashMap::new();
    for &(x, y) in cells {
        for dx in -1..=1 {
            for dy in -1..=1 {
                if dx != 0 || dy != 0 {
                    *neighbors.entry((x + dx, y + dy)).or_insert(0_u8) += 1;
                }
            }
        }
    }
    neighbors
        .into_iter()
        .filter_map(|(cell, count)| {
            (count == 3 || count == 2 && cells.contains(&cell)).then_some(cell)
        })
        .collect()
}
