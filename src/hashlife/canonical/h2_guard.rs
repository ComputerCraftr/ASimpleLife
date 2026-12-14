//! Exact sufficient guard for the source-proved H2 action family.
//! The base mask uses row-major bits with bit zero at the northwest corner;
//! predicate inputs use the canonical semantic prefix's MSB-first Morton bits.
use crate::hashlife::{CanonicalStructKey, HashLifeEngine, NodeId, SemanticPrefix};

pub(in crate::hashlife) const H2_EMPTY_MASK: u64 = 0x10_0824_0000;

const fn morton_index(x: u32, y: u32) -> u32 {
    (((y >> 2) & 1) * 2 + ((x >> 2) & 1)) * 16
        + (((y >> 1) & 1) * 2 + ((x >> 1) & 1)) * 4
        + (y & 1) * 2
        + (x & 1)
}

const fn transformed_morton_mask(action: u8) -> u64 {
    let mut result = 0_u64;
    let mut y = 0_u32;
    while y < 8 {
        let mut x = 0_u32;
        while x < 8 {
            if H2_EMPTY_MASK & (1_u64 << (y * 8 + x)) != 0 {
                let (a, b) = match action {
                    0 => (x, y),
                    1 => (7 - y, x),
                    2 => (7 - x, 7 - y),
                    3 => (y, 7 - x),
                    4 => (7 - x, y),
                    5 => (7 - y, 7 - x),
                    6 => (x, 7 - y),
                    _ => (y, x),
                };
                result |= 1_u64 << (63 - morton_index(a, b));
            }
            x += 1;
        }
        y += 1;
    }
    result
}

const H2_MORTON_MASKS: [u64; 8] = [
    transformed_morton_mask(0),
    transformed_morton_mask(1),
    transformed_morton_mask(2),
    transformed_morton_mask(3),
    transformed_morton_mask(4),
    transformed_morton_mask(5),
    transformed_morton_mask(6),
    transformed_morton_mask(7),
];

/// Sufficient eligibility only: accepted cells are contained in one D4 mask.
pub(in crate::hashlife) fn h2_leaf_empty(bits: u64) -> bool {
    H2_MORTON_MASKS.iter().any(|mask| bits & !mask == 0)
}

impl HashLifeEngine {
    pub(in crate::hashlife) fn h2_empty_certified(&self, node: NodeId) -> bool {
        let shape = self.node_columns.identity_ref(node);
        self.canonical_caches.shapes[shape.index()].h2_empty
    }

    pub(super) fn h2_shape_fact(
        &mut self,
        key: CanonicalStructKey,
        prefix: SemanticPrefix,
    ) -> bool {
        if !self.future_state.h2_guard_enabled() {
            return false;
        }
        if key.level == 3 {
            if !prefix.complete || prefix.bit_len != 64 {
                return false;
            }
            self.stats.scheduler.h2_guard.shape_checks += 1;
            return h2_leaf_empty(prefix.words[0]);
        }
        key.level > 3
            && key
                .children
                .into_iter()
                .all(|child| self.canonical_caches.shapes[child.index()].h2_empty)
    }
}

#[cfg(test)]
#[path = "h2_guard/tests.rs"]
mod tests;
