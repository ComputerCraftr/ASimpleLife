//! One-tick, level-four and level-five reuse of the empty centered answer.
//! The four common exterior cells are in canonical coordinates. Two straddle
//! the upper internal seam. At most two shared neighbours can reach a cell,
//! so the empty peer always yields a dead crop, including at the corners.
use super::deep_constraint::compact_miter::hermite_wire::correlated::{analyze, verify};
use super::{HashLifeEngine, NodeId};

mod shared_exterior;

// These worst-case construction debits bound the charged receiver, physical
// port-comparison, fixed-bit and joint-evaluation units. Actual charged work
// is reported separately, including refused/cancelled construction. A receiver
// costs at most 1 + 8 * (4 + 1) + 4 units, before early refusal; the
// 64/256 receivers therefore fit in the respective debits. These are work
// units, not counts of machine instructions.
const LEVEL4_SOURCE_DEBIT: usize = 8192;
const LEVEL5_SOURCE_DEBIT: usize = 32768;

#[cfg(test)]
use super::deep_constraint::compact_miter::hermite_wire::correlated::CorrelatedPorts;

#[cfg(test)]
const PORTS: [(usize, usize); 4] = [(7, 3), (8, 3), (3, 12), (12, 12)];

#[cfg(test)]
fn factors(words: [u64; 2]) -> Option<CorrelatedPorts> {
    shared_exterior::factors(words, 4, LEVEL4_SOURCE_DEBIT, || false).0
}

impl HashLifeEngine {
    pub(super) fn try_parent_extinction(&mut self, node: NodeId) -> Option<NodeId> {
        let limit = self
            .future_state
            .experimental
            .constraint_separator
            .read_limit
            .min(200_000);
        let level = self.node_columns.level(node);
        let debit = match level {
            4 => LEVEL4_SOURCE_DEBIT,
            5 => LEVEL5_SOURCE_DEBIT,
            _ => return None,
        };
        let remaining = limit.checked_sub(debit)?;
        if self.poll_advance_cancellation() {
            return None;
        }
        // Creating the empty ladder here could itself read child rows.
        let result = *self.empty_by_level.get(usize::try_from(level - 1).ok()?)?;
        let owner = self.node_columns.identity_ref(node);
        let meta = self.canonical_caches.shapes[owner.index()];
        let [nw, ne, sw, se] = meta.key.children;
        // Compare complete framed occurrences; no child row is opened.
        // Level four repeats its first two quadrants vertically. Level five
        // repeats one level-four child and requires its reflected rows.
        let source_admitted = match level {
            4 => nw == sw && ne == se,
            5 => {
                nw == ne
                    && nw == sw
                    && nw == se
                    && meta.stabilizer & (1 << (crate::hashlife::Symmetry::MirrorXRotate180 as u8))
                        != 0
            }
            _ => false,
        };
        if !source_admitted || meta.prefix.bit_len != 128 {
            return None;
        }
        #[cfg(feature = "future-memory-audit")]
        let before = self.node_columns.quadrant_reads();
        self.stats.miter.parent.source_reads += 1;
        let (ports, factor_work) =
            shared_exterior::factors(meta.prefix.words, level, debit, || {
                self.poll_advance_cancellation()
            });
        self.stats.miter.parent.extinction_factor_work = self
            .stats
            .miter
            .parent
            .extinction_factor_work
            .saturating_add(factor_work);
        let ports = ports?;
        let certificate = analyze(&ports, 39, remaining, || self.poll_advance_cancellation())?;
        self.stats.miter.parent.analyze_work += certificate.work;
        let checked = verify(
            &ports,
            &certificate,
            remaining.checked_sub(certificate.work)?,
            || self.poll_advance_cancellation(),
        )?;
        self.stats.miter.parent.verify_work += checked.work;
        if !checked.valid || certificate.count != 0 || self.poll_advance_cancellation() {
            return None;
        }
        // No frame conversion is needed for the all-dead output. The
        // scheduler still owns result publication and transaction rollback.
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        self.stats.miter.parent.extinction_hits += 1;
        self.stats.miter.parent.extinction_level5_hits += usize::from(level == 5);
        #[cfg(feature = "future-memory-audit")]
        {
            self.stats.miter.parent.hit_child_reads +=
                self.node_columns.quadrant_reads().saturating_sub(before);
        }
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::super::separator_dispatch_tests::{build_parent, exact_centre, reference_centre};
    use super::{HashLifeEngine, PORTS, factors};
    use crate::hashlife::Symmetry;
    use crate::hashlife::kernels::d4_tile::row_major_to_morton;

    #[test]
    fn joint_seam_matches_every_common_exterior() {
        let mut seed = 3437_u64;
        let mut checked = 0;
        for _ in 0..128 {
            let [a, b] = std::array::from_fn(|_| {
                let mut w = 0;
                for _ in 0..3 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    w |= 1 << (seed >> 58);
                }
                w
            });
            let source = factors([a, b].map(row_major_to_morton));
            for assignment in 0..16 {
                let mut tiles = [a, b, a, b];
                for (i, (x, y)) in PORTS.into_iter().enumerate() {
                    let word = &mut tiles[x / 8 + (y / 8) * 2];
                    let bit = 1_u64 << (x % 8 + (y % 8) * 8);
                    if assignment & (1 << i) == 0 {
                        *word &= !bit;
                    } else {
                        *word |= bit;
                    }
                }
                let alive = reference_centre(tiles, 1) != 0;
                if let Some(p) = source {
                    checked += 1;
                    let responds = p.left[assignment & 3].into_iter().any(|v| v)
                        || p.unary_left[0][(assignment >> 2) & 1]
                        || p.unary_left[1][assignment >> 3];
                    assert_eq!(responds, alive);
                } else {
                    assert!(alive);
                }
            }
        }
        assert!(checked > 128);
    }

    #[test]
    fn scheduler_uses_level_four_before_descending() {
        for frame in Symmetry::ALL {
            let mut engine = HashLifeEngine::default();
            engine.begin_allocation_transaction(u128::MAX);
            engine
                .future_state
                .experimental
                .constraint_separator
                .miter_parent = true;
            engine
                .future_state
                .experimental
                .constraint_separator
                .read_limit = 200_000;
            let root = build_parent(&mut engine, [1; 4]);
            let root = engine.transform_node(root, frame);
            engine.empty(3);
            let result = engine.advance_pow2(root, 0);
            assert_eq!(engine.stats.miter.parent.extinction_hits, 1, "{frame:?}");
            assert_eq!(engine.stats.miter.parent.hit_child_reads, 0);
            assert_eq!(engine.stats.scheduler.packed_separator_inputs, 0);
            assert_eq!(exact_centre(&engine, result), 0);
            let again = engine.advance_pow2(root, 0);
            assert_eq!(again, result);
            assert_eq!(engine.stats.miter.parent.extinction_hits, 1);
        }
    }

    #[test]
    fn level_five_source_binds_before_opening_quadrants() {
        for frame in Symmetry::ALL {
            let mut engine = HashLifeEngine::default();
            engine.begin_allocation_transaction(u128::MAX);
            engine
                .future_state
                .experimental
                .constraint_separator
                .read_limit = 200_000;
            let child = build_parent(&mut engine, [1 << 4, 1 << 3, 1 << 60, 1 << 59]);
            let root = engine.join(child, child, child, child);
            let root = engine.transform_node(root, frame);
            let empty = engine.empty(4);
            #[cfg(feature = "future-memory-audit")]
            let reads = engine.node_columns.quadrant_reads();
            assert_eq!(engine.try_parent_extinction(root), Some(empty), "{frame:?}");
            assert_eq!(engine.stats.miter.parent.extinction_hits, 1);
            assert!(engine.stats.miter.parent.extinction_factor_work > 0);
            assert!(engine.stats.miter.parent.extinction_factor_work <= 32_768);
            #[cfg(feature = "future-memory-audit")]
            assert_eq!(engine.node_columns.quadrant_reads(), reads);
        }
    }

    #[test]
    fn scheduler_uses_level_five_before_descending() {
        for frame in Symmetry::ALL {
            let mut engine = HashLifeEngine::default();
            engine.begin_allocation_transaction(u128::MAX);
            let policy = &mut engine.future_state.experimental.constraint_separator;
            policy.miter_parent = true;
            policy.read_limit = 200_000;
            let child = build_parent(&mut engine, [1 << 4, 1 << 3, 1 << 60, 1 << 59]);
            let root = engine.join(child, child, child, child);
            let root = engine.transform_node(root, frame);
            let empty = engine.empty(4);
            #[cfg(feature = "future-memory-audit")]
            let reads = engine.node_columns.quadrant_reads();
            let result = engine.advance_pow2(root, 0);
            assert_eq!(result, empty, "{frame:?}");
            assert_eq!(engine.stats.miter.parent.extinction_hits, 1, "{frame:?}");
            #[cfg(feature = "future-memory-audit")]
            assert_eq!(engine.node_columns.quadrant_reads(), reads, "{frame:?}");
            let hit_count = engine.stats.miter.parent.extinction_hits;
            let cache_hits = engine.stats.result_cache.jump_result_cache_hits;
            let warm = engine.advance_pow2(root, 0);
            assert_eq!(warm, empty, "{frame:?}");
            assert_eq!(engine.stats.miter.parent.extinction_hits, hit_count);
            assert!(
                engine.stats.result_cache.jump_result_cache_hits > cache_hits,
                "{frame:?}"
            );
            #[cfg(feature = "future-memory-audit")]
            assert_eq!(engine.node_columns.quadrant_reads(), reads, "{frame:?}");
        }
    }

    #[test]
    fn repeated_asymmetric_child_refuses_and_preserves_scalar_crop() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let bits = [0_u64, 0, 0b111, 0];
        let child = build_parent(&mut engine, bits);
        let root = engine.join(child, child, child, child);
        engine.empty(4);
        engine
            .future_state
            .experimental
            .constraint_separator
            .miter_parent = true;
        engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit = 200_000;
        let owner = engine.node_columns.identity_ref(root);
        let meta = engine.canonical_caches.shapes[owner.index()];
        let [nw, ne, sw, se] = meta.key.children;
        assert!(nw == ne && nw == sw && nw == se);
        assert_eq!(
            meta.stabilizer & (1 << (Symmetry::MirrorXRotate180 as u8)),
            0
        );
        assert!(engine.try_parent_extinction(root).is_none());
        assert_eq!(engine.stats.miter.parent.source_reads, 0);
        let result = engine.advance_pow2(root, 0);
        assert_eq!(engine.stats.miter.parent.extinction_level5_hits, 0);
        let source = |x: usize, y: usize| {
            let x = x % 16;
            let y = y % 16;
            bits[(y / 8) * 2 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0
        };
        let mut live = 0;
        for y in 8..24 {
            for x in 8..24 {
                let mut neighbors = 0;
                for v in y - 1..=y + 1 {
                    for u in x - 1..=x + 1 {
                        if (u, v) != (x, y) && source(u, v) {
                            neighbors += 1;
                        }
                    }
                }
                let expected = neighbors == 3 || (neighbors == 2 && source(x, y));
                live += usize::from(expected);
                assert_eq!(
                    engine.node_cell_alive(
                        result,
                        0,
                        0,
                        i64::try_from(x - 8).unwrap_or(i64::MAX),
                        i64::try_from(y - 8).unwrap_or(i64::MAX)
                    ),
                    expected
                );
            }
        }
        assert!(live > 0);
    }

    #[test]
    fn level_five_unavailable_empty_or_budget_falls_back() {
        for prepare in [false, true] {
            let mut engine = HashLifeEngine::default();
            engine.begin_allocation_transaction(u128::MAX);
            let child = build_parent(&mut engine, [1 << 4, 1 << 3, 1 << 60, 1 << 59]);
            let root = engine.join(child, child, child, child);
            if prepare {
                engine.empty(4);
            } else {
                assert!(engine.empty_by_level.len() <= 4);
            }
            let policy = &mut engine.future_state.experimental.constraint_separator;
            policy.miter_parent = true;
            policy.read_limit = if prepare { 1 } else { 200_000 };
            let result = engine.advance_pow2(root, 0);
            assert_eq!(engine.stats.miter.parent.extinction_hits, 0);
            assert_eq!(result, engine.empty(4));
        }
    }

    #[test]
    fn unavailable_result_or_insufficient_budget_uses_exact_scheduler() {
        for prepare in [false, true] {
            let mut engine = HashLifeEngine::default();
            engine.begin_allocation_transaction(u128::MAX);
            let root = build_parent(&mut engine, [1; 4]);
            if prepare {
                engine.empty(3);
            } else {
                assert!(engine.empty_by_level.len() <= 3);
            }
            let policy = &mut engine.future_state.experimental.constraint_separator;
            policy.miter_parent = true;
            policy.read_limit = if prepare { 1 } else { 200_000 };
            let result = engine.advance_pow2(root, 0);
            assert_eq!(engine.stats.miter.parent.extinction_hits, 0);
            assert!(engine.stats.scheduler.packed_separator_inputs > 0);
            assert_eq!(exact_centre(&engine, result), reference_centre([1; 4], 1));
        }
    }
}
