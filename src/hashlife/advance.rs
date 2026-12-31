#[cfg(test)]
use super::{BitGrid, Coord, RequiredExt};
use super::{HashLifeEngine, HashLifeStats, NodeId, should_run_active_hashlife_gc};
use crate::cache_policy::hashlife_gc_reason;

impl HashLifeEngine {
    pub(super) fn gc_reason(
        &self,
        previous_root: Option<NodeId>,
        current_root: Option<NodeId>,
    ) -> &'static str {
        let root_changed = previous_root != current_root;
        #[cfg(feature = "resumable-gc")]
        let root_changed = root_changed
            || self.last_collection.run_slot_revision != self.node_columns.slot_revision();
        hashlife_gc_reason(root_changed, self.node_count(), self.last_collection.nodes)
    }

    pub(super) fn begin_persistent_run(&mut self) -> Option<NodeId> {
        self.stats = HashLifeStats::default();
        #[cfg(feature = "resumable-gc")]
        {
            self.last_collection.run_slot_revision = self.node_columns.slot_revision();
        }
        self.retained_roots.last().copied()
    }

    pub(super) fn finish_persistent_run(
        &mut self,
        previous_root: Option<NodeId>,
        last_root: Option<NodeId>,
        hard_memory_bytes: u128,
    ) {
        if let Some(root) = last_root {
            self.record_retained_root(root);
        }
        self.stats.gc.jump_cache_before_clear = self.result_caches.jump.len();
        let gc_reason = self.gc_reason(previous_root, last_root);
        self.maybe_garbage_collect_with_budget(gc_reason, hard_memory_bytes);
    }

    pub(super) fn maybe_collect_active_run(
        &mut self,
        current_root: Option<NodeId>,
        soft_memory_bytes: u128,
        hard_memory_bytes: u128,
    ) -> Option<NodeId> {
        let before = self.allocated_bytes();
        let allocated = super::memory::wide_allocated_bytes(before);
        let near_hard_limit = allocated >= hard_memory_bytes.saturating_sub(hard_memory_bytes / 5);
        let changed = self.node_count() != self.last_collection.nodes
            || self.retained_roots.last().copied() != current_root
            || self.last_collection.needs_repack
            || self.canonical_caches.shapes.len() > self.node_count();
        if near_hard_limit && !changed && self.at_gc_safepoint() {
            // Cache-only pressure needs no repeated graph traversal or epoch change.
            let started = std::time::Instant::now();
            self.release_optional_cache_storage();
            #[cfg(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))]
            self.trim_idle_active_storage();
            let after = self.allocated_bytes();
            if after < before {
                #[cfg(feature = "resumable-gc")]
                self.record_active_reclaim(before, after);
                self.stats.gc.gc_runs += 1;
                self.stats.gc.gc_reason = "pressure_cache_release";
                self.stats.gc.gc_elapsed_ns += started.elapsed().as_nanos();
            }
            return current_root;
        }
        let urgent = near_hard_limit && (changed || allocated > hard_memory_bytes);
        let active_gc_needed = urgent
            || (allocated >= soft_memory_bytes
                && should_run_active_hashlife_gc(self.node_count(), self.last_collection.nodes));
        #[cfg(feature = "resumable-gc")]
        if changed {
            // A fresh mark cannot finish in one slice when clearing its mark
            // words alone exceeds the slice. Skip that slice only when the
            // following collection must mark, rather than release caches and
            // return, and when there is no existing mark to advance or reuse.
            let skip_discarded_slice = active_gc_needed
                && self.at_gc_safepoint()
                && self.retained_roots.len() <= 1
                && self.last_collection.pending_mark.is_none()
                && self.node_columns.capacity() / 64 > super::gc::GC_SLICE_UNITS
                && (!urgent || {
                    let mandatory_bytes = (self.intern.allocated_bytes() as u128)
                        .saturating_add(self.canonical_shape_rows_allocated_bytes() as u128)
                        .saturating_add(
                            self.canonical_caches.shape_intern.allocated_bytes() as u128
                        );
                    mandatory_bytes >= hard_memory_bytes.saturating_sub(hard_memory_bytes / 5)
                });
            if !skip_discarded_slice {
                let _ = self.poll_incremental_mark();
            }
        }
        if !active_gc_needed {
            #[cfg(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))]
            let idle_trimmed = self.at_gc_safepoint()
                && self.active_jump_results.idle_trim_pending()
                && self.trim_idle_active_storage();
            #[cfg(all(
                feature = "resumable-gc",
                not(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))
            ))]
            let idle_trimmed = false;
            #[cfg(feature = "resumable-gc")]
            if !idle_trimmed && !changed && allocated >= soft_memory_bytes {
                let _ = self.poll_incremental_cache_reclamation();
            }
            return current_root;
        }

        if let Some(root) = current_root {
            self.record_retained_root(root);
        } else {
            self.retained_roots.clear();
        }
        self.stats.gc.jump_cache_before_clear = self.result_caches.jump.len();
        self.maybe_garbage_collect_with_budget(
            if urgent {
                "budget_pressure"
            } else {
                "growth_threshold"
            },
            hard_memory_bytes,
        );
        #[cfg(feature = "resumable-gc")]
        self.record_active_reclaim(before, self.allocated_bytes());
        self.retained_roots.last().copied()
    }

    #[cfg(feature = "resumable-gc")]
    fn record_active_reclaim(&mut self, before: usize, after: usize) {
        if after < before && before > self.stats.gc.largest_active_reclaim.0 {
            self.stats.gc.largest_active_reclaim = (before, after);
        }
    }

    pub(super) fn advance_pow2(&mut self, node: NodeId, step_exp: u32) -> NodeId {
        #[cfg(feature = "resumable-gc")]
        self.invalidate_incremental_mark_authority();
        debug_assert!(self.node_columns.level(node) >= 2);
        if self.node_columns.population(node) == 0 {
            return self.empty(self.node_columns.level(node) - 1);
        }
        self.clear_active_jump_workspace();
        #[cfg(feature = "pressure-root-resident")]
        {
            self.result_caches.scheduler_resident_request = (step_exp >= 3
                && self.allocation_hard_limit != u128::MAX)
                .then_some((node, step_exp));
        }
        self.scheduler_active = true;
        let result = if step_exp == 0 {
            self.advance_one_generation_centered(node)
        } else {
            self.advance_power_of_two_recursive(node, step_exp)
        };
        self.scheduler_active = false;
        #[cfg(feature = "pressure-root-resident")]
        {
            self.result_caches.scheduler_resident_root = None;
            self.result_caches.scheduler_resident_request = None;
        }
        self.clear_active_jump_workspace();
        result
    }

    fn clear_active_jump_workspace(&mut self) {
        self.active_jump_results.reset();
        #[cfg(feature = "pressure-result-reclaim")]
        {
            self.result_caches.suppress_resident_jump_cache = false;
        }
        self.clear_future_tickets();
    }
}

#[cfg(test)]
impl HashLifeEngine {
    pub(crate) fn advance(&mut self, grid: &BitGrid, generations: u64) -> BitGrid {
        let previous_root = self.begin_persistent_run();
        let (advanced, last_root) = self.advance_segment(grid, generations);
        self.finish_persistent_run(previous_root, last_root, u128::MAX);
        advanced
    }

    fn advance_segment(&mut self, grid: &BitGrid, generations: u64) -> (BitGrid, Option<NodeId>) {
        if grid.is_empty() {
            return (BitGrid::empty(), Some(self.empty(0)));
        }
        if generations == 0 {
            return (grid.clone(), None);
        }
        let mut current = None::<BitGrid>;
        let mut remaining = generations;
        let mut last_root = None;
        while remaining != 0 {
            let current_grid = current.as_ref().unwrap_or(grid);
            if current_grid.is_empty() {
                break;
            }
            let bounds = current_grid
                .bounds()
                .or_invariant("non-empty HashLife segment lost its bounds");
            let safe_jump = max_hashlife_safe_jump_from_bounds(bounds);
            let step_limit = remaining.min(safe_jump.max(1));
            let step_exp = 63 - step_limit.leading_zeros();
            let step = 1_u64 << step_exp;
            let Some((next, root)) = self.advance_power_of_two(current_grid, bounds, step_exp)
            else {
                debug_assert!(self.allocation_failed());
                return (current_grid.clone(), last_root);
            };
            current = Some(next);
            last_root = Some(root);
            remaining -= step;
        }
        (current.unwrap_or_else(BitGrid::empty), last_root)
    }

    fn advance_power_of_two(
        &mut self,
        grid: &BitGrid,
        bounds: (Coord, Coord, Coord, Coord),
        step_exp: u32,
    ) -> Option<(BitGrid, NodeId)> {
        if grid.is_empty() {
            let root = self.empty(0);
            return (!self.allocation_failed()).then_some((BitGrid::empty(), root));
        }
        let embedded = self.embed_for_jump_with_bounds(grid, bounds, step_exp);
        if self.allocation_failed() {
            return None;
        }
        let cache_key = (embedded.root, step_exp);
        let advanced = if let Some(cached) = self.cached_root_result(cache_key) {
            if self.allocation_failed() {
                return None;
            }
            cached
        } else {
            let result = self.advance_pow2(embedded.root, step_exp);
            if self.allocation_failed() {
                return None;
            }
            self.insert_root_result(cache_key, result);
            result
        };
        if self.allocation_failed() {
            return None;
        }
        Some((self.extract_embedded_result(embedded, advanced), advanced))
    }
}

#[cfg(test)]
fn max_hashlife_safe_jump_from_bounds(
    (min_x, min_y, max_x, max_y): (Coord, Coord, Coord, Coord),
) -> u64 {
    let width = (max_x - min_x + 1).max(1);
    let height = (max_y - min_y + 1).max(1);
    max_hashlife_safe_jump_from_span(width.max(height))
}

#[cfg(test)]
pub(super) fn max_hashlife_safe_jump_from_span(span: Coord) -> u64 {
    if span <= 0 {
        return 1;
    }
    let raw_max_jump =
        u64::try_from(((i128::from(Coord::MAX) - 2 * i128::from(span) - 8) / 4).max(1))
            .or_invariant("safe HashLife jump bound should fit u64");
    let mut jump = 1_u64 << (63 - raw_max_jump.leading_zeros());
    while jump > 1
        && required_root_size_for_jump(
            u128::try_from(span).or_invariant("positive span should fit u128"),
            u128::from(jump),
        ) > Coord::MAX as u128
    {
        jump >>= 1;
    }
    if required_root_size_for_jump(
        u128::try_from(span).or_invariant("positive span should fit u128"),
        u128::from(jump),
    ) <= Coord::MAX as u128
    {
        jump
    } else {
        0
    }
}

#[cfg(test)]
pub(super) fn required_root_size_for_jump(span: u128, jump: u128) -> u128 {
    span.saturating_mul(2)
        .saturating_add(jump.saturating_add(2).saturating_mul(4))
        .max(jump.saturating_mul(4).saturating_add(4))
        .max(4)
        .checked_next_power_of_two()
        .unwrap_or(u128::MAX)
}

#[cfg(test)]
mod mandatory_failure_tests {
    use super::{BitGrid, HashLifeEngine, NodeId, RequiredExt};

    fn node_from_4x4_bits(engine: &mut HashLifeEngine, bits: u16) -> NodeId {
        let quadrants: [NodeId; 4] = std::array::from_fn(|quadrant| {
            let origin_x = (quadrant % 2) * 2;
            let origin_y = (quadrant / 2) * 2;
            let leaves: [NodeId; 4] = std::array::from_fn(|child| {
                let x = origin_x + child % 2;
                let y = origin_y + child / 2;
                if bits & (1_u16 << (y * 4 + x)) == 0 {
                    engine.dead_leaf
                } else {
                    engine.live_leaf
                }
            });
            engine.join(leaves[0], leaves[1], leaves[2], leaves[3])
        });
        engine.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3])
    }

    fn node_from_8x8_bits(engine: &mut HashLifeEngine, bits: u64) -> NodeId {
        let quadrants: [NodeId; 4] = std::array::from_fn(|quadrant| {
            let origin_x = (quadrant % 2) * 4;
            let origin_y = (quadrant / 2) * 4;
            let mut quadrant_bits = 0_u16;
            for y in 0..4 {
                for x in 0..4 {
                    if bits & (1_u64 << ((origin_y + y) * 8 + origin_x + x)) != 0 {
                        quadrant_bits |= 1_u16 << (y * 4 + x);
                    }
                }
            }
            node_from_4x4_bits(engine, quadrant_bits)
        });
        engine.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3])
    }

    #[cfg(feature = "pressure-root-resident")]
    #[test]
    fn long_jump_keeps_root_resident_for_repeat() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(32 * 1024 * 1024);
        let mut root = node_from_8x8_bits(&mut engine, 0x1c42_0108_5012_0204);
        for _ in 0..3 {
            root = engine.join(root, root, root, root);
        }
        let probe = engine.canonical_jump_probe((root, 3));
        let first = engine.advance_pow2(root, 3);
        assert_eq!(engine.take_allocation_failure(), None);
        assert!(engine.result_caches.jump.get(&probe.key).is_some());
        assert_eq!(engine.result_caches.jump.len(), 1);
        assert!(engine.result_caches.scheduler_resident_root.is_none());
        let hits = engine.stats.result_cache.jump_result_cache_hits;
        let second = engine.advance_pow2(root, 3);
        assert_eq!(engine.take_allocation_failure(), None);
        assert_eq!(first, second);
        assert!(engine.stats.result_cache.jump_result_cache_hits > hits);
    }

    #[cfg(feature = "pressure-root-resident")]
    #[test]
    fn cancelled_long_jump_clears_root_capture_before_retry() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(32 * 1024 * 1024);
        let mut root = node_from_8x8_bits(&mut engine, 0x1c42_0108_5012_0204);
        for _ in 0..3 {
            root = engine.join(root, root, root, root);
        }
        engine.advance_cancellation = Some([
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicBool::new(false)),
        ]);
        let _ = engine.advance_pow2(root, 3);
        assert!(engine.take_allocation_failure().is_some());
        assert!(!engine.scheduler_active);
        assert!(engine.result_caches.scheduler_resident_root.is_none());
        assert!(engine.result_caches.scheduler_resident_request.is_none());
        engine.advance_cancellation = None;
        engine.begin_allocation_transaction(32 * 1024 * 1024);
        let result = engine.advance_pow2(root, 3);
        assert_eq!(engine.take_allocation_failure(), None);
        assert!(!engine.scheduler_active);
        assert!(engine.result_caches.scheduler_resident_request.is_none());
        let repeated = engine.advance_pow2(root, 3);
        assert_eq!(engine.take_allocation_failure(), None);
        assert_eq!(result, repeated);
    }

    #[test]
    fn embedding_failure_does_not_extract_or_publish_a_sentinel() {
        let mut engine = HashLifeEngine::default();
        let grid = BitGrid::from_cells(&[(0, 0)]);
        let bounds = grid.bounds().or_invariant("single-cell bounds");
        let retained = crate::hashlife::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained);

        assert_eq!(engine.advance_power_of_two(&grid, bounds, 0), None);
        assert!(engine.allocation_failed());
        assert_eq!(engine.result_caches.root.len(), 0);
        assert_eq!(engine.result_caches.materialized_packed.len(), 0);

        let mut segmented = HashLifeEngine::default();
        let retained = crate::hashlife::memory::wide_allocated_bytes(segmented.allocated_bytes());
        segmented.begin_allocation_transaction(retained);
        let (preserved, last_root) = segmented.advance_segment(&grid, 1);
        assert_eq!(preserved, grid);
        assert_eq!(last_root, None);
    }

    #[test]
    fn denied_scheduler_preparation_does_not_publish_a_sentinel() {
        let mut engine = HashLifeEngine::default();
        let source = node_from_8x8_bits(&mut engine, 1_u64 << (3 * 8 + 3));
        // Exercise scheduler scratch even when the exact 8×8 join needs none.
        engine.future_state.experimental.exact_parent_join_h1 = false;
        engine.release_optional_cache_storage();
        let retained = crate::hashlife::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained);

        let result = engine.advance_pow2(source, 0);
        assert!(engine.allocation_failed());
        assert_eq!(result, engine.dead_leaf);
        assert_eq!(engine.active_jump_results.len(), 0);
        assert_eq!(engine.result_caches.jump.len(), 0);
    }
}
