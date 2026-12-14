#[cfg(not(feature = "segmented-transform-storage"))]
use super::PackedTransformNode;
use super::gc::GC_SLICE_UNITS;
use super::{CanonicalCaches, ResultCaches, TransformState};
use crate::probe_table::{ProbeTable, SliceReport};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CacheStorageLifecycle {
    RetainCapacity,
    Reclaim,
    ReleaseStorage,
}

impl CacheStorageLifecycle {
    pub(super) fn apply<K: Copy + Eq, V: Copy>(self, table: &mut ProbeTable<K, V>) -> SliceReport {
        match self {
            Self::RetainCapacity => {
                table.reset();
                SliceReport::default()
            }
            Self::Reclaim => clear_reclamation_table(table),
            Self::ReleaseStorage => {
                table.release_storage();
                SliceReport::default()
            }
        }
    }
}

pub(super) fn clear_reclamation_table<K: Copy + Eq, V: Copy>(
    table: &mut ProbeTable<K, V>,
) -> SliceReport {
    let mut cursor = 0;
    let mut report = SliceReport::default();
    loop {
        let mut budget = GC_SLICE_UNITS;
        let started = std::time::Instant::now();
        let done = table.clear_slice(&mut cursor, &mut budget);
        report.observe(GC_SLICE_UNITS - budget, started.elapsed().as_nanos());
        if done {
            break;
        }
        std::thread::yield_now();
    }
    report
}

impl ResultCaches {
    /// Optional acceleration tables other than the resident jump table.
    /// In-flight dependency presence can rely on `jump`, so it stays pinned.
    pub(super) fn releasable_secondary_bytes(&self) -> u128 {
        [
            self.root.allocated_bytes(),
            self.overlap.allocated_bytes(),
            self.oriented.allocated_bytes(),
            self.materialized_packed.allocated_bytes(),
            self.structural_fast_path.allocated_bytes(),
            self.packed_structural_fast_path.allocated_bytes(),
            self.shells.allocated_bytes(),
            self.bounds.allocated_bytes(),
        ]
        .into_iter()
        .map(|bytes| bytes as u128)
        .sum()
    }

    pub(super) fn release_secondary_storage(&mut self) {
        self.root.release_storage();
        self.overlap.release_storage();
        self.oriented.release_storage();
        self.materialized_packed.release_storage();
        self.structural_fast_path.release_storage();
        self.packed_structural_fast_path.release_storage();
        self.shells.release_storage();
        self.bounds.release_storage();
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        let Self {
            #[cfg(feature = "pressure-result-reclaim")]
                suppress_resident_jump_cache: _,
            #[cfg(feature = "pressure-root-resident")]
                scheduler_resident_root: _,
            #[cfg(feature = "pressure-root-resident")]
                scheduler_resident_request: _,
            jump,
            root,
            overlap,
            oriented,
            materialized_packed,
            structural_fast_path,
            packed_structural_fast_path,
            shells,
            bounds,
        } = self;

        jump.allocated_bytes()
            + root.allocated_bytes()
            + overlap.allocated_bytes()
            + oriented.allocated_bytes()
            + materialized_packed.allocated_bytes()
            + structural_fast_path.allocated_bytes()
            + packed_structural_fast_path.allocated_bytes()
            + shells.allocated_bytes()
            + bounds.allocated_bytes()
    }

    /// Release at most one allocated result-table owner per owned GC poll.
    /// Remaining tables still refer to the unchanged arena until filtering begins.
    #[cfg(feature = "resumable-gc")]
    pub(super) fn release_owned_result_slice(
        &mut self,
        cursor: &mut u8,
        budget: &mut usize,
    ) -> bool {
        macro_rules! release {
            ($field:ident) => {{
                if self.$field.allocated_bytes() != 0 {
                    self.$field.release_storage();
                    true
                } else {
                    false
                }
            }};
        }
        while *cursor < 9 && *budget > 0 {
            let released = match *cursor {
                0 => release!(jump),
                1 => release!(root),
                2 => release!(overlap),
                3 => release!(oriented),
                4 => release!(materialized_packed),
                5 => release!(structural_fast_path),
                6 => release!(packed_structural_fast_path),
                7 => release!(shells),
                8 => release!(bounds),
                _ => false,
            };
            *cursor += 1;
            *budget -= 1;
            if released {
                return false;
            }
        }
        *cursor >= 9
    }

    pub(super) fn apply_lifecycle(&mut self, lifecycle: CacheStorageLifecycle) -> SliceReport {
        let Self {
            #[cfg(feature = "pressure-result-reclaim")]
                suppress_resident_jump_cache: _,
            #[cfg(feature = "pressure-root-resident")]
                scheduler_resident_root: _,
            #[cfg(feature = "pressure-root-resident")]
                scheduler_resident_request: _,
            jump,
            root,
            overlap,
            oriented,
            materialized_packed,
            structural_fast_path,
            packed_structural_fast_path,
            shells,
            bounds,
        } = self;

        let mut report = SliceReport::default();
        report.merge(lifecycle.apply(jump));
        report.merge(lifecycle.apply(root));
        report.merge(lifecycle.apply(overlap));
        report.merge(lifecycle.apply(oriented));
        report.merge(lifecycle.apply(materialized_packed));
        report.merge(lifecycle.apply(structural_fast_path));
        report.merge(lifecycle.apply(packed_structural_fast_path));
        report.merge(lifecycle.apply(shells));
        report.merge(lifecycle.apply(bounds));
        report
    }
}

impl CanonicalCaches {
    /// Exactly the optional mapping storage released by `ReleaseStorage`
    /// with `preserve_hot = false`; mandatory shape identity is excluded.
    pub(super) fn releasable_mapping_bytes(&self) -> u128 {
        [
            self.node.allocated_bytes(),
            self.packed.allocated_bytes(),
            self.hot_packed.allocated_bytes(),
            self.oriented.allocated_bytes(),
            self.hot_oriented.allocated_bytes(),
            self.direct_parent.allocated_bytes(),
            self.hot_direct_parent.allocated_bytes(),
            self.symmetry_refs.allocated_bytes(),
        ]
        .into_iter()
        .map(|bytes| bytes as u128)
        .sum()
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        let Self {
            shape_epoch: _,
            #[cfg(feature = "resumable-gc")]
                free_shape_head: _,
            #[cfg(feature = "resumable-gc")]
                free_shape_count: _,
            #[cfg(feature = "resumable-gc")]
                shape_reuse_revision: _,
            shape_intern,
            shapes,
            node,
            packed,
            hot_packed,
            hot_packed_budget: _,
            oriented,
            hot_oriented,
            hot_oriented_budget: _,
            direct_parent,
            hot_direct_parent,
            hot_direct_parent_budget: _,
            symmetry_refs,
        } = self;

        #[cfg(not(feature = "compact-shape-index"))]
        let shape_bytes = shapes.capacity() * std::mem::size_of::<super::CanonicalShapeMeta>();
        #[cfg(feature = "compact-shape-index")]
        let shape_bytes = shapes.allocated_bytes();
        shape_intern.allocated_bytes()
            + shape_bytes
            + node.allocated_bytes()
            + packed.allocated_bytes()
            + hot_packed.allocated_bytes()
            + oriented.allocated_bytes()
            + hot_oriented.allocated_bytes()
            + direct_parent.allocated_bytes()
            + hot_direct_parent.allocated_bytes()
            + symmetry_refs.allocated_bytes()
    }

    pub(super) fn apply_lifecycle(
        &mut self,
        lifecycle: CacheStorageLifecycle,
        preserve_hot: bool,
    ) -> SliceReport {
        // Mandatory shape registry state and budgets survive optional cache lifecycle changes.
        let Self {
            shape_epoch: _,
            #[cfg(feature = "resumable-gc")]
                free_shape_head: _,
            #[cfg(feature = "resumable-gc")]
                free_shape_count: _,
            #[cfg(feature = "resumable-gc")]
                shape_reuse_revision: _,
            shape_intern: _,
            shapes: _,
            node,
            packed,
            hot_packed,
            hot_packed_budget: _,
            oriented,
            hot_oriented,
            hot_oriented_budget: _,
            direct_parent,
            hot_direct_parent,
            hot_direct_parent_budget: _,
            symmetry_refs,
        } = self;

        let mut report = SliceReport::default();
        report.merge(lifecycle.apply(node));
        report.merge(lifecycle.apply(packed));
        report.merge(lifecycle.apply(oriented));
        report.merge(lifecycle.apply(direct_parent));
        report.merge(lifecycle.apply(symmetry_refs));
        if !preserve_hot {
            report.merge(lifecycle.apply(hot_packed));
            report.merge(lifecycle.apply(hot_oriented));
            report.merge(lifecycle.apply(hot_direct_parent));
        }
        report
    }
}

impl TransformState {
    pub(super) fn allocated_bytes(&self) -> usize {
        let Self {
            #[cfg(test)]
                cache: _,
            canonical_cache,
            intern,
            nodes,
            #[cfg(not(feature = "resumable-gc"))]
            materialized,
            packed_roots,
        } = self;
        #[cfg(not(feature = "resumable-gc"))]
        let ids = materialized.capacity() * std::mem::size_of::<Option<super::NodeId>>();
        #[cfg(feature = "resumable-gc")]
        let ids = 0;
        // Test-only transform cache storage is intentionally outside the engine memory model.

        #[cfg(not(feature = "segmented-transform-storage"))]
        let columns = nodes.capacity() * std::mem::size_of::<PackedTransformNode>()
            + packed_roots.capacity() * std::mem::size_of::<super::TransformRootSlot>();
        #[cfg(feature = "segmented-transform-storage")]
        let columns = nodes.allocated_bytes() + packed_roots.allocated_bytes();
        canonical_cache.allocated_bytes() + intern.allocated_bytes() + columns + ids
    }
}

#[cfg(test)]
mod tests {
    use super::CacheStorageLifecycle;
    use crate::RequiredExt;
    use crate::hashlife::{
        CanonicalNodeIdentity, CanonicalStructKey, HashLifeEngine, NodeId, PackedNodeKey,
    };
    use crate::probe_table::{ProbeMode, ProbeTable};
    use crate::symmetry::D4Symmetry as Symmetry;

    #[test]
    fn canonical_releasable_mapping_bytes_match_the_actual_release() {
        let mut engine = HashLifeEngine::default();
        engine
            .canonical_caches
            .node
            .try_reserve(32)
            .or_invariant("node map");
        engine
            .canonical_caches
            .packed
            .try_reserve(32)
            .or_invariant("packed map");
        engine
            .canonical_caches
            .hot_packed
            .try_reserve(32)
            .or_invariant("hot packed map");
        engine
            .canonical_caches
            .oriented
            .try_reserve(32)
            .or_invariant("oriented map");
        engine
            .canonical_caches
            .hot_oriented
            .try_reserve(32)
            .or_invariant("hot oriented map");
        engine
            .canonical_caches
            .direct_parent
            .try_reserve(32)
            .or_invariant("parent map");
        engine
            .canonical_caches
            .hot_direct_parent
            .try_reserve(32)
            .or_invariant("hot parent map");
        engine
            .canonical_caches
            .symmetry_refs
            .try_reserve(32)
            .or_invariant("symmetry map");
        let before = engine.canonical_caches.allocated_bytes() as u128;
        let expected = engine.canonical_caches.releasable_mapping_bytes();
        engine
            .canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        let after = engine.canonical_caches.allocated_bytes() as u128;
        assert!(expected > 0);
        assert_eq!(before - after, expected);
    }

    #[test]
    fn lifecycle_clears_while_retaining_capacity_and_releases_storage() {
        let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 128);
        table.insert(NodeId::ZERO, NodeId::ZERO);
        let capacity = table.capacity();
        let allocated_bytes = table.allocated_bytes();

        CacheStorageLifecycle::RetainCapacity.apply(&mut table);

        assert_eq!(table.len(), 0);
        assert_eq!(table.capacity(), capacity);
        assert_eq!(table.allocated_bytes(), allocated_bytes);

        CacheStorageLifecycle::ReleaseStorage.apply(&mut table);

        assert_eq!(table.len(), 0);
        assert_eq!(table.capacity(), 0);
        assert_eq!(table.allocated_bytes(), 0);
    }

    #[test]
    fn canonical_lifecycle_preserves_requested_hot_entries_and_mandatory_registry() {
        let mut engine = HashLifeEngine::default();
        let packed = PackedNodeKey::new(0, [NodeId::ZERO; 4]);
        let identity = CanonicalNodeIdentity {
            packed,
            structural: CanonicalStructKey::leaf(false),
            symmetry: Symmetry::Identity,
        };
        engine.canonical_caches.packed.insert(packed, identity);
        engine.canonical_caches.hot_packed.insert(packed, identity);
        engine.canonical_caches.hot_packed_budget = 11;
        engine.canonical_caches.hot_oriented_budget = 13;
        engine.canonical_caches.hot_direct_parent_budget = 17;

        let shape_epoch = engine.canonical_caches.shape_epoch;
        let shape_count = engine.canonical_caches.shapes.len();
        let dead_shape = engine.find_canonical_shape(&identity.structural);
        let shape_intern_capacity = engine.canonical_caches.shape_intern.capacity();

        engine
            .canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::RetainCapacity, true);

        assert_eq!(engine.canonical_caches.packed.len(), 0);
        assert_eq!(engine.canonical_caches.hot_packed.len(), 1);
        assert_eq!(engine.canonical_caches.shape_epoch, shape_epoch);
        assert_eq!(engine.canonical_caches.shapes.len(), shape_count);
        assert_eq!(
            engine.find_canonical_shape(&identity.structural),
            dead_shape
        );
        assert_eq!(
            engine.canonical_caches.shape_intern.capacity(),
            shape_intern_capacity
        );
        assert_eq!(engine.canonical_caches.hot_packed_budget, 11);
        assert_eq!(engine.canonical_caches.hot_oriented_budget, 13);
        assert_eq!(engine.canonical_caches.hot_direct_parent_budget, 17);
    }

    #[test]
    fn owning_lifecycles_release_optional_table_allocations_only() {
        let mut engine = HashLifeEngine::default();
        let mandatory_shape_bytes = engine.canonical_caches.shape_intern.allocated_bytes();
        let mandatory_shape_capacity = engine.canonical_caches.shapes.capacity();

        engine
            .result_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage);
        engine
            .canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);

        assert_eq!(engine.result_caches.jump.allocated_bytes(), 0);
        assert_eq!(engine.result_caches.bounds.allocated_bytes(), 0);
        assert_eq!(engine.canonical_caches.node.allocated_bytes(), 0);
        assert_eq!(
            engine.canonical_caches.hot_direct_parent.allocated_bytes(),
            0
        );
        assert_eq!(
            engine.canonical_caches.shape_intern.allocated_bytes(),
            mandatory_shape_bytes
        );
        assert_eq!(
            engine.canonical_caches.shapes.capacity(),
            mandatory_shape_capacity
        );
    }

    #[test]
    fn owner_accounting_matches_engine_deltas_across_clear_and_release() {
        let mut engine = HashLifeEngine::default();
        let transform_bytes_without_test_cache = engine.transform_state.allocated_bytes();
        let engine_bytes_without_test_cache = engine.allocated_bytes();
        let test_cache_bytes = engine.transform_state.cache.allocated_bytes();
        assert_eq!(
            engine.transform_state.cache.try_reserve(1_024),
            Ok(()),
            "test transform cache growth should succeed"
        );
        assert!(engine.transform_state.cache.allocated_bytes() > test_cache_bytes);
        assert_eq!(
            engine.transform_state.allocated_bytes(),
            transform_bytes_without_test_cache
        );
        assert_eq!(engine.allocated_bytes(), engine_bytes_without_test_cache);

        engine
            .transform_state
            .nodes
            .try_reserve_exact(128)
            .or_invariant("reserve transform storage");
        engine
            .transform_state
            .packed_roots
            .try_reserve_exact(128)
            .or_invariant("reserve transform storage");

        let owner_bytes_before = engine.result_caches.allocated_bytes()
            + engine.canonical_caches.allocated_bytes()
            + engine.transform_state.allocated_bytes();
        let engine_bytes_before = engine.allocated_bytes();

        engine
            .result_caches
            .apply_lifecycle(CacheStorageLifecycle::RetainCapacity);
        engine
            .canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::RetainCapacity, false);
        engine.clear_packed_transform_state();

        assert_eq!(
            engine.result_caches.allocated_bytes()
                + engine.canonical_caches.allocated_bytes()
                + engine.transform_state.allocated_bytes(),
            owner_bytes_before
        );
        assert_eq!(engine.allocated_bytes(), engine_bytes_before);

        engine
            .result_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage);
        engine
            .canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        engine.release_packed_transform_state();

        let owner_bytes_after = engine.result_caches.allocated_bytes()
            + engine.canonical_caches.allocated_bytes()
            + engine.transform_state.allocated_bytes();
        let engine_bytes_after = engine.allocated_bytes();
        assert_eq!(
            engine_bytes_before - engine_bytes_after,
            owner_bytes_before - owner_bytes_after
        );
        assert_eq!(engine.result_caches.allocated_bytes(), 0);
        assert_eq!(engine.transform_state.allocated_bytes(), 0);
        assert_eq!(
            engine.canonical_caches.allocated_bytes(),
            engine.canonical_caches.shape_intern.allocated_bytes()
                + engine.canonical_shape_rows_allocated_bytes()
        );
    }
}
