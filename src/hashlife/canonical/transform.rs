use crate::RequiredExt;
#[cfg(test)]
use crate::hashlife::TransformCacheKey;
use crate::hashlife::cache_lifecycle::CacheStorageLifecycle;
use crate::hashlife::{
    CanonicalJumpKey, CanonicalJumpProbe, CanonicalShapeId, HashLifeEngine, NodeId, PackedNodeKey,
    PackedSymmetryKey, PackedTransformId, PackedTransformNode, PackedTransformShapeKey, ProbeKey,
    Symmetry, TransformNodes, TransformRoots,
};

impl PackedTransformNode {
    fn is_live_leaf(self) -> bool {
        #[cfg(feature = "resumable-gc")]
        {
            self.leaf_alive
        }
        #[cfg(not(feature = "resumable-gc"))]
        {
            self.leaf_population != 0
        }
    }
}

#[cfg(test)]
std::thread_local! {
    static TEST_TRANSFORM_DESCENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_TRANSFORM_LIMIT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

#[derive(Clone, Copy)]
struct TransformFrame {
    packed: PackedNodeKey,
    next_child: usize,
    child_ids: [PackedTransformId; 4],
}

impl HashLifeEngine {
    pub(in crate::hashlife) fn ensure_packed_transform_state(&mut self) {
        if self.transform_state.nodes.is_empty() {
            self.reset_packed_transform_state();
        }
    }

    pub(in crate::hashlife) fn release_packed_transform_state(&mut self) {
        self.transform_state.canonical_cache.release_storage();
        self.transform_state.intern.release_storage();
        #[cfg(not(feature = "resumable-gc"))]
        {
            self.transform_state.materialized = Vec::new();
        }
        self.transform_state.nodes = TransformNodes::new();
        self.transform_state.packed_roots = TransformRoots::new();
        #[cfg(test)]
        {
            self.transform_state.cache.release_storage();
        }
    }

    /// Invalidate all transform IDs before bounded release of their pages.
    #[cfg(feature = "resumable-gc")]
    pub(in crate::hashlife) fn begin_bounded_transform_release(&mut self) {
        self.transform_state.canonical_cache.release_storage();
        self.transform_state.intern.release_storage();
        #[cfg(test)]
        self.transform_state.cache.release_storage();
        #[cfg(feature = "segmented-transform-storage")]
        {
            self.transform_state.nodes.clear();
            self.transform_state.packed_roots.clear();
        }
        #[cfg(not(feature = "segmented-transform-storage"))]
        {
            self.transform_state.nodes = Vec::new();
            self.transform_state.packed_roots = Vec::new();
        }
    }

    #[cfg(feature = "resumable-gc")]
    pub(in crate::hashlife) fn release_transform_pages_slice(
        &mut self,
        budget: &mut usize,
    ) -> bool {
        #[cfg(feature = "segmented-transform-storage")]
        {
            self.transform_state.nodes.release_unused_tail_slice(budget)
                && self
                    .transform_state
                    .packed_roots
                    .release_unused_tail_slice(budget)
        }
        #[cfg(not(feature = "segmented-transform-storage"))]
        {
            let _ = budget;
            true
        }
    }

    pub(in crate::hashlife) fn clear_packed_transform_state(&mut self) {
        self.clear_packed_transform_tables(CacheStorageLifecycle::RetainCapacity);
    }

    pub(in crate::hashlife) fn clear_packed_transform_state_sliced(&mut self) {
        let report = self.clear_packed_transform_tables(CacheStorageLifecycle::Reclaim);
        self.stats.gc.record_cache_slices(report);
    }

    fn clear_packed_transform_tables(
        &mut self,
        lifecycle: CacheStorageLifecycle,
    ) -> crate::probe_table::SliceReport {
        let mut report = crate::probe_table::SliceReport::default();
        #[cfg(test)]
        {
            report.merge(lifecycle.apply(&mut self.transform_state.cache));
        }
        report.merge(lifecycle.apply(&mut self.transform_state.canonical_cache));
        #[cfg(not(feature = "compact-transform-index"))]
        report.merge(lifecycle.apply(&mut self.transform_state.intern));
        #[cfg(feature = "compact-transform-index")]
        {
            if lifecycle == CacheStorageLifecycle::ReleaseStorage {
                self.transform_state.intern.release_storage();
            } else {
                let mut cursor = 0;
                loop {
                    let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
                    let start = std::time::Instant::now();
                    let done = self
                        .transform_state
                        .intern
                        .clear_slice(&mut cursor, &mut budget);
                    if lifecycle == CacheStorageLifecycle::Reclaim {
                        report.observe(
                            crate::hashlife::gc::GC_SLICE_UNITS - budget,
                            start.elapsed().as_nanos(),
                        );
                    }
                    if done {
                        break;
                    }
                    std::thread::yield_now();
                }
            }
        }
        self.transform_state.nodes.clear();
        #[cfg(not(feature = "resumable-gc"))]
        {
            self.transform_state.materialized.clear();
        }
        self.transform_state.packed_roots.clear();
        report
    }

    pub(in crate::hashlife) fn reset_packed_transform_state(&mut self) {
        self.clear_packed_transform_state();
        if !self.prepare_mandatory_transform_growth(2) {
            return;
        }

        for alive in [false, true] {
            let Ok(leaf_id) = PackedTransformId::try_from(self.transform_state.nodes.len()) else {
                self.reject_allocation(u128::MAX);
                return;
            };
            self.transform_state.nodes.push(PackedTransformNode {
                level: 0,
                #[cfg(feature = "resumable-gc")]
                leaf_alive: alive,
                #[cfg(not(feature = "resumable-gc"))]
                leaf_population: u64::from(alive),
                children: [PackedTransformId::ZERO; 4],
                canonical_ref: if alive {
                    CanonicalShapeId::LIVE
                } else {
                    CanonicalShapeId::DEAD
                },
            });
            #[cfg(not(feature = "resumable-gc"))]
            self.transform_state.materialized.push(Some(if alive {
                self.live_leaf
            } else {
                self.dead_leaf
            }));
            #[cfg(not(feature = "compact-transform-roots"))]
            self.transform_state
                .packed_roots
                .push(Some(PackedNodeKey::new(
                    0,
                    [
                        NodeId::from(alive),
                        NodeId::ZERO,
                        NodeId::ZERO,
                        NodeId::ZERO,
                    ],
                )));
            #[cfg(feature = "compact-transform-roots")]
            self.transform_state.packed_roots.push(Some(if alive {
                self.live_leaf
            } else {
                self.dead_leaf
            }));
            if self
                .insert_transform_index(
                    PackedTransformShapeKey {
                        level: 0,
                        children: [
                            PackedTransformId::from(alive),
                            PackedTransformId::ZERO,
                            PackedTransformId::ZERO,
                            PackedTransformId::ZERO,
                        ],
                    },
                    leaf_id,
                )
                .is_err()
            {
                self.reject_allocation(1);
                return;
            }
        }
    }

    #[inline]
    fn leaf_transform_id(&self, alive: bool) -> PackedTransformId {
        PackedTransformId::from(alive)
    }

    fn intern_packed_transform_node(
        &mut self,
        level: u32,
        children: [PackedTransformId; 4],
    ) -> PackedTransformId {
        let shape = PackedTransformShapeKey { level, children };
        if let Some(existing) = self.find_transform(&shape) {
            return existing;
        }
        if !self.prepare_mandatory_transform_growth(1) {
            return PackedTransformId::ZERO;
        }
        let Ok(id) = PackedTransformId::try_from(self.transform_state.nodes.len()) else {
            self.reject_allocation(u128::MAX);
            return PackedTransformId::ZERO;
        };
        let order_children =
            children.map(|child| self.transform_state.nodes[child.index()].canonical_ref);
        let structural = self.canonical_parent_key(level, order_children);
        let canonical_ref = self.intern_canonical_shape(structural);
        if self.allocation_failed() {
            return PackedTransformId::ZERO;
        }
        self.transform_state.nodes.push(PackedTransformNode {
            level,
            #[cfg(feature = "resumable-gc")]
            leaf_alive: false,
            #[cfg(not(feature = "resumable-gc"))]
            leaf_population: 0,
            children,
            canonical_ref,
        });
        self.transform_state.packed_roots.push(None);
        #[cfg(not(feature = "resumable-gc"))]
        {
            self.transform_state.materialized.push(None);
        }
        if self.insert_transform_index(shape, id).is_err() {
            self.transform_state.nodes.pop();
            #[cfg(not(feature = "resumable-gc"))]
            {
                self.transform_state.materialized.pop();
            }
            self.transform_state.packed_roots.pop();
            self.reject_allocation(1);
            return PackedTransformId::ZERO;
        }
        id
    }

    pub(in crate::hashlife) fn transform_packed_node_key(
        &mut self,
        packed: PackedNodeKey,
        symmetry: Symmetry,
    ) -> PackedTransformId {
        self.ensure_packed_transform_state();
        if self.allocation_failed() {
            return PackedTransformId::ZERO;
        }
        if packed.level == 0 {
            return self.leaf_transform_id(packed.children[0] != NodeId::ZERO);
        }
        let root_key = PackedSymmetryKey { packed, symmetry };
        if let Some(transformed) = self.transform_state.canonical_cache.get(&root_key) {
            self.stats.transform.packed_recursive_transform_hits += 1;
            return transformed;
        }
        self.stats.transform.packed_recursive_transform_misses += 1;
        let empty_frame = TransformFrame {
            packed,
            next_child: 0,
            child_ids: [PackedTransformId::ZERO; 4],
        };
        let mut stack = [empty_frame; 64];
        let mut stack_len = 1;
        let mut completed = None;
        while stack_len != 0 {
            if let Some(child_id) = completed.take() {
                let parent = &mut stack[stack_len - 1];
                parent.child_ids[parent.next_child - 1] = child_id;
            }
            let current = stack[stack_len - 1].packed;
            let current_key = PackedSymmetryKey {
                packed: current,
                symmetry,
            };
            let mut descended = false;
            while stack[stack_len - 1].next_child < 4 {
                let child_index = stack[stack_len - 1].next_child;
                stack[stack_len - 1].next_child += 1;
                let child = self.node_columns.packed_key(current.children[child_index]);
                let child_id = if child.level == 0 {
                    Some(self.leaf_transform_id(child.children[0] != NodeId::ZERO))
                } else {
                    self.transform_state
                        .canonical_cache
                        .get(&PackedSymmetryKey {
                            packed: child,
                            symmetry,
                        })
                };
                if let Some(child_id) = child_id {
                    stack[stack_len - 1].child_ids[child_index] = child_id;
                    continue;
                }
                // All children of this frame use the same symmetry. An earlier
                // completed occurrence of the same physical node is an exact
                // result even when optional cache admission was refused.
                if let Some(previous) = current.children[..child_index]
                    .iter()
                    .position(|node| *node == current.children[child_index])
                {
                    stack[stack_len - 1].child_ids[child_index] =
                        stack[stack_len - 1].child_ids[previous];
                    continue;
                }
                #[cfg(test)]
                {
                    let visits = TEST_TRANSFORM_DESCENTS.with(|count| {
                        let next = count.get().saturating_add(1);
                        count.set(next);
                        next
                    });
                    if TEST_TRANSFORM_LIMIT.with(|limit| visits > limit.get()) {
                        return PackedTransformId::ZERO;
                    }
                }
                if stack_len == stack.len() {
                    crate::invariant_failure!("validated transform depth exceeded fixed workspace");
                }
                stack[stack_len] = TransformFrame {
                    packed: child,
                    next_child: 0,
                    child_ids: [PackedTransformId::ZERO; 4],
                };
                stack_len += 1;
                descended = true;
                break;
            }
            if descended {
                continue;
            }
            let child_ids = stack[stack_len - 1].child_ids;
            let perm = symmetry.quadrant_perm();
            let transformed = self.intern_packed_transform_node(
                current.level,
                [
                    child_ids[perm[0]],
                    child_ids[perm[1]],
                    child_ids[perm[2]],
                    child_ids[perm[3]],
                ],
            );
            // A zero transform ID is also the dead leaf. Never memoize it
            // when mandatory construction failed: a later retry must rebuild.
            if self.allocation_failed() {
                return PackedTransformId::ZERO;
            }
            self.publish_optional_cache(
                |engine| &engine.transform_state.canonical_cache,
                |engine| &mut engine.transform_state.canonical_cache,
                current_key,
                current_key.fingerprint(),
                transformed,
            );
            stack_len -= 1;
            if stack_len == 0 {
                return transformed;
            }
            completed = Some(transformed);
        }
        crate::invariant_failure!("transform traversal produced no root")
    }

    #[cfg(test)]
    pub(in crate::hashlife) fn compare_packed_transform_ids(
        &self,
        left: PackedTransformId,
        right: PackedTransformId,
    ) -> std::cmp::Ordering {
        if left == right {
            return std::cmp::Ordering::Equal;
        }
        let mut ordering = std::cmp::Ordering::Equal;
        let mut stack = [(left, right, 0_usize); 128];
        let mut stack_len = 1;
        while stack_len != 0 {
            stack_len -= 1;
            let (current_left, current_right, child_index) = stack[stack_len];
            if current_left == current_right {
                continue;
            }
            let left_node = self.transform_state.nodes[current_left.index()];
            let right_node = self.transform_state.nodes[current_right.index()];
            let node_ordering = left_node.level.cmp(&right_node.level).then_with(|| {
                if left_node.level == 0 {
                    left_node.is_live_leaf().cmp(&right_node.is_live_leaf())
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            if node_ordering != std::cmp::Ordering::Equal {
                ordering = node_ordering;
                break;
            }
            if left_node.level == 0 {
                continue;
            }
            if child_index < 4 {
                if stack_len + 2 > stack.len() {
                    crate::invariant_failure!("validated compare depth exceeded fixed workspace");
                }
                stack[stack_len] = (current_left, current_right, child_index + 1);
                stack_len += 1;
                let next_left = left_node.children[child_index];
                let next_right = right_node.children[child_index];
                if next_left != next_right {
                    stack[stack_len] = (next_left, next_right, 0);
                    stack_len += 1;
                }
            }
        }
        ordering
    }
}

#[cfg(all(test, not(feature = "resumable-gc")))]
impl HashLifeEngine {
    fn materialize_packed_transform_node_internal(&mut self, id: PackedTransformId) -> NodeId {
        if let Some(node) = self.transform_state.materialized[id.index()] {
            return node;
        }
        let mut stack = [(id, false); 256];
        let mut stack_len = 1;
        while stack_len != 0 {
            stack_len -= 1;
            let (current, ready) = stack[stack_len];
            if self.transform_state.materialized[current.index()].is_some() {
                continue;
            }
            let transform_node = self.transform_state.nodes[current.index()];
            debug_assert!(transform_node.level != 0);
            if !ready {
                if stack_len + 5 > stack.len() {
                    crate::invariant_failure!(
                        "validated packed-root depth exceeded fixed workspace"
                    );
                }
                stack[stack_len] = (current, true);
                stack_len += 1;
                for child in transform_node.children {
                    if self.transform_state.materialized[child.index()].is_none() {
                        if self.transform_state.nodes[child.index()].level == 0 {
                            let alive =
                                self.transform_state.nodes[child.index()].leaf_population != 0;
                            self.transform_state.materialized[child.index()] = Some(if alive {
                                self.live_leaf
                            } else {
                                self.dead_leaf
                            });
                        } else {
                            stack[stack_len] = (child, false);
                            stack_len += 1;
                        }
                    }
                }
                continue;
            }
            let children = transform_node.children.map(|child| {
                self.transform_state.materialized[child.index()].or_invariant(
                    "iterative transform materialization must resolve child before parent",
                )
            });
            let node = self.join(children[0], children[1], children[2], children[3]);
            if self.allocation_failed() {
                return self.dead_leaf;
            }
            self.transform_state.materialized[current.index()] = Some(node);
        }
        self.transform_state.materialized[id.index()]
            .or_invariant("iterative transform materialization must resolve target")
    }
}

impl HashLifeEngine {
    #[cfg(not(feature = "compact-transform-roots"))]
    pub(super) fn packed_root_from_transform_id(&mut self, id: PackedTransformId) -> PackedNodeKey {
        if let Some(packed) = self.transform_state.packed_roots[id.index()] {
            return packed;
        }
        let mut stack = [(id, false); 256];
        let mut stack_len = 1;
        while stack_len != 0 {
            stack_len -= 1;
            let (current, ready) = stack[stack_len];
            if self.transform_state.packed_roots[current.index()].is_some() {
                continue;
            }
            let transform_node = self.transform_state.nodes[current.index()];
            debug_assert!(transform_node.level != 0);
            if !ready {
                if stack_len + 5 > stack.len() {
                    crate::invariant_failure!(
                        "validated packed-root depth exceeded fixed workspace"
                    );
                }
                stack[stack_len] = (current, true);
                stack_len += 1;
                for child in transform_node.children {
                    if self.transform_state.packed_roots[child.index()].is_none() {
                        if self.transform_state.nodes[child.index()].level == 0 {
                            let leaf_alive =
                                self.transform_state.nodes[child.index()].is_live_leaf();
                            self.transform_state.packed_roots[child.index()] =
                                Some(PackedNodeKey::new(
                                    0,
                                    [
                                        NodeId::from(leaf_alive),
                                        NodeId::ZERO,
                                        NodeId::ZERO,
                                        NodeId::ZERO,
                                    ],
                                ));
                        } else {
                            stack[stack_len] = (child, false);
                            stack_len += 1;
                        }
                    }
                }
                continue;
            }
            let child_roots = transform_node.children.map(|child| {
                self.transform_state.packed_roots[child.index()]
                    .or_invariant("iterative packed roots must resolve children before parent")
            });
            let packed = PackedNodeKey::new(
                transform_node.level,
                child_roots.map(|child| self.materialize_packed_node_key_internal(child)),
            );
            if self.allocation_failed() {
                return PackedNodeKey::new(0, [NodeId::ZERO; 4]);
            }
            self.transform_state.packed_roots[current.index()] = Some(packed);
        }
        self.transform_state.packed_roots[id.index()]
            .or_invariant("iterative packed root must resolve target")
    }
}

#[cfg(test)]
impl HashLifeEngine {
    pub(in crate::hashlife) fn materialize_winning_packed_transform_root(
        &mut self,
        id: PackedTransformId,
    ) -> PackedNodeKey {
        self.packed_root_from_transform_id(id)
    }

    pub(in crate::hashlife) fn materialize_packed_transform_root(
        &mut self,
        id: PackedTransformId,
    ) -> NodeId {
        self.stats.transform.packed_cache_result_materializations += 1;
        #[cfg(not(feature = "resumable-gc"))]
        {
            self.materialize_packed_transform_node_internal(id)
        }
        #[cfg(feature = "resumable-gc")]
        {
            let packed = self.packed_root_from_transform_id(id);
            if self.allocation_failed() {
                return self.dead_leaf;
            }
            self.materialize_packed_node_key_internal(packed)
        }
    }
}

impl HashLifeEngine {
    #[inline]
    pub(in crate::hashlife) fn canonical_jump_probe(
        &mut self,
        key: (NodeId, u32),
    ) -> CanonicalJumpProbe {
        let symmetry_admitted = self.record_symmetry_gate_decision(key.0);
        let (node, _packed_fingerprint, used_cached_fingerprint) = if symmetry_admitted {
            #[cfg(any(test, feature = "experimental-future"))]
            let canonical = if self.future_state.experimental.direct_canonical_probe {
                self.canonicalize_jump_node_without_packed_fingerprint(key.0)
            } else {
                self.canonicalize_packed_node(key.0)
            };
            #[cfg(not(any(test, feature = "experimental-future")))]
            let canonical = self.canonicalize_packed_node(key.0);
            (
                canonical.node,
                canonical.fingerprint,
                canonical.used_cached_fingerprint,
            )
        } else {
            let canonical = self.canonicalize_blocked_jump_node(key.0);
            (
                canonical.node,
                canonical.fingerprint,
                canonical.used_cached_fingerprint,
            )
        };
        let probe = CanonicalJumpProbe {
            key: CanonicalJumpKey {
                structural: node.structural,
                step_exp: key.1,
                symmetry_admitted,
            },
            node,
            fingerprint: CanonicalJumpKey {
                structural: node.structural,
                step_exp: key.1,
                symmetry_admitted,
            }
            .fingerprint(),
            used_cached_fingerprint,
        };
        #[cfg(feature = "pressure-root-resident")]
        self.capture_resident_root_probe(key, probe.key);
        probe
    }

    #[inline]
    pub(in crate::hashlife) fn record_symmetry_gate_decision(&mut self, node: NodeId) -> bool {
        let allowed = self.should_symmetry_canonicalize_jump_node(node);
        if allowed {
            self.stats.canonical_cache.symmetry_gate_allowed += 1;
        } else {
            self.stats.canonical_cache.symmetry_gate_blocked += 1;
        }
        allowed
    }
}

#[cfg(test)]
impl HashLifeEngine {
    pub(in crate::hashlife) fn transform_node(
        &mut self,
        node: NodeId,
        symmetry: Symmetry,
    ) -> NodeId {
        if symmetry == Symmetry::Identity || self.node_columns.level(node) == 0 {
            return node;
        }
        if let Some(transformed) = self
            .transform_state
            .cache
            .get(&TransformCacheKey { node, symmetry })
        {
            return transformed;
        }
        let mut stack = Vec::with_capacity(
            (self.node_columns.level(node) as usize)
                .saturating_mul(4)
                .max(8),
        );
        stack.push((node, false));
        while let Some((current, ready)) = stack.pop() {
            if self.node_columns.level(current) == 0 {
                continue;
            }
            let key = TransformCacheKey {
                node: current,
                symmetry,
            };
            if self.transform_state.cache.get(&key).is_some() {
                continue;
            }
            if !ready {
                stack.push((current, true));
                for child in self.node_columns.quadrants(current) {
                    if self.node_columns.level(child) != 0
                        && self
                            .transform_state
                            .cache
                            .get(&TransformCacheKey {
                                node: child,
                                symmetry,
                            })
                            .is_none()
                    {
                        stack.push((child, false));
                    }
                }
                continue;
            }
            let transformed_children = self.node_columns.quadrants(current).map(|child| {
                if self.node_columns.level(child) == 0 {
                    child
                } else {
                    self.transform_state
                        .cache
                        .get(&TransformCacheKey {
                            node: child,
                            symmetry,
                        })
                        .or_invariant("iterative transform_node must resolve child before parent")
                }
            });
            let [next_nw, next_ne, next_sw, next_se] =
                symmetry.transform_quadrants(transformed_children);
            let transformed = self.join(next_nw, next_ne, next_sw, next_se);
            self.stats.materialization.transformed_node_materializations += 1;
            self.transform_state
                .cache
                .try_insert(key, transformed)
                .or_invariant("test transform cache allocation failed");
        }
        self.transform_state
            .cache
            .get(&TransformCacheKey { node, symmetry })
            .or_invariant("iterative transform_node must resolve target")
    }

    pub(in crate::hashlife) fn transform_node_batch<const N: usize>(
        &mut self,
        nodes: [NodeId; N],
        symmetry: Symmetry,
    ) -> [NodeId; N] {
        if symmetry == Symmetry::Identity {
            return nodes;
        }

        let mut transformed = [NodeId::ZERO; N];
        for lane in 0..N {
            let node = nodes[lane];
            if self.node_columns.level(node) == 0 {
                transformed[lane] = node;
                continue;
            }
            let mut reused = None;
            for prev in 0..lane {
                if nodes[prev] == node {
                    reused = Some(transformed[prev]);
                    break;
                }
            }
            transformed[lane] = reused.unwrap_or_else(|| self.transform_node(node, symmetry));
        }
        transformed
    }
}

#[cfg(test)]
mod allocation_tests {
    use super::{TEST_TRANSFORM_DESCENTS, TEST_TRANSFORM_LIMIT};
    use crate::hashlife::{EngineAllocationFailure, HashLifeEngine, Symmetry};

    #[test]
    fn packed_transform_reset_preflights_all_mandatory_columns() {
        let mut engine = HashLifeEngine::default();
        engine.release_optional_cache_storage();
        let retained = super::super::super::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained);

        engine.ensure_packed_transform_state();

        assert!(engine.transform_state.nodes.is_empty());
        assert!(engine.transform_state.packed_roots.is_empty());
        assert!(
            matches!(
                engine.take_allocation_failure(),
                Some(EngineAllocationFailure::Allocation { .. })
            ),
            "transform growth did not report allocation failure"
        );

        engine.begin_allocation_transaction(u128::MAX);
        engine.ensure_packed_transform_state();
        assert_eq!(engine.transform_state.nodes.len(), 2);
        assert_eq!(engine.transform_state.packed_roots.len(), 2);
        assert!(engine.take_allocation_failure().is_none());
    }

    #[test]
    fn refused_cache_reuses_shared_siblings_with_linear_descent() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let mut node = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        for _ in 0..14 {
            node = engine.join(node, node, node, node);
        }
        let packed = engine.node_columns.packed_key(node);
        let expected = engine.transform_packed_node_key(packed, Symmetry::Rotate90);
        assert_eq!(engine.take_allocation_failure(), None);
        engine.transform_state.canonical_cache.release_storage();
        let retained = super::super::super::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained);
        TEST_TRANSFORM_DESCENTS.with(|count| count.set(0));
        TEST_TRANSFORM_LIMIT.with(|limit| limit.set(64));
        let actual = engine.transform_packed_node_key(packed, Symmetry::Rotate90);
        let descents = TEST_TRANSFORM_DESCENTS.with(|count| count.get());
        TEST_TRANSFORM_LIMIT.with(|limit| limit.set(usize::MAX));
        assert_eq!(engine.take_allocation_failure(), None);
        assert_eq!(engine.transform_state.canonical_cache.len(), 0);
        assert_eq!(actual, expected);
        assert!(descents <= 14, "unexpected transform descents: {descents}");
    }

    #[test]
    fn pressured_transform_caches_do_not_control_exact_transform_results() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let source = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        let packed = engine.node_columns.packed_key(source);
        let expected = engine.transform_packed_node_key(packed, Symmetry::Rotate90);
        assert_eq!(engine.take_allocation_failure(), None);

        engine.transform_state.canonical_cache.release_storage();
        let retained = super::super::super::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained);
        let transformed = engine.transform_packed_node_key(packed, Symmetry::Rotate90);

        assert_eq!(engine.take_allocation_failure(), None);
        assert_eq!(transformed, expected);
        assert_eq!(engine.transform_state.canonical_cache.len(), 0);
    }
}

#[cfg(feature = "compact-transform-roots")]
impl HashLifeEngine {
    pub(super) fn packed_root_from_transform_id(&mut self, id: PackedTransformId) -> PackedNodeKey {
        let root = self.transform_state.nodes[id.index()];
        if root.level == 0 {
            return Self::packed_leaf_key(root.is_live_leaf());
        }
        if let Some(node) = self.transform_state.packed_roots[id.index()] {
            return self.node_columns.packed_key(node);
        }
        let mut stack = [(id, false); 256];
        let mut stack_len = 1;
        while stack_len != 0 {
            stack_len -= 1;
            let (current, ready) = stack[stack_len];
            if self.transform_state.packed_roots[current.index()].is_some() {
                continue;
            }
            let transform = self.transform_state.nodes[current.index()];
            if !ready {
                if stack_len + 5 > stack.len() {
                    crate::invariant_failure!(
                        "validated packed-root depth exceeded fixed workspace"
                    );
                }
                stack[stack_len] = (current, true);
                stack_len += 1;
                for child in transform.children {
                    if self.transform_state.packed_roots[child.index()].is_none() {
                        stack[stack_len] = (child, false);
                        stack_len += 1;
                    }
                }
                continue;
            }
            let children = transform.children.map(|child| {
                self.transform_state.packed_roots[child.index()]
                    .or_invariant("transform children are materialized")
            });
            let packed = PackedNodeKey::new(transform.level, children);
            if current == id {
                return packed;
            }
            let node = self.materialize_packed_node_key_internal(packed);
            if self.allocation_failed() {
                return PackedNodeKey::new(0, [NodeId::ZERO; 4]);
            }
            self.transform_state.packed_roots[current.index()] = Some(node);
        }
        crate::invariant_failure!("packed transform root was not resolved")
    }
}

#[cfg(all(test, feature = "compact-transform-roots"))]
mod compact_root_tests {
    use crate::hashlife::{HashLifeEngine, PackedTransformId};

    #[test]
    fn requested_root_remains_a_key_and_children_are_memoized() {
        let mut engine = HashLifeEngine::default();
        let dead = PackedTransformId::from(false);
        let live = PackedTransformId::from(true);
        let child = engine.intern_packed_transform_node(1, [live, dead, dead, live]);
        let other = engine.intern_packed_transform_node(1, [dead, dead, dead, dead]);
        let root = engine.intern_packed_transform_node(2, [child, other, child, other]);
        let packed = engine.packed_root_from_transform_id(root);
        assert!(!engine.allocation_failed());
        assert!(engine.transform_state.packed_roots[child.index()].is_some());
        assert!(engine.transform_state.packed_roots[root.index()].is_none());
        assert!(engine.find_node(&packed).is_none());
        let nodes = engine.node_count();
        assert_eq!(engine.packed_root_from_transform_id(root), packed);
        assert_eq!(engine.node_count(), nodes);
    }

    #[test]
    fn failed_child_materialization_does_not_publish_and_retry_succeeds() {
        let mut engine = HashLifeEngine::default();
        let dead = PackedTransformId::from(false);
        let live = PackedTransformId::from(true);
        let child = engine.intern_packed_transform_node(1, [live, dead, dead, live]);
        let other = engine.intern_packed_transform_node(1, [dead, dead, dead, dead]);
        let root = engine.intern_packed_transform_node(2, [child, other, child, other]);
        let old_limit = engine.id_capacity.node_count;
        engine.id_capacity.node_count = engine.node_count();
        let _ = engine.packed_root_from_transform_id(root);
        assert!(engine.allocation_failed());
        assert!(engine.transform_state.packed_roots[child.index()].is_none());
        assert!(engine.transform_state.packed_roots[root.index()].is_none());
        let _ = engine.take_allocation_failure();
        engine.id_capacity.node_count = old_limit;
        let packed = engine.packed_root_from_transform_id(root);
        assert!(!engine.allocation_failed());
        assert_eq!(packed.level, 2);
        assert!(engine.transform_state.packed_roots[child.index()].is_some());
        assert!(engine.transform_state.packed_roots[root.index()].is_none());
    }
}
