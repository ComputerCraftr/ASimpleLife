use super::{HashLifeEngine, NodeId, PackedNodeKey};
#[cfg(feature = "compact-node-index")]
use super::{ProbeKey, RequiredExt, fixed_key_equality};
use crate::probe_table::ProbeReserveError;

#[cfg(not(feature = "compact-node-index"))]
pub(super) type PhysicalIndex = crate::probe_table::ProbeTable<PackedNodeKey, NodeId>;
#[cfg(feature = "compact-node-index")]
pub(super) type PhysicalIndex = crate::probe_table::ShapeHandleTable;

/// Read-only physical-index lookup that borrows the engine until completion.
/// The borrow prevents arena or table mutation while a cursor is suspended.
#[cfg(feature = "compact-node-index")]
pub(in crate::hashlife) struct PhysicalLookup<'a> {
    engine: &'a HashLifeEngine,
    key: PackedNodeKey,
    cursor: Option<crate::probe_table::ShapeHandleCursor>,
    done: Option<Option<NodeId>>,
}

#[cfg(feature = "compact-node-index")]
impl PhysicalLookup<'_> {
    pub(in crate::hashlife) fn poll(&mut self, budget: &mut usize) -> Option<Option<NodeId>> {
        if let Some(done) = self.done {
            return Some(done);
        }
        let cursor = match &mut self.cursor {
            Some(cursor) => cursor,
            None => {
                self.done = Some(None);
                return Some(None);
            }
        };
        let result = self
            .engine
            .poll_physical_lookup_cursor(self.key, cursor, budget)?;
        self.done = Some(result);
        Some(result)
    }
}

/// Detached lookup for an exclusive reserved-step owner. Every poll checks
/// that no arena or index mutation occurred since the cursor was created.
#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) struct DetachedPhysicalLookup {
    key: PackedNodeKey,
    cursor: crate::probe_table::ShapeHandleCursor,
    index_revision: u64,
    arena_epoch: u64,
    slot_revision: u64,
    node_count: usize,
    done: Option<Option<NodeId>>,
}

#[cfg(feature = "reserved-gc-step")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) enum DetachedLookupPoll {
    Pending,
    Complete(Option<NodeId>),
    Invalidated,
}

#[cfg(feature = "reserved-gc-step")]
impl DetachedPhysicalLookup {
    pub(in crate::hashlife) fn begin(engine: &HashLifeEngine, key: PackedNodeKey) -> Option<Self> {
        if !engine.scheduler_active {
            return None;
        }
        Some(Self {
            key,
            cursor: engine
                .intern
                .begin_insert_slice(key.fingerprint(), 0)
                .ok()?,
            index_revision: engine.intern.revision()?,
            arena_epoch: engine.arena_epoch,
            slot_revision: engine.node_columns.slot_revision(),
            node_count: engine.node_count(),
            done: None,
        })
    }

    pub(in crate::hashlife) fn poll(
        &mut self,
        engine: &HashLifeEngine,
        budget: &mut usize,
    ) -> DetachedLookupPoll {
        // Bound the identity and ownership checks independently of probe work.
        const VALIDATION_UNITS: usize = 32;
        if *budget < VALIDATION_UNITS {
            return DetachedLookupPoll::Pending;
        }
        *budget -= VALIDATION_UNITS;
        if !engine.scheduler_active
            || engine.intern.revision() != Some(self.index_revision)
            || engine.arena_epoch != self.arena_epoch
            || engine.node_columns.slot_revision() != self.slot_revision
            || engine.node_count() != self.node_count
        {
            return DetachedLookupPoll::Invalidated;
        }
        if let Some(done) = self.done {
            return DetachedLookupPoll::Complete(done);
        }
        match engine.poll_physical_lookup_cursor(self.key, &mut self.cursor, budget) {
            None => DetachedLookupPoll::Pending,
            Some(result) => {
                self.done = Some(result);
                DetachedLookupPoll::Complete(result)
            }
        }
    }
}

impl HashLifeEngine {
    pub(super) fn packed_leaf_key(alive: bool) -> PackedNodeKey {
        PackedNodeKey::new(
            0,
            [
                NodeId::from(alive),
                NodeId::ZERO,
                NodeId::ZERO,
                NodeId::ZERO,
            ],
        )
    }

    #[cfg(feature = "compact-node-index")]
    fn poll_physical_lookup_cursor(
        &self,
        key: PackedNodeKey,
        cursor: &mut crate::probe_table::ShapeHandleCursor,
        budget: &mut usize,
    ) -> Option<Option<NodeId>> {
        let invalid = std::cell::Cell::new(false);
        let result = self.intern.lookup_slice_matching(cursor, budget, |raw| {
            let node = NodeId::try_from(raw as usize).or_invariant("node handle");
            if node.index() >= self.node_count() {
                invalid.set(true);
                return fixed_key_equality(false, 1);
            }
            #[cfg(feature = "reserved-gc-step")]
            if self.node_columns.is_free_slot(node) {
                invalid.set(true);
                return fixed_key_equality(false, 1);
            }
            let mut receipt = self.node_key_for_index(node).equality_receipt(&key);
            receipt.primitives.word_load_64 += 5;
            receipt
        });
        assert!(!invalid.get(), "physical index references an absent node");
        result.map(|value| {
            value.map(|raw| NodeId::try_from(raw as usize).or_invariant("node handle"))
        })
    }

    #[cfg(feature = "compact-node-index")]
    pub(super) fn node_key_for_index(&self, node: NodeId) -> PackedNodeKey {
        self.node_columns.packed_key(node)
    }
    #[cfg(test)]
    pub(super) fn find_node_with_fingerprint(
        &self,
        key: &PackedNodeKey,
        fingerprint: u64,
    ) -> Option<NodeId> {
        #[cfg(not(feature = "compact-node-index"))]
        {
            self.intern.get_with_fingerprint(key, fingerprint)
        }
        #[cfg(feature = "compact-node-index")]
        {
            self.intern
                .get_matching_fingerprint(fingerprint, |raw| {
                    let id = NodeId::try_from(raw as usize).or_invariant("node handle");
                    id.index() < self.node_count() && self.node_key_for_index(id) == *key
                })
                .map(|raw| NodeId::try_from(raw as usize).or_invariant("node handle"))
        }
    }
    #[cfg(feature = "compact-node-index")]
    pub(in crate::hashlife) fn begin_physical_lookup(
        &self,
        key: PackedNodeKey,
    ) -> PhysicalLookup<'_> {
        let cursor = self.intern.begin_insert_slice(key.fingerprint(), 0).ok();
        PhysicalLookup {
            engine: self,
            key,
            cursor,
            done: None,
        }
    }
    pub(super) fn find_node(&self, key: &PackedNodeKey) -> Option<NodeId> {
        #[cfg(not(feature = "compact-node-index"))]
        {
            self.intern.get(key)
        }
        #[cfg(feature = "compact-node-index")]
        {
            // The immutable borrow spans this complete probe. No suspended
            // cursor or cached handle crosses a publication boundary.
            if let Some(hit) = self.intern.home_group_lookup(key.fingerprint(), |raw| {
                let id = NodeId::try_from(raw as usize).or_invariant("node handle");
                assert!(
                    id.index() < self.node_count(),
                    "physical index references an absent node"
                );
                #[cfg(feature = "reserved-gc-step")]
                assert!(
                    !self.node_columns.is_free_slot(id),
                    "physical index references a free node"
                );
                self.node_key_for_index(id) == *key
            }) {
                return hit.map(|raw| NodeId::try_from(raw as usize).or_invariant("node handle"));
            }
            #[cfg(feature = "reserved-gc-step")]
            if let Some(mut cursor) = DetachedPhysicalLookup::begin(self, *key) {
                loop {
                    let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
                    match cursor.poll(self, &mut budget) {
                        DetachedLookupPoll::Pending => {}
                        DetachedLookupPoll::Complete(result) => return result,
                        DetachedLookupPoll::Invalidated => crate::invariant_failure!(
                            "physical index changed during synchronous lookup"
                        ),
                    }
                }
            }
            let mut cursor = self.begin_physical_lookup(*key);
            loop {
                let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
                if let Some(result) = cursor.poll(&mut budget) {
                    break result;
                }
            }
        }
    }
    pub(super) fn insert_node_index(
        &mut self,
        key: PackedNodeKey,
        node: NodeId,
    ) -> Result<(), ProbeReserveError> {
        #[cfg(not(feature = "compact-node-index"))]
        {
            self.intern.try_insert(key, node).map(|_| ())
        }
        #[cfg(feature = "compact-node-index")]
        {
            self.intern.insert_reserved(
                u32::try_from(node.index()).or_invariant("node handle"),
                key.fingerprint(),
            )
        }
    }
    pub(super) fn reserve_node_index(
        &mut self,
        additional: usize,
    ) -> Result<(), ProbeReserveError> {
        #[cfg(not(feature = "compact-node-index"))]
        {
            self.intern.try_reserve(additional)
        }
        #[cfg(feature = "reserved-gc-step")]
        {
            self.reserve_compact_index_bounded(
                crate::hashlife::memory::CompactIndexKind::Node,
                additional,
            )
        }
        #[cfg(all(feature = "compact-node-index", not(feature = "reserved-gc-step")))]
        {
            if self.poll_advance_cancellation() {
                return Err(ProbeReserveError::Full);
            }
            let columns = &self.node_columns;
            let cancellation = &self.advance_cancellation;
            let mut seen = 0usize;
            let mut interrupted = false;
            let result = self.intern.try_reserve_with(additional, |raw| {
                if seen.is_multiple_of(64)
                    && cancellation.as_ref().is_some_and(|tokens| {
                        tokens
                            .iter()
                            .any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
                    })
                {
                    interrupted = true;
                    return None;
                }
                seen += 1;
                let node = NodeId::try_from(raw as usize).ok()?;
                (node.index() < columns.len()).then(|| columns.fingerprint(node))
            });
            if interrupted {
                self.poll_advance_cancellation();
            }
            result
        }
    }
}

#[cfg(all(test, feature = "compact-node-index"))]
mod tests {
    use super::HashLifeEngine;
    #[cfg(feature = "reserved-gc-step")]
    use super::{DetachedLookupPoll, DetachedPhysicalLookup, RequiredExt};

    #[test]
    fn physical_lookup_yields_without_mutating_index() {
        let mut engine = HashLifeEngine::default();
        let node = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.live_leaf,
        );
        let key = engine.node_columns.packed_key(node);
        let entries = engine.intern.len();
        let mut cursor = engine.begin_physical_lookup(key);
        let mut budget = crate::probe_table::INDIRECT_GROUP_UNITS - 1;
        assert_eq!(cursor.poll(&mut budget), None);
        assert_eq!(budget, crate::probe_table::INDIRECT_GROUP_UNITS - 1);
        let found = loop {
            let mut budget = crate::probe_table::INDIRECT_GROUP_UNITS;
            if let Some(value) = cursor.poll(&mut budget) {
                break value;
            }
        };
        assert_eq!(found, Some(node));
        assert_eq!(cursor.poll(&mut 0), Some(Some(node)));
        assert_eq!(engine.intern.len(), entries);
        assert_eq!(engine.find_node(&key), Some(node));
    }
    #[cfg(feature = "reserved-gc-step")]
    #[test]
    fn detached_lookup_rejects_mutation_between_polls() {
        let mut engine = HashLifeEngine::default();
        let first = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.live_leaf,
        );
        let key = engine.node_columns.packed_key(first);
        engine.scheduler_active = true;
        let mut cursor =
            DetachedPhysicalLookup::begin(&engine, key).or_invariant("cursor admitted");
        let mut no_budget = 0;
        assert_eq!(
            cursor.poll(&engine, &mut no_budget),
            DetachedLookupPoll::Pending
        );
        assert_eq!(no_budget, 0);
        let mut budget = crate::probe_table::INDIRECT_GROUP_UNITS - 1;
        assert_eq!(
            cursor.poll(&engine, &mut budget),
            DetachedLookupPoll::Pending
        );
        let second = engine.join(
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
        );
        assert_ne!(first, second);
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        assert_eq!(
            cursor.poll(&engine, &mut budget),
            DetachedLookupPoll::Invalidated
        );
        engine.scheduler_active = false;
        assert_eq!(engine.find_node(&key), Some(first));
    }
}
