use super::*;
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
        let engine = self.engine;
        let key = self.key;
        let invalid = std::cell::Cell::new(false);
        let result = engine.intern.lookup_slice_matching(cursor, budget, |raw| {
            let node = NodeId::try_from(raw as usize).or_invariant("node handle");
            if node.index() >= engine.node_count() {
                invalid.set(true);
                return fixed_key_equality(false, 1);
            }
            let mut receipt = engine.node_key_for_index(node).equality_receipt(&key);
            receipt.primitives.word_load_64 += 5;
            receipt
        });
        assert!(!invalid.get(), "physical index references an absent node");
        let result = result?;
        let result = result.map(|raw| NodeId::try_from(raw as usize).or_invariant("node handle"));
        self.done = Some(result);
        Some(result)
    }
}

impl HashLifeEngine {
    #[cfg(feature = "compact-node-index")]
    pub(super) fn node_key_for_index(&self, node: NodeId) -> PackedNodeKey {
        if self.node_columns.level(node) == 0 {
            Self::packed_leaf_key(self.node_columns.population(node) == 1)
        } else {
            self.node_columns.packed_key(node)
        }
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
        #[cfg(feature = "compact-node-index")]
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
    use super::*;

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
}
