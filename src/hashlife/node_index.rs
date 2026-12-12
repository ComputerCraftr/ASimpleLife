use super::*;
use crate::probe_table::ProbeReserveError;

#[cfg(not(feature = "compact-node-index"))]
pub(super) type PhysicalIndex = crate::probe_table::ProbeTable<PackedNodeKey, NodeId>;
#[cfg(feature = "compact-node-index")]
pub(super) type PhysicalIndex = crate::probe_table::ShapeHandleTable;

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
    pub(super) fn find_node(&self, key: &PackedNodeKey) -> Option<NodeId> {
        #[cfg(not(feature = "compact-node-index"))]
        {
            self.intern.get(key)
        }
        #[cfg(feature = "compact-node-index")]
        {
            self.intern
                .get_matching_fingerprint(key.fingerprint(), |raw| {
                    let id = NodeId::try_from(raw as usize).or_invariant("node handle");
                    id.index() < self.node_count() && self.node_key_for_index(id) == *key
                })
                .map(|raw| NodeId::try_from(raw as usize).or_invariant("node handle"))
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
