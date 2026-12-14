use super::{HashLifeEngine, InternCursor, NodeId, RequiredExt, WorkPhase};
#[cfg(feature = "compact-node-index")]
use crate::probe_table::ProbeKey;

impl HashLifeEngine {
    pub(super) fn can_repack_mandatory_indexes(&self, live_nodes: usize) -> bool {
        // A surviving occurrence can only reuse an orbit present before GC.
        // The physical arena and its exact node index still need one row per node.
        let live_shapes = if cfg!(feature = "authoritative-d4") {
            live_nodes.min(self.canonical_caches.shapes.len())
        } else {
            live_nodes
        };
        self.at_gc_safepoint()
            && !self.allocation_failed()
            && self.intern.can_rebuild_without_allocation(live_nodes)
            && self
                .canonical_caches
                .shape_intern
                .can_rebuild_without_allocation(live_shapes)
            && self.canonical_caches.shapes.capacity() >= live_shapes
    }

    pub(super) fn rebuild_intern_slice(
        &mut self,
        cursor: &mut InternCursor,
        mut budget: usize,
    ) -> bool {
        let limit = budget;
        #[cfg(not(feature = "compact-node-index"))]
        let probe_units = 16;
        #[cfg(feature = "compact-node-index")]
        let probe_units = crate::probe_table::INDIRECT_GROUP_UNITS;
        while budget >= probe_units && cursor.next_node < self.node_count() {
            if cursor.pending.is_none() {
                if budget <= probe_units {
                    break;
                }
                budget -= 1;
                cursor.work.logical_compare += 1;
                cursor.work.word_load_64 += 5;
                let node_id = NodeId::try_from(cursor.next_node)
                    .or_invariant("HashLife rebuilt arena exceeded u32 capacity");
                let key = if self.node_columns.level(node_id) == 0 {
                    HashLifeEngine::packed_leaf_key(self.node_columns.population(node_id) == 1)
                } else {
                    self.node_columns.packed_key(node_id)
                };
                #[cfg(not(feature = "compact-node-index"))]
                {
                    cursor.pending = Some(
                        self.intern
                            .begin_insert_slice(
                                key,
                                self.node_columns.fingerprint(node_id),
                                node_id,
                            )
                            .or_invariant("prevalidated intern table has storage"),
                    );
                }
                #[cfg(feature = "compact-node-index")]
                {
                    cursor.pending_key = Some(key);
                    cursor.pending = Some(
                        self.intern
                            .begin_insert_slice(
                                self.node_columns.fingerprint(node_id),
                                u32::try_from(node_id.index()).or_invariant("node handle"),
                            )
                            .or_invariant("prevalidated intern table has storage"),
                    );
                }
            }
            let pending = cursor
                .pending
                .as_mut()
                .or_invariant("intern insertion cursor");
            #[cfg(not(feature = "compact-node-index"))]
            let result = self
                .intern
                .insert_slice(pending, &mut budget)
                .or_invariant("prevalidated intern table has capacity");
            #[cfg(feature = "compact-node-index")]
            let result = {
                let columns = &self.node_columns;
                let key = cursor.pending_key.or_invariant("pending node key");
                self.intern
                    .insert_slice_matching(pending, &mut budget, |raw| {
                        let node = NodeId::try_from(raw as usize).or_invariant("node handle");
                        let existing = if columns.level(node) == 0 {
                            HashLifeEngine::packed_leaf_key(columns.population(node) == 1)
                        } else {
                            columns.packed_key(node)
                        };
                        existing.equality_receipt(&key)
                    })
                    .or_invariant("prevalidated intern table has capacity")
            };
            if result.is_some() {
                self.future_state
                    .admission
                    .record_probe_receipt(WorkPhase::Reclamation, pending.take_receipt());
                cursor.pending = None;
                cursor.next_node += 1;
            }
        }
        self.record_gc_engine_slice(limit, budget);
        cursor.next_node == self.node_count()
    }
}
