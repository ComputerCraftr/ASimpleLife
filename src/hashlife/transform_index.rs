#[cfg(all(test, feature = "compact-transform-index"))]
use super::CanonicalNodeRef;
#[cfg(not(feature = "compact-transform-index"))]
use super::ProbeTable;
use super::{HashLifeEngine, PackedTransformId, PackedTransformShapeKey};
#[cfg(feature = "compact-transform-index")]
use super::{PackedTransformNode, ProbeKey, RequiredExt};
use crate::probe_table::ProbeReserveError;

#[cfg(not(feature = "compact-transform-index"))]
pub(super) type TransformIndex = ProbeTable<PackedTransformShapeKey, PackedTransformId>;
#[cfg(feature = "compact-transform-index")]
pub(super) type TransformIndex = crate::probe_table::ShapeHandleTable;

#[cfg(feature = "compact-transform-index")]
fn node_key(node: PackedTransformNode) -> PackedTransformShapeKey {
    if node.level == 0 {
        PackedTransformShapeKey {
            level: 0,
            children: [
                PackedTransformId::from(node.leaf_alive),
                PackedTransformId::ZERO,
                PackedTransformId::ZERO,
                PackedTransformId::ZERO,
            ],
        }
    } else {
        PackedTransformShapeKey {
            level: node.level,
            children: node.children,
        }
    }
}

impl HashLifeEngine {
    pub(super) fn find_transform(
        &self,
        key: &PackedTransformShapeKey,
    ) -> Option<PackedTransformId> {
        #[cfg(not(feature = "compact-transform-index"))]
        {
            self.transform_state.intern.get(key)
        }
        #[cfg(feature = "compact-transform-index")]
        {
            self.transform_state
                .intern
                .get_matching_fingerprint(key.fingerprint(), |raw| {
                    self.transform_state
                        .nodes
                        .get(raw as usize)
                        .is_some_and(|node| node_key(*node) == *key)
                })
                .map(|raw| {
                    PackedTransformId::try_from(raw as usize).or_invariant("transform handle")
                })
        }
    }
    pub(super) fn insert_transform_index(
        &mut self,
        key: PackedTransformShapeKey,
        id: PackedTransformId,
    ) -> Result<(), ProbeReserveError> {
        #[cfg(not(feature = "compact-transform-index"))]
        {
            self.transform_state.intern.try_insert(key, id).map(|_| ())
        }
        #[cfg(feature = "compact-transform-index")]
        {
            self.transform_state.intern.insert_reserved(
                u32::try_from(id.index()).or_invariant("transform handle"),
                key.fingerprint(),
            )
        }
    }
    pub(super) fn reserve_transform_index(
        &mut self,
        additional: usize,
    ) -> Result<(), ProbeReserveError> {
        #[cfg(not(feature = "compact-transform-index"))]
        {
            self.transform_state.intern.try_reserve(additional)
        }
        #[cfg(feature = "compact-transform-index")]
        {
            if self.poll_advance_cancellation() {
                return Err(ProbeReserveError::Full);
            }
            let nodes = &self.transform_state.nodes;
            let cancellation = &self.advance_cancellation;
            let mut seen = 0usize;
            let mut interrupted = false;
            let result = self
                .transform_state
                .intern
                .try_reserve_with(additional, |raw| {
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
                    nodes
                        .get(raw as usize)
                        .map(|node| node_key(*node).fingerprint())
                });
            if interrupted {
                self.poll_advance_cancellation();
            }
            result
        }
    }
}

#[cfg(all(test, feature = "compact-transform-index"))]
mod tests {
    use super::{
        CanonicalNodeRef, HashLifeEngine, PackedTransformId, PackedTransformNode, RequiredExt,
        node_key,
    };
    use std::sync::{Arc, atomic::AtomicBool};

    #[test]
    fn transform_index_reconstructs_leaf_and_parent_keys_and_resets() {
        let mut engine = HashLifeEngine::default();
        let dead = PackedTransformId::from(false);
        let live = PackedTransformId::from(true);
        let dead_key = node_key(engine.transform_state.nodes[dead.index()]);
        let live_key = node_key(engine.transform_state.nodes[live.index()]);
        assert_ne!(dead_key, live_key);
        assert_eq!(engine.find_transform(&dead_key), Some(dead));
        assert_eq!(engine.find_transform(&live_key), Some(live));
        assert!(engine.prepare_mandatory_transform_growth(1));
        let id = PackedTransformId::try_from(engine.transform_state.nodes.len()).or_invariant("id");
        let node = PackedTransformNode {
            level: 1,
            leaf_alive: false,
            children: [dead, live, dead, live],
            canonical_ref: CanonicalNodeRef::DEAD,
        };
        engine.transform_state.nodes.push(node);
        engine.transform_state.packed_roots.push(None);
        let key = node_key(node);
        engine
            .insert_transform_index(key, id)
            .or_invariant("insert");
        assert_eq!(engine.find_transform(&key), Some(id));
        engine.clear_packed_transform_state_sliced();
        assert_eq!(engine.find_transform(&key), None);
        engine.ensure_packed_transform_state();
        assert_eq!(engine.find_transform(&dead_key), Some(dead));
        assert_eq!(engine.find_transform(&live_key), Some(live));
    }

    #[test]
    fn cancelled_transform_rehash_keeps_existing_index() {
        let mut engine = HashLifeEngine::default();
        let key = node_key(engine.transform_state.nodes[0]);
        let before = engine.transform_state.intern.allocated_bytes();
        let cancel = Arc::new(AtomicBool::new(true));
        engine.advance_cancellation = Some([cancel.clone(), cancel]);
        assert!(engine.reserve_transform_index(1024).is_err());
        assert_eq!(engine.find_transform(&key), Some(PackedTransformId::ZERO));
        assert_eq!(engine.transform_state.intern.allocated_bytes(), before);
        assert_eq!(
            engine.allocation_failure,
            Some(super::super::memory::EngineAllocationFailure::Cancelled)
        );
    }
}
