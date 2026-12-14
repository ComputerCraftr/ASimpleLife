//! Active answers remain authoritative until the scheduler completes.
#[cfg(feature = "pressure-root-resident")]
use crate::hashlife::NodeId;
use crate::hashlife::{CanonicalJumpKey, HashLifeEngine};

impl HashLifeEngine {
    #[cfg(feature = "pressure-root-resident")]
    pub(super) fn capture_resident_root_probe(
        &mut self,
        request: (NodeId, u32),
        key: CanonicalJumpKey,
    ) {
        if self.scheduler_active
            && self.result_caches.scheduler_resident_request == Some(request)
            && !self.allocation_failed()
        {
            self.result_caches.scheduler_resident_root = Some(key);
        }
    }

    #[inline]
    pub(super) fn should_publish_secondary_node_cache(&self, primary_stored: bool) -> bool {
        #[cfg(feature = "pressure-root-resident")]
        if self.scheduler_active
            && self.result_caches.scheduler_resident_request.is_some()
            && primary_stored
        {
            return false;
        }
        let _ = primary_stored;
        true
    }

    #[inline]
    pub(super) fn should_publish_resident_jump(&self, key: CanonicalJumpKey) -> bool {
        #[cfg(all(
            feature = "pressure-result-reclaim",
            feature = "pressure-root-resident"
        ))]
        let is_root = self.result_caches.scheduler_resident_root == Some(key);
        #[cfg(all(
            feature = "pressure-result-reclaim",
            not(feature = "pressure-root-resident")
        ))]
        let is_root = false;
        #[cfg(feature = "pressure-result-reclaim")]
        if self.scheduler_active && self.result_caches.suppress_resident_jump_cache && !is_root {
            return false;
        }
        #[cfg(feature = "pressure-root-resident")]
        if self.scheduler_active
            && self.result_caches.scheduler_resident_request.is_some()
            && self.result_caches.scheduler_resident_root != Some(key)
        {
            return false;
        }
        let _ = key;
        true
    }
}

#[cfg(all(test, feature = "pressure-root-resident"))]
mod tests {
    use crate::hashlife::{
        CanonicalJumpKey, CanonicalShapeId, CanonicalStructKey, HashLifeEngine, NodeId,
        PackedNodeKey, PackedSymmetryKey, ProbeKey, Symmetry,
    };

    #[test]
    fn capture_only_accepts_the_requested_root_after_a_successful_probe() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let root = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        let other = engine.join(
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        engine.scheduler_active = true;
        engine.result_caches.scheduler_resident_request = Some((root, 3));
        let _ = engine.canonical_jump_probe((other, 3));
        assert!(engine.result_caches.scheduler_resident_root.is_none());
        let probe = engine.canonical_jump_probe((root, 3));
        assert_eq!(
            engine.result_caches.scheduler_resident_root,
            Some(probe.key)
        );
        engine.result_caches.scheduler_resident_root = None;
        engine.reject_allocation(1);
        engine.capture_resident_root_probe((root, 3), probe.key);
        assert!(engine.result_caches.scheduler_resident_root.is_none());
        assert!(engine.take_allocation_failure().is_some());
    }

    #[test]
    fn long_jump_keeps_one_exact_node_identity_mapping() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let node = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        let key = CanonicalJumpKey {
            structural: CanonicalStructKey::synthetic(5, [CanonicalShapeId::DEAD; 4]),
            step_exp: 3,
            symmetry_admitted: false,
        };
        engine.scheduler_active = true;
        engine.result_caches.scheduler_resident_request = Some((NodeId::ZERO, 3));
        engine.result_caches.scheduler_resident_root = Some(key);
        let first = engine.canonicalize_blocked_jump_node(node);
        assert_eq!(
            engine.result_caches.structural_fast_path.get(&node),
            Some(first.node)
        );
        assert_eq!(
            engine
                .result_caches
                .packed_structural_fast_path
                .get(&first.node.packed),
            None
        );
        let second = engine.canonicalize_blocked_jump_node(node);
        assert_eq!(first.node, second.node);
        assert_eq!(engine.take_allocation_failure(), None);
    }

    #[test]
    fn root_is_resident_while_intermediate_answer_remains_active() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let key = CanonicalJumpKey {
            structural: CanonicalStructKey::synthetic(5, [CanonicalShapeId::DEAD; 4]),
            step_exp: 3,
            symmetry_admitted: false,
        };
        let mut other = key;
        other.structural = CanonicalStructKey::synthetic(5, [CanonicalShapeId::LIVE; 4]);
        let entry = PackedSymmetryKey {
            packed: PackedNodeKey::new(4, [NodeId::ZERO; 4]),
            symmetry: Symmetry::Identity,
        };
        engine.scheduler_active = true;
        engine.result_caches.scheduler_resident_request = Some((NodeId::ZERO, 3));
        engine.result_caches.scheduler_resident_root = Some(key);
        engine.record_and_publish_jump_entry(other, other.fingerprint(), entry);
        assert_eq!(
            engine
                .active_jump_results
                .get_with_fingerprint(&other, other.fingerprint()),
            Some(entry)
        );
        assert_eq!(engine.result_caches.jump.get(&other), None);
        #[cfg(feature = "pressure-result-reclaim")]
        {
            engine.result_caches.suppress_resident_jump_cache = true;
        }
        engine.record_and_publish_jump_entry(key, key.fingerprint(), entry);
        assert_eq!(engine.result_caches.jump.get(&key), Some(entry));
        assert_eq!(engine.take_allocation_failure(), None);
    }
}
