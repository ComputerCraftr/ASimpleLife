//! Wave-local, one-tick parent comparison over four shared physical ports.
use super::{DiscoveredJumpTask, HashLifeEngine};
use crate::hashlife::scheduler::packed_parent::deep_constraint::{
    compact_miter::hermite_wire, wide_miter_source,
};
use crate::hashlife::{NodeId, PackedNodeKey};

// Conservative debit covers three physical prefix reads, both 16-receiver
// source scans, four-port incidence tests, and two scalar witness replays.
const SOURCE_WORK: usize = 8192;

#[derive(Clone, Copy)]
pub(super) struct ParentPeer {
    task: DiscoveredJumpTask,
    result: NodeId,
    packed: PackedNodeKey,
    word: u64,
    epoch: u64,
    #[cfg(feature = "resumable-gc")]
    generations: [u32; 2],
}

impl ParentPeer {
    #[cfg(test)]
    pub(super) fn capture(
        engine: &mut HashLifeEngine,
        task: DiscoveredJumpTask,
        result: NodeId,
    ) -> Self {
        engine.stats.miter.parent.source_reads += 1;
        let word = engine.packed_level_three_word(task.source_node);
        Self::capture_word(engine, task, result, word)
    }

    fn capture_word(
        engine: &mut HashLifeEngine,
        task: DiscoveredJumpTask,
        result: NodeId,
        word: u64,
    ) -> Self {
        engine.stats.miter.parent.peer_captures += 1;
        Self {
            task,
            result,
            packed: engine.node_columns.packed_key(result),
            word,
            epoch: engine.arena_epoch,
            #[cfg(feature = "resumable-gc")]
            generations: [
                engine.node_columns.slot_generation(task.source_node),
                engine.node_columns.slot_generation(result),
            ],
        }
    }

    pub(super) fn capture_if_next(
        engine: &mut HashLifeEngine,
        task: DiscoveredJumpTask,
        result: NodeId,
        next: Option<&DiscoveredJumpTask>,
        next_present: bool,
    ) -> Option<Self> {
        const INDEPENDENT_MASK: u64 = 0x0042_0000_0000_4200;
        const CORRELATED_MASK: u64 = 0x0042_0000_0000_0600;
        if engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit
            < SOURCE_WORK
        {
            engine.stats.miter.parent.prefilter_rejections += 1;
            return None;
        }
        let next = next?;
        if next_present
            || next.key == task.key
            || next.key.step_exp != 0
            || !next.key.symmetry_admitted
            || engine.node_columns.level(next.source_node) != 3
            || engine.node_columns.population(next.source_node) == 0
        {
            engine.stats.miter.parent.prefilter_rejections += 1;
            return None;
        }
        engine.stats.miter.parent.source_reads += 2;
        let word = engine.packed_level_three_word(task.source_node);
        let next_word = engine.packed_level_three_word(next.source_node);
        if (word ^ next_word) & INDEPENDENT_MASK != 0 && (word ^ next_word) & CORRELATED_MASK != 0 {
            engine.stats.miter.parent.prefilter_rejections += 1;
            return None;
        }
        Some(Self::capture_word(engine, task, result, word))
    }
}

impl HashLifeEngine {
    pub(super) fn try_parent_miter(
        &mut self,
        task: DiscoveredJumpTask,
        peer: ParentPeer,
    ) -> Option<(PackedNodeKey, bool)> {
        #[cfg(feature = "future-memory-audit")]
        let child_reads = self.node_columns.quadrant_reads();
        const CROP: u64 = 0x0000_3c3c_3c3c_0000;
        let limit = self
            .future_state
            .experimental
            .constraint_separator
            .read_limit
            .min(200_000);
        if limit < SOURCE_WORK
            || self.poll_advance_cancellation()
            || self.arena_epoch != peer.epoch
            || task.key == peer.task.key
        {
            self.stats.miter.parent.refused += 1;
            return None;
        }
        #[cfg(feature = "resumable-gc")]
        if peer.generations
            != [
                self.node_columns.slot_generation(peer.task.source_node),
                self.node_columns.slot_generation(peer.result),
            ]
        {
            self.stats.miter.parent.refused += 1;
            return None;
        }
        let left_owner = self.node_columns.identity_ref(task.source_node);
        let right_owner = self.node_columns.identity_ref(peer.task.source_node);
        if !task.key.symmetry_admitted
            || !peer.task.key.symmetry_admitted
            || task.key.step_exp != 0
            || peer.task.key.step_exp != 0
            || self.node_columns.level(task.source_node) != 3
            || self.node_columns.level(peer.task.source_node) != 3
            || self.node_columns.level(peer.result) != 2
            || self.canonical_caches.shapes[left_owner.index()].key != task.key.structural
            || self.canonical_caches.shapes[right_owner.index()].key != peer.task.key.structural
        {
            self.stats.miter.parent.refused += 1;
            return None;
        }
        let epoch = self.arena_epoch;
        #[cfg(feature = "resumable-gc")]
        let generation = self.node_columns.slot_generation(task.source_node);
        let left = self.packed_level_three_word(task.source_node);
        self.stats.miter.parent.source_reads += 1;
        self.stats.miter.parent.attempts += 1;
        let correlated = (left ^ peer.word) & 0x0042_0000_0000_4200 != 0;
        if correlated && (left ^ peer.word) & 0x0042_0000_0000_0600 != 0 {
            self.stats.miter.parent.refused += 1;
            return None;
        }
        if wide_miter_source::fixed_difference(left, peer.word, correlated) {
            let apply = if correlated {
                wide_miter_source::with_correlated_assignment
            } else {
                wide_miter_source::with_assignment
            };
            let a = apply(left, 0);
            let b = apply(peer.word, 0);
            if crate::hashlife::kernels::scalar_h1(a).interior & CROP
                != crate::hashlife::kernels::scalar_h1(b).interior & CROP
            {
                self.stats.miter.parent.different += 1;
                self.stats.miter.parent.fixed_witnesses += 1;
                self.stats.miter.parent.witnesses += 1;
                self.stats.miter.parent.last_witness = 0;
            } else {
                self.stats.miter.parent.refused += 1;
            }
            return None;
        }
        let outcome = (|| -> Option<(u8, Option<u8>)> {
            Some(if correlated {
                self.stats.miter.parent.correlated_attempts += 1;
                let source = wide_miter_source::SourcePair::correlated(left, peer.word)?;
                let source_ports = source.correlated_ports()?;
                let ports = hermite_wire::correlated::CorrelatedPorts {
                    left: source_ports.left,
                    right: source_ports.right,
                    unary_left: source_ports.unary_left,
                    unary_right: source_ports.unary_right,
                    fixed_disagreement: source_ports.fixed_disagreement,
                };
                let mut charged = 0;
                let cert =
                    hermite_wire::correlated::analyze(&ports, 39, limit - SOURCE_WORK, || {
                        let cancelled = self.poll_advance_cancellation();
                        charged += usize::from(!cancelled);
                        cancelled
                    });
                self.stats.miter.parent.analyze_work += charged;
                let cert = cert?;
                debug_assert_eq!(cert.work, charged);
                let remaining = limit.checked_sub(SOURCE_WORK)?.checked_sub(cert.work)?;
                let mut charged = 0;
                let verified = hermite_wire::correlated::verify(&ports, &cert, remaining, || {
                    let cancelled = self.poll_advance_cancellation();
                    charged += usize::from(!cancelled);
                    cancelled
                });
                self.stats.miter.parent.verify_work += charged;
                let verified = verified?;
                debug_assert_eq!(verified.work, charged);
                if !verified.valid {
                    return None;
                }
                (cert.count, source_ports.witness())
            } else {
                let source = wide_miter_source::SourcePair::new(left, peer.word)?;
                let source_ports = source.ports()?;
                let ports = hermite_wire::Ports {
                    left: source_ports.left,
                    right: source_ports.right,
                    fixed_disagreement: source_ports.fixed_disagreement,
                };
                let mut charged = 0;
                let cert = hermite_wire::analyze(&ports, 39, limit - SOURCE_WORK, || {
                    let cancelled = self.poll_advance_cancellation();
                    charged += usize::from(!cancelled);
                    cancelled
                });
                self.stats.miter.parent.analyze_work += charged;
                let cert = cert?;
                debug_assert_eq!(cert.work, charged);
                let remaining = limit.checked_sub(SOURCE_WORK)?.checked_sub(cert.work)?;
                let mut charged = 0;
                let verified = hermite_wire::verify(&ports, &cert, remaining, || {
                    let cancelled = self.poll_advance_cancellation();
                    charged += usize::from(!cancelled);
                    cancelled
                });
                self.stats.miter.parent.verify_work += charged;
                let verified = verified?;
                debug_assert_eq!(verified.work, charged);
                if !verified.valid {
                    return None;
                }
                (cert.count, source_ports.witness())
            })
        })();
        let Some((count, witness)) = outcome else {
            self.stats.miter.parent.refused += 1;
            return None;
        };
        if self.poll_advance_cancellation()
            || self.arena_epoch != epoch
            || self.arena_epoch != peer.epoch
        {
            self.stats.miter.parent.refused += 1;
            return None;
        }
        #[cfg(feature = "resumable-gc")]
        if generation != self.node_columns.slot_generation(task.source_node)
            || peer.generations
                != [
                    self.node_columns.slot_generation(peer.task.source_node),
                    self.node_columns.slot_generation(peer.result),
                ]
        {
            self.stats.miter.parent.refused += 1;
            return None;
        }
        if count != 0 {
            if let Some(witness) = witness {
                let apply = if correlated {
                    wide_miter_source::with_correlated_assignment
                } else {
                    wide_miter_source::with_assignment
                };
                let a = apply(left, witness);
                let b = apply(peer.word, witness);
                if crate::hashlife::kernels::scalar_h1(a).interior & CROP
                    != crate::hashlife::kernels::scalar_h1(b).interior & CROP
                {
                    self.stats.miter.parent.different += 1;
                    self.stats.miter.parent.witnesses += 1;
                    self.stats.miter.parent.last_witness = witness;
                    return None;
                }
            }
            self.stats.miter.parent.refused += 1;
            return None;
        }
        if witness.is_some() {
            self.stats.miter.parent.refused += 1;
            return None;
        }
        #[cfg(feature = "future-memory-audit")]
        {
            self.stats.miter.parent.hit_child_reads += self
                .node_columns
                .quadrant_reads()
                .saturating_sub(child_reads);
        }
        Some((peer.packed, correlated))
    }
}

#[cfg(test)]
mod tests {
    use super::{HashLifeEngine, ParentPeer};
    use crate::hashlife::Symmetry;
    use crate::hashlife::scheduler::packed_parent::tile_node;

    #[test]
    fn resident_parent_hit_uses_full_physical_crop_without_child_reads() {
        for frame in Symmetry::ALL {
            let mut engine = HashLifeEngine::default();
            engine.begin_allocation_transaction(u128::MAX);
            let left = tile_node(&mut engine, 0xc00 | (1 << 9), 8);
            let right = tile_node(&mut engine, 0x20400 | (1 << 9), 8);
            let left = engine.transform_node(left, frame);
            let right = engine.transform_node(right, frame);
            let result = engine.advance_pow2(left, 0);
            let expected = engine.node_columns.packed_key(result);
            let tasks = engine.discovered_jump_tasks_from_nodes([left, right], 0);
            let peer = ParentPeer::capture(&mut engine, tasks[0], result);
            #[cfg(feature = "future-memory-audit")]
            let reads = engine.node_columns.quadrant_reads();
            let actual = engine.try_parent_miter(tasks[1], peer);
            #[cfg(feature = "future-memory-audit")]
            assert_eq!(
                engine.node_columns.quadrant_reads(),
                reads,
                "frame {frame:?}"
            );
            assert_eq!(actual, Some((expected, false)), "frame {frame:?}");
            assert!(engine.stats.miter.parent.analyze_work > 0);
            assert!(engine.stats.miter.parent.verify_work > 0);
            assert!(engine.publish_miter_action(tasks[1], expected, true));
            assert_eq!(engine.cached_jump_result((right, 0)), Some(result));
        }
    }

    #[test]
    fn parent_miter_replays_distinguishing_witness_and_refuses_budget() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let left = tile_node(&mut engine, 0, 8);
        let right = tile_node(&mut engine, 0xc0000, 8);
        let result = engine.advance_pow2(left, 0);
        let tasks = engine.discovered_jump_tasks_from_nodes([left, right], 0);
        let peer = ParentPeer::capture(&mut engine, tasks[0], result);
        assert!(engine.try_parent_miter(tasks[1], peer).is_none());
        assert_eq!(engine.stats.miter.parent.witnesses, 1);
        let mut wrong = tasks[1];
        wrong.key.structural = tasks[0].key.structural;
        assert!(engine.try_parent_miter(wrong, peer).is_none());
        let mut stale = peer;
        stale.epoch = stale.epoch.wrapping_add(1);
        assert!(engine.try_parent_miter(tasks[1], stale).is_none());
        use std::sync::{Arc, atomic::AtomicBool};
        engine.advance_cancellation = Some([
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicBool::new(false)),
        ]);
        assert!(engine.try_parent_miter(tasks[1], peer).is_none());
        engine.advance_cancellation = None;
        engine.take_allocation_failure();
        engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit = super::SOURCE_WORK + 1;
        let before = engine.stats.miter.parent.analyze_work;
        assert!(engine.try_parent_miter(tasks[1], peer).is_none());
        assert_eq!(engine.stats.miter.parent.analyze_work - before, 1);
        engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit = 1;
        let reads = engine.stats.miter.parent.source_reads;
        assert!(
            ParentPeer::capture_if_next(&mut engine, tasks[0], result, Some(&tasks[1]), false)
                .is_none()
        );
        assert_eq!(engine.stats.miter.parent.source_reads, reads);
        assert!(engine.try_parent_miter(tasks[1], peer).is_none());
        assert!(engine.stats.miter.parent.refused > 0);
    }

    #[test]
    fn correlated_parent_uses_joint_outputs_and_replays_negative() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let left = tile_node(&mut engine, 0x0800_0600, 8);
        let right = tile_node(&mut engine, 0x0800_4600, 8);
        let result = engine.advance_pow2(left, 0);
        let expected = engine.node_columns.packed_key(result);
        let tasks = engine.discovered_jump_tasks_from_nodes([left, right], 0);
        let peer = ParentPeer::capture(&mut engine, tasks[0], result);
        #[cfg(feature = "future-memory-audit")]
        let reads = engine.node_columns.quadrant_reads();
        assert_eq!(
            engine.try_parent_miter(tasks[1], peer),
            Some((expected, true))
        );
        #[cfg(feature = "future-memory-audit")]
        assert_eq!(engine.node_columns.quadrant_reads(), reads);
        assert_eq!(engine.stats.miter.parent.correlated_attempts, 1);
        assert!(engine.publish_miter_action(tasks[1], expected, true));

        let left = tile_node(&mut engine, 0, 8);
        let right = tile_node(&mut engine, 0xc4000, 8);
        let result = engine.advance_pow2(left, 0);
        let tasks = engine.discovered_jump_tasks_from_nodes([left, right], 0);
        let peer = ParentPeer::capture(&mut engine, tasks[0], result);
        assert!(engine.try_parent_miter(tasks[1], peer).is_none());
        assert_eq!(engine.stats.miter.parent.witnesses, 1);
    }

    #[test]
    fn fixed_receiver_negative_replays_before_contraction() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let left = tile_node(&mut engine, 0, 8);
        let block = (1_u64 << 27) | (1_u64 << 28) | (1_u64 << 35) | (1_u64 << 36);
        let right = tile_node(&mut engine, block, 8);
        let result = engine.advance_pow2(left, 0);
        let tasks = engine.discovered_jump_tasks_from_nodes([left, right], 0);
        let peer = ParentPeer::capture(&mut engine, tasks[0], result);
        assert!(engine.try_parent_miter(tasks[1], peer).is_none());
        assert_eq!(engine.stats.miter.parent.fixed_witnesses, 1);
        assert_eq!(engine.stats.miter.parent.witnesses, 1);
        assert_eq!(engine.stats.miter.parent.analyze_work, 0);
    }
}
