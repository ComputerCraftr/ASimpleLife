//! Constraint-first handling of exact-miss recursive discovery lanes.
#[cfg(test)]
use super::ProbeMode;
use super::{CanonicalJumpKey, DiscoveredJumpTask, HashLifeEngine, ProbeTable};

/// One in-flight exact base action, owned by the scheduler stack.
#[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
#[derive(Clone, Copy)]
pub(super) struct MiterPeer {
    task: DiscoveredJumpTask,
    result: crate::hashlife::NodeId,
    epoch: u64,
    #[cfg(feature = "resumable-gc")]
    generations: [u32; 2],
}

#[cfg(not(all(feature = "packed-leaf", feature = "authoritative-d4")))]
#[derive(Clone, Copy)]
pub(super) struct MiterPeer;

impl MiterPeer {
    #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
    pub(super) fn capture(
        engine: &HashLifeEngine,
        task: DiscoveredJumpTask,
        result: crate::hashlife::NodeId,
    ) -> Self {
        Self {
            task,
            result,
            epoch: engine.arena_epoch,
            #[cfg(feature = "resumable-gc")]
            generations: [
                engine.node_columns.slot_generation(task.source_node),
                engine.node_columns.slot_generation(result),
            ],
        }
    }
}

impl HashLifeEngine {
    /// A wave-local comparison with one resident peer. The source and result
    /// are read only from complete owner prefixes and a live stack owner;
    /// absence or any uncertain certificate falls back to ordinary SIMD.
    #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
    fn try_wave_fullcrop_miter(
        &mut self,
        target: DiscoveredJumpTask,
        peer: MiterPeer,
        words: Option<(u16, u16)>,
    ) -> Option<crate::hashlife::PackedNodeKey> {
        use crate::hashlife::scheduler::packed_parent::deep_constraint::{
            compact_miter, live_miter,
        };

        let limit = self
            .future_state
            .experimental
            .constraint_separator
            .read_limit
            .min(20_000);
        // Fixed preflight charge: two level-2 prefix reads plus eight
        // receivers, at most nine port lookups each and four carry planes
        // for each of eight neighbors, including the capped gate pushes.
        const SOURCE_AND_ENCODER_WORK: usize = 8_192;
        if limit < SOURCE_AND_ENCODER_WORK {
            self.stats.scheduler.constraint_separator.miter_unknown += 1;
            return None;
        }
        if self.poll_advance_cancellation() {
            return None;
        }
        if self.arena_epoch != peer.epoch || target.key == peer.task.key {
            return None;
        }
        #[cfg(feature = "resumable-gc")]
        if peer.generations
            != [
                self.node_columns.slot_generation(peer.task.source_node),
                self.node_columns.slot_generation(peer.result),
            ]
        {
            return None;
        }
        let target_owner = self.node_columns.identity_ref(target.source_node);
        let peer_owner = self.node_columns.identity_ref(peer.task.source_node);
        if !target.key.symmetry_admitted
            || !peer.task.key.symmetry_admitted
            || target.key.step_exp != 0
            || peer.task.key.step_exp != 0
            || self.canonical_caches.shapes[target_owner.index()].key != target.key.structural
            || self.canonical_caches.shapes[peer_owner.index()].key != peer.task.key.structural
        {
            self.stats
                .scheduler
                .constraint_separator
                .miter_owner_refusals += 1;
            return None;
        }
        let epoch = self.arena_epoch;
        #[cfg(feature = "resumable-gc")]
        let generations = [
            self.node_columns.slot_generation(target.source_node),
            self.node_columns.slot_generation(peer.task.source_node),
        ];
        let (target_word, peer_word) = if let Some(words) = words {
            words
        } else {
            self.stats.scheduler.constraint_separator.miter_prefix_reads += 2;
            (
                self.packed_level_two_mask(target.source_node),
                self.packed_level_two_mask(peer.task.source_node),
            )
        };
        self.stats.scheduler.constraint_separator.miter_attempts += 1;
        let Some((circuit, discrepancy)) = live_miter::encode(target_word, peer_word) else {
            self.stats.scheduler.constraint_separator.miter_unknown += 1;
            return None;
        };
        let Some(miter) = circuit.graph.finish(discrepancy) else {
            self.stats.scheduler.constraint_separator.miter_unknown += 1;
            return None;
        };
        let mut tokens = [0_u8; 31];
        let limits = compact_miter::Limits {
            work: limit - SOURCE_AND_ENCODER_WORK,
            certificate_nodes: 31,
        };
        let analysis = compact_miter::analyze(miter, 0, limits, &mut tokens, || {
            self.poll_advance_cancellation()
        });
        let stats = &mut self.stats.scheduler.constraint_separator;
        stats.miter_gate_evaluations = stats
            .miter_gate_evaluations
            .saturating_add(analysis.gate_evaluations);
        stats.miter_cubes = stats.miter_cubes.saturating_add(analysis.cubes);
        let proof = match analysis.outcome {
            compact_miter::Outcome::Equivalent(proof) if analysis.coefficients == Some([0; 5]) => {
                proof
            }
            compact_miter::Outcome::Different { witness } => {
                let _ = stats;
                let Some(tiles) = live_miter::witness_tiles(target_word, peer_word, witness) else {
                    self.stats.scheduler.constraint_separator.miter_unknown += 1;
                    return None;
                };
                // Two lanes are below the vector threshold: this is an
                // independent scalar replay of the concrete shared witness.
                let (crops, accounting) =
                    crate::hashlife::kernels::KernelSet::selected().base_transition(&tiles, 2);
                self.record_kernel_accounting(accounting);
                let stats = &mut self.stats.scheduler.constraint_separator;
                if crops[0] != crops[1] {
                    stats.miter_different += 1;
                    stats.miter_witness_replayed += 1;
                    stats.miter_last_witness = witness;
                } else {
                    stats.miter_unknown += 1;
                }
                return None;
            }
            _ => {
                stats.miter_unknown += 1;
                return None;
            }
        };
        let remaining = limits.work.checked_sub(analysis.work)?;
        let verify_limits = compact_miter::Limits {
            work: remaining,
            certificate_nodes: 31,
        };
        let verified = compact_miter::verify(miter, &proof, verify_limits, || {
            self.poll_advance_cancellation()
        });
        let stats = &mut self.stats.scheduler.constraint_separator;
        stats.miter_gate_evaluations = stats
            .miter_gate_evaluations
            .saturating_add(verified.gate_evaluations);
        stats.miter_verify_work = stats.miter_verify_work.saturating_add(verified.work);
        remaining.checked_sub(verified.work)?;
        if verified.outcome != compact_miter::Verification::Valid {
            stats.miter_unknown += 1;
            return None;
        }
        if self.arena_epoch != epoch || self.poll_advance_cancellation() {
            return None;
        }
        #[cfg(feature = "resumable-gc")]
        if generations
            != [
                self.node_columns.slot_generation(target.source_node),
                self.node_columns.slot_generation(peer.task.source_node),
            ]
        {
            return None;
        }

        // The peer is a single already-completed action on the scheduler
        // stack. Its live result is authenticated by epoch, slot generation
        // and its complete physical level-one owner prefix; no child rows or
        // second answer cache are opened.
        if self.arena_epoch != peer.epoch || self.node_columns.level(peer.result) != 1 {
            return None;
        }
        #[cfg(feature = "resumable-gc")]
        if peer.generations
            != [
                self.node_columns.slot_generation(peer.task.source_node),
                self.node_columns.slot_generation(peer.result),
            ]
        {
            return None;
        }
        let prefix = self.canonical_prefix(self.node_columns.identity_ref(peer.result));
        if !prefix.complete || prefix.bit_len != 4 {
            return None;
        }
        let children = std::array::from_fn(|i| {
            if (prefix.words[0] >> (63 - i)) & 1 != 0 {
                self.live_leaf
            } else {
                self.dead_leaf
            }
        });
        let physical = crate::hashlife::PackedNodeKey::new(1, children);
        if self.poll_advance_cancellation() {
            return None;
        }
        Some(physical)
    }

    /// Test one completed peer against the latter half of a bounded SIMD
    /// batch. Uncertified lanes go through the ordinary batch kernel.
    #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
    pub(super) fn miter_base_batch(
        &mut self,
        tasks: &[DiscoveredJumpTask; crate::hashlife::SIMD_BATCH_LANES],
        nodes: [crate::hashlife::NodeId; crate::hashlife::SIMD_BATCH_LANES],
        count: usize,
    ) -> Option<(
        [crate::hashlife::NodeId; crate::hashlife::SIMD_BATCH_LANES],
        [Option<crate::hashlife::PackedNodeKey>; crate::hashlife::SIMD_BATCH_LANES],
    )> {
        const LANES: usize = crate::hashlife::SIMD_BATCH_LANES;
        if count == 0 || count > LANES {
            return None;
        }
        let mut words = [0_u16; LANES];
        for lane in 0..count {
            words[lane] = self.packed_level_two_mask(nodes[lane]);
        }
        self.stats.scheduler.constraint_separator.miter_prefix_reads += count;
        let mut eligible = [false; LANES];
        for lane in 1..count {
            eligible[lane] =
                tasks[lane].key != tasks[0].key && (words[lane] ^ words[0]) & 0x9009 == 0;
            if !eligible[lane] {
                self.stats
                    .scheduler
                    .constraint_separator
                    .miter_prefilter_rejections += 1;
            }
        }
        if !eligible[..count].iter().any(|&value| value) {
            return Some((self.base_transition_batch(nodes, count), [None; LANES]));
        }
        let seed = 1;
        let mut results = self.base_transition_batch(nodes, seed);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        let peer = MiterPeer::capture(self, tasks[0], results[0]);
        self.stats
            .scheduler
            .constraint_separator
            .miter_peer_captures += 1;
        let mut aliases = [None; LANES];
        let mut misses = [self.dead_leaf; LANES];
        let mut indices = [0_usize; LANES];
        let mut missing = 0;
        for lane in seed..count {
            if eligible[lane]
                && let Some(physical) =
                    self.try_wave_fullcrop_miter(tasks[lane], peer, Some((words[lane], words[0])))
            {
                aliases[lane] = Some(physical);
                results[lane] = peer.result;
            } else {
                if self.allocation_failed() || self.poll_advance_cancellation() {
                    return None;
                }
                indices[missing] = lane;
                misses[missing] = nodes[lane];
                missing += 1;
            }
        }
        if missing != 0 {
            let computed = self.base_transition_batch(misses, missing);
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return None;
            }
            for i in 0..missing {
                results[indices[i]] = computed[i];
            }
        }
        Some((results, aliases))
    }

    #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
    pub(super) fn publish_miter_action(
        &mut self,
        task: DiscoveredJumpTask,
        physical: crate::hashlife::PackedNodeKey,
    ) -> bool {
        use crate::probe_table::ProbeKey;
        let frame = self.step0_physical_to_owner(task);
        self.record_and_publish_jump_entry(
            task.key,
            task.key.fingerprint(),
            crate::hashlife::PackedSymmetryKey {
                packed: physical,
                symmetry: frame.inverse(),
            },
        );
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return false;
        }
        self.stats.scheduler.constraint_separator.miter_hits += 1;
        true
    }

    pub(super) fn complete_constraint_wave(
        &mut self,
        batch: &[DiscoveredJumpTask],
        present: &mut [bool],
        task_index: &ProbeTable<CanonicalJumpKey, usize>,
        action_owners: &super::owners::ActionOwners,
        peer: Option<MiterPeer>,
    ) -> bool {
        #[cfg(not(all(feature = "packed-leaf", feature = "authoritative-d4")))]
        let _ = peer;
        for lane in 0..batch.len() {
            let task = &batch[lane];
            let level = self.node_columns.level(task.source_node);
            let enabled = self
                .future_state
                .experimental
                .constraint_separator
                .miter_fullcrop
                && level == 2
                && task.key.step_exp == 0;
            if enabled {
                let stats = &mut self.stats.scheduler.constraint_separator;
                stats.miter_level2_lanes += 1;
                stats.miter_ready_lanes += usize::from(present[lane]);
                stats.miter_no_peer_lanes += usize::from(peer.is_none());
            }
            if present[lane] {
                continue;
            }
            if task_index.contains_key(&task.key) {
                if enabled {
                    self.stats
                        .scheduler
                        .constraint_separator
                        .miter_indexed_lanes += 1;
                }
                continue;
            }
            if action_owners.contains_consumer(task.key) {
                if enabled {
                    self.stats
                        .scheduler
                        .constraint_separator
                        .miter_consumer_lanes += 1;
                }
                continue;
            }
            #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
            let shared = if self
                .future_state
                .experimental
                .constraint_separator
                .miter_fullcrop
                && (level, task.key.step_exp) == (2, 0)
            {
                peer.and_then(|peer| self.try_wave_fullcrop_miter(*task, peer, None))
            } else {
                None
            };
            #[cfg(not(all(feature = "packed-leaf", feature = "authoritative-d4")))]
            let shared = None;
            if self.poll_advance_cancellation() {
                return false;
            }
            #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
            if let Some(physical) = shared {
                if !self.publish_miter_action(*task, physical) {
                    return false;
                }
                present[lane] = true;
                continue;
            }
            #[cfg(not(all(feature = "packed-leaf", feature = "authoritative-d4")))]
            let _ = shared;
            if !self.future_state.experimental.constraint_separator.enabled {
                continue;
            }
            let result = match (level, task.key.step_exp) {
                (4, 1) => self.try_constraint_separator_parent(task.source_node),
                (5, 2) => self.try_deep_constraint_parent(task.source_node),
                (5, 3) => self.try_through_eight_parent(task.source_node),
                _ => None,
            };
            let Some(result) = result else {
                continue;
            };
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return false;
            }
            // Existing publication converts the concrete result into this
            // structural key's canonical frame and populates the active table.
            self.insert_jump_result((task.source_node, task.key.step_exp), result);
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return false;
            }
            present[lane] = true;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{HashLifeEngine, ProbeMode, ProbeTable};
    use crate::RequiredExt;
    use crate::hashlife::Symmetry;
    use crate::hashlife::future::POISON_FUTURE_ACQUISITION;
    use crate::hashlife::scheduler::packed_parent::tile_node;

    #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
    #[test]
    fn fullcrop_miter_wave_reuses_only_certified_resident_physical_result() {
        for frame in Symmetry::ALL {
            let mut engine = HashLifeEngine::default();
            engine
                .future_state
                .experimental
                .constraint_separator
                .enabled = true;
            engine.future_state.experimental.h2_empty_guard = false;
            engine
                .future_state
                .experimental
                .constraint_separator
                .miter_fullcrop = true;
            engine.begin_allocation_transaction(u128::MAX);
            let a = tile_node(&mut engine, 0x0013, 4);
            let b = tile_node(&mut engine, 0x0015, 4);
            let peer = engine.transform_node(a, frame);
            let target = engine.transform_node(b, frame);
            let exact = engine.advance_pow2(peer, 0);
            let packed = engine.node_columns.packed_key(exact);
            assert_eq!(engine.materialize_packed_node_key(packed), exact);
            let batch = engine.discovered_jump_tasks_from_nodes([peer, target], 0);
            let index = ProbeTable::new(ProbeMode::Mutable);
            let owners = super::super::owners::ActionOwners::new();
            let mut present = [true, false];
            let owner = super::MiterPeer::capture(&engine, batch[0], exact);
            #[cfg(feature = "future-memory-audit")]
            let reads = engine.node_columns.quadrant_reads();
            assert!(engine.complete_constraint_wave(
                &batch,
                &mut present,
                &index,
                &owners,
                Some(owner)
            ));
            assert_eq!(present, [true, true], "frame {frame:?}");
            assert_eq!(engine.stats.scheduler.constraint_separator.miter_hits, 1);
            assert!(
                engine
                    .stats
                    .scheduler
                    .constraint_separator
                    .miter_verify_work
                    > 0
            );
            #[cfg(feature = "future-memory-audit")]
            assert_eq!(
                engine.node_columns.quadrant_reads(),
                reads,
                "wave opened child rows"
            );
            assert_eq!(engine.cached_jump_result((target, 0)), Some(exact));
            let expected_index = match frame {
                Symmetry::Identity => 0,
                Symmetry::Rotate90 => 2,
                Symmetry::Rotate180 => 3,
                Symmetry::Rotate270 => 1,
                Symmetry::MirrorX => 1,
                Symmetry::MirrorXRotate90 => 3,
                Symmetry::MirrorXRotate180 => 2,
                Symmetry::MirrorXRotate270 => 0,
            };
            for index in 0..4 {
                assert_eq!(
                    engine.node_cell_alive(exact, 0, 0, index % 2, index / 2),
                    index == expected_index
                );
            }
        }
    }

    #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
    #[test]
    fn fullcrop_miter_refuses_distinguishing_context_and_small_budget() {
        let mut engine = HashLifeEngine::default();
        engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = true;
        engine.future_state.experimental.h2_empty_guard = false;
        engine
            .future_state
            .experimental
            .constraint_separator
            .miter_fullcrop = true;
        engine.begin_allocation_transaction(u128::MAX);
        let peer = tile_node(&mut engine, 0x0012, 4);
        let target = tile_node(&mut engine, 0, 4);
        let exact = engine.advance_pow2(peer, 0);
        let packed = engine.node_columns.packed_key(exact);
        engine.materialize_packed_node_key(packed);
        let batch = engine.discovered_jump_tasks_from_nodes([peer, target], 0);
        let index = ProbeTable::new(ProbeMode::Mutable);
        let owners = super::super::owners::ActionOwners::new();
        let mut present = [true, false];
        let owner = super::MiterPeer::capture(&engine, batch[0], exact);
        assert!(engine.complete_constraint_wave(
            &batch,
            &mut present,
            &index,
            &owners,
            Some(owner)
        ));
        assert_eq!(present, [true, false]);
        assert_eq!(
            engine.stats.scheduler.constraint_separator.miter_different,
            1
        );
        assert_eq!(
            engine
                .stats
                .scheduler
                .constraint_separator
                .miter_witness_replayed,
            1
        );
        let mut wrong = batch;
        wrong[1].key.structural = wrong[0].key.structural;
        let mut rejected = [true, false];
        assert!(engine.complete_constraint_wave(
            &wrong,
            &mut rejected,
            &index,
            &owners,
            Some(owner)
        ));
        assert_eq!(rejected, [true, false]);
        use std::sync::{Arc, atomic::AtomicBool};
        engine.advance_cancellation = Some([
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicBool::new(false)),
        ]);
        let mut cancelled = [true, false];
        assert!(!engine.complete_constraint_wave(
            &batch,
            &mut cancelled,
            &index,
            &owners,
            Some(owner)
        ));
        assert_eq!(cancelled, [true, false]);
        engine.advance_cancellation = None;
        engine.take_allocation_failure();
        engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit = 0;
        let mut present = [true, false];
        assert!(engine.complete_constraint_wave(
            &batch,
            &mut present,
            &index,
            &owners,
            Some(owner)
        ));
        assert_eq!(present, [true, false]);
    }

    #[test]
    fn pointed_constraint_wave_publishes_an_adaptable_exact_frame() {
        struct PoisonGuard;
        impl Drop for PoisonGuard {
            fn drop(&mut self) {
                POISON_FUTURE_ACQUISITION.with(|flag| flag.set(false));
            }
        }
        let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(u32::MAX, u64::MAX);
        engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = true;
        engine.future_state.experimental.h2_empty_guard = false;
        let inputs = [
            0xa51b_738e_49c2_3f80,
            0x41f1_609f_d003_a583,
            0x5ca2_e7f9_a15b_9073,
            0x8902_b58a_b308_c051,
        ];
        let children = inputs.map(|bits| tile_node(&mut engine, bits, 8));
        let source = engine.join(children[0], children[1], children[2], children[3]);
        let rotated = engine.transform_node(source, Symmetry::Rotate90);
        let batch = engine.discovered_jump_tasks_from_nodes([source], 1);
        let index = ProbeTable::new(ProbeMode::Mutable);
        let owners = super::super::owners::ActionOwners::new();
        let mut present = [false];
        engine.begin_allocation_transaction(u128::MAX);
        let guard = PoisonGuard;
        POISON_FUTURE_ACQUISITION.with(|flag| flag.set(true));
        assert!(engine.complete_constraint_wave(&batch, &mut present, &index, &owners, None));
        assert_eq!(present, [true]);
        let original = engine
            .cached_jump_result((source, 1))
            .or_invariant("published original frame");
        let adapted = engine
            .cached_jump_result((rotated, 1))
            .or_invariant("published rotated frame");
        drop(guard);
        let expected = engine.transform_node(original, Symmetry::Rotate90);
        assert_eq!(adapted, expected);
        assert!(engine.stats.result_cache.symmetric_jump_result_cache_hits > 0);
        assert_eq!(engine.stats.scheduler.constraint_separator.hits, 1);
    }
}
