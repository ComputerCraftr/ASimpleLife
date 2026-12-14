//! Request-local ownership of certified actions.
#[cfg(test)]
use super::NodeId;
use super::{
    CanonicalJumpKey, HashLifeEngine, ProbeKey, RecursiveSchedulerState, RequiredExt,
    Step0SchedulerState, notify_dependents, notify_step0_dependents,
};
use crate::hashlife::Symmetry;
use crate::hashlife::future::KnownFutureAction;

const SLOTS: usize = 128;
#[derive(Clone, Copy)]
struct Owner {
    action: KnownFutureAction,
    producer: CanonicalJumpKey,
}
#[derive(Clone, Copy)]
struct Alias {
    producer: CanonicalJumpKey,
    consumer: CanonicalJumpKey,
    symmetry: Symmetry,
    packed: bool,
}
pub(super) struct ActionOwners {
    owners: [Option<Owner>; SLOTS],
    aliases: [Option<Alias>; SLOTS],
    alias_len: usize,
}
impl ActionOwners {
    pub(super) fn new() -> Self {
        Self {
            owners: [None; SLOTS],
            aliases: [None; SLOTS],
            alias_len: 0,
        }
    }
    pub(super) fn claim(&mut self, engine: &mut HashLifeEngine, key: CanonicalJumpKey) -> bool {
        #[cfg(any(test, feature = "experimental-future"))]
        let action =
            if engine.packed_future_discovery_enabled() && engine.packed_future_supports(key) {
                engine.known_packed_action(key)
            } else {
                engine.known_future_action(key)
            };
        #[cfg(not(any(test, feature = "experimental-future")))]
        let action = engine.known_future_action(key);
        let Some(action) = action else {
            return false;
        };
        if self.aliases[..self.alias_len]
            .iter()
            .flatten()
            .any(|alias| alias.consumer == key)
        {
            return true;
        }
        let start = usize::try_from(action.key().fingerprint() & 127).or_invariant("owner slot");
        for offset in 0..SLOTS {
            let index = (start + offset) % SLOTS;
            match self.owners[index] {
                None => {
                    engine.stats.scheduler.certified.owners += 1;
                    self.owners[index] = Some(Owner {
                        action,
                        producer: key,
                    });
                    return false;
                }
                Some(owner) if owner.action.key() == action.key() => {
                    if owner.producer == key {
                        return false;
                    }
                    let Some(symmetry) = owner.action.transport_to(action) else {
                        return false;
                    };
                    if self.alias_len == SLOTS {
                        engine.stats.scheduler.certified.capacity_bypasses += 1;
                        return false;
                    }
                    self.aliases[self.alias_len] = Some(Alias {
                        producer: owner.producer,
                        consumer: key,
                        symmetry,
                        #[cfg(any(test, feature = "experimental-future"))]
                        packed: action.is_packed(),
                        #[cfg(not(any(test, feature = "experimental-future")))]
                        packed: false,
                    });
                    self.alias_len += 1;
                    engine.stats.scheduler.certified.aliases += 1;
                    return true;
                }
                Some(_) => {}
            }
        }
        engine.stats.scheduler.certified.capacity_bypasses += 1;
        false
    }
    #[cfg(any(test, feature = "experimental-future"))]
    pub(super) fn contains_consumer(&self, key: CanonicalJumpKey) -> bool {
        self.aliases[..self.alias_len]
            .iter()
            .flatten()
            .any(|alias| alias.consumer == key)
    }

    fn resolve_one(engine: &mut HashLifeEngine, alias: Alias) -> Option<bool> {
        if engine.poll_advance_cancellation() {
            return None;
        }
        let fingerprint = alias.producer.fingerprint();
        let entry = engine
            .active_jump_results
            .get_with_fingerprint(&alias.producer, fingerprint)
            .or_else(|| {
                engine
                    .result_caches
                    .jump
                    .get_with_fingerprint(&alias.producer, fingerprint)
            });
        let Some(entry) = entry else {
            return Some(false);
        };
        let result = {
            let _adaptation = alias.packed.then(|| {
                engine
                    .future_state
                    .admission
                    .work_phase_scope(crate::hashlife::work::WorkPhase::Adaptation)
            });
            engine.materialize_oriented_packed_result(entry.packed, entry.symmetry, alias.symmetry)
        };
        if engine.allocation_failed() || engine.poll_advance_cancellation() {
            return None;
        }
        engine.insert_canonical_jump_result(alias.consumer, result);
        if engine.allocation_failed() || engine.poll_advance_cancellation() {
            return None;
        }
        #[cfg(any(test, feature = "experimental-future"))]
        if alias.packed {
            engine.record_packed_alias_completion(alias.consumer);
        }
        Some(true)
    }
    pub(super) fn resolve_recursive(
        &mut self,
        engine: &mut HashLifeEngine,
        state: &mut RecursiveSchedulerState<'_>,
    ) -> Option<()> {
        let mut index = 0;
        while index < self.alias_len {
            let alias = self.aliases[index].or_invariant("occupied alias slot");
            if !Self::resolve_one(engine, alias)? {
                index += 1;
                continue;
            }
            engine.stats.scheduler.certified.resolved_aliases += 1;
            self.alias_len -= 1;
            self.aliases[index] = if index < self.alias_len {
                self.aliases[self.alias_len].take()
            } else {
                None
            };
            notify_dependents(
                engine,
                &alias.consumer,
                state.tasks,
                state.dependents,
                state.dependent_edges,
                state.ready,
            );
            if engine.allocation_failed() || engine.poll_advance_cancellation() {
                return None;
            }
        }
        Some(())
    }
    pub(super) fn resolve_step0(
        &mut self,
        engine: &mut HashLifeEngine,
        state: &mut Step0SchedulerState<'_>,
    ) -> Option<()> {
        let mut index = 0;
        while index < self.alias_len {
            let alias = self.aliases[index].or_invariant("occupied alias slot");
            if !Self::resolve_one(engine, alias)? {
                index += 1;
                continue;
            }
            engine.stats.scheduler.certified.resolved_aliases += 1;
            self.alias_len -= 1;
            self.aliases[index] = if index < self.alias_len {
                self.aliases[self.alias_len].take()
            } else {
                None
            };
            notify_step0_dependents(
                engine,
                alias.consumer,
                state.tasks,
                state.dependents,
                state.dependent_edges,
                state.ready,
            );
            if engine.allocation_failed() || engine.poll_advance_cancellation() {
                return None;
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "pressure-result-reclaim")]
    use super::ProbeKey;
    use super::{ActionOwners, Alias, HashLifeEngine, NodeId, RequiredExt};
    use crate::hashlife::Symmetry;

    fn tile(engine: &mut HashLifeEngine, bits: u64) -> NodeId {
        let quadrants: [NodeId; 4] = std::array::from_fn(|q| {
            let sub: [NodeId; 4] = std::array::from_fn(|part| {
                let leaves: [NodeId; 4] = std::array::from_fn(|i| {
                    let x = (q % 2) * 4 + (part % 2) * 2 + i % 2;
                    let y = (q / 2) * 4 + (part / 2) * 2 + i / 2;
                    if bits & (1_u64 << (y * 8 + x)) != 0 {
                        engine.live_leaf
                    } else {
                        engine.dead_leaf
                    }
                });
                engine.join(leaves[0], leaves[1], leaves[2], leaves[3])
            });
            engine.join(sub[0], sub[1], sub[2], sub[3])
        });
        engine.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3])
    }

    #[test]
    fn certified_alias_waits_then_transports_an_active_only_result() {
        let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(u32::MAX, u64::MAX);
        let block = (1_u64 << 18) | (1 << 19) | (1 << 26) | (1 << 27);
        let source = tile(&mut engine, block);
        let consumer = tile(&mut engine, block | (1 << 45));
        let producer = engine.canonical_jump_probe((source, 0)).key;
        let target = engine.canonical_jump_probe((consumer, 0)).key;
        assert_ne!(producer, target);
        for _ in 0..64 {
            let _ = engine.lookup_future_jump_result_with_admission(producer, true);
            let _ = engine.lookup_future_jump_result_with_admission(target, true);
            if engine.known_future_action(producer).is_some()
                && engine.known_future_action(target).is_some()
            {
                break;
            }
        }
        let first = engine
            .known_future_action(producer)
            .or_invariant("producer certificate");
        let second = engine
            .known_future_action(target)
            .or_invariant("consumer certificate");
        assert_eq!(first.key(), second.key());
        let mut owners = ActionOwners::new();
        assert!(!owners.claim(&mut engine, producer));
        assert!(owners.claim(&mut engine, target));
        assert!(owners.claim(&mut engine, target));
        assert_eq!(owners.alias_len, 1);
        let alias = owners.aliases[0].or_invariant("pending alias");
        assert_eq!(ActionOwners::resolve_one(&mut engine, alias), Some(false));
        let result = engine.advance_one_generation_centered(source);
        engine.result_caches.jump.release_storage();
        assert_eq!(ActionOwners::resolve_one(&mut engine, alias), Some(true));
        assert_eq!(engine.cached_jump_result((consumer, 0)), Some(result));
        assert!(!engine.allocation_failed());
    }

    #[test]
    fn completed_nonstructural_future_is_a_present_dependency() {
        let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(u32::MAX, u64::MAX);
        let block = (1_u64 << 18) | (1 << 19) | (1 << 26) | (1 << 27);
        let source = tile(&mut engine, block);
        let consumer = tile(&mut engine, block | (1 << 45));
        let producer = engine.canonical_jump_probe((source, 0)).key;
        let target = engine.canonical_jump_probe((consumer, 0)).key;
        for _ in 0..64 {
            let _ = engine.lookup_future_jump_result_with_admission(producer, true);
            let _ = engine.lookup_future_jump_result_with_admission(target, true);
            if engine.known_future_action(producer).is_some()
                && engine.known_future_action(target).is_some()
            {
                break;
            }
        }
        let result = engine.advance_one_generation_centered(source);
        engine.result_caches.jump.reset();
        engine.active_jump_results.reset();
        let tasks = engine.stats.scheduler.scheduler_tasks;
        let hits = engine.stats.scheduler.certified.completed_hits;
        assert!(engine.probe_jump_cache_presence_batch(&[target], 1)[0]);
        assert!(engine.active_jump_results.get(&target).is_some());
        assert_eq!(engine.stats.scheduler.scheduler_tasks, tasks);
        assert_eq!(engine.stats.scheduler.certified.completed_hits, hits + 1);
        assert_eq!(engine.cached_jump_result((consumer, 0)), Some(result));
    }

    #[test]
    fn recursive_discovery_coalesces_known_nonstructural_children() {
        let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(u32::MAX, u64::MAX);
        let block = (1_u64 << 18) | (1 << 19) | (1 << 26) | (1 << 27);
        let source = tile(&mut engine, block);
        let consumer = tile(&mut engine, block | (1 << 45));
        let empty = engine.empty(3);
        let a = engine.join(source, empty, empty, empty);
        let b = engine.join(consumer, empty, empty, empty);
        let root = engine.join(a, b, a, b);
        let a_key = engine.canonical_jump_probe((a, 0)).key;
        let b_key = engine.canonical_jump_probe((b, 0)).key;
        assert_ne!(a_key, b_key);
        for node in [a, b] {
            let key = engine.canonical_jump_probe((node, 0)).key;
            for _ in 0..64 {
                let _ = engine.lookup_future_jump_result_with_admission(key, true);
                if engine.known_future_action(key).is_some() {
                    break;
                }
            }
        }
        assert_eq!(
            engine
                .known_future_action(a_key)
                .or_invariant("producer")
                .key(),
            engine
                .known_future_action(b_key)
                .or_invariant("consumer")
                .key()
        );
        let output = engine.advance_power_of_two_recursive(root, 1);
        assert_eq!(engine.node_columns.level(output), 4);
        assert!(!engine.allocation_failed());
        assert!(engine.stats.scheduler.certified.resolved_aliases > 0);
        assert_eq!(
            engine.stats.scheduler.certified.aliases,
            engine.stats.scheduler.certified.resolved_aliases
        );
    }

    #[test]
    fn absent_certificates_leave_ownership_empty() {
        let mut engine = HashLifeEngine::default();
        let node = engine.empty(2);
        let key = engine.canonical_jump_probe((node, 0)).key;
        let mut owners = ActionOwners::new();
        assert!(!owners.claim(&mut engine, key));
        assert!(owners.owners.iter().all(Option::is_none));
        assert_eq!(owners.alias_len, 0);
    }

    #[cfg(test)]
    #[test]
    fn alias_waits_for_exact_producer_before_publishing() {
        for active_only in [false, true] {
            let mut engine = HashLifeEngine::default();
            let producer_node = engine.empty(3);
            let live = engine.live_leaf;
            let one = engine.join(live, live, live, live);
            let two = engine.join(one, one, one, one);
            let consumer_node = engine.join(two, two, two, two);
            let producer_probe = engine.canonical_jump_probe((producer_node, 0));
            let consumer_probe = engine.canonical_jump_probe((consumer_node, 0));
            let alias = Alias {
                producer: producer_probe.key,
                consumer: consumer_probe.key,
                symmetry: Symmetry::Rotate90,
                packed: true,
            };
            assert_eq!(ActionOwners::resolve_one(&mut engine, alias), Some(false));
            assert!(!engine.probe_jump_cache_presence_batch(&[consumer_probe.key], 1)[0]);
            let dead = engine.dead_leaf;
            let corner = engine.join(live, dead, dead, dead);
            let empty = engine.empty(1);
            let result = engine.join(corner, empty, empty, empty);
            let expected = engine.materialize_oriented_packed_result(
                engine.node_columns.packed_key(result),
                Symmetry::Identity,
                Symmetry::Rotate90,
            );
            engine.insert_jump_result((producer_node, 0), result);
            if active_only {
                engine.result_caches.jump.release_storage();
            }
            assert_eq!(ActionOwners::resolve_one(&mut engine, alias), Some(true));
            assert!(engine.probe_jump_cache_presence_batch(&[consumer_probe.key], 1)[0]);
            assert_eq!(
                engine.cached_jump_result((consumer_node, 0)),
                Some(expected)
            );
        }
    }
    #[cfg(feature = "pressure-result-reclaim")]
    #[test]
    fn resident_dependency_is_pinned_before_pressure_eviction() {
        let mut engine = HashLifeEngine::default();
        let source = tile(&mut engine, (1 << 18) | (1 << 19) | (1 << 26) | (1 << 27));
        let result = engine.advance_one_generation_centered(source);
        engine.insert_jump_result((source, 0), result);
        let key = engine.canonical_jump_probe((source, 0)).key;
        let entry = engine
            .result_caches
            .jump
            .get(&key)
            .or_invariant("resident result");
        engine
            .result_caches
            .jump
            .try_reserve(1024)
            .or_invariant("resident capacity");
        engine.active_jump_results.release_storage();
        engine.scheduler_active = true;
        assert!(engine.probe_jump_cache_presence_batch(&[key], 1)[0]);
        assert_eq!(engine.active_jump_results.get(&key), Some(entry));
        let resident_bytes = engine.result_caches.allocated_bytes() as u128;
        let canonical_bytes = engine.canonical_caches.releasable_mapping_bytes();
        let retained = engine.allocated_bytes() as u128;
        assert!(resident_bytes > 2);
        engine.begin_allocation_transaction(retained);
        assert!(engine.ensure_mandatory_reservation(canonical_bytes + resident_bytes / 2));
        assert_eq!(engine.result_caches.jump.allocated_bytes(), 0);
        assert_eq!(engine.active_jump_results.get(&key), Some(entry));
        assert!(engine.result_caches.suppress_resident_jump_cache);
        engine.record_and_publish_jump_entry(key, key.fingerprint(), entry);
        assert_eq!(engine.result_caches.jump.allocated_bytes(), 0);
        assert_eq!(engine.active_jump_results.get(&key), Some(entry));
        assert_eq!(engine.cached_jump_result((source, 0)), Some(result));
        engine.scheduler_active = false;
        assert_eq!(engine.take_allocation_failure(), None);
    }
    #[cfg(feature = "pressure-result-reclaim")]
    #[test]
    fn cancelled_resident_pin_keeps_result_for_retry() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut engine = HashLifeEngine::default();
        let source = tile(&mut engine, (1 << 18) | (1 << 19) | (1 << 26) | (1 << 27));
        let result = engine.advance_one_generation_centered(source);
        engine.insert_jump_result((source, 0), result);
        let key = engine.canonical_jump_probe((source, 0)).key;
        let resident = engine
            .result_caches
            .jump
            .get(&key)
            .or_invariant("resident result");
        engine.active_jump_results.release_storage();
        let cancel = Arc::new(AtomicBool::new(true));
        engine.advance_cancellation = Some([cancel.clone(), cancel]);
        engine.scheduler_active = true;
        assert!(!engine.probe_jump_cache_presence_batch(&[key], 1)[0]);
        assert_eq!(engine.active_jump_results.get(&key), None);
        assert_eq!(engine.result_caches.jump.get(&key), Some(resident));
        assert!(engine.take_allocation_failure().is_some());
        engine.advance_cancellation = None;
        assert!(engine.probe_jump_cache_presence_batch(&[key], 1)[0]);
        assert_eq!(engine.active_jump_results.get(&key), Some(resident));
        engine.scheduler_active = false;
    }
}
