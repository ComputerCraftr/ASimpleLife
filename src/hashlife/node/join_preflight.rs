//! Bounded, mutation-free prerequisite for an exclusive parent join.
use super::*;
use crate::hashlife::arena::{ReusableSlotCursor, SlotSearchPoll};
use crate::hashlife::node_index::{DetachedLookupPoll, DetachedPhysicalLookup};
use crate::probe_table::{PreparedLookup, PreparedVacancy, ShapeHandleCursor};

const VALIDATION_UNITS: usize = 128;

#[derive(Clone, Copy)]
struct Snapshot {
    arena_epoch: u64,
    slot_revision: u64,
    shape_epoch: u64,
    shape_revision: u64,
    node_count: usize,
    shape_count: usize,
    physical_index_revision: u64,
    shape_index_revision: u64,
}

impl Snapshot {
    fn capture(engine: &HashLifeEngine) -> Option<Self> {
        Some(Self {
            arena_epoch: engine.arena_epoch,
            slot_revision: engine.node_columns.slot_revision(),
            shape_epoch: engine.canonical_caches.shape_epoch,
            shape_revision: engine.canonical_caches.shape_reuse_revision,
            node_count: engine.node_count(),
            shape_count: engine.canonical_caches.shapes.len(),
            physical_index_revision: engine.intern.revision()?,
            shape_index_revision: engine.canonical_caches.shape_intern.revision()?,
        })
    }
    fn matches(self, engine: &HashLifeEngine) -> bool {
        engine.scheduler_active
            && self.arena_epoch == engine.arena_epoch
            && self.slot_revision == engine.node_columns.slot_revision()
            && self.shape_epoch == engine.canonical_caches.shape_epoch
            && self.shape_revision == engine.canonical_caches.shape_reuse_revision
            && self.node_count == engine.node_count()
            && self.shape_count == engine.canonical_caches.shapes.len()
            && engine.intern.revision() == Some(self.physical_index_revision)
            && engine.canonical_caches.shape_intern.revision() == Some(self.shape_index_revision)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) enum JoinPreflightPoll {
    Pending,
    Found(NodeId),
    Vacant {
        node: Option<NodeId>,
        index_slot: PreparedVacancy,
    },
    Unavailable,
    Invalidated,
}

enum Phase {
    Start,
    Physical(DetachedPhysicalLookup),
    Vacancy(ShapeHandleCursor),
    Slot {
        cursor: ReusableSlotCursor,
        index_slot: PreparedVacancy,
    },
    Done(JoinPreflightPoll),
}

/// Exclusive ownership must be held until completion or the cursor is dropped.
/// No shape, arena row or index is changed during this preflight.
pub(in crate::hashlife) struct JoinPreflight {
    key: PackedNodeKey,
    snapshot: Option<Snapshot>,
    phase: Phase,
}

impl JoinPreflight {
    pub(in crate::hashlife) fn new(key: PackedNodeKey) -> Self {
        Self {
            key,
            snapshot: None,
            phase: Phase::Start,
        }
    }

    pub(in crate::hashlife) fn poll(
        &mut self,
        engine: &HashLifeEngine,
        budget: &mut usize,
    ) -> JoinPreflightPoll {
        if *budget < VALIDATION_UNITS {
            return JoinPreflightPoll::Pending;
        }
        *budget -= VALIDATION_UNITS;
        if let Some(snapshot) = self.snapshot {
            if !snapshot.matches(engine) {
                return JoinPreflightPoll::Invalidated;
            }
        } else {
            if !engine.scheduler_active
                || self.key.children.iter().any(|child| {
                    child.index() >= engine.node_count() || engine.node_columns.is_free_slot(*child)
                })
            {
                return JoinPreflightPoll::Invalidated;
            }
            let Some(snapshot) = Snapshot::capture(engine) else {
                return JoinPreflightPoll::Unavailable;
            };
            self.snapshot = Some(snapshot);
        }
        loop {
            match &mut self.phase {
                Phase::Start => {
                    let Some(cursor) = DetachedPhysicalLookup::begin(engine, self.key) else {
                        return JoinPreflightPoll::Invalidated;
                    };
                    self.phase = Phase::Physical(cursor);
                }
                Phase::Physical(cursor) => match cursor.poll(engine, budget) {
                    DetachedLookupPoll::Pending => return JoinPreflightPoll::Pending,
                    DetachedLookupPoll::Invalidated => return JoinPreflightPoll::Invalidated,
                    DetachedLookupPoll::Complete(Some(node)) => {
                        self.phase = Phase::Done(JoinPreflightPoll::Found(node));
                    }
                    DetachedLookupPoll::Complete(None) => {
                        let Ok(cursor) =
                            engine.intern.begin_insert_slice(self.key.fingerprint(), 0)
                        else {
                            return JoinPreflightPoll::Unavailable;
                        };
                        self.phase = Phase::Vacancy(cursor);
                    }
                },
                Phase::Vacancy(cursor) => {
                    let invalid = std::cell::Cell::new(false);
                    let result = engine.intern.prepare_slot_slice(cursor, budget, |raw| {
                        let node = NodeId::try_from(raw as usize).or_invariant("node handle");
                        if node.index() >= engine.node_count() {
                            invalid.set(true);
                            return crate::hashlife::fixed_key_equality(false, 1);
                        }
                        let mut receipt =
                            engine.node_key_for_index(node).equality_receipt(&self.key);
                        receipt.primitives.word_load_64 += 5;
                        receipt
                    });
                    if invalid.get() {
                        return JoinPreflightPoll::Invalidated;
                    }
                    match result {
                        Ok(None) => return JoinPreflightPoll::Pending,
                        Ok(Some(PreparedLookup::Found(raw))) => {
                            let node = NodeId::try_from(raw as usize).or_invariant("node handle");
                            self.phase = Phase::Done(JoinPreflightPoll::Found(node));
                        }
                        Ok(Some(PreparedLookup::Vacant(index_slot))) => {
                            let minimum = self
                                .key
                                .children
                                .map(NodeId::index)
                                .into_iter()
                                .max()
                                .unwrap_or(0);
                            self.phase = Phase::Slot {
                                cursor: ReusableSlotCursor::new(minimum),
                                index_slot,
                            };
                        }
                        Err(_) => return JoinPreflightPoll::Invalidated,
                    }
                }
                Phase::Slot { cursor, index_slot } => {
                    match cursor.poll(&engine.node_columns, budget) {
                        SlotSearchPoll::Pending => return JoinPreflightPoll::Pending,
                        SlotSearchPoll::Invalidated => return JoinPreflightPoll::Invalidated,
                        SlotSearchPoll::Complete(node) => {
                            self.phase = Phase::Done(JoinPreflightPoll::Vacant {
                                node,
                                index_slot: *index_slot,
                            });
                        }
                    }
                }
                Phase::Done(result) => return *result,
            }
        }
    }
}

/// Synchronous compatibility path; an owned continuation may retain the
/// cursor instead of draining it here.
pub(super) fn existing(engine: &mut HashLifeEngine, key: PackedNodeKey) -> Option<NodeId> {
    engine.invalidate_incremental_mark_authority();
    let mut cursor = JoinPreflight::new(key);
    loop {
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        match cursor.poll(engine, &mut budget) {
            JoinPreflightPoll::Pending => {}
            JoinPreflightPoll::Found(node) => return Some(node),
            JoinPreflightPoll::Vacant { .. } | JoinPreflightPoll::Unavailable => return None,
            JoinPreflightPoll::Invalidated => {
                crate::invariant_failure!("reserved join inputs changed during preflight")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_yields_without_mutating_and_rejects_intervening_join() {
        let mut engine = HashLifeEngine::default();
        let existing = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.live_leaf,
        );
        let key = engine.node_columns.packed_key(existing);
        engine.scheduler_active = true;
        let mut cursor = JoinPreflight::new(key);
        let mut short = VALIDATION_UNITS - 1;
        assert_eq!(cursor.poll(&engine, &mut short), JoinPreflightPoll::Pending);
        assert_eq!(short, VALIDATION_UNITS - 1);
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        assert_eq!(
            cursor.poll(&engine, &mut budget),
            JoinPreflightPoll::Found(existing)
        );
        assert!(budget < crate::hashlife::gc::GC_SLICE_UNITS);

        let missing = PackedNodeKey::new(
            1,
            [
                engine.live_leaf,
                engine.live_leaf,
                engine.dead_leaf,
                engine.dead_leaf,
            ],
        );
        let rows = engine.node_count();
        let mut cursor = JoinPreflight::new(missing);
        let mut budget = VALIDATION_UNITS;
        assert_eq!(
            cursor.poll(&engine, &mut budget),
            JoinPreflightPoll::Pending
        );
        assert_eq!(engine.node_count(), rows);
        let changed = engine.join(
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
        );
        assert_ne!(changed, existing);
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        assert_eq!(
            cursor.poll(&engine, &mut budget),
            JoinPreflightPoll::Invalidated
        );
        engine.scheduler_active = false;
    }
}
