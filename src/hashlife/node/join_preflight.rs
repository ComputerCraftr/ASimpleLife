//! Bounded, mutation-free prerequisite for an exclusive parent join.
use super::{HashLifeEngine, NodeId, PackedNodeKey, ProbeKey, RequiredExt};
use crate::hashlife::arena::{ReusableSlotCursor, SlotSearchPoll};
use crate::hashlife::{CanonicalNodeRef, CanonicalStructKey};
use crate::probe_table::{PreparedLookup, PreparedVacancy, ShapeHandleCursor};

/// One per reserved engine, allocated before pressure and reset on every tick.
/// The slot is empty while the stream is polling, with capacity still charged.
#[derive(Default)]
pub(in crate::hashlife) struct JoinWorkspace {
    pub(in crate::hashlife) nibbles: [Option<NodeId>; 16],
    pub(in crate::hashlife) empty_levels: [Option<NodeId>; 14],
    pub(in crate::hashlife) join: Option<ReservedJoin>,
}

impl std::fmt::Debug for JoinWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JoinWorkspace")
            .field("pending", &self.join.is_some())
            .finish_non_exhaustive()
    }
}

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
        examined: usize,
    },
    Unavailable,
    Invalidated,
}

enum Phase {
    Start,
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
                    let Ok(cursor) = engine.intern.begin_insert_slice(self.key.fingerprint(), 0)
                    else {
                        return JoinPreflightPoll::Unavailable;
                    };
                    self.phase = Phase::Vacancy(cursor);
                }
                Phase::Vacancy(cursor) => {
                    let invalid = std::cell::Cell::new(false);
                    let result = engine.intern.prepare_slot_slice(cursor, budget, |raw| {
                        let node = NodeId::try_from(raw as usize).or_invariant("node handle");
                        if node.index() >= engine.node_count()
                            || engine.node_columns.is_free_slot(node)
                        {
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
                                examined: cursor.examined(),
                            });
                        }
                    }
                }
                Phase::Done(result) => return *result,
            }
        }
    }
}

/// An exclusive, resumable physical lookup and free-slot search. Final shape
/// acquisition still uses the ordinary synchronous implementation.
pub(in crate::hashlife) struct ReservedJoin {
    key: PackedNodeKey,
    cursor: JoinPreflight,
    #[cfg(not(feature = "authoritative-d4"))]
    shape: Option<crate::hashlife::canonical::shape_preflight::ShapePreflight>,
    #[cfg(not(feature = "authoritative-d4"))]
    shape_result: Option<crate::hashlife::canonical::shape_preflight::ShapePreflightPoll>,
}

impl ReservedJoin {
    pub(in crate::hashlife) fn new(engine: &mut HashLifeEngine, children: [NodeId; 4]) -> Self {
        engine.invalidate_incremental_mark_authority();
        let key = PackedNodeKey::new(engine.node_columns.level(children[0]) + 1, children);
        Self {
            key,
            cursor: JoinPreflight::new(key),
            #[cfg(not(feature = "authoritative-d4"))]
            shape: None,
            #[cfg(not(feature = "authoritative-d4"))]
            shape_result: None,
        }
    }

    pub(in crate::hashlife) fn poll(
        &mut self,
        engine: &mut HashLifeEngine,
        budget: &mut usize,
    ) -> Option<NodeId> {
        match self.cursor.poll(engine, budget) {
            JoinPreflightPoll::Pending => None,
            JoinPreflightPoll::Found(node) => Some(node),
            JoinPreflightPoll::Vacant {
                node,
                index_slot,
                examined,
            } => {
                #[cfg(not(feature = "authoritative-d4"))]
                let identity = {
                    use crate::hashlife::canonical::shape_preflight::{
                        ShapePreflight, ShapePreflightPoll,
                    };
                    if self.shape.is_none() {
                        let refs = self
                            .key
                            .children
                            .map(|child| engine.node_columns.identity_ref(child));
                        let key = engine.canonical_parent_key(self.key.level, refs);
                        self.shape = Some(ShapePreflight::new(engine, key));
                    }
                    if self.shape_result.is_none() {
                        match self
                            .shape
                            .as_mut()
                            .or_invariant("shape preflight")
                            .poll(engine, budget)
                        {
                            ShapePreflightPoll::Pending => return None,
                            ShapePreflightPoll::Invalidated => {
                                crate::invariant_failure!("shape preflight invalidated")
                            }
                            result => self.shape_result = Some(result),
                        }
                    }
                    match self.shape_result.or_invariant("shape result") {
                        ShapePreflightPoll::Found(shape) => Some(shape),
                        _ => None,
                    }
                };
                #[cfg(feature = "authoritative-d4")]
                let identity = None;
                #[cfg(not(feature = "authoritative-d4"))]
                let prepared_shape = match self.shape_result {
                    Some(
                        crate::hashlife::canonical::shape_preflight::ShapePreflightPoll::Vacant(
                            slot,
                        ),
                    ) => Some((self.shape.as_ref().or_invariant("shape cursor").key(), slot)),
                    _ => None,
                };
                #[cfg(feature = "authoritative-d4")]
                let prepared_shape = None;
                // The D4 owner and growth fallbacks remain synchronous; this
                // reservation does not bound their work.
                if *budget < 256 {
                    return None;
                }
                *budget -= 256;
                engine.record_reusable_slot_search(examined);
                Some(
                    engine
                        .intern_preselected_parent(
                            self.key,
                            node,
                            index_slot,
                            identity,
                            prepared_shape,
                        )
                        .unwrap_or_else(|| engine.intern_parent(self.key)),
                )
            }
            JoinPreflightPoll::Unavailable => {
                if *budget < 256 {
                    return None;
                }
                *budget -= 256;
                Some(engine.intern_parent(self.key))
            }
            JoinPreflightPoll::Invalidated => {
                crate::invariant_failure!("reserved join inputs changed during preflight")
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
            JoinPreflightPoll::Vacant {
                node,
                index_slot,
                examined,
            } => {
                engine.record_reusable_slot_search(examined);
                return engine.intern_preselected_parent(key, node, index_slot, None, None);
            }
            JoinPreflightPoll::Unavailable => return None,
            JoinPreflightPoll::Invalidated => {
                crate::invariant_failure!("reserved join inputs changed during preflight")
            }
        }
    }
}

impl HashLifeEngine {
    fn intern_preselected_parent(
        &mut self,
        key: PackedNodeKey,
        reusable: Option<NodeId>,
        index_slot: PreparedVacancy,
        known_identity: Option<CanonicalNodeRef>,
        prepared_shape: Option<(CanonicalStructKey, PreparedVacancy)>,
    ) -> Option<NodeId> {
        if self.intern.reservation_bytes(1).ok()? != 0
            || !self.intern.prepared_is_current(index_slot)
        {
            return None;
        }
        // Only the already-reserved case reaches direct publication. Growth
        // and rehash use the existing exact synchronous fallback.
        let append_shape = usize::from(self.canonical_caches.free_shape_count == 0);
        if self
            .canonical_caches
            .shapes
            .len()
            .checked_add(append_shape)?
            > self.canonical_caches.shapes.capacity()
            || self
                .canonical_caches
                .shapes
                .len()
                .checked_add(append_shape)?
                > self.id_capacity.canonical_count
            || self
                .canonical_caches
                .shape_intern
                .reservation_bytes(1)
                .ok()?
                != 0
            || self
                .node_columns
                .growth_reservation_bytes_for(usize::from(reusable.is_none()))
                != 0
            || (reusable.is_none()
                && self.node_count().checked_add(1)? > self.id_capacity.node_count)
        {
            return None;
        }
        let arena_epoch = self.arena_epoch;
        let slot_revision = self.node_columns.slot_revision();
        let node_count = self.node_count();
        let population = crate::hashlife::PopulationStat::sum(
            key.children
                .map(|child| self.node_columns.population_stat(child)),
        );
        if !self.prepare_mandatory_node_growth_inner(1, reusable.is_some()) {
            return Some(self.dead_leaf);
        }
        #[cfg(not(feature = "authoritative-d4"))]
        let identity = if let Some(shape) = known_identity {
            shape
        } else if let Some((shape_key, vacancy)) = prepared_shape {
            match self.publish_prepared_shape(shape_key, vacancy) {
                Some(shape) => shape,
                None => return None,
            }
        } else {
            self.build_node_identity_ref(key.level, key.children, population.value())
        };
        #[cfg(feature = "authoritative-d4")]
        let identity = {
            let _ = prepared_shape;
            known_identity.unwrap_or_else(|| {
                self.build_node_identity_ref(key.level, key.children, population.value())
            })
        };
        if self.allocation_failed() {
            return Some(self.dead_leaf);
        }
        if self.arena_epoch != arena_epoch
            || self.node_columns.slot_revision() != slot_revision
            || self.node_count() != node_count
            || !self.intern.prepared_is_current(index_slot)
        {
            return None;
        }
        let node =
            self.push_node_with_identity(key.level, population, key.children, identity, reusable);
        self.intern
            .commit_prepared(
                index_slot,
                u32::try_from(node.index()).or_invariant("node handle"),
            )
            .or_invariant("prepared physical index vacancy changed");
        Some(node)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        HashLifeEngine, JoinPreflight, JoinPreflightPoll, PackedNodeKey, RequiredExt, ReservedJoin,
        VALIDATION_UNITS,
    };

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
    #[test]
    fn vacant_preflight_resumes_and_publishes_one_exact_node() {
        let mut engine = HashLifeEngine {
            scheduler_active: true,
            ..HashLifeEngine::default()
        };
        let key = PackedNodeKey::new(
            1,
            [
                engine.live_leaf,
                engine.dead_leaf,
                engine.live_leaf,
                engine.dead_leaf,
            ],
        );
        let before = engine.node_count();
        let mut cursor = JoinPreflight::new(key);
        let mut tiny = VALIDATION_UNITS;
        assert_eq!(cursor.poll(&engine, &mut tiny), JoinPreflightPoll::Pending);
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        assert!(matches!(
            cursor.poll(&engine, &mut budget),
            JoinPreflightPoll::Vacant { .. }
        ));
        assert_eq!(engine.node_count(), before);
        let node = engine.join(
            key.children[0],
            key.children[1],
            key.children[2],
            key.children[3],
        );
        assert_eq!(engine.node_columns.packed_key(node), key);
        assert_eq!(engine.node_count(), before + 1);
        assert_eq!(
            engine.join(
                key.children[0],
                key.children[1],
                key.children[2],
                key.children[3]
            ),
            node
        );
        assert_eq!(engine.node_count(), before + 1);
        engine.scheduler_active = false;
    }
    #[test]
    fn reserved_join_keeps_its_cursor_across_short_polls() {
        let mut engine = HashLifeEngine::default();
        let children = [
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
        ];
        engine.scheduler_active = true;
        let before = engine.node_count();
        let mut task = ReservedJoin::new(&mut engine, children);
        let mut short = VALIDATION_UNITS;
        assert_eq!(task.poll(&mut engine, &mut short), None);
        assert_eq!(engine.node_count(), before);
        let mut result = None;
        for _ in 0..16 {
            let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
            if let Some(node) = task.poll(&mut engine, &mut budget) {
                result = Some(node);
                break;
            }
        }
        let node = result.or_invariant("join made progress");
        assert_eq!(
            engine.node_columns.packed_key(node),
            PackedNodeKey::new(1, children)
        );
        assert_eq!(
            engine.join(children[0], children[1], children[2], children[3]),
            node
        );
        engine.scheduler_active = false;
    }
}
