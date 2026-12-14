//! Exact positive-time interfaces for reusing completed HashLife jumps.
//!
//! A level-3 (8x8) interface retains the current two-cell border and the
//! complete next generation of the strict 6x6 interior. Every radius-one
//! neighborhood needed for those 36 next cells lies inside the 8x8 source,
//! so this signature is exact rather than probabilistic. Smaller nodes retain
//! their complete current shape. Larger interfaces are congruence tuples of
//! their four child interfaces, level, and rule. Induction over that tuple is
//! the composition proof used by the normal HashLife recurrence.
//!
//! The result table is queried only by jump operations. `step_exp == 0` means
//! one generation in HashLife, never a zero-time identity query. Structural
//! and D4 caches are always probed first. A cached result remains in the
//! behavioral canonical input frame, independently of structural D4;
//! composed packed-result metadata restores the caller's frame. Its packed level
//! records the normal one-level centered crop explicitly.

#[cfg(feature = "authoritative-d4")]
use super::CanonicalNodeRef;
use super::cache_lifecycle::clear_reclamation_table;
use super::{
    CanonicalJumpKey, CanonicalShapeId, CanonicalStructKey, HashLifeEngine, PackedSymmetryKey,
    ProbeKey, ProbeMode, ProbeTable, RequiredExt, SemanticPrefix, Symmetry, hash_words, kernels,
};
#[cfg(test)]
use super::{HashLifeStats, PackedNodeKey, SIMD_BATCH_LANES};
#[cfg(any(test, feature = "experimental-future"))]
use super::{NodeId, snapshot};

mod admission;
#[cfg(test)]
mod decision;
#[cfg(test)]
mod measurement_output;
mod orientation;
#[cfg(any(test, feature = "experimental-future"))]
mod packed_h2;
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) mod promotion;
#[cfg(test)]
mod runner;
#[cfg(any(test, feature = "experimental-future"))]
pub(crate) mod runtime;
mod ticket_key;
mod tickets;
use tickets::Tickets;
#[cfg(test)]
std::thread_local! {
    pub(in crate::hashlife) static POISON_FUTURE_ACQUISITION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(in crate::hashlife) static POISON_DEEP_KEY: std::cell::Cell<Option<CanonicalJumpKey>> = const { std::cell::Cell::new(None) };
    pub(in crate::hashlife) static DEEP_TARGET_SOLVED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(in crate::hashlife) static DEEP_TARGET_THROUGH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(in crate::hashlife) static ARM_THROUGH_DEMAND_POISON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(in crate::hashlife) static DEEP_TARGET_NORMALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

use admission::{Admission, AnalysisTicket};
use orientation::{FutureOrbit, FutureOrientation, FutureRecord};
pub(in crate::hashlife) use orientation::{KnownFutureAction, KnownFutureActionKey};

pub(in crate::hashlife) const DEFAULT_H2_EMPTY_GUARD: bool = true;

const FUTURE_PROOF_MAX_VISITS: usize = 4_096;
const FUTURE_OPTIONAL_MAX_BYTES: usize = 24 * 1024 * 1024;
const FUTURE_RETAINED_SOFT_BYTES: usize = 18 * 1024 * 1024;
const FUTURE_TRANSIENT_MAX_BYTES: usize = 8 * 1024 * 1024;
const FUTURE_MISS_SAMPLE: usize = 32;
const FUTURE_MISS_COOLDOWN: usize = 512;
const FUTURE_HASH_DOMAIN: u64 = 0x4655_5455_5245_434C;
const FUTURE_RESULT_HASH_DOMAIN: u64 = 0x4655_5455_5245_4A50;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FutureClass(u32);

impl FutureClass {
    fn from_index(index: usize) -> Option<Self> {
        u32::try_from(index).ok().map(Self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FutureRule {
    Conway,
}

impl FutureRule {
    const fn code(self) -> u64 {
        match self {
            Self::Conway => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FutureKey {
    Exact8x8 {
        rule: FutureRule,
        current_border: u64,
        next_interior: u64,
    },
    Parent {
        level: u32,
        rule: FutureRule,
        children: [FutureClass; 4],
    },
}

impl ProbeKey for FutureKey {
    fn fingerprint(&self) -> u64 {
        match *self {
            Self::Exact8x8 {
                rule,
                current_border,
                next_interior,
            } => hash_words(
                FUTURE_HASH_DOMAIN,
                [1, rule.code(), current_border, next_interior],
            ),
            Self::Parent {
                level,
                rule,
                children,
            } => hash_words(
                FUTURE_HASH_DOMAIN,
                [
                    2,
                    u64::from(level),
                    rule.code(),
                    u64::from(children[0].0),
                    u64::from(children[1].0),
                    u64::from(children[2].0),
                    u64::from(children[3].0),
                ],
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FutureResultKey {
    class: FutureClass,
    jump: PositiveJump,
    source_level: u32,
}

impl ProbeKey for FutureResultKey {
    fn fingerprint(&self) -> u64 {
        hash_words(
            FUTURE_RESULT_HASH_DOMAIN,
            [
                u64::from(self.class.0),
                u64::from(self.jump.step_exp),
                u64::from(self.source_level),
            ],
        )
    }
}

/// A strictly positive HashLife jump. Exponent zero denotes one generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PositiveJump {
    step_exp: u32,
}

impl PositiveJump {
    fn power_of_two(step_exp: u32, source_level: u32) -> Option<Self> {
        let max_exp = source_level.checked_sub(2)?;
        (step_exp <= max_exp).then_some(Self { step_exp })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FutureJumpResult {
    entry: PackedSymmetryKey,
    result_level: u32,
    registry_epoch: u64,
    estimated_scheduler_work: usize,
}

enum FutureLookup {
    Cached,
    KnownChildren,
    Admitted,
}

#[derive(Debug)]
pub(super) struct FutureState {
    #[cfg(feature = "parent-miss-kernel")]
    pub(in crate::hashlife) parent_miss_watch: Option<NodeId>,
    #[cfg(feature = "parent-miss-kernel")]
    pub(in crate::hashlife) parent_miss_probe: Option<(CanonicalJumpKey, u64)>,
    registry_epoch: u64,
    shape_epoch: u64,
    class_intern: ProbeTable<FutureKey, FutureClass>,
    class_count: usize,
    results: ProbeTable<FutureResultKey, FutureJumpResult>,
    analyzed_misses: usize,
    analysis_cooldown: usize,
    records: Vec<FutureRecord>,
    orientations: ProbeTable<CanonicalShapeId, FutureOrbit>,
    pub(in crate::hashlife) admission: Admission,
    tickets: Tickets<AnalysisTicket, 256>,
    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) experimental: runtime::ExperimentalState,
}

impl FutureState {
    /// Disjoint inline fields explicitly included in `allocated_bytes`.
    /// Requested heap allocations do not include this in-place storage.
    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) const fn accounted_inline_lower_bound() -> usize {
        std::mem::size_of::<Admission>()
            + std::mem::size_of::<Tickets<AnalysisTicket, 256>>()
            + std::mem::size_of::<runtime::ExperimentalState>()
    }

    #[inline]
    pub(in crate::hashlife) fn h2_guard_enabled(&self) -> bool {
        #[cfg(any(test, feature = "experimental-future"))]
        {
            self.experimental.h2_empty_guard
        }
        #[cfg(not(any(test, feature = "experimental-future")))]
        {
            DEFAULT_H2_EMPTY_GUARD
        }
    }

    pub(super) fn new(shape_epoch: u64) -> Self {
        Self {
            #[cfg(feature = "parent-miss-kernel")]
            parent_miss_watch: None,
            #[cfg(feature = "parent-miss-kernel")]
            parent_miss_probe: None,
            registry_epoch: 0,
            shape_epoch,
            class_intern: ProbeTable::new(ProbeMode::AppendOnly),
            class_count: 0,
            results: ProbeTable::new(ProbeMode::RebuildOnGc),
            analyzed_misses: 0,
            analysis_cooldown: 0,
            records: Vec::new(),
            orientations: ProbeTable::new(ProbeMode::RebuildOnGc),
            admission: Admission::default(),
            tickets: Tickets::new(),
            #[cfg(any(test, feature = "experimental-future"))]
            experimental: runtime::ExperimentalState::default(),
        }
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        self.class_intern.allocated_bytes()
            + self.results.allocated_bytes()
            + self.orientations.allocated_bytes()
            + self.records.capacity() * std::mem::size_of::<FutureRecord>()
            + self.admission.allocated_bytes()
            + std::mem::size_of_val(&self.tickets)
            + self.experimental_bytes()
            + self.parent_miss_capture_bytes()
    }

    fn parent_miss_capture_bytes(&self) -> usize {
        #[cfg(feature = "parent-miss-kernel")]
        {
            std::mem::size_of_val(&self.parent_miss_watch)
                + std::mem::size_of_val(&self.parent_miss_probe)
        }
        #[cfg(not(feature = "parent-miss-kernel"))]
        {
            0
        }
    }

    fn experimental_bytes(&self) -> usize {
        #[cfg(any(test, feature = "experimental-future"))]
        {
            self.experimental.allocated_bytes()
        }
        #[cfg(not(any(test, feature = "experimental-future")))]
        {
            0
        }
    }

    pub(super) fn result_len(&self) -> usize {
        self.results.len()
    }
}

#[derive(Clone, Copy, Debug)]
struct FutureProofBudget {
    visits: usize,
    exhausted: bool,
    limit: usize,
}

impl Default for FutureProofBudget {
    fn default() -> Self {
        Self {
            visits: 0,
            exhausted: false,
            limit: FUTURE_PROOF_MAX_VISITS,
        }
    }
}

impl FutureProofBudget {
    fn visit_child_slots(&mut self, count: usize) -> bool {
        let Some(total) = self.visits.checked_add(count) else {
            self.exhausted = true;
            return false;
        };
        if total > self.limit {
            self.exhausted = true;
            return false;
        }
        self.visits = total;
        true
    }
}

impl HashLifeEngine {
    fn future_shape_epoch_is_current(&self) -> bool {
        self.future_state.shape_epoch == self.canonical_caches.shape_epoch
    }

    fn reset_future_registry(&mut self, shape_epoch: u64, release_storage: bool) {
        debug_assert!(
            self.at_gc_safepoint(),
            "FutureClass registry reset requires a quiescent engine"
        );
        self.future_state.registry_epoch = self
            .future_state
            .registry_epoch
            .checked_add(1)
            .or_invariant("FutureClass registry epoch overflow");
        self.future_state.shape_epoch = shape_epoch;
        #[cfg(any(test, feature = "experimental-future"))]
        self.future_state.experimental.invalidate();
        self.stats.future.registry_resets += 1;
        self.stats.future.economics.useful_entries_lost += self.future_state.results.len();
        self.future_state.tickets.clear();
        self.future_state.analyzed_misses = 0;
        self.future_state.analysis_cooldown = 0;
        if release_storage {
            self.future_state.class_intern.release_storage();
            self.future_state.class_count = 0;
            self.future_state.results.release_storage();
            self.future_state.orientations.release_storage();
            self.future_state.records = Vec::new();
        } else {
            let slices = clear_reclamation_table(&mut self.future_state.class_intern);
            self.stats.gc.record_cache_slices(slices);
            self.future_state.class_count = 0;
            let slices = clear_reclamation_table(&mut self.future_state.results);
            self.stats.gc.record_cache_slices(slices);
            let slices = clear_reclamation_table(&mut self.future_state.orientations);
            self.stats.gc.record_cache_slices(slices);
            self.future_state.records.clear();
        }
    }

    pub(super) fn prepare_future_for_shape_rebuild(&mut self) {
        let next_shape_epoch = self
            .canonical_caches
            .shape_epoch
            .checked_add(1)
            .or_invariant("canonical shape registry epoch overflow");
        if self.future_state.shape_epoch != next_shape_epoch {
            self.reset_future_registry(next_shape_epoch, false);
        }
    }

    pub(super) fn release_future_state(&mut self) {
        self.reset_future_registry(self.canonical_caches.shape_epoch, true);
    }

    pub(super) fn clear_future_results(&mut self) {
        self.future_state.results.reset();
        #[cfg(any(test, feature = "experimental-future"))]
        self.future_state.experimental.clear_results();
        self.clear_future_tickets();
    }

    pub(super) fn clear_future_tickets(&mut self) {
        self.future_state.tickets.clear();
        #[cfg(any(test, feature = "experimental-future"))]
        self.future_state.experimental.clear_tickets();
    }

    pub(super) fn filter_future_results_to_live_nodes(&mut self) {
        let before = self.future_state.results.len();
        let columns = &self.node_columns;
        let epoch = self.future_state.registry_epoch;
        let (_, receipt, slices) = self.future_state.results.retain_observed(|_, result| {
            result.registry_epoch == epoch
                && super::gc::packed_node_is_live_for_cache(result.entry.packed, columns)
        });
        self.future_state
            .admission
            .record_probe_receipt(super::work::WorkPhase::Reclamation, receipt);
        self.stats.gc.record_cache_slices(slices);
        self.stats.future.weak_results_dropped += before - self.future_state.results.len();
        #[cfg(any(test, feature = "experimental-future"))]
        let slices = self.future_state.experimental.filter_results(|entry| {
            super::gc::packed_node_is_live_for_cache(entry.packed, columns)
        });
        #[cfg(any(test, feature = "experimental-future"))]
        self.stats.gc.record_cache_slices(slices);
    }

    fn future_optional_growth_permitted(&self, required_bytes: u128) -> bool {
        let future_bytes = self.future_state.allocated_bytes() as u128;
        if future_bytes
            .checked_add(required_bytes)
            .is_none_or(|bytes| bytes > FUTURE_OPTIONAL_MAX_BYTES as u128)
        {
            return false;
        }
        crate::hashlife::memory::wide_allocated_bytes(self.allocated_bytes())
            .checked_add(self.allocation_transient_reserved)
            .and_then(|used| used.checked_add(required_bytes))
            .is_some_and(|projected| projected <= self.allocation_hard_limit)
    }

    fn future_analysis_admitted(&mut self) -> bool {
        if self.future_state.analysis_cooldown == 0 {
            return true;
        }
        self.future_state.analysis_cooldown -= 1;
        self.stats.future.analysis_sampling_bypasses += 1;
        false
    }

    fn record_future_analysis_miss(&mut self) {
        self.future_state.analyzed_misses += 1;
        if self.future_state.analyzed_misses == FUTURE_MISS_SAMPLE {
            self.future_state.analyzed_misses = 0;
            self.future_state.analysis_cooldown = FUTURE_MISS_COOLDOWN;
            self.stats.future.analysis_cooldowns += 1;
        }
    }

    fn intern_future_key(
        &mut self,
        key: FutureKey,
        budget: &mut FutureProofBudget,
    ) -> Option<FutureClass> {
        self.stats.future.class_lookups += 1;
        let fingerprint = key.fingerprint();
        if let Some(class) = self
            .future_state
            .class_intern
            .get_with_fingerprint(&key, fingerprint)
        {
            self.stats.future.class_hits += 1;
            return Some(class);
        }
        self.stats.future.class_misses += 1;
        let prefix_work = match key {
            FutureKey::Exact8x8 { .. } => 84,
            FutureKey::Parent { .. } => 4,
        };
        if !budget.visit_child_slots(prefix_work) {
            return None;
        }
        let class = FutureClass::from_index(self.future_state.class_count)?;
        let next_class_count = self.future_state.class_count.checked_add(1)?;
        let table_bytes = self
            .future_state
            .class_intern
            .reservation_bytes_for_insert_with_fingerprint(&key, fingerprint)
            .ok()?;
        let record_growth =
            if self.future_state.records.len() == self.future_state.records.capacity() {
                self.future_state.records.len().max(64)
            } else {
                0
            };
        let record_bytes = if record_growth != 0 {
            // Vec replacement may coexist with the old allocation. The ledger
            // already includes old capacity; reserve the full new allocation.
            (self.future_state.records.len().checked_add(record_growth)? as u128)
                .checked_mul(std::mem::size_of::<FutureRecord>() as u128)?
        } else {
            0
        };
        if self.future_state.allocated_bytes() >= FUTURE_RETAINED_SOFT_BYTES
            || !self.future_optional_growth_permitted(table_bytes.checked_add(record_bytes)?)
        {
            return None;
        }
        if record_bytes != 0 {
            self.future_state
                .records
                .try_reserve_exact(record_growth)
                .ok()?;
        }
        let record = self.future_record(key)?;
        if self
            .future_state
            .class_intern
            .try_insert_with_fingerprint(key, fingerprint, class)
            .is_err()
        {
            return None;
        }
        self.future_state.class_count = next_class_count;
        self.future_state.records.push(record);
        self.stats.future.classes_interned += 1;
        Some(class)
    }

    fn canonical_shape_bits_8x8(
        &self,
        shape: CanonicalShapeId,
        budget: &mut FutureProofBudget,
    ) -> Option<u64> {
        self.canonical_caches.shapes.get(shape.index())?;
        let root = self.oriented_shape_key(shape);
        if root.level != 3 || !budget.visit_child_slots(4) {
            return None;
        }
        let mut bits = 0_u64;
        for (quadrant_4x4, shape_4x4) in root.children.into_iter().enumerate() {
            self.canonical_caches.shapes.get(shape_4x4.index())?;
            let node_4x4 = self.oriented_shape_key(shape_4x4);
            if node_4x4.level != 2 || !budget.visit_child_slots(4) {
                return None;
            }
            for (quadrant_2x2, shape_2x2) in node_4x4.children.into_iter().enumerate() {
                self.canonical_caches.shapes.get(shape_2x2.index())?;
                let node_2x2 = self.oriented_shape_key(shape_2x2);
                if node_2x2.level != 1 || !budget.visit_child_slots(4) {
                    return None;
                }
                for (leaf_index, leaf) in node_2x2.children.into_iter().enumerate() {
                    if leaf == CanonicalShapeId::LIVE {
                        let x = (quadrant_4x4 % 2) * 4 + (quadrant_2x2 % 2) * 2 + leaf_index % 2;
                        let y = (quadrant_4x4 / 2) * 4 + (quadrant_2x2 / 2) * 2 + leaf_index / 2;
                        bits |= 1_u64 << (y * 8 + x);
                    }
                }
            }
        }
        Some(bits)
    }

    pub(in crate::hashlife) fn lookup_future_jump_result_with_admission(
        &mut self,
        key: CanonicalJumpKey,
        admit: bool,
    ) -> Option<PackedSymmetryKey> {
        #[cfg(test)]
        POISON_FUTURE_ACQUISITION.with(|poison| {
            assert!(
                !poison.get() || key.structural.level != 4 || key.step_exp != 1,
                "eligible future acquisition was poisoned"
            );
        });
        #[cfg(test)]
        POISON_DEEP_KEY.with(|poison| {
            assert_ne!(
                poison.get(),
                Some(key),
                "deep future acquisition was poisoned"
            )
        });
        let policy = if admit {
            FutureLookup::Admitted
        } else {
            FutureLookup::Cached
        };
        self.lookup_future_jump_result(key, policy)
    }

    fn lookup_future_jump_result(
        &mut self,
        key: CanonicalJumpKey,
        policy: FutureLookup,
    ) -> Option<PackedSymmetryKey> {
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.structural_only() {
            return None;
        }
        self.stats.future.result_lookups += 1;
        if self.allocation_failed() {
            self.stats.future.result_bypasses += 1;
            return None;
        }
        if key.structural.level < 3 {
            // Exact classes below 8x8 cannot add reuse beyond the structural
            // cache that was already probed.
            self.stats.future.ineligible_lookups += 1;
            return None;
        }
        let Some(jump) = PositiveJump::power_of_two(key.step_exp, key.structural.level) else {
            self.stats.future.result_bypasses += 1;
            return None;
        };
        let sampling_before = self.stats.future.analysis_sampling_bypasses;
        let orientation = match policy {
            FutureLookup::Cached => self.resolved_future_orientation(key),
            FutureLookup::KnownChildren => self.admitted_future_orientation(key, false),
            FutureLookup::Admitted => self.admitted_future_orientation(key, true),
        };
        let Some(orientation) = orientation else {
            if self.stats.future.analysis_sampling_bypasses == sampling_before {
                self.stats.future.result_bypasses += 1;
            }
            return None;
        };
        self.retain_future_ticket(key, orientation);
        let result_key = FutureResultKey {
            class: orientation.class,
            jump,
            source_level: key.structural.level,
        };
        let Some(result) = self.future_state.results.get(&result_key) else {
            self.stats.future.result_misses += 1;
            self.record_future_analysis_miss();
            return None;
        };
        if result.registry_epoch != self.future_state.registry_epoch
            || result.result_level.checked_add(1) != Some(key.structural.level)
        {
            self.stats.future.result_bypasses += 1;
            return None;
        }
        self.future_state.analyzed_misses = 0;
        self.future_state.admission.productive(key);
        self.stats.future.result_hits += 1;
        self.mark_future_candidate_hit(key, result.estimated_scheduler_work);
        // The packed entry stays unchanged: compose the two input frames into
        // its interpretation rather than rotating any structural DAG here.
        Some(PackedSymmetryKey {
            packed: result.entry.packed,
            symmetry: orientation.to_canonical.then(result.entry.symmetry),
        })
    }

    pub(in crate::hashlife) fn publish_future_jump_entry(
        &mut self,
        key: CanonicalJumpKey,
        entry: PackedSymmetryKey,
    ) {
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.structural_only() {
            return;
        }
        if self.allocation_failed() || !self.future_shape_epoch_is_current() {
            self.stats.future.publication_bypasses += 1;
            return;
        }
        if key.structural.level < 3 {
            self.stats.future.ineligible_publications += 1;
            return;
        }
        let Some(result_level) = key.structural.level.checked_sub(1) else {
            return;
        };
        let Some(jump) = PositiveJump::power_of_two(key.step_exp, key.structural.level) else {
            self.stats.future.publication_bypasses += 1;
            return;
        };
        if entry.packed.level != result_level {
            self.stats.future.publication_bypasses += 1;
            return;
        }
        let ticket = self.take_future_ticket(key);
        if ticket.is_some() {
            self.stats.future.economics.ticket_publications += 1;
        }
        let estimated_scheduler_work = ticket.map_or(0, |ticket| {
            self.stats
                .scheduler
                .scheduler_tasks
                .saturating_sub(ticket.scheduler_start)
        });
        let Some(orientation) = ticket
            .map(|ticket| ticket.orientation)
            .or_else(|| self.resolved_future_orientation(key))
        else {
            self.stats.future.economics.publication_without_analysis += 1;
            self.stats.future.publication_bypasses += 1;
            return;
        };
        let result_key = FutureResultKey {
            class: orientation.class,
            jump,
            source_level: key.structural.level,
        };
        let value = FutureJumpResult {
            entry: PackedSymmetryKey {
                packed: entry.packed,
                symmetry: orientation.from_canonical.then(entry.symmetry),
            },
            result_level,
            registry_epoch: self.future_state.registry_epoch,
            estimated_scheduler_work,
        };
        let fingerprint = result_key.fingerprint();
        let Ok(bytes) = self
            .future_state
            .results
            .reservation_bytes_for_insert_with_fingerprint(&result_key, fingerprint)
        else {
            self.stats.future.publication_bypasses += 1;
            return;
        };
        if !self.future_optional_growth_permitted(bytes)
            || self
                .future_state
                .results
                .try_insert_with_fingerprint(result_key, fingerprint, value)
                .is_err()
        {
            self.stats.future.publication_bypasses += 1;
            return;
        }
        self.stats.future.result_publications += 1;
    }
}

fn exact_8x8_signature(current: u64) -> (u64, u64) {
    const BORDER_MASK: u64 = 0xFFFF_C3C3_C3C3_FFFF;
    let next_8x8 = crate::life::evolve_center_chunk_bitwise(&crate::memo::ChunkNeighborhood([
        0, 0, 0, 0, current, 0, 0, 0, 0,
    ]));
    let mut next_interior = 0_u64;
    for row in 0..6 {
        let packed_row = (next_8x8 >> ((row + 1) * 8 + 1)) & 0x3F;
        next_interior |= packed_row << (row * 6);
    }
    (current & BORDER_MASK, next_interior)
}

#[cfg(test)]
mod tests;
