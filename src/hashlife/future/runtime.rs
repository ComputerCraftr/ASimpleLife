//! Experimental result reuse. No runtime policy can enable this in default builds.
#[cfg(test)]
use super::SIMD_BATCH_LANES;
use super::ticket_key::{TicketJumpKey, TicketShapeKey};
use super::{
    Admission, CanonicalJumpKey, CanonicalShapeId, CanonicalStructKey, DEFAULT_H2_EMPTY_GUARD,
    FUTURE_OPTIONAL_MAX_BYTES, FUTURE_RETAINED_SOFT_BYTES, FUTURE_TRANSIENT_MAX_BYTES, FutureClass,
    FutureProofBudget, FutureState, HashLifeEngine, KnownFutureAction, KnownFutureActionKey,
    NodeId, PackedSymmetryKey, PositiveJump, ProbeKey, ProbeMode, ProbeTable, Symmetry, Tickets,
    hash_words, kernels, packed_h2,
};
use crate::hashlife::HashLifeSession;
use crate::hashlife::work::{PrimitiveWorkV1, WorkPhase};
use serde::{Deserialize, Serialize};

mod h1;
mod h2;
mod registry;
mod workloads;

pub use workloads::measure_request_json;
#[cfg(feature = "future-memory-audit")]
pub use workloads::{
    ALLOCATION_AUDIT_PHASE_COUNT, AllocationAuditCheckpoint, AllocationAuditPeaks,
    AllocationAuditPhaseBytes, measure_request_json_with_allocation_bound,
};

const RESULT_SLOTS: usize = 128;
#[cfg(test)]
pub(crate) const FIXTURES: &[&str] = &[
    "block",
    "glider",
    "interface-pair",
    "dense-border-pair",
    "live-residual-pair",
];

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExecutionProfile {
    StructuralOnly,
    #[default]
    Interface8,
    #[serde(rename = "packed-h1", alias = "candidate")]
    Candidate,
    #[serde(rename = "packed-h2", alias = "candidate-h2")]
    CandidateH2,
    #[serde(rename = "packed-parent-h1", alias = "composed-parent-h1")]
    ComposedParentH1,
    #[serde(rename = "packed-parent-h2", alias = "composed-parent-h2")]
    ComposedParentH2,
}

impl ExecutionProfile {
    #[cfg(feature = "experimental-future")]
    pub fn from_name(name: &str) -> Result<Self, String> {
        serde_json::from_value(serde_json::Value::String(name.to_owned()))
            .map_err(|error| error.to_string())
    }

    fn candidate_geometry(self) -> Option<(u32, u32)> {
        match self {
            Self::Candidate => Some((3, 1)),
            Self::CandidateH2 => Some((3, 2)),
            Self::ComposedParentH1 => Some((4, 1)),
            Self::ComposedParentH2 => Some((4, 2)),
            Self::StructuralOnly | Self::Interface8 => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CandidateTrace {
    digest: u64,
    events: u64,
    exhausted: bool,
}

impl CandidateTrace {
    fn record(&mut self, key: CanonicalJumpKey, outcome: u8) {
        let Some(events) = self.events.checked_add(1) else {
            self.exhausted = true;
            return;
        };
        self.events = events;
        self.digest = crate::hashing::hash_words(
            self.digest,
            [
                key.structural.fingerprint(),
                u64::from(key.structural.level),
                u64::from(key.step_exp),
                u64::from(outcome),
            ],
        );
    }
}

use registry::{ClassRecord, ClassSignature, Frame, Registry};

const MAX_LANES: usize = 8;
// Includes extraction, the lane circuit, eight D4 representatives and bounded
// class probing. This admission charge is independent of the chosen ISA.
const H1_CREDIT: usize = 1_280;

#[derive(Clone, Copy, Debug)]
struct CandidateTicket {
    key: TicketJumpKey,
    frame: Frame,
    adapting: bool,
}

#[cfg(any(test, feature = "experimental-future"))]
#[derive(Debug)]
pub(in crate::hashlife) struct ConstraintSeparatorOptions {
    pub(in crate::hashlife) enabled: bool,
    pub(in crate::hashlife) miter_fullcrop: bool,
    pub(in crate::hashlife) miter_parent: bool,
    pub(in crate::hashlife) faq_marked: bool,
    pub(in crate::hashlife) monge_marked: bool,
    pub(in crate::hashlife) read_limit: usize,
    pub(in crate::hashlife) through_sector: bool,
    pub(in crate::hashlife) deep_memo:
        Option<crate::hashlife::scheduler::packed_parent::deep_constraint::Memo>,
    pub(in crate::hashlife) faq_memo:
        Option<crate::hashlife::scheduler::packed_parent::faq_four_tick::Memo>,
}

#[cfg(any(test, feature = "experimental-future"))]
impl Default for ConstraintSeparatorOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            miter_fullcrop: false,
            miter_parent: false,
            faq_marked: false,
            monge_marked: false,
            read_limit: usize::MAX,
            through_sector: false,
            deep_memo: None,
            faq_memo: None,
        }
    }
}

#[derive(Debug)]
pub(in crate::hashlife) struct ExperimentalState {
    pub(in crate::hashlife) profile: ExecutionProfile,
    pub(in crate::hashlife) exact_parent_join_h1: bool,
    pub(in crate::hashlife) exact_separator_join: bool,
    pub(in crate::hashlife) exact_separator_candidate: bool,
    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) constraint_separator: ConstraintSeparatorOptions,
    pub(in crate::hashlife) exact_warm_hit: bool,
    pub(in crate::hashlife) h2_empty_guard: bool,
    pub(in crate::hashlife) direct_canonical_probe: bool,
    pub(in crate::hashlife) exhaustive_orientations: bool,
    registry: Registry,
    tickets: Tickets<CandidateTicket, RESULT_SLOTS>,
    inputs: [Option<(TicketShapeKey, Frame)>; RESULT_SLOTS],
    last_leaf: Option<[CanonicalShapeId; 4]>,
    pub(super) hits: usize,
    pub(super) unavailable: usize,
    operations: usize,
    merges: usize,
    peak_bytes: usize,
    native_lanes: usize,
    portable_lanes: usize,
    scalar_lanes: usize,
    candidate_limit: usize,
    trace: CandidateTrace,
}

impl Default for ExperimentalState {
    fn default() -> Self {
        Self {
            profile: ExecutionProfile::Interface8,
            exact_parent_join_h1: crate::hashlife::scheduler::DEFAULT_EXACT_JOINS.1,
            exact_separator_join: crate::hashlife::scheduler::DEFAULT_EXACT_JOINS.0,
            exact_separator_candidate: false,
            #[cfg(any(test, feature = "experimental-future"))]
            constraint_separator: ConstraintSeparatorOptions::default(),
            exact_warm_hit: false,
            h2_empty_guard: DEFAULT_H2_EMPTY_GUARD,
            direct_canonical_probe: false,
            exhaustive_orientations: false,
            registry: Registry::default(),
            tickets: Tickets::new(),
            inputs: [None; RESULT_SLOTS],
            last_leaf: None,
            hits: 0,
            unavailable: 0,
            operations: 0,
            merges: 0,
            peak_bytes: 0,
            native_lanes: 0,
            portable_lanes: 0,
            scalar_lanes: 0,
            candidate_limit: FUTURE_OPTIONAL_MAX_BYTES,
            trace: CandidateTrace::default(),
        }
    }
}

impl ExperimentalState {
    pub(super) fn allocated_bytes(&self) -> usize {
        let topology = self.profile.candidate_geometry().map_or(0, |(_, horizon)| {
            if horizon == 2 {
                packed_h2::bounds().topology_bytes
            } else {
                0
            }
        });
        std::mem::size_of::<Self>() + self.registry.allocated_bytes() + topology
    }

    pub(super) fn structural_only(&self) -> bool {
        self.profile == ExecutionProfile::StructuralOnly
    }

    pub(in crate::hashlife) fn invalidate(&mut self) {
        self.clear_tickets();
        self.inputs.fill(None);
        self.last_leaf = None;
        self.registry = Registry::default();
        #[cfg(any(test, feature = "experimental-future"))]
        {
            self.constraint_separator.faq_memo = None;
        }
    }

    pub(super) fn clear_results(&mut self) {
        self.filter_results(|_| false);
        self.clear_tickets();
    }

    pub(super) fn clear_tickets(&mut self) {
        self.tickets.clear();
    }

    pub(super) fn filter_results(
        &mut self,
        mut live: impl FnMut(PackedSymmetryKey) -> bool,
    ) -> crate::probe_table::SliceReport {
        const RECORDS_PER_SLICE: usize = crate::hashlife::gc::GC_SLICE_UNITS / 3;
        let mut report = crate::probe_table::SliceReport::default();
        for (slice, records) in self
            .registry
            .records
            .chunks_mut(RECORDS_PER_SLICE)
            .enumerate()
        {
            if slice != 0 {
                std::thread::yield_now();
            }
            let started = std::time::Instant::now();
            let units = records.len() * 3;
            for record in records {
                for slot in &mut record.results {
                    if slot.is_some_and(|result| !live(result)) {
                        *slot = None;
                    }
                }
            }
            report.observe(units, started.elapsed().as_nanos());
        }
        report
    }

    fn input_slot(&self, key: CanonicalStructKey) -> Option<(usize, Option<Frame>)> {
        let home = usize::from(key.fingerprint().to_le_bytes()[0]) % RESULT_SLOTS;
        let lookup = TicketShapeKey::from(key);
        for offset in 0..RESULT_SLOTS {
            let slot = (home + offset) % RESULT_SLOTS;
            match self.inputs[slot] {
                Some((stored, frame)) if stored == lookup => return Some((slot, Some(frame))),
                None => return Some((slot, None)),
                _ => {}
            }
        }
        None
    }
}

fn ticket_slot(key: CanonicalJumpKey) -> usize {
    usize::from(key.fingerprint().to_le_bytes()[0]) % RESULT_SLOTS
}

impl HashLifeEngine {
    pub(in crate::hashlife) fn packed_future_discovery_enabled(&self) -> bool {
        self.future_state
            .experimental
            .profile
            .candidate_geometry()
            .is_some()
    }

    pub(in crate::hashlife) fn packed_future_supports(&self, key: CanonicalJumpKey) -> bool {
        self.future_state
            .experimental
            .profile
            .candidate_geometry()
            .is_some_and(|(level, horizon)| {
                (3..=level).contains(&key.structural.level) && (horizon == 1 || key.step_exp != 0)
            })
    }

    pub(in crate::hashlife) fn known_packed_action(
        &self,
        key: CanonicalJumpKey,
    ) -> Option<KnownFutureAction> {
        use super::orientation::FutureActionContract;

        if !self.future_shape_epoch_is_current()
            || !self.packed_future_supports(key)
            || self.allocation_failed()
        {
            return None;
        }
        PositiveJump::power_of_two(key.step_exp, key.structural.level)?;
        let state = &self.future_state.experimental;
        let contract = match state.profile {
            ExecutionProfile::Candidate => FutureActionContract::PackedH1,
            ExecutionProfile::CandidateH2 => FutureActionContract::PackedH2,
            ExecutionProfile::ComposedParentH1 => FutureActionContract::PackedParentH1,
            ExecutionProfile::ComposedParentH2 => FutureActionContract::PackedParentH2,
            _ => return None,
        };
        let ticket = state.tickets[ticket_slot(key)]
            .filter(|ticket| ticket.key == key.into() && !ticket.adapting)?;
        Some(KnownFutureAction {
            key: KnownFutureActionKey {
                contract,
                class: ticket.frame.id,
                level: key.structural.level,
                step_exp: key.step_exp,
                symmetry_admitted: key.symmetry_admitted,
                registry_epoch: self.future_state.registry_epoch,
                shape_epoch: self.future_state.shape_epoch,
            },
            to_canonical: ticket.frame.to_canonical,
            from_canonical: ticket.frame.to_canonical.inverse(),
        })
    }

    pub(in crate::hashlife) fn lookup_parametric_jump_result(
        &mut self,
        key: CanonicalJumpKey,
    ) -> Option<PackedSymmetryKey> {
        let mut values = [None];
        self.probe_packed_discovery_batch(&[key], &mut values);
        values[0]
    }

    pub(in crate::hashlife) fn probe_packed_discovery_batch(
        &mut self,
        keys: &[CanonicalJumpKey],
        results: &mut [Option<PackedSymmetryKey>],
    ) {
        debug_assert_eq!(keys.len(), results.len());
        let enabled = self.packed_future_discovery_enabled();
        self.future_state.admission.record_phase_work(
            WorkPhase::AdmissionProbing,
            PrimitiveWorkV1 {
                logical_compare: 1,
                ..PrimitiveWorkV1::default()
            },
        );
        if !enabled || self.allocation_failed() || !self.future_shape_epoch_is_current() {
            return;
        }
        for (keys, results) in keys.chunks(MAX_LANES).zip(results.chunks_mut(MAX_LANES)) {
            self.probe_packed_chunk(keys, results);
        }
    }

    fn probe_packed_chunk(
        &mut self,
        keys: &[CanonicalJumpKey],
        results: &mut [Option<PackedSymmetryKey>],
    ) {
        let Some((level, horizon)) = self.future_state.experimental.profile.candidate_geometry()
        else {
            return;
        };
        let mut pending = [None; MAX_LANES];
        let mut tiles = [0; MAX_LANES];
        let mut count = 0;
        for (lane, (&key, result)) in keys.iter().zip(results.iter_mut()).enumerate() {
            if !matches!(key.structural.level, 3 | 4)
                || key.structural.level > level
                || (horizon == 2 && key.step_exp == 0)
                || PositiveJump::power_of_two(key.step_exp, key.structural.level).is_none()
            {
                continue;
            }
            if keys[..lane].contains(&key) {
                continue;
            }
            let Some((_, frame)) = self.future_state.experimental.input_slot(key.structural) else {
                continue;
            };
            if let Some(frame) = frame {
                *result = self.packed_result(key, frame, level);
                continue;
            }
            let retained = self.future_state.allocated_bytes();
            if retained >= FUTURE_RETAINED_SOFT_BYTES
                || self.future_state.experimental.registry.allocated_bytes()
                    >= self.future_state.experimental.candidate_limit
            {
                self.note_packed_unavailable(key);
                continue;
            }
            if key.structural.level == 4 {
                if let Some(frame) = self.resolve_packed_parent(key, horizon) {
                    *result = self.packed_result(key, frame, level);
                } else {
                    self.note_packed_unavailable(key);
                }
                continue;
            }
            let neighboring = self
                .future_state
                .experimental
                .last_leaf
                .is_some_and(|children| {
                    children
                        .iter()
                        .zip(key.structural.children)
                        .filter(|(a, b)| **a == *b)
                        .count()
                        >= 3
                });
            if !self.future_state.admission.admit(key, neighboring) {
                continue;
            }
            if horizon == 2 {
                if let Some(frame) = self.resolve_packed_h2(key) {
                    *result = self.packed_result(key, frame, level);
                } else {
                    self.note_packed_unavailable(key);
                }
                continue;
            }
            if !self.debit_packed(key, H1_CREDIT) {
                self.note_packed_unavailable(key);
                continue;
            }
            let Some(shape) = self.lookup_owned_shape(key.structural) else {
                continue;
            };
            let Some(bits) =
                self.canonical_shape_bits_8x8(shape, &mut FutureProofBudget::default())
            else {
                continue;
            };
            pending[count] = Some(lane);
            tiles[count] = bits;
            count += 1;
        }
        if count == 0 {
            return;
        }
        let (signatures, work) = kernels::KernelSet::selected().future_h1(&tiles, count);
        self.future_state
            .admission
            .record_phase_work(WorkPhase::DerivationComposition, work.primitive_work);
        let state = &mut self.future_state.experimental;
        state.native_lanes += work.native_avx2_lanes + work.native_neon_lanes;
        state.portable_lanes += work.portable_vector_lanes;
        state.scalar_lanes += work.scalar_lanes;
        for (pending, signature) in pending.into_iter().zip(signatures).take(count) {
            let Some(lane) = pending else { continue };
            let key = keys[lane];
            let (signature, to_canonical, stabilizer) =
                registry::canonical_h1(h1::words(signature));
            let signature = ClassSignature::H1(signature);
            if let Some(frame) =
                self.publish_packed_class(key, signature, to_canonical, stabilizer, None)
            {
                results[lane] = self.packed_result(key, frame, level);
            } else {
                self.note_packed_unavailable(key);
            }
        }
    }

    fn debit_packed(&mut self, key: CanonicalJumpKey, bound: usize) -> bool {
        let admission = &mut self.future_state.admission;
        if admission.available() < bound {
            return false;
        }
        // The bounded charge is admission debt, not a WorkCostV1 receipt.
        admission.finish_charged(key, bound as u128, 0, false);
        self.future_state.experimental.operations += bound;
        true
    }

    fn note_packed_unavailable(&mut self, key: CanonicalJumpKey) {
        let state = &mut self.future_state.experimental;
        state.unavailable += 1;
        state.trace.record(key, 2);
    }

    fn packed_child_frame(&self, child: CanonicalShapeId) -> Option<Frame> {
        let state = &self.future_state.experimental;
        let owner = self.canonical_caches.shapes.get(child.index())?;
        // A jump recorded in the representative chart must first undo
        // this child's placement inside the parent.
        #[cfg(feature = "authoritative-d4")]
        if child.frame() != Symmetry::Identity {
            if let Some((_, Some(cached))) = state.input_slot(owner.key) {
                return Some(Frame {
                    id: cached.id,
                    to_canonical: child.frame().inverse().then(cached.to_canonical),
                });
            }
            return state.input_slot(self.oriented_shape_key(child))?.1;
        }
        state.input_slot(owner.key)?.1
    }

    fn resolve_packed_parent(&mut self, key: CanonicalJumpKey, horizon: u32) -> Option<Frame> {
        let mut children = [Frame {
            id: FutureClass(0),
            to_canonical: Symmetry::Identity,
        }; 4];
        for (child, frame) in key.structural.children.into_iter().zip(&mut children) {
            *frame = self.packed_child_frame(child)?;
        }
        let bound = if horizon == 1 {
            H1_CREDIT * 2
        } else {
            h2::parent_credit()?
        };
        if !self.future_state.admission.admit(key, true) {
            return None;
        }
        self.with_transient_allocation_scope(|engine| {
            if horizon == 2
                && !engine
                    .reserve_optional_transient_bytes(packed_h2::bounds().scratch_bytes as u128)
            {
                return None;
            }
            if !engine.debit_packed(key, bound) {
                return None;
            }
            let (children, to_canonical, stabilizer) = engine
                .future_state
                .experimental
                .registry
                .canonical_parent(children)?;
            engine.publish_packed_class(
                key,
                ClassSignature::Parent(children),
                to_canonical,
                stabilizer,
                None,
            )
        })
    }

    fn publish_packed_class(
        &mut self,
        key: CanonicalJumpKey,
        signature: ClassSignature,
        to_canonical: Symmetry,
        stabilizer: u8,
        candidate_h2: Option<packed_h2::PackedH2>,
    ) -> Option<Frame> {
        let (input_slot, existing) = self.future_state.experimental.input_slot(key.structural)?;
        if let Some(frame) = existing {
            return Some(frame);
        }
        let fingerprint = signature.fingerprint();
        let registry = &self.future_state.experimental.registry;
        let head = registry
            .index
            .get_with_fingerprint(&fingerprint, fingerprint);
        let (id, merged) = if let Some(id) =
            registry.find(head, signature, stabilizer, candidate_h2.as_ref())?
        {
            (id, true)
        } else {
            let id = FutureClass::from_index(registry.records.len())?;
            let grow_by = if registry.records.len() == registry.records.capacity() {
                registry.records.len().clamp(4, 32)
            } else {
                0
            };
            let vector_bytes = if grow_by == 0 {
                0
            } else {
                (registry.records.len().checked_add(grow_by)? as u128)
                    .checked_mul(std::mem::size_of::<ClassRecord>() as u128)?
            };
            let index_bytes = registry
                .index
                .reservation_bytes_for_insert_with_fingerprint(&fingerprint, fingerprint)
                .ok()?;
            let grow_h2 = if candidate_h2.is_some() && registry.h2.len() == registry.h2.capacity() {
                registry.h2.len().clamp(2, 8)
            } else {
                0
            };
            let h2_bytes = if grow_h2 != 0 {
                (registry.h2.len().checked_add(grow_h2)? as u128)
                    .checked_mul(std::mem::size_of::<packed_h2::PackedH2>() as u128)?
            } else {
                0
            };
            let requested = vector_bytes
                .checked_add(index_bytes)?
                .checked_add(h2_bytes)?;
            if (registry.allocated_bytes() as u128).checked_add(requested)?
                > self.future_state.experimental.candidate_limit as u128
                || !self.future_optional_growth_permitted(requested)
            {
                return None;
            }
            if index_bytes != 0 {
                let allowance = self.future_state.admission.available().min(8_192);
                let (reserved, receipt) = self
                    .future_state
                    .experimental
                    .registry
                    .index
                    .try_reserve_metered_bounded(1, allowance as u128);
                self.future_state
                    .admission
                    .record_probe_receipt(WorkPhase::DerivationComposition, receipt);
                let work = PrimitiveWorkV1::from(receipt.primitives).checked_total()?;
                self.future_state
                    .admission
                    .finish_charged(key, work, 0, reserved.is_err());
                reserved.ok()?;
            }
            let registry = &mut self.future_state.experimental.registry;
            let admission = &mut self.future_state.admission;
            let records = packed_replacement(&registry.records, grow_by, admission)?;
            let payloads = packed_replacement(&registry.h2, grow_h2, admission)?;
            registry
                .index
                .try_insert_with_fingerprint(fingerprint, fingerprint, id)
                .ok()?;
            install_packed_replacement(&mut registry.records, records, admission);
            install_packed_replacement(&mut registry.h2, payloads, admission);
            if let Some(payload) = candidate_h2 {
                registry.h2.push(payload);
            }
            registry.records.push(ClassRecord {
                signature,
                stabilizer,
                next: head,
                results: [None; 3],
            });
            self.sample_allocation_lifetime();
            (id, false)
        };
        let state = &mut self.future_state.experimental;
        let frame = Frame { id, to_canonical };
        state.inputs[input_slot] = Some((key.structural.into(), frame));
        state.merges += usize::from(merged);
        state.peak_bytes = state.peak_bytes.max(state.registry.allocated_bytes());
        if key.structural.level == 3 {
            state.last_leaf = Some(key.structural.children);
        }
        Some(frame)
    }

    fn packed_result(
        &mut self,
        key: CanonicalJumpKey,
        frame: Frame,
        result_level: u32,
    ) -> Option<PackedSymmetryKey> {
        let state = &mut self.future_state.experimental;
        if key.structural.level != result_level {
            return None;
        }
        let record = state.registry.record(frame.id)?;
        let exponent = usize::try_from(key.step_exp).ok()?;
        let result = record.results.get(exponent).copied().flatten();
        state.tickets[ticket_slot(key)] = Some(CandidateTicket {
            key: key.into(),
            frame,
            adapting: result.is_some(),
        });
        state.trace.record(key, u8::from(result.is_some()));
        result.map(|result| PackedSymmetryKey {
            packed: result.packed,
            symmetry: frame.to_canonical.then(result.symmetry),
        })
    }

    pub(in crate::hashlife) fn finish_parametric_adapter(
        &mut self,
        key: CanonicalJumpKey,
        succeeded: bool,
    ) {
        if !self.packed_future_discovery_enabled() {
            return;
        }
        let state = &mut self.future_state.experimental;
        let ticket = &mut state.tickets[ticket_slot(key)];
        if ticket.is_some_and(|ticket| ticket.key == key.into() && ticket.adapting) {
            *ticket = None;
            if succeeded {
                state.hits += 1;
                state.trace.record(key, 3);
            } else {
                state.unavailable += 1;
                state.trace.record(key, 4);
            }
            self.future_state.admission.record_phase_work(
                WorkPhase::Adaptation,
                PrimitiveWorkV1 {
                    init_word: 1,
                    logical_compare: 2,
                    ..PrimitiveWorkV1::default()
                },
            );
        }
    }

    pub(in crate::hashlife) fn record_packed_alias_completion(&mut self, key: CanonicalJumpKey) {
        let state = &mut self.future_state.experimental;
        state.hits += 1;
        state.trace.record(key, 5);
    }

    pub(in crate::hashlife) fn publish_parametric_jump_entry(
        &mut self,
        key: CanonicalJumpKey,
        entry: PackedSymmetryKey,
    ) {
        if !self.packed_future_discovery_enabled()
            || self.allocation_failed()
            || !self.future_shape_epoch_is_current()
            || entry.packed.level.checked_add(1) != Some(key.structural.level)
        {
            return;
        }
        let state = &mut self.future_state.experimental;
        let slot = &mut state.tickets[ticket_slot(key)];
        let Some(ticket) = slot.filter(|ticket| ticket.key == key.into() && !ticket.adapting)
        else {
            return;
        };
        *slot = None;
        let Ok(exponent) = usize::try_from(key.step_exp) else {
            return;
        };
        if let Some(record) = state.registry.record_mut(ticket.frame.id)
            && let Some(result) = record.results.get_mut(exponent)
        {
            result.get_or_insert(PackedSymmetryKey {
                packed: entry.packed,
                symmetry: ticket.frame.to_canonical.inverse().then(entry.symmetry),
            });
        }
    }
}

fn packed_replacement<T>(
    values: &[T],
    additional: usize,
    admission: &mut Admission,
) -> Option<Option<Vec<T>>> {
    if additional == 0 {
        return Some(None);
    }
    let capacity = values.len().checked_add(additional)?;
    let mut replacement = Vec::new();
    let result = replacement.try_reserve_exact(capacity);
    let bytes = (replacement.capacity() as u128) * (std::mem::size_of::<T>() as u128);
    admission.record_phase_allocation(WorkPhase::DerivationComposition, 1, bytes);
    result.ok()?;
    (replacement.capacity() == capacity).then_some(Some(replacement))
}

fn install_packed_replacement<T>(
    values: &mut Vec<T>,
    replacement: Option<Vec<T>>,
    admission: &mut Admission,
) {
    if let Some(mut replacement) = replacement {
        debug_assert!(replacement.capacity() >= values.len());
        let bytes = (values.len() as u128) * (std::mem::size_of::<T>() as u128);
        replacement.append(values);
        *values = replacement;
        admission.record_phase_work(
            WorkPhase::DerivationComposition,
            PrimitiveWorkV1 {
                copy_word: bytes.div_ceil(8),
                ..PrimitiveWorkV1::default()
            },
        );
    }
}

mod measurement;
#[cfg(test)]
pub use measurement::MemoryEvidence;
pub(in crate::hashlife) use measurement::report;
#[cfg(test)]
pub(in crate::hashlife) use measurement::tile_node;
pub use measurement::{Measurement, measure};
#[cfg(test)]
#[path = "runtime/tests.rs"]
mod tests;
