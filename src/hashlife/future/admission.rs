//! Constant-space admission hints. Nothing in this module proves equivalence.
use super::ticket_key::TicketJumpKey;
use super::{
    CanonicalJumpKey, FUTURE_PROOF_MAX_VISITS, FUTURE_RETAINED_SOFT_BYTES, FutureLookup,
    FutureOrientation, FutureProofBudget, HashLifeEngine, KnownFutureAction, KnownFutureActionKey,
    PackedSymmetryKey, PositiveJump, ProbeKey,
};
#[cfg(test)]
use super::{HashLifeStats, SIMD_BATCH_LANES, kernels};

const BOOTSTRAP: u128 = 4_096;
const SAMPLE_MASK: usize = 255;

#[doc = "source-policy: checked-narrowing-boundary"]
fn diagnostic_work_units(charged_work: u128) -> usize {
    usize::try_from(charged_work).unwrap_or(usize::MAX)
}

#[derive(Clone, Copy, Debug, Default)]
struct Frequency {
    fingerprint: u64,
    occurrences: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct Bucket {
    attempts: usize,
    failures: u8,
    cost: usize,
    benefit: usize,
    observations: usize,
}

#[derive(Debug)]
pub(in crate::hashlife) struct Admission {
    frequencies: [Frequency; 256],
    buckets: [Bucket; 64],
    earned: u128,
    spent: u128,
    ordinary_seen: u128,
    ordinary_remainder: u128,
    credit_invalid: bool,
    ordinary_work: crate::hashlife::work::OrdinaryWorkLedger,
    phase_owner: crate::hashlife::work::WorkPhaseOwner,
}

impl Default for Admission {
    fn default() -> Self {
        Self {
            frequencies: [Frequency::default(); 256],
            buckets: [Bucket::default(); 64],
            earned: BOOTSTRAP,
            spent: 0,
            ordinary_seen: 0,
            ordinary_remainder: 0,
            credit_invalid: false,
            ordinary_work: crate::hashlife::work::OrdinaryWorkLedger::default(),
            phase_owner: crate::hashlife::work::WorkPhaseOwner::default(),
        }
    }
}

impl Admission {
    pub(super) const fn allocated_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + crate::hashlife::work::PHASE_OWNER_ALLOCATED_BYTES
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife::future) fn is_pristine(&self) -> bool {
        self.earned == BOOTSTRAP
            && self.spent == 0
            && self.ordinary_seen == 0
            && self.ordinary_remainder == 0
            && !self.credit_invalid
            && self.frequencies.iter().all(|entry| entry.occurrences == 0)
            && self.buckets.iter().all(|bucket| bucket.attempts == 0)
    }

    fn bucket(key: CanonicalJumpKey) -> usize {
        let level = usize::try_from(key.structural.level).unwrap_or(usize::MAX);
        let exponent = usize::try_from(key.step_exp).unwrap_or(usize::MAX);
        level.min(7) * 8 + exponent.min(7)
    }

    /// Records a caller-supplied scalar-equivalent receipt. Only ordinary execution
    /// contributes to the monotonic admission-credit counter.
    pub(in crate::hashlife) fn record_phase_work(
        &mut self,
        phase: crate::hashlife::work::WorkPhase,
        work: crate::hashlife::work::PrimitiveWorkV1,
    ) {
        let phase = self.phase_owner.effective(phase);
        self.ordinary_work.record(phase, work);
    }

    pub(in crate::hashlife) fn work_phase_scope(
        &self,
        phase: crate::hashlife::work::WorkPhase,
    ) -> crate::hashlife::work::WorkPhaseScope {
        self.phase_owner.scope(phase)
    }

    /// Records allocation evidence without minting admission credit.
    pub(in crate::hashlife) fn record_phase_allocation(
        &mut self,
        phase: crate::hashlife::work::WorkPhase,
        allocations: u128,
        bytes: u128,
    ) {
        let phase = self.phase_owner.effective(phase);
        self.ordinary_work
            .record_allocation(phase, allocations, bytes);
    }

    /// Consumes a table-local receipt. Full-key confirmation count and equality
    /// completeness is propagated to the ledger; declared primitive work and
    /// actual allocator calls enter WorkCostV1 even for incomplete receipts.
    pub(in crate::hashlife) fn record_probe_receipt(
        &mut self,
        phase: crate::hashlife::work::WorkPhase,
        receipt: crate::probe_table::ProbeWorkReceipt,
    ) {
        if !receipt.key_equality_complete || receipt.overflowed {
            let effective = self.phase_owner.effective(phase);
            self.ordinary_work.mark_incomplete(effective);
        }
        let primitives = if receipt.overflowed {
            crate::hashlife::work::PrimitiveWorkV1 {
                logical_scalar_arithmetic: u128::MAX,
                logical_boolean: u128::MAX,
                ..crate::hashlife::work::PrimitiveWorkV1::default()
            }
        } else {
            receipt.primitives.into()
        };
        self.record_phase_work(phase, primitives);
        self.record_phase_allocation(phase, receipt.allocator_calls, receipt.allocated_bytes);
    }

    pub(in crate::hashlife) const fn work_checkpoint(&self) -> Option<u128> {
        self.ordinary_work.checkpoint()
    }

    pub(in crate::hashlife) const fn work_since(&self, checkpoint: Option<u128>) -> Option<u128> {
        self.ordinary_work.since(checkpoint)
    }

    /// Audit builds return detailed phase evidence. Timing builds return an
    /// explicitly incomplete zero snapshot and retain only compact counters.
    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn work_snapshot(
        &self,
    ) -> crate::hashlife::future::promotion::WorkCostSnapshotV1 {
        self.ordinary_work.snapshot()
    }

    pub(super) fn available(&mut self) -> usize {
        let mut work = crate::hashlife::work::PrimitiveWorkV1::default();
        work.logical_compare += 1;
        let ordinary_charged = self.ordinary_work.charged();
        let Some(ordinary_charged) = ordinary_charged else {
            self.credit_invalid = true;
            work.word_store_64 += 1;
            self.record_phase_work(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
            return 0;
        };
        work.logical_boolean += 1;
        let invalid = if self.credit_invalid {
            true
        } else {
            work.logical_compare += 1;
            ordinary_charged < self.ordinary_seen
        };
        if invalid {
            self.credit_invalid = true;
            work.word_store_64 += 1;
            self.record_phase_work(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
            return 0;
        }
        work.logical_scalar_arithmetic += 1;
        let new_work = ordinary_charged - self.ordinary_seen;
        self.ordinary_seen = ordinary_charged;
        work.word_store_64 += 1;
        work.logical_scalar_arithmetic += 1;
        work.logical_compare += 1;
        let Some(total) = self.ordinary_remainder.checked_add(new_work) else {
            self.credit_invalid = true;
            work.word_store_64 += 1;
            self.record_phase_work(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
            return 0;
        };
        work.logical_scalar_arithmetic += 2;
        work.logical_compare += 1;
        let Some(earned) = self.earned.checked_add(total / 64) else {
            self.credit_invalid = true;
            work.word_store_64 += 1;
            self.record_phase_work(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
            return 0;
        };
        self.earned = earned;
        self.ordinary_remainder = total % 64;
        work.logical_scalar_arithmetic += 2;
        work.logical_compare += 1;
        work.word_store_64 += 2;
        let available =
            usize::try_from(self.earned.saturating_sub(self.spent)).unwrap_or(usize::MAX);
        self.record_phase_work(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
        available
    }

    pub(super) fn admit(&mut self, key: CanonicalJumpKey, ready_children: bool) -> bool {
        let mut work = crate::hashlife::work::PrimitiveWorkV1 {
            // StructuralFingerprint::probe_hash hashes two 64-bit words.
            logical_scalar_arithmetic: 7,
            logical_boolean: 5,
            word_load_64: 2,
            init_word: 1,
            ..crate::hashlife::work::PrimitiveWorkV1::default()
        };
        let fingerprint = key.structural.fingerprint();
        let slot = usize::from(fingerprint.to_le_bytes()[0]);
        let entry = &mut self.frequencies[slot];
        work.logical_compare += 1;
        if entry.fingerprint == fingerprint {
            work.logical_scalar_arithmetic += 1;
            entry.occurrences = entry.occurrences.saturating_add(1);
        } else {
            *entry = Frequency {
                fingerprint,
                occurrences: 1,
            };
        }
        work.logical_compare += 1;
        let repeated = entry.occurrences >= 2;
        work.logical_compare += 2;
        work.logical_scalar_arithmetic += 2;
        let bucket = &mut self.buckets[Self::bucket(key)];
        work.logical_boolean += 1;
        work.logical_compare += 1;
        let sample = bucket.attempts & SAMPLE_MASK == 0;
        work.logical_scalar_arithmetic += 1;
        bucket.attempts = bucket.attempts.saturating_add(1);
        work.logical_compare += 1;
        work.logical_boolean += 1;
        let productive = if bucket.observations < 32 {
            true
        } else {
            work.logical_compare += 1;
            bucket.benefit > bucket.cost
        };
        work.logical_boolean += 1;
        let admitted = if sample {
            true
        } else {
            work.logical_compare += 1;
            work.logical_boolean += 1;
            let healthy = bucket.failures < 2 && productive;
            work.logical_boolean += 1;
            if healthy {
                work.logical_boolean += 1;
                repeated || ready_children
            } else {
                false
            }
        };
        self.record_phase_work(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
        admitted
    }

    pub(super) fn finish_charged(
        &mut self,
        key: CanonicalJumpKey,
        charged_work: u128,
        diagnostic_visits: usize,
        exhausted: bool,
    ) {
        let Some(spent) = self.spent.checked_add(charged_work) else {
            self.credit_invalid = true;
            return;
        };
        self.spent = spent;
        let work = diagnostic_work_units(charged_work);
        let bucket = &mut self.buckets[Self::bucket(key)];
        bucket.cost = bucket.cost.saturating_add(work);
        bucket.observations = bucket.observations.saturating_add(1);
        let _ = diagnostic_visits;
        if exhausted {
            let bucket = &mut self.buckets[Self::bucket(key)];
            bucket.failures = bucket.failures.saturating_add(1);
        }
    }

    pub(super) fn productive(&mut self, key: CanonicalJumpKey) {
        self.buckets[Self::bucket(key)].failures = 0;
    }

    pub(super) fn retained(&mut self, key: CanonicalJumpKey, bytes: usize) {
        let bucket = &mut self.buckets[Self::bucket(key)];
        bucket.cost = bucket.cost.saturating_add(bytes.div_ceil(64));
    }

    pub(super) fn served(
        &mut self,
        key: CanonicalJumpKey,
        adapter_work: usize,
        estimated_saved: usize,
    ) {
        let bucket = &mut self.buckets[Self::bucket(key)];
        bucket.cost = bucket.cost.saturating_add(adapter_work);
        bucket.benefit = bucket.benefit.saturating_add(estimated_saved);
        bucket.observations = bucket.observations.saturating_add(1);
        if bucket.observations >= 256 {
            bucket.cost /= 2;
            bucket.benefit /= 2;
            bucket.observations /= 2;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct AnalysisTicket {
    pub(super) key: TicketJumpKey,
    pub(super) orientation: FutureOrientation,
    pub(super) epoch: u64,
    pub(super) scheduler_start: usize,
    pub(super) hit_estimate: usize,
}

impl HashLifeEngine {
    pub(super) fn resolved_future_orientation(
        &mut self,
        key: CanonicalJumpKey,
    ) -> Option<FutureOrientation> {
        if !self.future_shape_epoch_is_current() {
            return None;
        }
        let slot = usize::from(key.fingerprint().to_le_bytes()[0]);
        if let Some(ticket) = self.future_state.tickets[slot]
            && ticket.key == key.into()
            && ticket.epoch == self.future_state.registry_epoch
        {
            self.stats.future.economics.orientation_hits += 1;
            return Some(ticket.orientation);
        }
        let (shape, shape_receipt) = self.find_canonical_shape_metered(&key.structural);
        self.future_state.admission.record_probe_receipt(
            crate::hashlife::work::WorkPhase::AdmissionProbing,
            shape_receipt,
        );
        #[cfg(feature = "authoritative-d4")]
        let shape = shape.or_else(|| self.lookup_owned_shape(key.structural));
        let shape = shape?;
        let (orbit, orientation_receipt) = self.future_state.orientations.get_metered(&shape);
        self.future_state.admission.record_probe_receipt(
            crate::hashlife::work::WorkPhase::AdmissionProbing,
            orientation_receipt,
        );
        let orbit = orbit?;
        self.stats.future.economics.orientation_hits += 1;
        Some(orbit.orientation)
    }

    pub(super) fn admitted_future_orientation(
        &mut self,
        key: CanonicalJumpKey,
        resolve_descendants: bool,
    ) -> Option<FutureOrientation> {
        if !self.future_shape_epoch_is_current() {
            return None;
        }
        if let Some(orientation) = self.resolved_future_orientation(key) {
            return Some(orientation);
        }
        let ready = key.structural.level > 3
            && key
                .structural
                .children
                .iter()
                .all(|child| self.future_state.orientations.get(child).is_some());
        if !ready && !resolve_descendants {
            return None;
        }
        if self.future_state.allocated_bytes() >= FUTURE_RETAINED_SOFT_BYTES {
            self.stats.future.economics.admission_bypasses += 1;
            return None;
        }
        let credits = self.future_state.admission.available();
        if credits == 0 {
            self.stats.future.economics.credit_bypasses += 1;
            return None;
        }
        if !self.future_state.admission.admit(key, ready) || !self.future_analysis_admitted() {
            self.stats.future.economics.admission_bypasses += 1;
            return None;
        }
        let mut budget = FutureProofBudget {
            limit: credits.min(FUTURE_PROOF_MAX_VISITS),
            ..FutureProofBudget::default()
        };
        let retained_before = self.future_state.allocated_bytes();
        let work_before = self.future_state.admission.work_checkpoint();
        let orbit = if ready {
            self.future_orbit_from_known_children(key.structural, &mut budget)
        } else {
            let shape = self.lookup_owned_shape(key.structural)?;
            self.future_orbit_for_shape(shape, &mut budget)
        };
        let retained = self
            .future_state
            .allocated_bytes()
            .saturating_sub(retained_before);
        self.future_state.admission.retained(key, retained);
        self.stats.future.economics.analysis_retained_bytes += retained;
        let measured_work = self
            .future_state
            .admission
            .work_since(work_before)
            .unwrap_or(u128::MAX);
        let charged_work = measured_work.max(budget.visits as u128);
        self.future_state.admission.finish_charged(
            key,
            charged_work,
            budget.visits,
            budget.exhausted,
        );
        self.stats.future.economics.analysis_work += budget.visits;
        self.stats.future.proof_visits += budget.visits;
        if budget.exhausted {
            self.stats.future.proof_budget_bypasses += 1;
        }
        orbit.map(|orbit| orbit.orientation)
    }

    /// Scheduler admission never resolves missing descendants. Cached parent
    /// orbits are cheap; a new shallow orbit requires all four child orbits.
    pub(in crate::hashlife) fn known_future_action(
        &mut self,
        key: CanonicalJumpKey,
    ) -> Option<KnownFutureAction> {
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.structural_only() {
            return None;
        }
        if self.allocation_failed()
            || self.future_state.class_count == 0
            || !self.future_shape_epoch_is_current()
            || key.structural.level < 3
            || PositiveJump::power_of_two(key.step_exp, key.structural.level).is_none()
        {
            return None;
        }
        let orientation = self.admitted_future_orientation(key, false)?;
        Some(KnownFutureAction {
            key: KnownFutureActionKey {
                contract: super::orientation::FutureActionContract::Interface8,
                class: orientation.class,
                level: key.structural.level,
                step_exp: key.step_exp,
                symmetry_admitted: key.symmetry_admitted,
                registry_epoch: self.future_state.registry_epoch,
                shape_epoch: self.future_state.shape_epoch,
            },
            to_canonical: orientation.to_canonical,
            from_canonical: orientation.from_canonical,
        })
    }

    /// Probe completed results using cached or shallowly composed classes.
    pub(in crate::hashlife) fn lookup_known_future_jump_result(
        &mut self,
        key: CanonicalJumpKey,
    ) -> Option<PackedSymmetryKey> {
        if self.future_state.results.len() == 0 {
            return None;
        }
        self.lookup_future_jump_result(key, FutureLookup::KnownChildren)
    }

    pub(super) fn retain_future_ticket(
        &mut self,
        key: CanonicalJumpKey,
        orientation: FutureOrientation,
    ) {
        let index = usize::from(key.fingerprint().to_le_bytes()[0]);
        if self.future_state.tickets[index].is_some_and(|ticket| {
            ticket.key == key.into() && ticket.epoch == self.future_state.registry_epoch
        }) {
            return;
        }
        self.future_state.tickets[index] = Some(AnalysisTicket {
            key: key.into(),
            orientation,
            epoch: self.future_state.registry_epoch,
            scheduler_start: self.stats.scheduler.scheduler_tasks,
            hit_estimate: 0,
        });
    }

    pub(super) fn take_future_ticket(&mut self, key: CanonicalJumpKey) -> Option<AnalysisTicket> {
        let index = usize::from(key.fingerprint().to_le_bytes()[0]);
        let ticket = self.future_state.tickets[index]?;
        if ticket.key != key.into() || ticket.epoch != self.future_state.registry_epoch {
            return None;
        }
        self.future_state.tickets[index] = None;
        Some(ticket)
    }

    pub(super) fn mark_future_candidate_hit(&mut self, key: CanonicalJumpKey, estimate: usize) {
        let index = usize::from(key.fingerprint().to_le_bytes()[0]);
        if let Some(ticket) = &mut self.future_state.tickets[index]
            && ticket.key == key.into()
            && ticket.epoch == self.future_state.registry_epoch
        {
            ticket.hit_estimate = estimate;
        }
    }

    pub(in crate::hashlife) fn finish_future_adapter(
        &mut self,
        key: CanonicalJumpKey,
        work: usize,
        success: bool,
    ) {
        let estimate = self
            .take_future_ticket(key)
            .filter(|_| success)
            .map_or(0, |ticket| ticket.hit_estimate);
        self.future_state.admission.served(key, work, estimate);
        self.stats.future.economics.estimated_scheduler_work_avoided += estimate;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Admission, BOOTSTRAP, CanonicalJumpKey, HashLifeEngine, HashLifeStats, SIMD_BATCH_LANES,
        kernels,
    };
    use crate::hashlife::future::promotion::WorkPhaseV1;

    #[test]
    fn incomplete_probe_receipt_preserves_admission_and_checkpoint() {
        let mut admission = Admission::default();
        let mut complete = Admission::default();
        let checkpoint = admission.work_checkpoint();
        let receipt = crate::probe_table::ProbeWorkReceipt {
            primitives: crate::probe_table::ProbePrimitiveReceipt {
                logical_compare: 64,
                ..Default::default()
            },
            ..Default::default()
        };
        complete.record_probe_receipt(crate::hashlife::work::WorkPhase::OrdinaryExecution, receipt);
        admission.record_probe_receipt(
            crate::hashlife::work::WorkPhase::OrdinaryExecution,
            crate::probe_table::ProbeWorkReceipt {
                key_equality_complete: false,
                ..receipt
            },
        );
        assert_eq!(admission.available(), complete.available());
        admission.record_probe_receipt(
            crate::hashlife::work::WorkPhase::Reclamation,
            crate::probe_table::ProbeWorkReceipt {
                key_equality_complete: false,
                ..receipt
            },
        );
        assert!(admission.work_since(checkpoint).is_some());
        assert!(!admission.work_snapshot().is_complete());
    }

    #[test]
    fn credits_are_earned_only_by_charged_ordinary_work() {
        let mut admission = Admission::default();
        let key = CanonicalJumpKey::empty();
        assert_eq!(admission.available(), BOOTSTRAP as usize);
        admission.finish_charged(key, BOOTSTRAP, BOOTSTRAP as usize, true);
        admission.record_phase_work(
            crate::hashlife::work::WorkPhase::OrdinaryExecution,
            crate::hashlife::work::PrimitiveWorkV1 {
                logical_boolean: 63,
                ..crate::hashlife::work::PrimitiveWorkV1::default()
            },
        );
        assert_eq!(admission.available(), 0);
        admission.record_phase_work(
            crate::hashlife::work::WorkPhase::OrdinaryExecution,
            crate::hashlife::work::PrimitiveWorkV1 {
                logical_boolean: 1,
                ..crate::hashlife::work::PrimitiveWorkV1::default()
            },
        );
        assert_eq!(admission.available(), 1);
        assert_eq!(admission.available(), 1);
        admission.record_phase_work(
            crate::hashlife::work::WorkPhase::OrdinaryExecution,
            crate::hashlife::work::PrimitiveWorkV1 {
                logical_boolean: 64,
                ..crate::hashlife::work::PrimitiveWorkV1::default()
            },
        );
        assert_eq!(admission.available(), 2);
    }

    #[test]
    fn exhausted_buckets_only_resample_even_for_repeated_shapes() {
        let mut admission = Admission::default();
        let key = CanonicalJumpKey::empty();
        admission.finish_charged(key, 0, 0, true);
        admission.finish_charged(key, 0, 0, true);
        for index in 0..1024 {
            assert_eq!(admission.admit(key, true), index % 256 == 0);
        }
    }

    #[test]
    fn no_new_kernel_charge_earns_no_credit() {
        let mut admission = Admission::default();
        let key = CanonicalJumpKey::empty();
        admission.finish_charged(key, BOOTSTRAP, BOOTSTRAP as usize, true);
        assert_eq!(admission.available(), 0);
        assert_eq!(admission.available(), 0);
    }

    #[test]
    fn admission_controller_records_only_supplemental_work() {
        let mut admission = Admission::default();
        let work_before = admission.work_snapshot();

        let _ = admission.available();
        let _ = admission.admit(CanonicalJumpKey::empty(), true);

        let work_after = admission.work_snapshot();
        assert_eq!(
            work_after.phase(WorkPhaseV1::OrdinaryExecution),
            work_before.phase(WorkPhaseV1::OrdinaryExecution)
        );
        let after = work_after
            .phase(WorkPhaseV1::AdmissionProbing)
            .scalar_equivalent_total();
        let before = work_before
            .phase(WorkPhaseV1::AdmissionProbing)
            .scalar_equivalent_total();
        assert!(matches!((after, before), (Ok(after), Ok(before)) if after > before));
    }

    #[test]
    fn stats_reset_does_not_change_cumulative_credits() {
        let mut engine = HashLifeEngine::default();
        engine.future_state.admission.finish_charged(
            CanonicalJumpKey::empty(),
            BOOTSTRAP,
            BOOTSTRAP as usize,
            true,
        );
        let boards = [0_u16; SIMD_BATCH_LANES];
        let work_before = engine
            .future_state
            .admission
            .work_snapshot()
            .phase(WorkPhaseV1::OrdinaryExecution)
            .primitives;
        let (_, accounting) = kernels::KernelSet::selected().base_transition(&boards, 1);
        engine.record_kernel_accounting(accounting);
        let snapshot = engine.future_state.admission.work_snapshot();
        let work_after = snapshot.phase(WorkPhaseV1::OrdinaryExecution).primitives;
        assert_eq!(
            crate::hashlife::future::promotion::cost::PrimitiveCostV1 {
                logical_scalar_arithmetic: work_after.logical_scalar_arithmetic
                    - work_before.logical_scalar_arithmetic,
                logical_boolean: work_after.logical_boolean - work_before.logical_boolean,
                logical_compare: work_after.logical_compare - work_before.logical_compare,
                word_load_64: work_after.word_load_64 - work_before.word_load_64,
                word_store_64: work_after.word_store_64 - work_before.word_store_64,
                control_byte_compare: work_after.control_byte_compare
                    - work_before.control_byte_compare,
                init_word: work_after.init_word - work_before.init_word,
                copy_word: work_after.copy_word - work_before.copy_word,
            },
            crate::hashlife::future::promotion::cost::PrimitiveCostV1 {
                logical_scalar_arithmetic: 36,
                logical_boolean: 48,
                logical_compare: 44,
                ..crate::hashlife::future::promotion::cost::PrimitiveCostV1::default()
            }
        );
        assert!(!snapshot.is_complete());
        let before = engine.future_state.admission.available();
        engine.stats = HashLifeStats::default();
        assert_eq!(engine.future_state.admission.available(), before);
    }

    #[test]
    fn cumulative_overflow_fails_closed() {
        let mut engine = HashLifeEngine::default();
        engine.future_state.admission.record_phase_work(
            crate::hashlife::work::WorkPhase::OrdinaryExecution,
            crate::hashlife::work::PrimitiveWorkV1 {
                logical_scalar_arithmetic: u128::MAX,
                logical_boolean: u128::MAX,
                ..crate::hashlife::work::PrimitiveWorkV1::default()
            },
        );
        assert_eq!(engine.future_state.admission.available(), 0);
    }
}
