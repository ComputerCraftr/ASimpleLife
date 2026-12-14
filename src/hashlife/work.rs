//! Monotonic primitive-work accounting used by runtime admission.

#[cfg(any(test, feature = "experimental-future"))]
use super::future::promotion::WorkCostV1;
#[cfg(any(test, feature = "future-work-audit"))]
use super::future::promotion::WorkPhaseV1;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

#[repr(C)]
struct ArcPhaseAllocationLayout {
    strong: AtomicUsize,
    weak: AtomicUsize,
    value: AtomicU8,
}

pub(in crate::hashlife) const PHASE_OWNER_ALLOCATED_BYTES: usize =
    std::mem::size_of::<ArcPhaseAllocationLayout>();

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) enum WorkPhase {
    OrdinaryExecution,
    AdmissionProbing,
    DerivationComposition,
    D4Canonicalization,
    Adaptation,
    Reclamation,
}

impl WorkPhase {
    const fn code(self) -> u8 {
        self as u8
    }

    const fn from_code(code: u8) -> Self {
        match code {
            1 => Self::AdmissionProbing,
            2 => Self::DerivationComposition,
            3 => Self::D4Canonicalization,
            4 => Self::Adaptation,
            5 => Self::Reclamation,
            _ => Self::OrdinaryExecution,
        }
    }
}

#[derive(Debug)]
pub(in crate::hashlife) struct WorkPhaseOwner {
    active: Arc<AtomicU8>,
}

impl Default for WorkPhaseOwner {
    fn default() -> Self {
        Self {
            active: Arc::new(AtomicU8::new(WorkPhase::OrdinaryExecution.code())),
        }
    }
}

impl WorkPhaseOwner {
    pub(in crate::hashlife) fn scope(&self, phase: WorkPhase) -> WorkPhaseScope {
        let previous = self.active.swap(phase.code(), Ordering::Relaxed);
        WorkPhaseScope {
            active: Arc::clone(&self.active),
            previous,
            _not_send: PhantomData,
        }
    }

    pub(in crate::hashlife) fn effective(&self, requested: WorkPhase) -> WorkPhase {
        let active = WorkPhase::from_code(self.active.load(Ordering::Relaxed));
        if active == WorkPhase::OrdinaryExecution {
            requested
        } else {
            active
        }
    }
}

pub(in crate::hashlife) struct WorkPhaseScope {
    active: Arc<AtomicU8>,
    previous: u8,
    _not_send: PhantomData<Rc<()>>,
}

impl Drop for WorkPhaseScope {
    fn drop(&mut self) {
        self.active.store(self.previous, Ordering::Relaxed);
    }
}

impl WorkPhase {
    #[cfg(any(test, feature = "future-work-audit"))]
    const fn evidence(self) -> WorkPhaseV1 {
        match self {
            Self::OrdinaryExecution => WorkPhaseV1::OrdinaryExecution,
            Self::AdmissionProbing => WorkPhaseV1::AdmissionProbing,
            Self::DerivationComposition => WorkPhaseV1::DerivationComposition,
            Self::D4Canonicalization => WorkPhaseV1::D4Canonicalization,
            Self::Adaptation => WorkPhaseV1::Adaptation,
            Self::Reclamation => WorkPhaseV1::Reclamation,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PrimitiveWorkV1 {
    pub(super) logical_scalar_arithmetic: u128,
    pub(super) logical_boolean: u128,
    pub(super) logical_compare: u128,
    pub(super) word_load_64: u128,
    pub(super) word_store_64: u128,
    pub(super) control_byte_compare: u128,
    pub(super) init_word: u128,
    pub(super) copy_word: u128,
}

impl PrimitiveWorkV1 {
    pub(super) fn checked_total(self) -> Option<u128> {
        [
            self.logical_scalar_arithmetic,
            self.logical_boolean,
            self.logical_compare,
            self.word_load_64,
            self.word_store_64,
            self.control_byte_compare,
            self.init_word,
            self.copy_word,
        ]
        .into_iter()
        .try_fold(0_u128, u128::checked_add)
    }

    pub(super) fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self {
            logical_scalar_arithmetic: self
                .logical_scalar_arithmetic
                .checked_add(other.logical_scalar_arithmetic)?,
            logical_boolean: self.logical_boolean.checked_add(other.logical_boolean)?,
            logical_compare: self.logical_compare.checked_add(other.logical_compare)?,
            word_load_64: self.word_load_64.checked_add(other.word_load_64)?,
            word_store_64: self.word_store_64.checked_add(other.word_store_64)?,
            control_byte_compare: self
                .control_byte_compare
                .checked_add(other.control_byte_compare)?,
            init_word: self.init_word.checked_add(other.init_word)?,
            copy_word: self.copy_word.checked_add(other.copy_word)?,
        })
    }
}

impl From<crate::probe_table::ProbePrimitiveReceipt> for PrimitiveWorkV1 {
    fn from(receipt: crate::probe_table::ProbePrimitiveReceipt) -> Self {
        Self {
            logical_scalar_arithmetic: receipt.logical_scalar_arithmetic,
            logical_boolean: receipt.logical_boolean,
            logical_compare: receipt.logical_compare,
            word_load_64: receipt.word_load_64,
            word_store_64: receipt.word_store_64,
            control_byte_compare: receipt.control_byte_compare,
            init_word: receipt.init_word,
            copy_word: receipt.copy_word,
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct OrdinaryWorkLedger {
    ordinary_charged: u128,
    supplemental_charged: u128,
    ordinary_overflowed: bool,
    supplemental_overflowed: bool,
    // Coverage gaps do not invalidate the observed primitive subtotal.
    incomplete_phases: u8,
    // Keep the same fields in non-audit measurement builds: layout affects
    // allocation accounting and therefore promotion timing comparisons.
    #[cfg(any(test, feature = "future-work-audit"))]
    cost: WorkCostV1,
    #[cfg(all(
        not(test),
        feature = "experimental-future",
        not(feature = "future-work-audit")
    ))]
    _reserved_cost: WorkCostV1,
    #[cfg(any(test, feature = "future-work-audit"))]
    evidence_overflowed: bool,
    #[cfg(all(
        not(test),
        feature = "experimental-future",
        not(feature = "future-work-audit")
    ))]
    _reserved_evidence_overflowed: bool,
}

impl OrdinaryWorkLedger {
    pub(super) fn mark_incomplete(&mut self, phase: WorkPhase) {
        self.incomplete_phases |= 1 << phase.code();
    }

    #[cfg(test)]
    fn phase_incomplete(&self, phase: WorkPhase) -> bool {
        self.incomplete_phases & (1 << phase.code()) != 0
    }

    pub(super) fn record(&mut self, phase: WorkPhase, work: PrimitiveWorkV1) {
        let Some(total) = work.checked_total() else {
            self.fail_phase(phase);
            return;
        };
        let target = match phase {
            WorkPhase::OrdinaryExecution => &mut self.ordinary_charged,
            _ => &mut self.supplemental_charged,
        };
        let Some(charged) = target.checked_add(total) else {
            self.fail_phase(phase);
            return;
        };
        *target = charged;

        #[cfg(any(test, feature = "future-work-audit"))]
        if self.cost.record_primitives(phase.evidence(), work).is_err() {
            self.evidence_overflowed = true;
        }
    }

    pub(super) fn record_allocation(&mut self, phase: WorkPhase, allocations: u128, bytes: u128) {
        #[cfg(any(test, feature = "future-work-audit"))]
        if self
            .cost
            .record_allocation(phase.evidence(), allocations, bytes)
            .is_err()
        {
            self.evidence_overflowed = true;
        }
        #[cfg(not(any(test, feature = "future-work-audit")))]
        let _ = (phase, allocations, bytes);
    }

    fn fail_phase(&mut self, phase: WorkPhase) {
        match phase {
            WorkPhase::OrdinaryExecution => self.ordinary_overflowed = true,
            _ => self.supplemental_overflowed = true,
        }
    }

    pub(super) const fn charged(&self) -> Option<u128> {
        if self.ordinary_overflowed {
            None
        } else {
            Some(self.ordinary_charged)
        }
    }

    pub(super) const fn checkpoint(&self) -> Option<u128> {
        if self.supplemental_overflowed {
            None
        } else {
            Some(self.supplemental_charged)
        }
    }

    pub(super) const fn since(&self, checkpoint: Option<u128>) -> Option<u128> {
        match (checkpoint, self.checkpoint()) {
            (Some(before), Some(after)) => after.checked_sub(before),
            _ => None,
        }
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(super) const fn snapshot(&self) -> super::future::promotion::WorkCostSnapshotV1 {
        #[cfg(all(not(test), not(feature = "future-work-audit")))]
        return WorkCostV1::default_snapshot();

        #[cfg(any(test, feature = "future-work-audit"))]
        if self.evidence_overflowed {
            WorkCostV1::default_snapshot()
        } else {
            self.cost.snapshot()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        OrdinaryWorkLedger, PrimitiveWorkV1, WorkCostV1, WorkPhase, WorkPhaseOwner, WorkPhaseV1,
    };

    #[test]
    fn phase_detail_preserves_compact_ordinary_credit_counter() {
        let mut ledger = OrdinaryWorkLedger::default();
        ledger.record(
            WorkPhase::OrdinaryExecution,
            PrimitiveWorkV1 {
                logical_boolean: 64,
                ..PrimitiveWorkV1::default()
            },
        );
        let checkpoint = ledger.checkpoint();
        ledger.record(
            WorkPhase::AdmissionProbing,
            PrimitiveWorkV1 {
                logical_compare: 11,
                ..PrimitiveWorkV1::default()
            },
        );
        ledger.record_allocation(WorkPhase::AdmissionProbing, 2, 96);

        assert_eq!(ledger.charged(), Some(64));
        assert_eq!(ledger.since(checkpoint), Some(11));
        let snapshot = ledger.snapshot();
        assert_eq!(
            snapshot
                .phase(WorkPhaseV1::OrdinaryExecution)
                .scalar_equivalent_total(),
            Ok(64)
        );
        assert_eq!(
            snapshot
                .phase(WorkPhaseV1::AdmissionProbing)
                .scalar_equivalent_total(),
            Ok(11)
        );
        assert_eq!(
            snapshot.phase(WorkPhaseV1::AdmissionProbing).allocation,
            super::super::future::promotion::AllocationCostV1 {
                allocations: 2,
                bytes: 96,
            }
        );
        assert!(!snapshot.is_complete());
    }

    #[test]
    fn supplemental_overflow_does_not_mint_or_destroy_ordinary_work() {
        let mut ledger = OrdinaryWorkLedger::default();
        ledger.record(
            WorkPhase::OrdinaryExecution,
            PrimitiveWorkV1 {
                logical_boolean: 64,
                ..PrimitiveWorkV1::default()
            },
        );
        let checkpoint = ledger.checkpoint();
        ledger.record(
            WorkPhase::DerivationComposition,
            PrimitiveWorkV1 {
                logical_boolean: u128::MAX,
                logical_compare: u128::MAX,
                ..PrimitiveWorkV1::default()
            },
        );

        assert_eq!(ledger.charged(), Some(64));
        assert_eq!(ledger.since(checkpoint), None);
        assert!(!ledger.snapshot().is_complete());
    }

    #[test]
    fn incomplete_work_preserves_credits_and_checkpoints() {
        let mut ledger = OrdinaryWorkLedger::default();
        ledger.record(
            WorkPhase::OrdinaryExecution,
            PrimitiveWorkV1 {
                logical_compare: 3,
                ..PrimitiveWorkV1::default()
            },
        );
        let before = ledger.checkpoint();
        ledger.mark_incomplete(WorkPhase::Reclamation);
        ledger.mark_incomplete(WorkPhase::OrdinaryExecution);
        ledger.record(
            WorkPhase::Reclamation,
            PrimitiveWorkV1 {
                logical_compare: 2,
                ..PrimitiveWorkV1::default()
            },
        );
        assert_eq!(ledger.charged(), Some(3));
        assert_eq!(ledger.since(before), Some(2));
        assert!(ledger.phase_incomplete(WorkPhase::Reclamation));
        assert!(ledger.phase_incomplete(WorkPhase::OrdinaryExecution));
        assert!(!ledger.phase_incomplete(WorkPhase::AdmissionProbing));
        assert!(!ledger.snapshot().is_complete());
    }

    #[test]
    fn detailed_evidence_overflow_does_not_change_compact_credits() {
        let mut ledger = OrdinaryWorkLedger::default();
        ledger.record_allocation(WorkPhase::AdmissionProbing, u128::MAX, 0);
        ledger.record_allocation(WorkPhase::AdmissionProbing, 1, 0);
        ledger.record(
            WorkPhase::OrdinaryExecution,
            PrimitiveWorkV1 {
                logical_boolean: 64,
                ..PrimitiveWorkV1::default()
            },
        );

        assert_eq!(ledger.charged(), Some(64));
        assert_eq!(ledger.snapshot(), WorkCostV1::default_snapshot());
    }

    #[test]
    fn phase_scope_is_nested_and_restores_during_unwind() {
        let owner = WorkPhaseOwner::default();
        assert_eq!(
            owner.effective(WorkPhase::OrdinaryExecution),
            WorkPhase::OrdinaryExecution
        );
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _adaptation = owner.scope(WorkPhase::Adaptation);
            assert_eq!(
                owner.effective(WorkPhase::OrdinaryExecution),
                WorkPhase::Adaptation
            );
            {
                let _reclamation = owner.scope(WorkPhase::Reclamation);
                assert_eq!(
                    owner.effective(WorkPhase::OrdinaryExecution),
                    WorkPhase::Reclamation
                );
            }
            assert_eq!(
                owner.effective(WorkPhase::D4Canonicalization),
                WorkPhase::Adaptation
            );
            std::panic::resume_unwind(Box::new(()));
        }));
        assert!(outcome.is_err());
        assert_eq!(
            owner.effective(WorkPhase::OrdinaryExecution),
            WorkPhase::OrdinaryExecution
        );
    }
}
