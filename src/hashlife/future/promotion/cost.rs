use crate::hashlife::work::PrimitiveWorkV1;
use serde::{Deserialize, Serialize};

pub(crate) const WORK_PHASE_COUNT_V1: usize = 6;
pub(crate) const WORK_PRIMITIVE_COUNT_V1: usize = 8;

/// Mutually exclusive ownership domains for charged work.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum WorkPhaseV1 {
    OrdinaryExecution,
    AdmissionProbing,
    DerivationComposition,
    D4Canonicalization,
    Adaptation,
    Reclamation,
}

impl WorkPhaseV1 {
    const fn index(self) -> usize {
        match self {
            Self::OrdinaryExecution => 0,
            Self::AdmissionProbing => 1,
            Self::DerivationComposition => 2,
            Self::D4Canonicalization => 3,
            Self::Adaptation => 4,
            Self::Reclamation => 5,
        }
    }
}

/// Fixed scalar-equivalent operations. Every operation has weight one.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum WorkPrimitiveV1 {
    LogicalScalarArithmetic,
    LogicalBoolean,
    LogicalCompare,
    WordLoad64,
    WordStore64,
    ControlByteCompare,
    InitWord,
    CopyWord,
}

impl WorkPrimitiveV1 {
    const fn index(self) -> usize {
        match self {
            Self::LogicalScalarArithmetic => 0,
            Self::LogicalBoolean => 1,
            Self::LogicalCompare => 2,
            Self::WordLoad64 => 3,
            Self::WordStore64 => 4,
            Self::ControlByteCompare => 5,
            Self::InitWord => 6,
            Self::CopyWord => 7,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct PrimitiveCostV1 {
    pub(crate) logical_scalar_arithmetic: u128,
    pub(crate) logical_boolean: u128,
    pub(crate) logical_compare: u128,
    pub(crate) word_load_64: u128,
    pub(crate) word_store_64: u128,
    pub(crate) control_byte_compare: u128,
    pub(crate) init_word: u128,
    pub(crate) copy_word: u128,
}

impl PrimitiveCostV1 {
    fn get_mut(&mut self, primitive: WorkPrimitiveV1) -> &mut u128 {
        match primitive {
            WorkPrimitiveV1::LogicalScalarArithmetic => &mut self.logical_scalar_arithmetic,
            WorkPrimitiveV1::LogicalBoolean => &mut self.logical_boolean,
            WorkPrimitiveV1::LogicalCompare => &mut self.logical_compare,
            WorkPrimitiveV1::WordLoad64 => &mut self.word_load_64,
            WorkPrimitiveV1::WordStore64 => &mut self.word_store_64,
            WorkPrimitiveV1::ControlByteCompare => &mut self.control_byte_compare,
            WorkPrimitiveV1::InitWord => &mut self.init_word,
            WorkPrimitiveV1::CopyWord => &mut self.copy_word,
        }
    }

    fn checked_total(self) -> Option<u128> {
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

    fn checked_add_work(self, work: PrimitiveWorkV1) -> Option<Self> {
        Some(Self {
            logical_scalar_arithmetic: self
                .logical_scalar_arithmetic
                .checked_add(work.logical_scalar_arithmetic)?,
            logical_boolean: self.logical_boolean.checked_add(work.logical_boolean)?,
            logical_compare: self.logical_compare.checked_add(work.logical_compare)?,
            word_load_64: self.word_load_64.checked_add(work.word_load_64)?,
            word_store_64: self.word_store_64.checked_add(work.word_store_64)?,
            control_byte_compare: self
                .control_byte_compare
                .checked_add(work.control_byte_compare)?,
            init_word: self.init_word.checked_add(work.init_word)?,
            copy_word: self.copy_word.checked_add(work.copy_word)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct AllocationCostV1 {
    pub(crate) allocations: u128,
    pub(crate) bytes: u128,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct PhaseCostV1 {
    pub(crate) primitives: PrimitiveCostV1,
    pub(crate) allocation: AllocationCostV1,
}

impl PhaseCostV1 {
    pub(crate) fn scalar_equivalent_total(self) -> Result<u128, WorkCostOverflow> {
        self.primitives.checked_total().ok_or(WorkCostOverflow)
    }
}

/// Imported evidence coverage. Runtime recorders cannot assert coverage merely
/// by observing nonzero counts; it requires an audited instrumentation mapping.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct CompletenessV1 {
    pub(crate) ordinary_execution: bool,
    pub(crate) admission_probing: bool,
    pub(crate) derivation_composition: bool,
    pub(crate) d4_canonicalization: bool,
    pub(crate) adaptation: bool,
    pub(crate) reclamation: bool,
}

impl CompletenessV1 {
    pub(crate) const fn is_complete(self) -> bool {
        self.ordinary_execution
            && self.admission_probing
            && self.derivation_composition
            && self.d4_canonicalization
            && self.adaptation
            && self.reclamation
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WorkCostOverflow;

/// Immutable, auditable snapshot used by evidence records.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct WorkCostSnapshotV1 {
    phases: [PhaseCostV1; WORK_PHASE_COUNT_V1],
    completeness: CompletenessV1,
}

impl WorkCostSnapshotV1 {
    pub(crate) const fn phase(self, phase: WorkPhaseV1) -> PhaseCostV1 {
        self.phases[phase.index()]
    }

    pub(crate) const fn is_complete(self) -> bool {
        self.completeness.is_complete()
    }

    pub(crate) fn scalar_equivalent_total(self) -> Result<u128, WorkCostOverflow> {
        self.phases.into_iter().try_fold(0_u128, |total, phase| {
            total
                .checked_add(phase.scalar_equivalent_total()?)
                .ok_or(WorkCostOverflow)
        })
    }

    pub(crate) fn allocation_total(self) -> Result<AllocationCostV1, WorkCostOverflow> {
        self.phases
            .into_iter()
            .try_fold(AllocationCostV1::default(), |mut total, phase| {
                total.allocations = total
                    .allocations
                    .checked_add(phase.allocation.allocations)
                    .ok_or(WorkCostOverflow)?;
                total.bytes = total
                    .bytes
                    .checked_add(phase.allocation.bytes)
                    .ok_or(WorkCostOverflow)?;
                Ok(total)
            })
    }
}

/// Mutable recorder. Its only export is a copied immutable snapshot.
#[derive(Debug, Default)]
pub(crate) struct WorkCostV1 {
    phases: [PhaseCostV1; WORK_PHASE_COUNT_V1],
    completeness: CompletenessV1,
}

impl WorkCostV1 {
    pub(crate) const fn default_snapshot() -> WorkCostSnapshotV1 {
        WorkCostSnapshotV1 {
            phases: [PhaseCostV1 {
                primitives: PrimitiveCostV1 {
                    logical_scalar_arithmetic: 0,
                    logical_boolean: 0,
                    logical_compare: 0,
                    word_load_64: 0,
                    word_store_64: 0,
                    control_byte_compare: 0,
                    init_word: 0,
                    copy_word: 0,
                },
                allocation: AllocationCostV1 {
                    allocations: 0,
                    bytes: 0,
                },
            }; WORK_PHASE_COUNT_V1],
            completeness: CompletenessV1 {
                ordinary_execution: false,
                admission_probing: false,
                derivation_composition: false,
                d4_canonicalization: false,
                adaptation: false,
                reclamation: false,
            },
        }
    }

    pub(crate) fn record_primitives(
        &mut self,
        phase: WorkPhaseV1,
        work: PrimitiveWorkV1,
    ) -> Result<(), WorkCostOverflow> {
        let primitives = self.phases[phase.index()]
            .primitives
            .checked_add_work(work)
            .ok_or(WorkCostOverflow)?;
        self.phases[phase.index()].primitives = primitives;
        Ok(())
    }

    pub(crate) fn record(
        &mut self,
        phase: WorkPhaseV1,
        primitive: WorkPrimitiveV1,
        count: u128,
    ) -> Result<(), WorkCostOverflow> {
        debug_assert!(phase.index() < WORK_PHASE_COUNT_V1);
        debug_assert!(primitive.index() < WORK_PRIMITIVE_COUNT_V1);
        let slot = self.phases[phase.index()].primitives.get_mut(primitive);
        *slot = slot.checked_add(count).ok_or(WorkCostOverflow)?;
        Ok(())
    }

    pub(crate) fn record_allocation(
        &mut self,
        phase: WorkPhaseV1,
        allocations: u128,
        bytes: u128,
    ) -> Result<(), WorkCostOverflow> {
        let allocation = &mut self.phases[phase.index()].allocation;
        let next_allocations = allocation
            .allocations
            .checked_add(allocations)
            .ok_or(WorkCostOverflow)?;
        let next_bytes = allocation
            .bytes
            .checked_add(bytes)
            .ok_or(WorkCostOverflow)?;
        allocation.allocations = next_allocations;
        allocation.bytes = next_bytes;
        Ok(())
    }

    pub(crate) const fn snapshot(&self) -> WorkCostSnapshotV1 {
        WorkCostSnapshotV1 {
            phases: self.phases,
            completeness: self.completeness,
        }
    }
}
