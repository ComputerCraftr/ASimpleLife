use std::fmt;
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};

use super::manager::{DecisionWorkReceipt, HARD_MAX_PRIMITIVE_WORK, try_vec_with_exact_capacity};

mod construction;
#[cfg(test)]
mod constructor_tests;
mod h1_accounting;
mod h2;
mod parent;

use h2::H2LeafCandidate;
use parent::ParentCandidate;

const RECORD_LIMIT: usize = 128;
const HARD_MAX_OPERATIONS: usize = 1_000_000;
const WIDTH: usize = 8;
const BORDER_MASK: u64 = 0xFF81_8181_8181_81FF;
const INTERIOR_WIDTH: usize = 6;
const BOUNDARY_LEN: usize = 4 * WIDTH - 4;

const BOUNDARY_CELLS: [u8; BOUNDARY_LEN] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 23, 24, 31, 32, 39, 40, 47, 48, 55, 56, 57, 58, 59, 60, 61,
    62, 63,
];
const INTERIOR_NEIGHBOR_MASKS: [u64; BOUNDARY_LEN] = [
    0x0000_0000_0000_0302,
    0x0000_0000_0000_0705,
    0x0000_0000_0000_0e0a,
    0x0000_0000_0000_1c14,
    0x0000_0000_0000_3828,
    0x0000_0000_0000_7050,
    0x0000_0000_0000_e0a0,
    0x0000_0000_0000_c040,
    0x0000_0000_0003_0203,
    0x0000_0000_00c0_40c0,
    0x0000_0000_0302_0300,
    0x0000_0000_c040_c000,
    0x0000_0003_0203_0000,
    0x0000_00c0_40c0_0000,
    0x0000_0302_0300_0000,
    0x0000_c040_c000_0000,
    0x0003_0203_0000_0000,
    0x00c0_40c0_0000_0000,
    0x0302_0300_0000_0000,
    0xc040_c000_0000_0000,
    0x0203_0000_0000_0000,
    0x0507_0000_0000_0000,
    0x0a0e_0000_0000_0000,
    0x141c_0000_0000_0000,
    0x2838_0000_0000_0000,
    0x5070_0000_0000_0000,
    0xa0e0_0000_0000_0000,
    0x40c0_0000_0000_0000,
];
static NEXT_CANDIDATE_EPOCH: AtomicU64 = AtomicU64::new(1);
static NEXT_SYMBOLIC_EPOCH: AtomicU64 = AtomicU64::new(1);

fn next_symbolic_epoch() -> Result<u64, CandidateError> {
    next_epoch(&NEXT_SYMBOLIC_EPOCH)
}

fn next_epoch(epoch: &AtomicU64) -> Result<u64, CandidateError> {
    let mut current = epoch.load(Ordering::Relaxed);
    loop {
        let next = current
            .checked_add(1)
            .ok_or(CandidateError::IdentifierSpace)?;
        match epoch.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(current),
            Err(observed) => current = observed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife::future) enum CandidateHorizon {
    One,
    Two,
}

impl CandidateHorizon {
    pub(super) const fn ticks(self) -> u8 {
        match self {
            Self::One => 1,
            Self::Two => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hashlife::future) struct SymbolicCandidateStats {
    pub(in crate::hashlife::future) ops: usize,
    pub(in crate::hashlife::future) classes: usize,
    pub(in crate::hashlife::future) merges: usize,
    pub(in crate::hashlife::future) records: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife::future) enum SymbolicCandidateMode {
    LeafH2,
    ParentH1,
    ParentH2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife::future) enum SymbolicInput {
    Leaf8(u64),
    /// Exact oriented quadrants in `[NW, NE, SW, SE]` order.
    Parent16([u64; 4]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::hashlife::future) struct SymbolicClass {
    epoch: u64,
    class: u32,
}

pub(in crate::hashlife::future) struct SymbolicCandidate {
    mode: SymbolicCandidateMode,
    byte_limit: usize,
    peak_bytes: usize,
    inner: Option<SymbolicCandidateInner>,
}

impl fmt::Debug for SymbolicCandidate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SymbolicCandidate")
            .field("mode", &self.mode)
            .field("allocated_bytes", &self.allocated_bytes())
            .field("peak_bytes", &self.peak_bytes())
            .field(
                "next_resolution_reserve_bytes",
                &self.next_resolution_reserve_bytes(),
            )
            .field(
                "next_resolution_work_bound",
                &self.next_resolution_work_bound(),
            )
            .field("stats", &self.stats())
            .finish()
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "mode engines stay inline so candidate construction remains fallible and fully budgeted"
)]
#[derive(Debug)]
enum SymbolicCandidateInner {
    LeafH2(H2LeafCandidate),
    Parent(ParentCandidate),
}

impl SymbolicCandidate {
    pub(in crate::hashlife::future) const MAX_BYTES: usize = 8 * 1024 * 1024;

    /// Conservative receipt-work ceiling, not a minimum ticket for `resolve`.
    pub(in crate::hashlife::future) const fn initial_resolution_work_bound(
        _mode: SymbolicCandidateMode,
    ) -> usize {
        HARD_MAX_PRIMITIVE_WORK
    }

    /// Attempts one exact derivation while charging at most `max_work` receipt primitives.
    pub(in crate::hashlife::future) fn resolve(
        &mut self,
        input: SymbolicInput,
        max_work: usize,
    ) -> Result<SymbolicClass, CandidateError> {
        let input_matches = matches!(
            (&self.inner, input),
            (
                Some(SymbolicCandidateInner::LeafH2(_)),
                SymbolicInput::Leaf8(_)
            ) | (
                Some(SymbolicCandidateInner::Parent(_)),
                SymbolicInput::Parent16(_)
            )
        );
        if self.inner.is_none() {
            return Err(CandidateError::Unavailable);
        }
        if !input_matches {
            return Err(CandidateError::InputMismatch);
        }
        if let Some(class) = self.resolved(input) {
            return Ok(class);
        }
        match (self.inner.as_mut(), input) {
            (Some(SymbolicCandidateInner::LeafH2(candidate)), SymbolicInput::Leaf8(bits)) => {
                candidate.resolve(bits, max_work)
            }
            (
                Some(SymbolicCandidateInner::Parent(candidate)),
                SymbolicInput::Parent16(quadrants),
            ) => candidate.resolve(quadrants, max_work),
            _ => Err(CandidateError::InputMismatch),
        }
    }

    pub(in crate::hashlife::future) fn resolved(
        &self,
        input: SymbolicInput,
    ) -> Option<SymbolicClass> {
        match (self.inner.as_ref(), input) {
            (Some(SymbolicCandidateInner::LeafH2(candidate)), SymbolicInput::Leaf8(bits)) => {
                candidate.resolved(bits)
            }
            (
                Some(SymbolicCandidateInner::Parent(candidate)),
                SymbolicInput::Parent16(quadrants),
            ) => candidate.resolved(quadrants),
            _ => None,
        }
    }

    pub(in crate::hashlife::future) fn allocated_bytes(&self) -> usize {
        match &self.inner {
            Some(SymbolicCandidateInner::LeafH2(candidate)) => candidate.allocated_bytes(),
            Some(SymbolicCandidateInner::Parent(candidate)) => candidate.allocated_bytes(),
            None => 0,
        }
    }

    pub(in crate::hashlife::future) fn peak_bytes(&self) -> usize {
        let current = match &self.inner {
            Some(SymbolicCandidateInner::LeafH2(candidate)) => candidate.peak_bytes(),
            Some(SymbolicCandidateInner::Parent(candidate)) => candidate.peak_bytes(),
            None => 0,
        };
        self.peak_bytes.max(current)
    }

    pub(in crate::hashlife::future) fn next_resolution_reserve_bytes(&self) -> usize {
        self.byte_limit.saturating_sub(self.allocated_bytes())
    }

    /// Conservative per-attempt ceiling; smaller tickets remain valid attempts.
    pub(in crate::hashlife::future) fn next_resolution_work_bound(&self) -> usize {
        match &self.inner {
            Some(SymbolicCandidateInner::LeafH2(candidate)) => {
                candidate.next_resolution_work_bound()
            }
            Some(SymbolicCandidateInner::Parent(candidate)) => {
                candidate.next_resolution_work_bound()
            }
            None => Self::initial_resolution_work_bound(self.mode),
        }
    }

    pub(in crate::hashlife::future) fn stats(&self) -> SymbolicCandidateStats {
        match &self.inner {
            Some(SymbolicCandidateInner::LeafH2(candidate)) => candidate.stats(),
            Some(SymbolicCandidateInner::Parent(candidate)) => candidate.stats(),
            None => SymbolicCandidateStats::default(),
        }
    }

    #[allow(
        dead_code,
        reason = "runtime accounting consumes candidate receipts in the next integration boundary"
    )]
    pub(in crate::hashlife::future) fn work_receipt(&self) -> DecisionWorkReceipt {
        match &self.inner {
            Some(SymbolicCandidateInner::LeafH2(candidate)) => candidate.work_receipt(),
            Some(SymbolicCandidateInner::Parent(candidate)) => candidate.work_receipt(),
            None => DecisionWorkReceipt::default(),
        }
    }

    /// Drops every symbolic root and invalidates all previously returned classes.
    pub(in crate::hashlife::future) fn reset(&mut self) -> Result<(), CandidateError> {
        let peak_bytes = self.peak_bytes();
        self.peak_bytes = peak_bytes;
        self.inner = None;
        self.inner = Self::new(self.mode, self.byte_limit)?.inner;
        Ok(())
    }

    /// Reclaims unreachable manager nodes in place while preserving classes.
    pub(in crate::hashlife::future) fn compact(&mut self) -> Result<(), CandidateError> {
        match self.inner.as_mut() {
            Some(SymbolicCandidateInner::LeafH2(candidate)) => candidate.compact(),
            Some(SymbolicCandidateInner::Parent(candidate)) => candidate.compact(),
            None => Ok(()),
        }
    }
}

/// Equality-only identity for one exact function class in one candidate epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::hashlife::future) struct CandidateClass {
    epoch: u64,
    class: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife::future) enum CandidateError {
    Allocation,
    ByteBudget,
    OperationBudget,
    IdentifierSpace,
    InputMismatch,
    Unavailable,
    WorkBudget,
    Symbolic(super::manager::Exhaustion),
    RecordLimit,
}

impl From<super::manager::Exhaustion> for CandidateError {
    fn from(error: super::manager::Exhaustion) -> Self {
        match error {
            super::manager::Exhaustion::OperationBudget => Self::OperationBudget,
            other => Self::Symbolic(other),
        }
    }
}

fn candidate_storage_error(error: super::manager::Exhaustion) -> CandidateError {
    match error {
        super::manager::Exhaustion::Allocation => CandidateError::Allocation,
        super::manager::Exhaustion::ByteBudget => CandidateError::ByteBudget,
        other => CandidateError::from(other),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hashlife::future) struct CandidateStats {
    pub(in crate::hashlife::future) ops: usize,
    pub(in crate::hashlife::future) classes: usize,
    pub(in crate::hashlife::future) merges: usize,
}

impl CandidateStats {
    pub(in crate::hashlife::future) const fn ops(self) -> usize {
        self.ops
    }

    pub(in crate::hashlife::future) const fn classes(self) -> usize {
        self.classes
    }

    pub(in crate::hashlife::future) const fn merges(self) -> usize {
        self.merges
    }
}

#[derive(Clone, Copy, Debug)]
struct H1Signature {
    current_border: u64,
    next_interior: u64,
    boundary_truth: [u8; BOUNDARY_LEN],
}

struct InputRecord {
    bits: u64,
    class: CandidateClass,
    signature: H1Signature,
}

/// Bounded horizon-one classifier for exact, oriented 8x8 future contracts.
pub(in crate::hashlife::future) struct Candidate {
    records: Vec<InputRecord>,
    epoch: u64,
    record_limit: usize,
    operation_limit: usize,
    operations: usize,
    classes: usize,
    merges: usize,
    work_receipt: DecisionWorkReceipt,
}

impl Candidate {
    pub(in crate::hashlife::future) const MAX_BYTES: usize = RECORD_LIMIT
        * size_of::<InputRecord>()
        + size_of::<Self>()
        + size_of::<InputRecord>()
        + size_of::<H1Signature>();

    pub(in crate::hashlife::future) const fn max_resolution_work() -> usize {
        h1_accounting::max_resolution_work(RECORD_LIMIT)
    }

    pub(in crate::hashlife::future) const fn initial_resolution_work_bound() -> usize {
        h1_accounting::initial_resolution_work_bound()
    }

    pub(in crate::hashlife::future) const fn construction_work_bound() -> usize {
        64
    }

    pub(in crate::hashlife::future) fn new(byte_limit: usize) -> Result<Self, CandidateError> {
        Self::new_metered(byte_limit).0
    }

    pub(in crate::hashlife::future) fn new_metered(
        byte_limit: usize,
    ) -> (Result<Self, CandidateError>, DecisionWorkReceipt) {
        Self::new_with_limits_metered(byte_limit, HARD_MAX_OPERATIONS, RECORD_LIMIT)
    }

    fn new_with_limits(
        byte_limit: usize,
        operation_limit: usize,
        record_limit: usize,
    ) -> Result<Self, CandidateError> {
        Self::new_with_limits_metered(byte_limit, operation_limit, record_limit).0
    }

    fn new_with_limits_metered(
        byte_limit: usize,
        operation_limit: usize,
        record_limit: usize,
    ) -> (Result<Self, CandidateError>, DecisionWorkReceipt) {
        let mut work_receipt = DecisionWorkReceipt::default();
        // Epoch allocation and constructor control flow are not decomposed yet.
        work_receipt.mark_incomplete();
        let result = (|| {
            if record_limit == 0 || record_limit > RECORD_LIMIT {
                return Err(CandidateError::RecordLimit);
            }
            if byte_limit < Self::MAX_BYTES {
                return Err(CandidateError::ByteBudget);
            }
            let record_bytes = RECORD_LIMIT
                .checked_mul(size_of::<InputRecord>())
                .ok_or(CandidateError::ByteBudget)?;
            let epoch = next_epoch(&NEXT_CANDIDATE_EPOCH)?;
            let (records, receipt) = try_vec_with_exact_capacity(RECORD_LIMIT);
            work_receipt.merge(receipt);
            let records = records.map_err(candidate_storage_error)?;
            let allocated = records
                .capacity()
                .checked_mul(size_of::<InputRecord>())
                .ok_or(CandidateError::ByteBudget)?;
            if allocated != record_bytes {
                return Err(CandidateError::ByteBudget);
            }

            Ok(Self {
                records,
                epoch,
                record_limit,
                operation_limit,
                operations: 0,
                classes: 0,
                merges: 0,
                work_receipt,
            })
        })();
        (result, work_receipt)
    }

    pub(in crate::hashlife::future) fn resolved(&self, bits: u64) -> Option<CandidateClass> {
        self.records
            .iter()
            .find(|record| record.bits == bits)
            .map(|record| record.class)
    }

    pub(in crate::hashlife::future) fn next_resolution_work_bound(&self) -> usize {
        let bound = h1_accounting::max_resolution_work(self.records.len());
        debug_assert!(bound <= Self::max_resolution_work());
        bound
    }

    pub(in crate::hashlife::future) fn resolve(
        &mut self,
        bits: u64,
    ) -> Result<CandidateClass, CandidateError> {
        let reservation = self.next_resolution_work_bound();
        self.preflight_operations(reservation)?;

        let (resolved, scan_work) = h1_accounting::scan_records(&self.records, bits);
        self.record_h1_work(scan_work)?;
        if let Some(class) = resolved {
            return Ok(class);
        }
        if self.records.len() == self.record_limit {
            return Err(CandidateError::RecordLimit);
        }

        let (signature, build_work) = h1_accounting::build_signature(bits);
        self.record_h1_work(build_work)?;
        let mut equivalent = None;
        for index in 0..self.records.len() {
            let (matches, comparison_work) =
                h1_accounting::compare_signatures(&signature, &self.records[index].signature);
            self.record_h1_work(comparison_work)?;
            if matches {
                equivalent = Some(self.records[index].class);
                break;
            }
        }

        let class = if let Some(class) = equivalent {
            self.merges += 1;
            class
        } else {
            let class = u32::try_from(self.classes).map_err(|_| CandidateError::IdentifierSpace)?;
            self.classes += 1;
            CandidateClass {
                epoch: self.epoch,
                class,
            }
        };
        self.records.push(InputRecord {
            bits,
            class,
            signature,
        });
        Ok(class)
    }

    /// Conservative bytes charged to this candidate's private allowance.
    pub(in crate::hashlife::future) fn allocated_bytes(&self) -> usize {
        Self::MAX_BYTES
    }

    pub(in crate::hashlife::future) fn peak_bytes(&self) -> usize {
        Self::MAX_BYTES
    }

    /// Charged primitives for resolved-input scans, signature construction, and
    /// exact signature comparison. Work denied by preflight is not counted.
    pub(in crate::hashlife::future) fn stats(&self) -> CandidateStats {
        CandidateStats {
            ops: self.operations,
            classes: self.classes,
            merges: self.merges,
        }
    }

    #[allow(
        dead_code,
        reason = "runtime accounting consumes candidate receipts in the next integration boundary"
    )]
    pub(in crate::hashlife::future) const fn work_receipt(&self) -> DecisionWorkReceipt {
        self.work_receipt
    }

    fn preflight_operations(&self, operations: usize) -> Result<(), CandidateError> {
        let Some(total) = self.operations.checked_add(operations) else {
            return Err(CandidateError::OperationBudget);
        };
        (total <= self.operation_limit)
            .then_some(())
            .ok_or(CandidateError::OperationBudget)
    }

    fn record_h1_work(
        &mut self,
        primitives: crate::hashlife::work::PrimitiveWorkV1,
    ) -> Result<(), CandidateError> {
        let amount = primitives
            .checked_total()
            .and_then(|total| usize::try_from(total).ok())
            .ok_or(CandidateError::OperationBudget)?;
        self.operations = self
            .operations
            .checked_add(amount)
            .ok_or(CandidateError::OperationBudget)?;
        self.work_receipt
            .merge(h1_accounting::decision_receipt(primitives));
        Ok(())
    }
}

impl H1Signature {
    #[cfg(test)]
    fn new(bits: u64) -> Self {
        h1_accounting::build_signature(bits).0
    }

    #[cfg(test)]
    fn compare(&self, other: &Self) -> (bool, usize) {
        let (equal, work) = h1_accounting::compare_signatures(self, other);
        let operations = work.checked_total().unwrap_or(usize::MAX as u128) as usize;
        (equal, operations)
    }
}

impl fmt::Debug for Candidate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Candidate")
            .field("records", &self.records.len())
            .field("record_limit", &self.record_limit)
            .field("allocated_bytes", &self.allocated_bytes())
            .field("peak_bytes", &self.peak_bytes())
            .field("stats", &self.stats())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::super::manager::{
        DecisionLimits, DecisionManager, HARD_MAX_NODES, HARD_MAX_SCRATCH_BYTES, ScratchBudget,
    };
    use super::super::template::{ComposableTemplate, CountRepresentation, VariableOrder};
    use super::*;
    use crate::RequiredExt;

    const BLOCK: u64 = (1_u64 << 18) | (1_u64 << 19) | (1_u64 << 26) | (1_u64 << 27);
    const BLOCK_PLUS_REMOTE_ISOLATED: u64 = BLOCK | (1_u64 << 45);

    struct SymbolicOracle {
        template: ComposableTemplate,
        manager: DecisionManager,
    }

    impl SymbolicOracle {
        fn new() -> Self {
            let mut budget =
                ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("oracle budget");
            let template =
                ComposableTemplate::new(8, 1, VariableOrder::PerimeterWithTimeCopies, &mut budget)
                    .or_invariant("oracle template");
            let manager = DecisionManager::new(
                DecisionLimits {
                    max_nodes: HARD_MAX_NODES,
                    max_operations: HARD_MAX_OPERATIONS,
                    max_scratch_bytes: HARD_MAX_SCRATCH_BYTES,
                },
                &mut budget,
            )
            .or_invariant("oracle manager");
            Self { template, manager }
        }

        fn equivalent(&mut self, left: u64, right: u64) -> bool {
            let left = self
                .template
                .build(
                    &[left],
                    CountRepresentation::BooleanCircuit,
                    &mut self.manager,
                )
                .or_invariant("left symbolic contract");
            let right = self
                .template
                .build(
                    &[right],
                    CountRepresentation::BooleanCircuit,
                    &mut self.manager,
                )
                .or_invariant("right symbolic contract");
            left.equivalent_to(&right, &self.manager)
                .or_invariant("same-scope equivalence")
        }
    }

    #[test]
    fn fast_signature_matches_symbolic_oracle_for_concrete_pairs() {
        let mut oracle = SymbolicOracle::new();
        let dense = u64::MAX;
        for (left, right) in [
            (BLOCK, BLOCK_PLUS_REMOTE_ISOLATED),
            (dense, dense ^ (1_u64 << 11)),
            (dense, dense ^ (1_u64 << 9)),
            (0, 1),
            (0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
        ] {
            assert_eq!(
                H1Signature::new(left).compare(&H1Signature::new(right)).0,
                oracle.equivalent(left, right),
                "left={left:#018x} right={right:#018x}"
            );
        }
    }

    #[test]
    fn fast_signature_matches_symbolic_oracle_for_random_pairs() {
        let mut oracle = SymbolicOracle::new();
        let mut state = 0x243f_6a88_85a3_08d3_u64;
        for _ in 0..12 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let left = crate::hashing::mix64(state);
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let right = crate::hashing::mix64(state);
            assert_eq!(
                H1Signature::new(left).compare(&H1Signature::new(right)).0,
                oracle.equivalent(left, right),
                "left={left:#018x} right={right:#018x}"
            );
        }
    }

    #[test]
    fn all_two_by_two_local_assignments_match_symbolic_equivalence() {
        let mut oracle = SymbolicOracle::new();
        let assignments: [u64; 16] = std::array::from_fn(|pattern| {
            let mut bits = 0_u64;
            for local in 0..4 {
                if pattern & (1 << local) != 0 {
                    bits |= 1_u64 << ((local / 2) * WIDTH + local % 2);
                }
            }
            bits
        });
        let contracts: Vec<_> = assignments
            .iter()
            .map(|&bits| {
                oracle
                    .template
                    .build(
                        &[bits],
                        CountRepresentation::BooleanCircuit,
                        &mut oracle.manager,
                    )
                    .or_invariant("2x2 symbolic contract")
            })
            .collect();
        for left in 0..assignments.len() {
            for right in left..assignments.len() {
                assert_eq!(
                    H1Signature::new(assignments[left])
                        .compare(&H1Signature::new(assignments[right]))
                        .0,
                    contracts[left]
                        .equivalent_to(&contracts[right], &oracle.manager)
                        .or_invariant("2x2 same-scope equivalence"),
                    "left={left:#x} right={right:#x}"
                );
            }
        }
    }

    #[test]
    fn candidate_merges_dense_increment_and_separates_negative_fixture() {
        let mut candidate = Candidate::new(HARD_MAX_SCRATCH_BYTES).or_invariant("candidate");
        let block = candidate.resolve(BLOCK).or_invariant("block signature");
        let transient = candidate
            .resolve(BLOCK_PLUS_REMOTE_ISOLATED)
            .or_invariant("transient signature");
        assert_eq!(block, transient);

        let dense = candidate.resolve(u64::MAX).or_invariant("dense signature");
        let changed = candidate
            .resolve(u64::MAX ^ (1_u64 << 11))
            .or_invariant("changed dense signature");
        assert_eq!(dense, changed);
        assert_ne!(
            super::super::super::exact_8x8_signature(u64::MAX).0,
            super::super::super::exact_8x8_signature(u64::MAX ^ (1_u64 << 11)).0,
            "the narrower Interface8 class still observes the second border"
        );

        let negative = candidate
            .resolve(u64::MAX ^ (1_u64 << 9))
            .or_invariant("negative dense signature");
        assert_ne!(dense, negative);
        assert_eq!(candidate.stats().classes(), 3);
        assert_eq!(candidate.stats().merges(), 2);
    }

    #[test]
    fn bounded_denial_happens_before_any_h1_work() {
        let mut candidate = Candidate::new_with_limits(
            HARD_MAX_SCRATCH_BYTES,
            Candidate::initial_resolution_work_bound(),
            RECORD_LIMIT,
        )
        .or_invariant("bounded candidate");
        candidate.resolve(BLOCK).or_invariant("bounded block");
        let completed = candidate.stats();
        let receipt = candidate.work_receipt();
        assert_eq!(
            candidate.resolve(BLOCK_PLUS_REMOTE_ISOLATED),
            Err(CandidateError::OperationBudget)
        );
        let denied = candidate.stats();
        assert_eq!(denied.ops(), completed.ops());
        assert_eq!(denied.classes(), completed.classes());
        assert_eq!(denied.merges(), completed.merges());
        assert_eq!(candidate.resolved(BLOCK_PLUS_REMOTE_ISOLATED), None);
        assert_eq!(candidate.work_receipt(), receipt);
    }

    #[test]
    fn compact_records_preflight_and_charge_repeated_input_scans() {
        let mut candidate = Candidate::new(HARD_MAX_SCRATCH_BYTES).or_invariant("candidate");
        let allocated = candidate.allocated_bytes();
        let class = candidate.resolve(BLOCK).or_invariant("first resolution");
        let stats = candidate.stats();
        let receipt = candidate.work_receipt();

        assert!(allocated < 32 * 1024, "charged bytes={allocated}");
        assert_eq!(candidate.allocated_bytes(), allocated);
        assert_eq!(candidate.peak_bytes(), allocated);
        assert_eq!(candidate.resolve(BLOCK), Ok(class));
        assert_eq!(
            candidate.stats().ops() - stats.ops(),
            h1_accounting::RECORD_SCAN_WORK
        );
        assert_eq!(
            candidate
                .work_receipt()
                .since(receipt)
                .primitives()
                .checked_total(),
            Some(h1_accounting::RECORD_SCAN_WORK as u128)
        );
    }

    #[test]
    fn record_limit_denial_is_typed_and_charges_only_the_scan() {
        let mut candidate =
            Candidate::new_with_limits(HARD_MAX_SCRATCH_BYTES, HARD_MAX_OPERATIONS, 1)
                .or_invariant("single-record candidate");
        let class = candidate.resolve(BLOCK).or_invariant("completed record");
        let completed = candidate.stats();

        assert_eq!(
            candidate.resolve(BLOCK | 1),
            Err(CandidateError::RecordLimit)
        );
        let denied = candidate.stats();
        assert_eq!(
            denied.ops() - completed.ops(),
            h1_accounting::RECORD_SCAN_WORK
        );
        assert_eq!(denied.classes(), completed.classes());
        assert_eq!(denied.merges(), completed.merges());
        assert_eq!(candidate.resolved(BLOCK | 1), None);
        assert_eq!(candidate.resolve(BLOCK), Ok(class));
        assert_eq!(
            candidate.stats().ops() - denied.ops(),
            h1_accounting::RECORD_SCAN_WORK
        );
    }

    #[test]
    fn h1_bound_and_receipt_use_the_same_primitive_units() {
        let mut candidate = Candidate::new(HARD_MAX_SCRATCH_BYTES).or_invariant("candidate");
        let before = candidate.work_receipt();

        candidate.resolve(u64::MAX).or_invariant("dense signature");

        let charged = candidate
            .work_receipt()
            .since(before)
            .primitives()
            .checked_total()
            .or_invariant("bounded receipt");
        assert_eq!(charged, Candidate::initial_resolution_work_bound() as u128);
        assert_eq!(candidate.stats().ops() as u128, charged);
        assert_eq!(
            candidate.next_resolution_work_bound(),
            Candidate::initial_resolution_work_bound()
                + h1_accounting::RECORD_SCAN_WORK
                + h1_accounting::MAX_SIGNATURE_COMPARISON_WORK
        );
    }

    #[test]
    fn symbolic_h2_dense_increment_merges_exactly() {
        let mode = SymbolicCandidateMode::LeafH2;
        let bound = SymbolicCandidate::initial_resolution_work_bound(mode);
        let mut candidate =
            SymbolicCandidate::new(mode, SymbolicCandidate::MAX_BYTES).or_invariant("h2 leaf");
        let dense = candidate
            .resolve(SymbolicInput::Leaf8(u64::MAX), bound)
            .or_invariant("dense h2 contract");
        candidate.compact().or_invariant("compact h2 record roots");
        assert_eq!(
            candidate.resolved(SymbolicInput::Leaf8(u64::MAX)),
            Some(dense)
        );
        let changed = candidate
            .resolve(SymbolicInput::Leaf8(u64::MAX ^ (1_u64 << 11)), bound)
            .or_invariant("changed dense h2 contract");

        assert_eq!(dense, changed);
        assert_eq!(candidate.stats().classes, 1);
        assert_eq!(candidate.stats().merges, 1);
        assert_eq!(candidate.stats().records, 2);
    }

    #[test]
    fn symbolic_parent_modes_merge_oriented_dense_child_increment() {
        let dense = [u64::MAX; 4];
        let mut changed = dense;
        changed[0] ^= 1_u64 << 11;
        for mode in [
            SymbolicCandidateMode::ParentH1,
            SymbolicCandidateMode::ParentH2,
        ] {
            let bound = SymbolicCandidate::initial_resolution_work_bound(mode);
            let mut candidate = SymbolicCandidate::new(mode, SymbolicCandidate::MAX_BYTES)
                .or_invariant("parent candidate");
            let original = candidate
                .resolve(SymbolicInput::Parent16(dense), bound)
                .or_invariant("dense parent contract");
            candidate
                .compact()
                .or_invariant("compact composed-parent record roots");
            assert_eq!(
                candidate.resolved(SymbolicInput::Parent16(dense)),
                Some(original)
            );
            let increment = candidate
                .resolve(SymbolicInput::Parent16(changed), bound)
                .or_invariant("changed parent contract");

            assert_eq!(original, increment, "mode={mode:?}");
            assert_eq!(candidate.stats().classes, 1, "mode={mode:?}");
            assert_eq!(candidate.stats().merges, 1, "mode={mode:?}");
        }
    }

    #[test]
    fn symbolic_denial_warm_hit_and_reset_are_scoped() {
        let mode = SymbolicCandidateMode::LeafH2;
        let bound = SymbolicCandidate::initial_resolution_work_bound(mode);
        let input = SymbolicInput::Leaf8(0);
        let mut candidate =
            SymbolicCandidate::new(mode, SymbolicCandidate::MAX_BYTES).or_invariant("h2 leaf");

        assert_eq!(
            candidate.resolve(input, 4_096),
            Err(CandidateError::OperationBudget)
        );
        let denied = candidate.stats();
        assert!(denied.ops <= 4_096);
        assert_eq!(denied.classes, 0);
        assert_eq!(denied.merges, 0);
        assert_eq!(denied.records, 0);
        assert_eq!(candidate.resolved(input), None);
        assert_eq!(
            candidate.resolve(input, 4_096),
            Err(CandidateError::OperationBudget)
        );
        let retried = candidate.stats();
        assert!(retried.ops > denied.ops);
        assert!(retried.ops - denied.ops <= 4_096);
        assert_eq!(retried.records, 0);
        assert_eq!(
            candidate.resolve(SymbolicInput::Parent16([0; 4]), usize::MAX),
            Err(CandidateError::InputMismatch)
        );

        let first = candidate
            .resolve(input, bound)
            .or_invariant("completed h2 contract");
        let completed = candidate.stats();
        let completed_peak = candidate.peak_bytes();
        assert_eq!(candidate.resolve(input, 0), Ok(first));
        assert_eq!(candidate.stats(), completed);

        candidate.reset().or_invariant("destructive reset");
        assert!(candidate.peak_bytes() >= completed_peak);
        assert_eq!(candidate.resolved(input), None);
        let second = candidate
            .resolve(input, bound)
            .or_invariant("rebuilt h2 contract");
        assert_ne!(first, second);
    }
}
