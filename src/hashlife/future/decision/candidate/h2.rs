use std::fmt;

use super::{
    CandidateError, SymbolicCandidateStats, SymbolicClass, candidate_storage_error,
    next_symbolic_epoch,
};
use crate::hashlife::future::decision::contract::BoundaryCellContract;
use crate::hashlife::future::decision::manager::{
    ContractScope, DecisionLimits, DecisionManager, DecisionWorkReceipt, HARD_MAX_NODES,
    HARD_MAX_OPERATIONS, HARD_MAX_PRIMITIVE_WORK, ManagerBundle, NodeId, OperationAllowance,
    PublishedRoots, ScratchBudget, ScratchCharge,
};
use crate::hashlife::future::decision::template::{
    ComposableTemplate, CountRepresentation, VariableOrder,
};

const RECORD_LIMIT: usize = 128;

struct Record {
    bits: u64,
    class: SymbolicClass,
    contract: BoundaryCellContract,
}

struct PublishedRecords {
    records: Vec<Record>,
}

impl PublishedRoots for PublishedRecords {
    fn scope(&self) -> ContractScope {
        self.records[0].contract.scope
    }

    fn root_count(&self) -> usize {
        self.records
            .iter()
            .map(|record| record.contract.root_count())
            .sum()
    }

    fn visit_roots(&self, visitor: &mut dyn FnMut(NodeId)) {
        for record in &self.records {
            record.contract.visit_roots(visitor);
        }
    }

    fn set_scope(&mut self, scope: ContractScope) {
        for record in &mut self.records {
            record.contract.set_scope(scope);
        }
    }

    fn visit_roots_mut(&mut self, visitor: &mut dyn FnMut(&mut NodeId)) {
        for record in &mut self.records {
            record.contract.visit_roots_mut(visitor);
        }
    }
}

pub(super) struct H2LeafCandidate {
    pending_manager: Option<DecisionManager>,
    pending_records: Option<PublishedRecords>,
    bundle: Option<ManagerBundle<PublishedRecords>>,
    template: ComposableTemplate,
    budget: ScratchBudget,
    _records_charge: ScratchCharge,
    epoch: u64,
    classes: usize,
    merges: usize,
    operations: usize,
    work_receipt: DecisionWorkReceipt,
}

impl H2LeafCandidate {
    pub(super) fn new(byte_limit: usize) -> Result<Self, CandidateError> {
        Self::new_metered(byte_limit).0
    }

    pub(super) fn new_metered(
        byte_limit: usize,
    ) -> (Result<Self, CandidateError>, DecisionWorkReceipt) {
        let mut work_receipt = DecisionWorkReceipt::default();
        // Template initialization, token allocation, and budget locking remain unmetered.
        work_receipt.mark_incomplete();
        let result = (|| {
            let (mut budget, budget_receipt) = ScratchBudget::new_metered(byte_limit)?;
            work_receipt.merge(budget_receipt);
            let template =
                ComposableTemplate::new(8, 2, VariableOrder::PerimeterWithTimeCopies, &mut budget)?;
            let (manager, manager_receipt) = DecisionManager::new_metered(
                DecisionLimits {
                    max_nodes: HARD_MAX_NODES,
                    max_operations: HARD_MAX_OPERATIONS,
                    max_scratch_bytes: byte_limit,
                },
                &mut budget,
            );
            work_receipt.merge(manager_receipt);
            let manager = manager?;
            let (records, records_receipt) = budget.try_hold_vec_exact::<Record>(RECORD_LIMIT);
            work_receipt.merge(records_receipt);
            let (records, records_charge) = records.map_err(candidate_storage_error)?;
            Ok(Self {
                pending_manager: Some(manager),
                pending_records: Some(PublishedRecords { records }),
                bundle: None,
                template,
                budget,
                _records_charge: records_charge,
                epoch: next_symbolic_epoch()?,
                classes: 0,
                merges: 0,
                operations: 0,
                work_receipt,
            })
        })();
        (result, work_receipt)
    }

    fn records(&self) -> &[Record] {
        if let Some(bundle) = &self.bundle {
            &bundle.published().records
        } else if let Some(published) = &self.pending_records {
            &published.records
        } else {
            &[]
        }
    }

    pub(super) fn resolved(&self, bits: u64) -> Option<SymbolicClass> {
        self.records()
            .iter()
            .find(|record| record.bits == bits)
            .map(|record| record.class)
    }

    pub(super) fn resolve(
        &mut self,
        bits: u64,
        max_work: usize,
    ) -> Result<SymbolicClass, CandidateError> {
        if let Some(class) = self.resolved(bits) {
            return Ok(class);
        }
        if self.records().len() == RECORD_LIMIT {
            return Err(CandidateError::RecordLimit);
        }
        if max_work == 0 {
            return Err(CandidateError::WorkBudget);
        }
        let remaining_dispatches =
            HARD_MAX_OPERATIONS.saturating_sub(self.bundle.as_ref().map_or_else(
                || {
                    self.pending_manager
                        .as_ref()
                        .map_or(HARD_MAX_OPERATIONS, DecisionManager::operation_count)
                },
                |bundle| bundle.manager().operation_count(),
            ));
        let mut allowance = OperationAllowance::new(max_work as u128, remaining_dispatches);
        let outcome = if let Some(bundle) = &mut self.bundle {
            allowance.run(bundle.manager_mut(), |manager| {
                self.template
                    .build(&[bits], CountRepresentation::BooleanCircuit, manager)
            })
        } else {
            allowance.run(
                self.pending_manager
                    .as_mut()
                    .ok_or(CandidateError::Unavailable)?,
                |manager| {
                    self.template
                        .build(&[bits], CountRepresentation::BooleanCircuit, manager)
                },
            )
        };
        self.operations = self.operations.saturating_add(outcome.operations);
        self.work_receipt.merge(outcome.receipt);
        let contract = outcome.result?;

        let mut equivalent = None;
        if let Some(bundle) = &self.bundle {
            for record in &bundle.published().records {
                if contract.equivalent_to(&record.contract, bundle.manager())? {
                    equivalent = Some(record.class);
                    break;
                }
            }
        }
        let class = if let Some(class) = equivalent {
            self.merges += 1;
            class
        } else {
            let class = u32::try_from(self.classes).map_err(|_| CandidateError::IdentifierSpace)?;
            self.classes += 1;
            SymbolicClass {
                epoch: self.epoch,
                class,
            }
        };
        let record = Record {
            bits,
            class,
            contract,
        };
        if let Some(bundle) = &mut self.bundle {
            bundle.published_mut().records.push(record);
        } else {
            let mut published = self
                .pending_records
                .take()
                .ok_or(CandidateError::Unavailable)?;
            published.records.push(record);
            let manager = self
                .pending_manager
                .take()
                .ok_or(CandidateError::Unavailable)?;
            self.bundle = Some(ManagerBundle::new(manager, published)?);
        }
        Ok(class)
    }

    pub(super) fn compact(&mut self) -> Result<(), CandidateError> {
        if let Some(bundle) = &mut self.bundle {
            bundle.compact()?;
        } else if let Some(manager) = &mut self.pending_manager {
            // No roots have been published yet; retain arena capacity for reuse.
            manager.compact_unpublished()?;
        }
        Ok(())
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        self.budget.owned()
    }

    pub(super) fn peak_bytes(&self) -> usize {
        self.budget.peak()
    }

    pub(super) fn next_resolution_work_bound(&self) -> usize {
        let operations = self.bundle.as_ref().map_or_else(
            || {
                self.pending_manager
                    .as_ref()
                    .map_or(HARD_MAX_OPERATIONS, DecisionManager::operation_count)
            },
            |bundle| bundle.manager().operation_count(),
        );
        if operations < HARD_MAX_OPERATIONS {
            HARD_MAX_PRIMITIVE_WORK
        } else {
            0
        }
    }

    pub(super) fn stats(&self) -> SymbolicCandidateStats {
        SymbolicCandidateStats {
            ops: self.operations,
            classes: self.classes,
            merges: self.merges,
            records: self.records().len(),
        }
    }

    #[allow(
        dead_code,
        reason = "runtime accounting consumes candidate receipts in the next integration boundary"
    )]
    pub(super) const fn work_receipt(&self) -> DecisionWorkReceipt {
        self.work_receipt
    }
}

impl fmt::Debug for H2LeafCandidate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("H2LeafCandidate")
            .field("allocated_bytes", &self.allocated_bytes())
            .field("peak_bytes", &self.peak_bytes())
            .field("stats", &self.stats())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RequiredExt;
    use crate::hashlife::future::decision::manager::HARD_MAX_SCRATCH_BYTES;

    #[test]
    fn failed_first_derivation_compacts_unpublished_nodes_without_shrinking_capacity() {
        let mut candidate =
            H2LeafCandidate::new(HARD_MAX_SCRATCH_BYTES).or_invariant("bounded H2 candidate");
        const RESIDUE_TICKET: usize = 65_536;
        assert_eq!(
            candidate.resolve(0, RESIDUE_TICKET),
            Err(CandidateError::OperationBudget)
        );
        let nodes_before = candidate
            .pending_manager
            .as_ref()
            .map_or(0, DecisionManager::node_count);
        let node_capacity_before = candidate
            .pending_manager
            .as_ref()
            .map_or(0, DecisionManager::node_capacity);
        let retained_before = candidate.allocated_bytes();
        assert!(nodes_before > 2);

        candidate.compact().or_invariant("unpublished compaction");

        assert_eq!(
            candidate
                .pending_manager
                .as_ref()
                .map_or(0, DecisionManager::node_count),
            2
        );
        assert_eq!(
            candidate
                .pending_manager
                .as_ref()
                .map_or(0, DecisionManager::node_capacity),
            node_capacity_before
        );
        assert!(candidate.allocated_bytes() <= retained_before);
        assert_eq!(
            candidate.resolve(0, RESIDUE_TICKET),
            Err(CandidateError::OperationBudget)
        );
    }
}
