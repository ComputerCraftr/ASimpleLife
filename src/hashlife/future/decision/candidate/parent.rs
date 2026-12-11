use std::fmt;

use super::{
    CandidateError, CandidateHorizon, SymbolicCandidateStats, SymbolicClass,
    candidate_storage_error, next_symbolic_epoch,
};
use crate::hashlife::future::decision::composition::compose_children;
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
    quadrants: [u64; 4],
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

pub(super) struct ParentCandidate {
    source: DecisionManager,
    pending_destination: Option<DecisionManager>,
    pending_records: Option<PublishedRecords>,
    bundle: Option<ManagerBundle<PublishedRecords>>,
    child: ComposableTemplate,
    parent: ComposableTemplate,
    budget: ScratchBudget,
    _records_charge: ScratchCharge,
    epoch: u64,
    classes: usize,
    merges: usize,
    operations: usize,
    work_receipt: DecisionWorkReceipt,
}

impl ParentCandidate {
    pub(super) fn new(
        byte_limit: usize,
        horizon: CandidateHorizon,
    ) -> Result<Self, CandidateError> {
        Self::new_metered(byte_limit, horizon).0
    }

    pub(super) fn new_metered(
        byte_limit: usize,
        horizon: CandidateHorizon,
    ) -> (Result<Self, CandidateError>, DecisionWorkReceipt) {
        let mut work_receipt = DecisionWorkReceipt::default();
        // Template initialization, token allocation, and budget locking remain unmetered.
        work_receipt.mark_incomplete();
        let result = (|| {
            let (mut budget, budget_receipt) = ScratchBudget::new_metered(byte_limit)?;
            work_receipt.merge(budget_receipt);
            let child = ComposableTemplate::new(
                8,
                horizon.ticks(),
                VariableOrder::PerimeterWithTimeCopies,
                &mut budget,
            )?;
            let parent = ComposableTemplate::new(
                16,
                horizon.ticks(),
                VariableOrder::PerimeterWithTimeCopies,
                &mut budget,
            )?;
            let limits = DecisionLimits {
                max_nodes: HARD_MAX_NODES,
                max_operations: HARD_MAX_OPERATIONS,
                max_scratch_bytes: byte_limit,
            };
            let (source, source_receipt) = DecisionManager::new_metered(limits, &mut budget);
            work_receipt.merge(source_receipt);
            let source = source?;
            let (destination, destination_receipt) =
                DecisionManager::new_metered(limits, &mut budget);
            work_receipt.merge(destination_receipt);
            let destination = destination?;
            let (records, records_receipt) = budget.try_hold_vec_exact::<Record>(RECORD_LIMIT);
            work_receipt.merge(records_receipt);
            let (records, records_charge) = records.map_err(candidate_storage_error)?;
            Ok(Self {
                source,
                pending_destination: Some(destination),
                pending_records: Some(PublishedRecords { records }),
                bundle: None,
                child,
                parent,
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

    pub(super) fn resolved(&self, quadrants: [u64; 4]) -> Option<SymbolicClass> {
        self.records()
            .iter()
            .find(|record| record.quadrants == quadrants)
            .map(|record| record.class)
    }

    pub(super) fn resolve(
        &mut self,
        quadrants: [u64; 4],
        max_work: usize,
    ) -> Result<SymbolicClass, CandidateError> {
        if let Some(class) = self.resolved(quadrants) {
            return Ok(class);
        }
        if self.records().len() == RECORD_LIMIT {
            return Err(CandidateError::RecordLimit);
        }
        if max_work == 0 {
            return Err(CandidateError::WorkBudget);
        }
        let remaining_epoch = HARD_MAX_OPERATIONS.saturating_sub(
            self.source.operation_count()
                + self.bundle.as_ref().map_or_else(
                    || {
                        self.pending_destination
                            .as_ref()
                            .map_or(HARD_MAX_OPERATIONS, DecisionManager::operation_count)
                    },
                    |bundle| bundle.manager().operation_count(),
                ),
        );
        let mut allowance = OperationAllowance::new(max_work as u128, remaining_epoch);
        let children = allowance.run(&mut self.source, |source| {
            Ok([
                self.child
                    .build(&[quadrants[0]], CountRepresentation::BooleanCircuit, source)?,
                self.child
                    .build(&[quadrants[1]], CountRepresentation::BooleanCircuit, source)?,
                self.child
                    .build(&[quadrants[2]], CountRepresentation::BooleanCircuit, source)?,
                self.child
                    .build(&[quadrants[3]], CountRepresentation::BooleanCircuit, source)?,
            ])
        });
        self.operations = self.operations.saturating_add(children.operations);
        self.work_receipt.merge(children.receipt);
        let [northwest, northeast, southwest, southeast] = children.result?;
        let destination = if let Some(bundle) = &mut self.bundle {
            bundle.manager_mut()
        } else {
            self.pending_destination
                .as_mut()
                .ok_or(CandidateError::Unavailable)?
        };
        let composed = allowance.run(destination, |destination| {
            compose_children(
                &self.parent,
                [&self.child; 4],
                [&self.source; 4],
                [&northwest, &northeast, &southwest, &southeast],
                CountRepresentation::BooleanCircuit,
                destination,
            )
        });
        self.operations = self.operations.saturating_add(composed.operations);
        self.work_receipt.merge(composed.receipt);
        let contract = composed.result?;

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
            quadrants,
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
            let destination = self
                .pending_destination
                .take()
                .ok_or(CandidateError::Unavailable)?;
            self.bundle = Some(ManagerBundle::new(destination, published)?);
        }
        Ok(class)
    }

    pub(super) fn compact(&mut self) -> Result<(), CandidateError> {
        self.source.compact_unpublished()?;
        if let Some(bundle) = &mut self.bundle {
            bundle.compact()?;
        } else if let Some(destination) = &mut self.pending_destination {
            destination.compact_unpublished()?;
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
        let destination_operations = self.bundle.as_ref().map_or_else(
            || {
                self.pending_destination
                    .as_ref()
                    .map_or(HARD_MAX_OPERATIONS, DecisionManager::operation_count)
            },
            |bundle| bundle.manager().operation_count(),
        );
        if self.source.operation_count() + destination_operations < HARD_MAX_OPERATIONS {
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

impl fmt::Debug for ParentCandidate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ParentCandidate")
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

    #[test]
    fn failed_derivation_respects_aggregate_work_nodes_and_bytes() {
        let mut candidate = ParentCandidate::new(
            super::super::SymbolicCandidate::MAX_BYTES,
            CandidateHorizon::Two,
        )
        .or_invariant("parent candidate");

        assert_eq!(
            candidate.resolve([u64::MAX; 4], 4_096),
            Err(CandidateError::OperationBudget)
        );
        let usage = candidate.budget.usage();
        assert!(candidate.stats().ops <= 4_096);
        assert_eq!(candidate.stats().records, 0);
        assert!(usage.retained_nodes <= HARD_MAX_NODES);
        assert_eq!(usage.transient_nodes, 0);
        assert!(usage.retained_bytes <= usage.limit_bytes);
        assert_eq!(usage.transient_bytes, 0);
    }
}
