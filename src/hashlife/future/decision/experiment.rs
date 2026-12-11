use super::manager::{
    DecisionLimits, DecisionManager, Exhaustion, HARD_MAX_SCRATCH_BYTES, ScratchBudget,
};
use super::template::{ContractTemplate, CountRepresentation, VariableOrder};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExperimentCase {
    pub(super) initial: u64,
    pub(super) horizon: u8,
    pub(super) order: VariableOrder,
    pub(super) representation: CountRepresentation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExperimentReport {
    pub(super) nodes: usize,
    pub(super) operations: usize,
    pub(super) expanded_apply_operations: usize,
    pub(super) logical_outputs: usize,
    pub(super) scratch_bytes: usize,
    pub(super) result: Result<(), Exhaustion>,
}

pub(crate) fn run_8x8_experiment(case: ExperimentCase) -> ExperimentReport {
    let mut scratch = match ScratchBudget::new(HARD_MAX_SCRATCH_BYTES) {
        Ok(scratch) => scratch,
        Err(error) => return empty_report(error),
    };
    let template = match ContractTemplate::new(8, case.horizon, case.order, &mut scratch) {
        Ok(template) => template,
        Err(error) => return empty_report(error),
    };
    let mut manager = match DecisionManager::new(DecisionLimits::DIAGNOSTIC, &mut scratch) {
        Ok(manager) => manager,
        Err(error) => return empty_report(error),
    };
    let result = template
        .build(case.initial, case.representation, &mut manager)
        .map(|contract| {
            contract.outgoing_len()
                * match case.representation {
                    CountRepresentation::BooleanCircuit => 2,
                    CountRepresentation::SmallIntegerTerminals => 1,
                }
                + contract.terminal_len()
        });
    ExperimentReport {
        nodes: manager.node_count(),
        operations: manager.operation_count(),
        expanded_apply_operations: manager.expanded_apply_count(),
        logical_outputs: result.unwrap_or(0),
        scratch_bytes: scratch.peak(),
        result: result.map(|_| ()),
    }
}

fn empty_report(error: Exhaustion) -> ExperimentReport {
    ExperimentReport {
        nodes: 0,
        operations: 0,
        expanded_apply_operations: 0,
        logical_outputs: 0,
        scratch_bytes: 0,
        result: Err(error),
    }
}
