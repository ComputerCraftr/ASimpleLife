use super::manager::{
    ContractScope, DecisionManager, Exhaustion, NodeId, ScratchCharge, TemplateToken,
};
use super::template::{CountRepresentation, VariableOrder};

pub(super) const MAX_WIDTH: usize = 16;
pub(super) const MAX_CELLS: usize = MAX_WIDTH * MAX_WIDTH;
pub(super) const MAX_RING: usize = 4 * MAX_WIDTH + 4;
pub(super) const MAX_HORIZON: usize = 2;
pub(super) const MAX_INPUTS: usize = MAX_RING * MAX_HORIZON;
pub(super) const MAX_OUTGOING: usize = MAX_INPUTS;
pub(super) const MAX_BOUNDARY: usize = 4 * MAX_WIDTH - 4;
pub(super) const MAX_PORTS: usize = MAX_BOUNDARY * MAX_HORIZON;
pub(super) const MAX_LIMBS: usize = MAX_CELLS / u64::BITS as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ContractVersion {
    #[cfg(test)]
    CountsV1,
    BoundaryCellsV2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Neighborhood {
    Moore,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LifeRule {
    ConwayB3S23,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CoordinateOrder {
    RowMajor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TerminalEncoding {
    BooleanCellState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SynchronousStateSemantics {
    PreStepPortsPostHorizonTerminal,
}

/// Complete value identity for symbolic future roots. Manager/template tokens
/// remain provenance guards and are deliberately not part of this identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FutureContract {
    pub(super) version: ContractVersion,
    pub(super) width: u8,
    pub(super) horizon: u8,
    pub(super) variable_order: VariableOrder,
    pub(super) count_representation: CountRepresentation,
    pub(super) neighborhood: Neighborhood,
    pub(super) radius: u8,
    pub(super) rule: LifeRule,
    pub(super) coordinate_order: CoordinateOrder,
    pub(super) terminal_encoding: TerminalEncoding,
    pub(super) state_semantics: SynchronousStateSemantics,
}

impl FutureContract {
    pub(super) const fn new(
        version: ContractVersion,
        width: u8,
        horizon: u8,
        variable_order: VariableOrder,
        count_representation: CountRepresentation,
    ) -> Self {
        Self {
            version,
            width,
            horizon,
            variable_order,
            count_representation,
            neighborhood: Neighborhood::Moore,
            radius: 1,
            rule: LifeRule::ConwayB3S23,
            coordinate_order: CoordinateOrder::RowMajor,
            terminal_encoding: TerminalEncoding::BooleanCellState,
            state_semantics: SynchronousStateSemantics::PreStepPortsPostHorizonTerminal,
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AssignmentIdentity {
    template: TemplateToken,
    version: ContractVersion,
    width: u8,
    horizon: u8,
    order: VariableOrder,
}

#[cfg(test)]
impl AssignmentIdentity {
    pub(super) fn new(template: TemplateToken, contract: FutureContract) -> Self {
        Self {
            template,
            version: contract.version,
            width: contract.width,
            horizon: contract.horizon,
            order: contract.variable_order,
        }
    }

    pub(super) fn matches(self, template: TemplateToken, contract: FutureContract) -> bool {
        self == Self::new(template, contract)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CountRoots {
    Boolean([NodeId; 2]),
    Integer(NodeId),
}

#[cfg(test)]
pub(super) struct ContractAssignment {
    identity: AssignmentIdentity,
    values: [bool; MAX_INPUTS],
    len: usize,
}

#[cfg(test)]
impl ContractAssignment {
    pub(super) fn new(identity: AssignmentIdentity, len: usize) -> Result<Self, Exhaustion> {
        if len > MAX_INPUTS {
            return Err(Exhaustion::IdentifierSpace);
        }
        Ok(Self {
            identity,
            values: [false; MAX_INPUTS],
            len,
        })
    }

    pub(super) fn set(&mut self, index: usize, value: bool) -> Result<(), Exhaustion> {
        let slot = self
            .values
            .get_mut(index)
            .filter(|_| index < self.len)
            .ok_or(Exhaustion::IdentifierSpace)?;
        *slot = value;
        Ok(())
    }

    pub(super) fn values(&self) -> &[bool] {
        &self.values[..self.len]
    }

    fn matches(&self, template: TemplateToken, contract: FutureContract) -> bool {
        self.identity.matches(template, contract)
    }
}

pub(super) struct BoundaryCellContract {
    pub(super) _scratch_charge: ScratchCharge,
    pub(super) template: TemplateToken,
    pub(super) identity: FutureContract,
    pub(super) scope: ContractScope,
    pub(super) outgoing: [CountRoots; MAX_OUTGOING],
    pub(super) outgoing_len: usize,
    pub(super) boundary: [NodeId; MAX_PORTS],
    pub(super) boundary_len: usize,
    pub(super) boundary_per_tick: usize,
    pub(super) terminal: [NodeId; MAX_CELLS],
    pub(super) terminal_len: usize,
}

impl BoundaryCellContract {
    pub(super) fn equivalent_to(
        &self,
        other: &Self,
        manager: &DecisionManager,
    ) -> Result<bool, Exhaustion> {
        if !manager.owns(self.scope) || !manager.owns(other.scope) {
            return Err(Exhaustion::ScopeMismatch);
        }
        Ok(self.structurally_equal(other))
    }

    #[cfg(test)]
    pub(super) fn evaluate_outgoing(
        &self,
        manager: &DecisionManager,
        index: usize,
        assignment: &ContractAssignment,
    ) -> Result<u64, Exhaustion> {
        evaluate_count(
            manager,
            self.scope,
            self.template,
            self.identity,
            *self
                .outgoing
                .get(index)
                .filter(|_| index < self.outgoing_len)
                .ok_or(Exhaustion::IdentifierSpace)?,
            assignment,
        )
    }

    #[cfg(test)]
    pub(super) fn evaluate_boundary(
        &self,
        manager: &DecisionManager,
        tick: usize,
        index: usize,
        assignment: &ContractAssignment,
    ) -> Result<u64, Exhaustion> {
        let offset = tick
            .checked_mul(self.boundary_per_tick)
            .and_then(|base| base.checked_add(index))
            .ok_or(Exhaustion::IdentifierSpace)?;
        evaluate_root(
            manager,
            self.scope,
            self.template,
            self.identity,
            *self
                .boundary
                .get(offset)
                .filter(|_| offset < self.boundary_len && index < self.boundary_per_tick)
                .ok_or(Exhaustion::IdentifierSpace)?,
            assignment,
        )
    }

    #[cfg(test)]
    pub(super) fn evaluate_terminal(
        &self,
        manager: &DecisionManager,
        index: usize,
        assignment: &ContractAssignment,
    ) -> Result<u64, Exhaustion> {
        evaluate_root(
            manager,
            self.scope,
            self.template,
            self.identity,
            *self
                .terminal
                .get(index)
                .filter(|_| index < self.terminal_len)
                .ok_or(Exhaustion::IdentifierSpace)?,
            assignment,
        )
    }

    fn structurally_equal(&self, other: &Self) -> bool {
        self.template == other.template
            && self.identity == other.identity
            && self.scope == other.scope
            && self.outgoing_len == other.outgoing_len
            && self.boundary_len == other.boundary_len
            && self.boundary_per_tick == other.boundary_per_tick
            && self.terminal_len == other.terminal_len
            && self.outgoing[..self.outgoing_len] == other.outgoing[..other.outgoing_len]
            && self.boundary[..self.boundary_len] == other.boundary[..other.boundary_len]
            && self.terminal[..self.terminal_len] == other.terminal[..other.terminal_len]
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct D4Permutation {
    pub(super) inputs: [u16; MAX_INPUTS],
    pub(super) input_len: usize,
    pub(super) ports: [u16; MAX_PORTS],
    pub(super) port_len: usize,
    pub(super) outgoing: [u16; MAX_OUTGOING],
    pub(super) outgoing_len: usize,
    pub(super) terminal: [u16; MAX_CELLS],
    pub(super) terminal_len: usize,
}

#[cfg(test)]
fn evaluate_count(
    manager: &DecisionManager,
    scope: ContractScope,
    template: TemplateToken,
    contract: FutureContract,
    roots: CountRoots,
    assignment: &ContractAssignment,
) -> Result<u64, Exhaustion> {
    if !manager.owns(scope) || !assignment.matches(template, contract) {
        return Err(Exhaustion::ScopeMismatch);
    }
    match roots {
        CountRoots::Integer(root) => manager
            .evaluate(root, assignment.values())
            .ok_or(Exhaustion::IdentifierSpace),
        CountRoots::Boolean([low, high]) => {
            let low = manager
                .evaluate(low, assignment.values())
                .ok_or(Exhaustion::IdentifierSpace)?;
            let high = manager
                .evaluate(high, assignment.values())
                .ok_or(Exhaustion::IdentifierSpace)?;
            Ok(low + 2 * high)
        }
    }
}

#[cfg(test)]
fn evaluate_root(
    manager: &DecisionManager,
    scope: ContractScope,
    template: TemplateToken,
    contract: FutureContract,
    root: NodeId,
    assignment: &ContractAssignment,
) -> Result<u64, Exhaustion> {
    if !manager.owns(scope) || !assignment.matches(template, contract) {
        return Err(Exhaustion::ScopeMismatch);
    }
    manager
        .evaluate(root, assignment.values())
        .ok_or(Exhaustion::IdentifierSpace)
}
