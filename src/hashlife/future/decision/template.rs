#[cfg(test)]
use super::contract::{AssignmentIdentity, ContractAssignment, D4Permutation};
use super::contract::{
    BoundaryCellContract, ContractVersion, CountRoots as V2CountRoots, FutureContract,
    MAX_BOUNDARY as V2_MAX_BOUNDARY, MAX_CELLS as V2_MAX_CELLS, MAX_INPUTS as V2_MAX_INPUTS,
    MAX_LIMBS, MAX_OUTGOING as V2_MAX_OUTGOING, MAX_PORTS as V2_MAX_PORTS, MAX_RING as V2_MAX_RING,
    MAX_WIDTH,
};
use super::manager::ContractScope;
use super::manager::{
    DecisionManager, Exhaustion, NodeId, ScratchBudget, ScratchCharge, TemplateToken,
    new_template_token,
};
#[cfg(test)]
use crate::symmetry::D4Symmetry;
use std::mem::size_of;
#[cfg(test)]
const MAX_CELLS: usize = 64;
#[cfg(test)]
const MAX_RING: usize = 36;
#[cfg(test)]
const MAX_INPUTS: usize = 72;
#[cfg(test)]
const MAX_OUTGOING: usize = 72;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VariableOrder {
    #[cfg(test)]
    TimeMajorRowMajor,
    #[cfg(test)]
    MortonWithTimeCopies,
    PerimeterWithTimeCopies,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CountRepresentation {
    BooleanCircuit,
    #[cfg(test)]
    SmallIntegerTerminals,
}
impl CountRepresentation {
    const fn code(self) -> u8 {
        match self {
            Self::BooleanCircuit => 0,
            #[cfg(test)]
            Self::SmallIntegerTerminals => 1,
        }
    }
}

#[derive(Clone, Copy)]
enum Neighbor {
    Interior(u8),
    Exterior(u8),
}
#[derive(Clone, Copy)]
struct CellTopology {
    neighbors: [Neighbor; 8],
}
#[derive(Clone, Copy)]
struct ObservationTopology {
    cells: [u8; 3],
    len: u8,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CountRoots {
    Boolean([NodeId; 2]),
    Integer(NodeId),
}

#[cfg(test)]
pub(super) struct Assignment {
    identity: AssignmentIdentity,
    values: [bool; MAX_INPUTS],
    len: usize,
}
#[cfg(test)]
impl Assignment {
    pub(super) fn values(&self) -> &[bool] {
        &self.values[..self.len]
    }

    fn matches(&self, template: TemplateToken, contract: FutureContract) -> bool {
        self.identity.matches(template, contract)
    }
}

#[cfg(test)]
pub(super) struct SymbolicContract {
    _scratch_charge: ScratchCharge,
    template: TemplateToken,
    identity: FutureContract,
    scope: ContractScope,
    outgoing: [CountRoots; MAX_OUTGOING],
    outgoing_len: usize,
    terminal: [NodeId; MAX_CELLS],
    terminal_len: usize,
}
#[cfg(test)]
impl SymbolicContract {
    pub(super) fn outgoing_len(&self) -> usize {
        self.outgoing_len
    }

    pub(super) fn terminal_len(&self) -> usize {
        self.terminal_len
    }

    pub(super) fn equivalent_to(
        &self,
        other: &Self,
        manager: &DecisionManager,
    ) -> Result<bool, Exhaustion> {
        if !manager.owns(self.scope) || !manager.owns(other.scope) {
            return Err(Exhaustion::ScopeMismatch);
        }
        Ok(self.identity == other.identity
            && self.scope == other.scope
            && self.outgoing_len == other.outgoing_len
            && self.terminal_len == other.terminal_len
            && self.outgoing[..self.outgoing_len] == other.outgoing[..other.outgoing_len]
            && self.terminal[..self.terminal_len] == other.terminal[..other.terminal_len])
    }

    pub(super) fn evaluate_outgoing(
        &self,
        manager: &DecisionManager,
        index: usize,
        assignment: &Assignment,
    ) -> Result<u64, Exhaustion> {
        if !manager.owns(self.scope) || !assignment.matches(self.template, self.identity) {
            return Err(Exhaustion::ScopeMismatch);
        }
        match *self
            .outgoing
            .get(index)
            .filter(|_| index < self.outgoing_len)
            .ok_or(Exhaustion::IdentifierSpace)?
        {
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

    pub(super) fn evaluate_terminal(
        &self,
        manager: &DecisionManager,
        index: usize,
        assignment: &Assignment,
    ) -> Result<u64, Exhaustion> {
        if !manager.owns(self.scope)
            || !assignment.matches(self.template, self.identity)
            || index >= self.terminal_len
        {
            return Err(Exhaustion::ScopeMismatch);
        }
        manager
            .evaluate(self.terminal[index], assignment.values())
            .ok_or(Exhaustion::IdentifierSpace)
    }
}

#[cfg(test)]
pub(crate) struct ContractTemplate {
    _scratch_charge: ScratchCharge,
    scratch_budget: ScratchBudget,
    token: TemplateToken,
    width: u8,
    horizon: u8,
    order: VariableOrder,
    ring: [(i16, i16); MAX_RING],
    ring_len: usize,
    cells: [CellTopology; MAX_CELLS],
    observations: [ObservationTopology; MAX_RING],
    exterior_variables: [u16; MAX_INPUTS],
}
#[cfg(test)]
impl ContractTemplate {
    pub(super) fn new_composable(
        width: u8,
        horizon: u8,
        order: VariableOrder,
        scratch: &mut ScratchBudget,
    ) -> Result<ComposableTemplate, Exhaustion> {
        ComposableTemplate::new(width, horizon, order, scratch)
    }

    pub(super) fn new(
        width: u8,
        horizon: u8,
        order: VariableOrder,
        scratch: &mut ScratchBudget,
    ) -> Result<Self, Exhaustion> {
        if !(2..=8).contains(&width) || !(1..=2).contains(&horizon) {
            return Err(Exhaustion::IdentifierSpace);
        }
        let fixed_scratch = size_of::<Self>();
        let scratch_charge = scratch.hold(fixed_scratch)?;
        let token = new_template_token()?;
        let mut template = Self {
            _scratch_charge: scratch_charge,
            scratch_budget: scratch.clone(),
            token,
            width,
            horizon,
            order,
            ring: [(0, 0); MAX_RING],
            ring_len: 0,
            cells: [CellTopology {
                neighbors: [Neighbor::Interior(0); 8],
            }; MAX_CELLS],
            observations: [ObservationTopology {
                cells: [0; 3],
                len: 0,
            }; MAX_RING],
            exterior_variables: [0; MAX_INPUTS],
        };
        template.initialize_ring()?;
        template.initialize_cells()?;
        template.initialize_observations()?;
        template.initialize_variables(order)?;
        Ok(template)
    }

    pub(super) fn ring_len(&self) -> usize {
        self.ring_len
    }

    pub(super) fn identity(&self, representation: CountRepresentation) -> FutureContract {
        FutureContract::new(
            ContractVersion::CountsV1,
            self.width,
            self.horizon,
            self.order,
            representation,
        )
    }

    pub(super) fn assignment(&self, exterior_by_tick: &[u64]) -> Result<Assignment, Exhaustion> {
        if exterior_by_tick.len() != usize::from(self.horizon) {
            return Err(Exhaustion::IdentifierSpace);
        }
        let len = self.ring_len * usize::from(self.horizon);
        let mut assignment = Assignment {
            identity: AssignmentIdentity::new(
                self.token,
                self.identity(CountRepresentation::BooleanCircuit),
            ),
            values: [false; MAX_INPUTS],
            len,
        };
        for (tick, &exterior) in exterior_by_tick.iter().enumerate() {
            for ring in 0..self.ring_len {
                let logical = tick * self.ring_len + ring;
                let variable = usize::from(self.exterior_variables[logical]);
                assignment.values[variable] = exterior & (1_u64 << ring) != 0;
            }
        }
        Ok(assignment)
    }

    pub(super) fn build(
        &self,
        initial: u64,
        representation: CountRepresentation,
        manager: &mut DecisionManager,
    ) -> Result<SymbolicContract, Exhaustion> {
        if !manager.shares_budget(&self.scratch_budget) {
            return Err(Exhaustion::ScopeMismatch);
        }
        let work_bytes = 2_usize
            .checked_mul(size_of::<[NodeId; MAX_CELLS]>())
            .and_then(|bytes| bytes.checked_add(2 * size_of::<[NodeId; 8]>()))
            .ok_or(Exhaustion::ByteBudget)?;
        let _work_charge = self.scratch_budget.hold(work_bytes)?;
        let contract_charge = self.scratch_budget.hold(size_of::<SymbolicContract>())?;
        let scope = manager.begin_contract(self.token, representation.code())?;
        let cell_len = usize::from(self.width) * usize::from(self.width);
        let mut cells = [NodeId::FALSE; MAX_CELLS];
        for (cell, slot) in cells[..cell_len].iter_mut().enumerate() {
            *slot = if initial & (1_u64 << cell) == 0 {
                NodeId::FALSE
            } else {
                NodeId::TRUE
            };
        }
        let empty_count = match representation {
            CountRepresentation::BooleanCircuit => CountRoots::Boolean([NodeId::FALSE; 2]),
            CountRepresentation::SmallIntegerTerminals => CountRoots::Integer(NodeId::FALSE),
        };
        let mut contract = SymbolicContract {
            _scratch_charge: contract_charge,
            template: self.token,
            identity: self.identity(representation),
            scope,
            outgoing: [empty_count; MAX_OUTGOING],
            outgoing_len: 0,
            terminal: [NodeId::FALSE; MAX_CELLS],
            terminal_len: cell_len,
        };
        for tick in 0..self.horizon {
            self.capture_outgoing(manager, &cells, representation, &mut contract)?;
            cells = self.step(manager, &cells, tick, representation)?;
        }
        contract.terminal[..cell_len].copy_from_slice(&cells[..cell_len]);
        Ok(contract)
    }

    fn capture_outgoing(
        &self,
        manager: &mut DecisionManager,
        cells: &[NodeId; MAX_CELLS],
        representation: CountRepresentation,
        contract: &mut SymbolicContract,
    ) -> Result<(), Exhaustion> {
        for topology in &self.observations[..self.ring_len] {
            let mut inputs = [NodeId::FALSE; 8];
            for index in 0..usize::from(topology.len) {
                inputs[index] = cells[usize::from(topology.cells[index])];
            }
            contract.outgoing[contract.outgoing_len] = match representation {
                CountRepresentation::BooleanCircuit => {
                    let bits = boolean_count(manager, &inputs[..usize::from(topology.len)])?;
                    CountRoots::Boolean([bits[0], bits[1]])
                }
                CountRepresentation::SmallIntegerTerminals => CountRoots::Integer(integer_count(
                    manager,
                    &inputs[..usize::from(topology.len)],
                )?),
            };
            contract.outgoing_len += 1;
        }
        Ok(())
    }

    fn step(
        &self,
        manager: &mut DecisionManager,
        cells: &[NodeId; MAX_CELLS],
        tick: u8,
        representation: CountRepresentation,
    ) -> Result<[NodeId; MAX_CELLS], Exhaustion> {
        let cell_len = usize::from(self.width) * usize::from(self.width);
        let mut next = [NodeId::FALSE; MAX_CELLS];
        for cell in 0..cell_len {
            let mut neighbors = [NodeId::FALSE; 8];
            for (index, neighbor) in self.cells[cell].neighbors.iter().enumerate() {
                neighbors[index] = match *neighbor {
                    Neighbor::Interior(index) => cells[usize::from(index)],
                    Neighbor::Exterior(ring) => {
                        manager.variable(self.exterior_variable(tick, ring))?
                    }
                };
            }
            let (born, survives) = match representation {
                CountRepresentation::BooleanCircuit => {
                    let bits = boolean_count(manager, &neighbors)?;
                    (
                        boolean_equals(manager, bits, 3)?,
                        boolean_equals(manager, bits, 2)?,
                    )
                }
                CountRepresentation::SmallIntegerTerminals => {
                    let count = integer_count(manager, &neighbors)?;
                    (manager.equals(count, 3)?, manager.equals(count, 2)?)
                }
            };
            let retained = manager.and(cells[cell], survives)?;
            next[cell] = manager.or(born, retained)?;
        }
        Ok(next)
    }

    fn initialize_ring(&mut self) -> Result<(), Exhaustion> {
        let width = i16::from(self.width);
        for y in -1..=width {
            for x in -1..=width {
                if x == -1 || y == -1 || x == width || y == width {
                    let slot = self
                        .ring
                        .get_mut(self.ring_len)
                        .ok_or(Exhaustion::IdentifierSpace)?;
                    *slot = (x, y);
                    self.ring_len += 1;
                }
            }
        }
        Ok(())
    }

    fn initialize_cells(&mut self) -> Result<(), Exhaustion> {
        for y in 0..self.width {
            for x in 0..self.width {
                let cell = usize::from(y) * usize::from(self.width) + usize::from(x);
                let mut neighbor_index = 0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let (nx, ny) = (i16::from(x) + dx, i16::from(y) + dy);
                        self.cells[cell].neighbors[neighbor_index] = if self.inside(nx, ny) {
                            Neighbor::Interior(self.cell_index(nx, ny)?)
                        } else {
                            Neighbor::Exterior(self.ring_index(nx, ny)?)
                        };
                        neighbor_index += 1;
                    }
                }
            }
        }
        Ok(())
    }

    fn initialize_observations(&mut self) -> Result<(), Exhaustion> {
        for ring in 0..self.ring_len {
            let (x, y) = self.ring[ring];
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (x + dx, y + dy);
                    if self.inside(nx, ny) {
                        let cell = self.cell_index(nx, ny)?;
                        let topology = &mut self.observations[ring];
                        let index = usize::from(topology.len);
                        topology.cells[index] = cell;
                        topology.len += 1;
                    }
                }
            }
        }
        Ok(())
    }

    fn initialize_variables(&mut self, order: VariableOrder) -> Result<(), Exhaustion> {
        for tick in 0..self.horizon {
            for ring in 0..self.ring_len {
                let logical = usize::from(tick) * self.ring_len + ring;
                let rank = match order {
                    VariableOrder::TimeMajorRowMajor => logical,
                    VariableOrder::MortonWithTimeCopies => {
                        self.spatial_rank(ring, SpatialOrder::Morton)? * usize::from(self.horizon)
                            + usize::from(tick)
                    }
                    VariableOrder::PerimeterWithTimeCopies => {
                        self.spatial_rank(ring, SpatialOrder::Perimeter)?
                            * usize::from(self.horizon)
                            + usize::from(tick)
                    }
                };
                self.exterior_variables[logical] =
                    u16::try_from(rank).map_err(|_| Exhaustion::IdentifierSpace)?;
            }
        }
        Ok(())
    }

    fn spatial_rank(&self, ring: usize, order: SpatialOrder) -> Result<usize, Exhaustion> {
        let target = spatial_key(self.ring[ring], self.width, order)?;
        Ok(self.ring[..self.ring_len]
            .iter()
            .filter(|&&coordinate| {
                spatial_key(coordinate, self.width, order).is_ok_and(|key| key < target)
            })
            .count())
    }

    fn exterior_variable(&self, tick: u8, ring: u8) -> u16 {
        self.exterior_variables[usize::from(tick) * self.ring_len + usize::from(ring)]
    }

    fn inside(&self, x: i16, y: i16) -> bool {
        x >= 0 && y >= 0 && x < i16::from(self.width) && y < i16::from(self.width)
    }

    fn cell_index(&self, x: i16, y: i16) -> Result<u8, Exhaustion> {
        let x = u8::try_from(x).map_err(|_| Exhaustion::IdentifierSpace)?;
        let y = u8::try_from(y).map_err(|_| Exhaustion::IdentifierSpace)?;
        y.checked_mul(self.width)
            .and_then(|row| row.checked_add(x))
            .ok_or(Exhaustion::IdentifierSpace)
    }

    fn ring_index(&self, x: i16, y: i16) -> Result<u8, Exhaustion> {
        self.ring[..self.ring_len]
            .iter()
            .position(|&coordinate| coordinate == (x, y))
            .and_then(|index| u8::try_from(index).ok())
            .ok_or(Exhaustion::IdentifierSpace)
    }
}

#[path = "template_v2.rs"]
mod template_v2;
pub(super) use template_v2::ComposableTemplate;

#[derive(Clone, Copy)]
enum SpatialOrder {
    #[cfg(test)]
    Morton,
    Perimeter,
}

fn spatial_key(
    coordinate: (i16, i16),
    width: u8,
    order: SpatialOrder,
) -> Result<(u16, u16), Exhaustion> {
    let (x, y) = coordinate;
    let shifted_x = u16::try_from(x + 1).map_err(|_| Exhaustion::IdentifierSpace)?;
    let shifted_y = u16::try_from(y + 1).map_err(|_| Exhaustion::IdentifierSpace)?;
    Ok(match order {
        #[cfg(test)]
        SpatialOrder::Morton => (morton(shifted_x, shifted_y), 0),
        SpatialOrder::Perimeter => {
            let side = u16::from(width) + 2;
            let last = side - 1;
            let position = if shifted_y == 0 {
                shifted_x
            } else if shifted_x == last {
                last + shifted_y
            } else if shifted_y == last {
                3 * last - shifted_x
            } else {
                4 * last - shifted_y
            };
            (position, 0)
        }
    })
}

#[cfg(test)]
fn integer_count(manager: &mut DecisionManager, inputs: &[NodeId]) -> Result<NodeId, Exhaustion> {
    let mut count = NodeId::FALSE;
    for &input in inputs {
        count = manager.add(count, input)?;
    }
    Ok(count)
}

fn boolean_count(
    manager: &mut DecisionManager,
    inputs: &[NodeId],
) -> Result<[NodeId; 4], Exhaustion> {
    let mut bits = [NodeId::FALSE; 4];
    for &input in inputs {
        let mut carry = input;
        for bit in &mut bits {
            let sum = manager.xor(*bit, carry)?;
            carry = manager.and(*bit, carry)?;
            *bit = sum;
        }
    }
    Ok(bits)
}

fn boolean_equals(
    manager: &mut DecisionManager,
    bits: [NodeId; 4],
    value: u8,
) -> Result<NodeId, Exhaustion> {
    let mut equal = NodeId::TRUE;
    for (bit, root) in bits.into_iter().enumerate() {
        let expected = value & (1_u8 << bit) != 0;
        let term = if expected { root } else { manager.not(root)? };
        equal = manager.and(equal, term)?;
    }
    Ok(equal)
}

#[cfg(test)]
fn morton(x: u16, y: u16) -> u16 {
    let mut result = 0_u16;
    for bit in 0..8 {
        result |= ((x >> bit) & 1) << (bit * 2);
        result |= ((y >> bit) & 1) << (bit * 2 + 1);
    }
    result
}
pub(super) fn v2_count(
    manager: &mut DecisionManager,
    inputs: &[NodeId],
    representation: CountRepresentation,
) -> Result<V2CountRoots, Exhaustion> {
    Ok(match representation {
        CountRepresentation::BooleanCircuit => {
            let bits = boolean_count(manager, inputs)?;
            V2CountRoots::Boolean([bits[0], bits[1]])
        }
        #[cfg(test)]
        CountRepresentation::SmallIntegerTerminals => {
            V2CountRoots::Integer(integer_count(manager, inputs)?)
        }
    })
}
fn limb_bit(limbs: &[u64], index: usize) -> bool {
    limbs[index / u64::BITS as usize] & (1_u64 << (index % u64::BITS as usize)) != 0
}
fn reject_unused_bits(limbs: &[u64], bit_len: usize) -> Result<(), Exhaustion> {
    let required = bit_len.div_ceil(u64::BITS as usize);
    if limbs.len() < required {
        return Err(Exhaustion::IdentifierSpace);
    }
    if !bit_len.is_multiple_of(u64::BITS as usize) {
        let used = bit_len % u64::BITS as usize;
        if limbs[required - 1] >> used != 0 {
            return Err(Exhaustion::IdentifierSpace);
        }
    }
    if limbs[required..].iter().any(|&limb| limb != 0) {
        return Err(Exhaustion::IdentifierSpace);
    }
    Ok(())
}

#[cfg(test)]
fn transform_cell(cell: usize, width: usize, symmetry: D4Symmetry) -> usize {
    let (x, y) = symmetry.transform_coords(cell % width, cell / width, width - 1);
    y * width + x
}

#[cfg(test)]
fn transform_exterior(
    coordinate: (i16, i16),
    width: usize,
    symmetry: D4Symmetry,
) -> Result<(i16, i16), Exhaustion> {
    let x = usize::try_from(coordinate.0 + 1).map_err(|_| Exhaustion::IdentifierSpace)?;
    let y = usize::try_from(coordinate.1 + 1).map_err(|_| Exhaustion::IdentifierSpace)?;
    let (x, y) = symmetry.transform_coords(x, y, width + 1);
    Ok((
        i16::try_from(x).map_err(|_| Exhaustion::IdentifierSpace)? - 1,
        i16::try_from(y).map_err(|_| Exhaustion::IdentifierSpace)? - 1,
    ))
}
