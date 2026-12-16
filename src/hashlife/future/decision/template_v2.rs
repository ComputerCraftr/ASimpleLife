use super::{
    AssignmentIdentity, BoundaryCellContract, CellTopology, ContractAssignment, ContractScope,
    ContractVersion, CountRepresentation, D4Permutation, D4Symmetry, DecisionManager, Exhaustion,
    FutureContract, MAX_LIMBS, MAX_WIDTH, Neighbor, NodeId, ObservationTopology, ScratchBudget,
    ScratchCharge, Square, TemplateToken, V2_MAX_BOUNDARY, V2_MAX_CELLS, V2_MAX_INPUTS,
    V2_MAX_OUTGOING, V2_MAX_PORTS, V2_MAX_RING, V2CountRoots, VariableOrder, boolean_count,
    boolean_equals, integer_count, limb_bit, new_template_token, reject_unused_bits, size_of,
    transform_cell, transform_exterior, v2_count,
};

pub(in crate::hashlife::future::decision) struct ComposableTemplate {
    _scratch_charge: ScratchCharge,
    scratch_budget: ScratchBudget,
    token: TemplateToken,
    width: u8,
    horizon: u8,
    order: VariableOrder,
    ring: [(i16, i16); V2_MAX_RING],
    ring_len: usize,
    cells: [CellTopology; V2_MAX_CELLS],
    observations: [ObservationTopology; V2_MAX_RING],
    exterior_variables: [u16; V2_MAX_INPUTS],
    boundary_cells: [u8; V2_MAX_BOUNDARY],
    boundary_len: usize,
}

impl ComposableTemplate {
    /// Conservative admission ceiling for the production perimeter-order topology.
    /// Each summand bounds a fixed loop body; it is not a measured WorkCost receipt.
    pub(in crate::hashlife::future::decision) const CONSTRUCTION_WORK_BOUND: usize =
        (MAX_WIDTH + 2) * (MAX_WIDTH + 2) * 32
            + V2_MAX_CELLS * (8 * 80 + 32)
            + V2_MAX_RING * (9 * 48 + 16)
            + V2_MAX_INPUTS * 64
            + size_of::<Self>().div_ceil(size_of::<u64>())
            + 512;

    pub(in crate::hashlife::future::decision) fn new(
        width: u8,
        horizon: u8,
        order: VariableOrder,
        scratch: &mut ScratchBudget,
    ) -> Result<Self, Exhaustion> {
        if !(2..=u8::try_from(MAX_WIDTH).map_err(|_| Exhaustion::IdentifierSpace)?).contains(&width)
            || !(1..=2).contains(&horizon)
        {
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
            ring: [(0, 0); V2_MAX_RING],
            ring_len: 0,
            cells: [CellTopology {
                neighbors: [Neighbor::Interior(0); 8],
            }; V2_MAX_CELLS],
            observations: [ObservationTopology {
                cells: [0; 3],
                len: 0,
            }; V2_MAX_RING],
            exterior_variables: [0; V2_MAX_INPUTS],
            boundary_cells: [0; V2_MAX_BOUNDARY],
            boundary_len: 0,
        };
        template.initialize()?;
        Ok(template)
    }

    pub(in crate::hashlife::future::decision) fn width(&self) -> usize {
        usize::from(self.width)
    }

    pub(in crate::hashlife::future::decision) fn horizon(&self) -> usize {
        usize::from(self.horizon)
    }

    pub(in crate::hashlife::future::decision) fn ring_len(&self) -> usize {
        self.ring_len
    }

    pub(in crate::hashlife::future::decision) fn boundary_len(&self) -> usize {
        self.boundary_len
    }

    pub(in crate::hashlife::future::decision) fn token(&self) -> TemplateToken {
        self.token
    }

    pub(in crate::hashlife::future::decision) fn identity(
        &self,
        representation: CountRepresentation,
    ) -> FutureContract {
        FutureContract::new(
            ContractVersion::BoundaryCellsV2,
            self.width,
            self.horizon,
            self.order,
            representation,
        )
    }

    #[cfg(test)]
    pub(in crate::hashlife::future::decision) fn assignment(
        &self,
        exterior_by_tick: &[[u64; 2]],
    ) -> Result<ContractAssignment, Exhaustion> {
        if exterior_by_tick.len() != self.horizon() {
            return Err(Exhaustion::IdentifierSpace);
        }
        let identity = AssignmentIdentity::new(
            self.token,
            self.identity(CountRepresentation::BooleanCircuit),
        );
        let mut assignment = ContractAssignment::new(identity, self.ring_len * self.horizon())?;
        for (tick, exterior) in exterior_by_tick.iter().enumerate() {
            reject_unused_bits(exterior, self.ring_len)?;
            for ring in 0..self.ring_len {
                let variable = usize::from(self.exterior_variable(tick, ring)?);
                assignment.set(variable, limb_bit(exterior, ring))?;
            }
        }
        Ok(assignment)
    }

    pub(in crate::hashlife::future::decision) fn build(
        &self,
        initial: &[u64],
        representation: CountRepresentation,
        manager: &mut DecisionManager,
    ) -> Result<BoundaryCellContract, Exhaustion> {
        if !manager.shares_budget(&self.scratch_budget) {
            return Err(Exhaustion::ScopeMismatch);
        }
        let cell_len = self.width() * self.width();
        let required_limbs = cell_len.div_ceil(u64::BITS as usize);
        if initial.len() != required_limbs || initial.len() > MAX_LIMBS {
            return Err(Exhaustion::IdentifierSpace);
        }
        reject_unused_bits(initial, cell_len)?;
        let work_bytes = 3_usize
            .checked_mul(size_of::<[NodeId; V2_MAX_CELLS]>())
            .ok_or(Exhaustion::ByteBudget)?;
        let _work_charge = self.hold_work_scratch(work_bytes)?;
        let contract_charge = self.hold_contract()?;
        let scope = manager.begin_contract(self.token, representation.code() + 2)?;
        let mut cells = [NodeId::FALSE; V2_MAX_CELLS];
        for (cell, slot) in cells[..cell_len].iter_mut().enumerate() {
            *slot = if limb_bit(initial, cell) {
                NodeId::TRUE
            } else {
                NodeId::FALSE
            };
        }
        let empty_count = match representation {
            CountRepresentation::BooleanCircuit => V2CountRoots::Boolean([NodeId::FALSE; 2]),
            #[cfg(test)]
            CountRepresentation::SmallIntegerTerminals => V2CountRoots::Integer(NodeId::FALSE),
        };
        let mut contract = BoundaryCellContract {
            _scratch_charge: contract_charge,
            template: self.token,
            identity: self.identity(representation),
            scope,
            outgoing: [empty_count; V2_MAX_OUTGOING],
            outgoing_len: 0,
            boundary: [NodeId::FALSE; V2_MAX_PORTS],
            boundary_len: self.boundary_len * self.horizon(),
            boundary_per_tick: self.boundary_len,
            terminal: [NodeId::FALSE; V2_MAX_CELLS],
            terminal_len: cell_len,
        };
        for tick in 0..self.horizon() {
            self.capture_boundary(&cells, tick, &mut contract)?;
            self.capture_outgoing_v2(manager, &cells, representation, &mut contract)?;
            cells = self.step_v2(manager, &cells, tick, representation)?;
        }
        contract.terminal[..cell_len].copy_from_slice(&cells[..cell_len]);
        Ok(contract)
    }

    pub(in crate::hashlife::future::decision) fn hold_contract(
        &self,
    ) -> Result<ScratchCharge, Exhaustion> {
        self.scratch_budget.hold(size_of::<BoundaryCellContract>())
    }

    pub(in crate::hashlife::future::decision) fn hold_work_scratch(
        &self,
        bytes: usize,
    ) -> Result<ScratchCharge, Exhaustion> {
        self.scratch_budget.hold(bytes)
    }

    pub(in crate::hashlife::future::decision) fn shares_allowance(
        &self,
        manager: &DecisionManager,
    ) -> bool {
        manager.shares_budget(&self.scratch_budget)
    }

    #[cfg(test)]
    pub(in crate::hashlife::future::decision) fn d4_permutation(
        &self,
        symmetry: D4Symmetry,
    ) -> Result<D4Permutation, Exhaustion> {
        let mut permutation = D4Permutation {
            inputs: [0; V2_MAX_INPUTS],
            input_len: self.ring_len * self.horizon(),
            ports: [0; V2_MAX_PORTS],
            port_len: self.boundary_len * self.horizon(),
            outgoing: [0; V2_MAX_OUTGOING],
            outgoing_len: self.ring_len * self.horizon(),
            terminal: [0; V2_MAX_CELLS],
            terminal_len: self.width() * self.width(),
        };
        for tick in 0..self.horizon() {
            for ring in 0..self.ring_len {
                let transformed = transform_exterior(self.ring[ring], self.width(), symmetry)?;
                let destination_ring =
                    Square(self.width).ring_index(transformed.0, transformed.1)?;
                let source = usize::from(self.exterior_variable(tick, ring)?);
                permutation.inputs[source] =
                    self.exterior_variable(tick, usize::from(destination_ring))?;
                permutation.outgoing[tick * self.ring_len + ring] =
                    u16::try_from(tick * self.ring_len + usize::from(destination_ring))
                        .map_err(|_| Exhaustion::IdentifierSpace)?;
            }
            for port in 0..self.boundary_len {
                let cell = usize::from(self.boundary_cells[port]);
                let transformed = transform_cell(cell, self.width(), symmetry);
                let destination = self.boundary_index(transformed)?;
                permutation.ports[tick * self.boundary_len + port] =
                    u16::try_from(tick * self.boundary_len + destination)
                        .map_err(|_| Exhaustion::IdentifierSpace)?;
            }
        }
        for cell in 0..permutation.terminal_len {
            permutation.terminal[cell] =
                u16::try_from(transform_cell(cell, self.width(), symmetry))
                    .map_err(|_| Exhaustion::IdentifierSpace)?;
        }
        Ok(permutation)
    }

    pub(in crate::hashlife::future::decision) fn ring_coordinate(
        &self,
        ring: usize,
    ) -> Result<(i16, i16), Exhaustion> {
        self.ring
            .get(ring)
            .copied()
            .filter(|_| ring < self.ring_len)
            .ok_or(Exhaustion::IdentifierSpace)
    }

    pub(in crate::hashlife::future::decision) fn ring_index_of(
        &self,
        x: i16,
        y: i16,
    ) -> Result<usize, Exhaustion> {
        Square(self.width).ring_index(x, y).map(usize::from)
    }

    pub(in crate::hashlife::future::decision) fn exterior_variable(
        &self,
        tick: usize,
        ring: usize,
    ) -> Result<u16, Exhaustion> {
        if tick >= self.horizon() || ring >= self.ring_len {
            return Err(Exhaustion::IdentifierSpace);
        }
        self.exterior_variables
            .get(tick * self.ring_len + ring)
            .copied()
            .ok_or(Exhaustion::IdentifierSpace)
    }

    pub(in crate::hashlife::future::decision) fn boundary_cell(
        &self,
        port: usize,
    ) -> Result<usize, Exhaustion> {
        self.boundary_cells
            .get(port)
            .copied()
            .map(usize::from)
            .filter(|_| port < self.boundary_len)
            .ok_or(Exhaustion::IdentifierSpace)
    }

    pub(in crate::hashlife::future::decision) fn boundary_index(
        &self,
        cell: usize,
    ) -> Result<usize, Exhaustion> {
        self.boundary_cells[..self.boundary_len]
            .iter()
            .position(|&candidate| usize::from(candidate) == cell)
            .ok_or(Exhaustion::IdentifierSpace)
    }

    pub(in crate::hashlife::future::decision) fn observation(
        &self,
        ring: usize,
    ) -> Result<&[u8], Exhaustion> {
        let topology = self
            .observations
            .get(ring)
            .filter(|_| ring < self.ring_len)
            .ok_or(Exhaustion::IdentifierSpace)?;
        Ok(&topology.cells[..usize::from(topology.len)])
    }

    pub(in crate::hashlife::future::decision) fn begin_contract(
        &self,
        representation: CountRepresentation,
        manager: &mut DecisionManager,
    ) -> Result<ContractScope, Exhaustion> {
        if !self.shares_allowance(manager) {
            return Err(Exhaustion::ScopeMismatch);
        }
        manager.begin_contract(self.token, representation.code() + 2)
    }

    fn initialize(&mut self) -> Result<(), Exhaustion> {
        let layout = Square(self.width);
        self.ring_len = layout.initialize(
            &mut self.ring,
            &mut self.cells,
            &mut self.observations,
            |cell| {
                self.boundary_cells[self.boundary_len] = cell;
                self.boundary_len += 1;
            },
        )?;
        layout.variables(
            &self.ring[..self.ring_len],
            self.horizon,
            self.order,
            &mut self.exterior_variables,
        )
    }

    fn capture_boundary(
        &self,
        cells: &[NodeId; V2_MAX_CELLS],
        tick: usize,
        contract: &mut BoundaryCellContract,
    ) -> Result<(), Exhaustion> {
        for port in 0..self.boundary_len {
            let output = tick * self.boundary_len + port;
            contract.boundary[output] = cells[self.boundary_cell(port)?];
        }
        Ok(())
    }

    fn capture_outgoing_v2(
        &self,
        manager: &mut DecisionManager,
        cells: &[NodeId; V2_MAX_CELLS],
        representation: CountRepresentation,
        contract: &mut BoundaryCellContract,
    ) -> Result<(), Exhaustion> {
        for topology in &self.observations[..self.ring_len] {
            let mut inputs = [NodeId::FALSE; 3];
            for index in 0..usize::from(topology.len) {
                inputs[index] = cells[usize::from(topology.cells[index])];
            }
            contract.outgoing[contract.outgoing_len] = v2_count(
                manager,
                &inputs[..usize::from(topology.len)],
                representation,
            )?;
            contract.outgoing_len += 1;
        }
        Ok(())
    }

    fn step_v2(
        &self,
        manager: &mut DecisionManager,
        cells: &[NodeId; V2_MAX_CELLS],
        tick: usize,
        representation: CountRepresentation,
    ) -> Result<[NodeId; V2_MAX_CELLS], Exhaustion> {
        let cell_len = self.width() * self.width();
        let mut next = [NodeId::FALSE; V2_MAX_CELLS];
        for cell in 0..cell_len {
            let mut neighbors = [NodeId::FALSE; 8];
            for (index, neighbor) in self.cells[cell].neighbors.iter().enumerate() {
                neighbors[index] = match *neighbor {
                    Neighbor::Interior(index) => cells[usize::from(index)],
                    Neighbor::Exterior(ring) => {
                        manager.variable(self.exterior_variable(tick, usize::from(ring))?)?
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
                #[cfg(test)]
                CountRepresentation::SmallIntegerTerminals => {
                    let count = integer_count(manager, &neighbors)?;
                    (manager.equals(count, 3)?, manager.equals(count, 2)?)
                }
            };
            let retained = manager.and(cells[cell], survives)?;
            next[cell] = manager.or(retained, born)?;
        }
        Ok(next)
    }
}

#[cfg(test)]
mod topology_tests {
    use super::{ComposableTemplate, MAX_WIDTH, ScratchBudget, VariableOrder};
    use crate::RequiredExt;
    use crate::hashlife::future::decision::manager::HARD_MAX_SCRATCH_BYTES;

    #[test]
    fn constant_time_perimeter_indices_match_enumerated_order() {
        for width in 2..=MAX_WIDTH {
            for horizon in 1..=2 {
                let mut scratch =
                    ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("topology scratch");
                let template = ComposableTemplate::new(
                    u8::try_from(width).or_invariant("bounded width"),
                    horizon,
                    VariableOrder::PerimeterWithTimeCopies,
                    &mut scratch,
                )
                .or_invariant("bounded topology");
                let w = i16::try_from(width).or_invariant("bounded width");
                let perimeter: Vec<_> = (-1..w)
                    .map(|x| (x, -1))
                    .chain((-1..w).map(|y| (w, y)))
                    .chain((0..=w).rev().map(|x| (x, w)))
                    .chain((0..=w).rev().map(|y| (-1, y)))
                    .collect();
                for (tick, ring) in [
                    (usize::MAX, 1),
                    (1, usize::MAX),
                    (0, perimeter.len()),
                    (usize::from(horizon), 0),
                ] {
                    assert!(template.exterior_variable(tick, ring).is_err());
                }
                let mut row_order = perimeter.clone();
                row_order.sort_by_key(|&(x, y)| (y, x));
                assert_eq!(template.ring_len(), perimeter.len());
                assert_eq!(&template.ring[..template.ring_len], row_order);
                for (index, &(x, y)) in row_order.iter().enumerate() {
                    assert_eq!(template.ring_index_of(x, y), Ok(index));
                    let rank = perimeter
                        .iter()
                        .position(|&p| p == (x, y))
                        .or_invariant("exterior point");
                    for tick in 0..usize::from(horizon) {
                        assert_eq!(
                            template.exterior_variable(tick, index).map(usize::from),
                            Ok(rank * usize::from(horizon) + tick),
                        );
                    }
                }
                for (x, y) in [(0, 0), (i16::MIN, 0), (0, i16::MAX), (-2, -1)] {
                    assert!(template.ring_index_of(x, y).is_err());
                }
            }
        }
    }
}
