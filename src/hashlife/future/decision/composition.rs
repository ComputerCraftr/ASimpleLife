use std::mem::size_of;

#[cfg(test)]
use super::contract::MAX_OUTGOING;
use super::contract::{
    BoundaryCellContract, ContractVersion, CountRoots, MAX_CELLS, MAX_INPUTS, MAX_PORTS,
};
use super::manager::{DecisionManager, Exhaustion, NodeId};
use super::template::{ComposableTemplate, CountRepresentation, v2_count};
#[cfg(test)]
use crate::symmetry::D4Symmetry;

#[cfg(test)]
const MAX_TRANSFORM_ROOTS: usize = 2 * MAX_OUTGOING + MAX_PORTS + MAX_CELLS;

#[cfg(test)]
pub(super) fn transform_contract(
    template: &ComposableTemplate,
    symmetry: D4Symmetry,
    source_manager: &DecisionManager,
    source: &BoundaryCellContract,
    destination: &mut DecisionManager,
) -> Result<BoundaryCellContract, Exhaustion> {
    let representation = source.identity.count_representation;
    let expected = template.identity(representation);
    let expected_outgoing = template.ring_len() * template.horizon();
    let expected_boundary = template.boundary_len() * template.horizon();
    let expected_terminal = template.width() * template.width();
    if source.identity != expected
        || source.outgoing_len != expected_outgoing
        || source.boundary_len != expected_boundary
        || source.boundary_per_tick != template.boundary_len()
        || source.terminal_len != expected_terminal
        || !template.shares_allowance(source_manager)
        || !source_manager.owns(source.scope)
    {
        return Err(Exhaustion::ScopeMismatch);
    }
    let work_bytes = 2_usize
        .checked_mul(size_of::<[NodeId; MAX_TRANSFORM_ROOTS]>())
        .and_then(|bytes| bytes.checked_add(size_of::<[NodeId; MAX_INPUTS]>()))
        .and_then(|bytes| bytes.checked_add(2 * size_of::<super::contract::D4Permutation>()))
        .ok_or(Exhaustion::ByteBudget)?;
    let _work_charge = template.hold_work_scratch(work_bytes)?;
    let permutation = template.d4_permutation(symmetry)?;
    let inverse = template.d4_permutation(symmetry.inverse())?;
    let contract_charge = template.hold_contract()?;
    let scope = template.begin_contract(representation, destination)?;
    let mut replacements = [NodeId::FALSE; MAX_INPUTS];
    for destination_variable in 0..permutation.input_len {
        let source_variable = usize::from(inverse.inputs[destination_variable]);
        replacements[source_variable] = destination.variable(
            u16::try_from(destination_variable).map_err(|_| Exhaustion::IdentifierSpace)?,
        )?;
    }
    let empty_count = match representation {
        CountRepresentation::BooleanCircuit => CountRoots::Boolean([NodeId::FALSE; 2]),
        #[cfg(test)]
        CountRepresentation::SmallIntegerTerminals => CountRoots::Integer(NodeId::FALSE),
    };
    let mut transformed = BoundaryCellContract {
        _scratch_charge: contract_charge,
        template: template.token(),
        identity: expected,
        scope,
        outgoing: [empty_count; MAX_OUTGOING],
        outgoing_len: expected_outgoing,
        boundary: [NodeId::FALSE; MAX_PORTS],
        boundary_len: expected_boundary,
        boundary_per_tick: template.boundary_len(),
        terminal: [NodeId::FALSE; MAX_CELLS],
        terminal_len: expected_terminal,
    };
    let roots_per_count = match representation {
        CountRepresentation::BooleanCircuit => 2,
        CountRepresentation::SmallIntegerTerminals => 1,
    };
    let count_root_len = source.outgoing_len * roots_per_count;
    let boundary_start = count_root_len;
    let terminal_start = boundary_start + source.boundary_len;
    let root_len = terminal_start + source.terminal_len;
    let mut roots = [NodeId::FALSE; MAX_TRANSFORM_ROOTS];
    for (index, count) in source.outgoing[..source.outgoing_len].iter().enumerate() {
        match *count {
            CountRoots::Boolean(bits) => roots[index * 2..index * 2 + 2].copy_from_slice(&bits),
            CountRoots::Integer(root) => roots[index] = root,
        }
    }
    roots[boundary_start..terminal_start].copy_from_slice(&source.boundary[..source.boundary_len]);
    roots[terminal_start..root_len].copy_from_slice(&source.terminal[..source.terminal_len]);
    let mut imported = [NodeId::FALSE; MAX_TRANSFORM_ROOTS];
    destination.import_substituted(
        source_manager,
        source.scope,
        &roots[..root_len],
        &replacements[..permutation.input_len],
        &mut imported[..root_len],
    )?;
    for source_index in 0..source.outgoing_len {
        let destination_index = usize::from(permutation.outgoing[source_index]);
        transformed.outgoing[destination_index] = match representation {
            CountRepresentation::BooleanCircuit => {
                CountRoots::Boolean([imported[source_index * 2], imported[source_index * 2 + 1]])
            }
            CountRepresentation::SmallIntegerTerminals => {
                CountRoots::Integer(imported[source_index])
            }
        };
    }
    permute_roots(
        &imported[boundary_start..terminal_start],
        &permutation.ports[..permutation.port_len],
        &mut transformed.boundary[..transformed.boundary_len],
    )?;
    permute_roots(
        &imported[terminal_start..root_len],
        &permutation.terminal[..permutation.terminal_len],
        &mut transformed.terminal[..transformed.terminal_len],
    )?;
    Ok(transformed)
}

#[cfg(test)]
fn permute_roots(
    imported: &[NodeId],
    permutation: &[u16],
    output: &mut [NodeId],
) -> Result<(), Exhaustion> {
    if imported.len() != permutation.len() || imported.len() != output.len() {
        return Err(Exhaustion::IdentifierSpace);
    }
    for (source, &root) in imported.iter().enumerate() {
        output[usize::from(permutation[source])] = root;
    }
    Ok(())
}

/// Composes row-major children `[NW, NE, SW, SE]` into one exact parent.
pub(super) fn compose_children(
    parent: &ComposableTemplate,
    child_templates: [&ComposableTemplate; 4],
    sources: [&DecisionManager; 4],
    children: [&BoundaryCellContract; 4],
    representation: CountRepresentation,
    destination: &mut DecisionManager,
) -> Result<BoundaryCellContract, Exhaustion> {
    validate_inputs(parent, child_templates, sources, children, representation)?;
    let work_bytes = size_of::<[[NodeId; MAX_PORTS]; 4]>()
        .checked_add(size_of::<[NodeId; MAX_INPUTS]>())
        .and_then(|bytes| bytes.checked_add(size_of::<[NodeId; MAX_CELLS]>()))
        .ok_or(Exhaustion::ByteBudget)?;
    let _work_charge = parent.hold_work_scratch(work_bytes)?;
    let contract_charge = parent.hold_contract()?;
    let scope = parent.begin_contract(representation, destination)?;
    let empty_count = match representation {
        CountRepresentation::BooleanCircuit => CountRoots::Boolean([NodeId::FALSE; 2]),
        #[cfg(test)]
        CountRepresentation::SmallIntegerTerminals => CountRoots::Integer(NodeId::FALSE),
    };
    let mut result = BoundaryCellContract {
        _scratch_charge: contract_charge,
        template: parent.token(),
        identity: parent.identity(representation),
        scope,
        outgoing: [empty_count; super::contract::MAX_OUTGOING],
        outgoing_len: 0,
        boundary: [NodeId::FALSE; MAX_PORTS],
        boundary_len: parent.boundary_len() * parent.horizon(),
        boundary_per_tick: parent.boundary_len(),
        terminal: [NodeId::FALSE; MAX_CELLS],
        terminal_len: parent.width() * parent.width(),
    };
    let mut imported_ports = [[NodeId::FALSE; MAX_PORTS]; 4];
    for tick in 0..parent.horizon() {
        for child in 0..4 {
            let mut replacements = [NodeId::FALSE; MAX_INPUTS];
            build_replacements(
                parent,
                child_templates[child],
                child,
                tick,
                &imported_ports,
                destination,
                &mut replacements,
            )?;
            let boundary_len = child_templates[child].boundary_len();
            let start = tick * boundary_len;
            destination.import_substituted(
                sources[child],
                children[child].scope,
                &children[child].boundary[start..start + boundary_len],
                &replacements[..child_templates[child].ring_len() * parent.horizon()],
                &mut imported_ports[child][start..start + boundary_len],
            )?;
        }
        assemble_parent_boundary(
            parent,
            child_templates[0],
            tick,
            &imported_ports,
            &mut result,
        )?;
        capture_parent_outgoing(parent, tick, representation, destination, &mut result)?;
    }
    import_terminals(
        parent,
        child_templates,
        sources,
        children,
        &imported_ports,
        destination,
        &mut result,
    )?;
    Ok(result)
}

fn validate_inputs(
    parent: &ComposableTemplate,
    child_templates: [&ComposableTemplate; 4],
    sources: [&DecisionManager; 4],
    children: [&BoundaryCellContract; 4],
    representation: CountRepresentation,
) -> Result<(), Exhaustion> {
    let child_width = child_templates[0].width();
    if child_width.checked_mul(2) != Some(parent.width()) {
        return Err(Exhaustion::IdentifierSpace);
    }
    for child in 0..4 {
        let expected = child_templates[child].identity(representation);
        if expected.version != ContractVersion::BoundaryCellsV2
            || expected != children[child].identity
            || child_templates[child].width() != child_width
            || child_templates[child].horizon() != parent.horizon()
            || children[child].boundary_per_tick != child_templates[child].boundary_len()
            || children[child].terminal_len != child_width * child_width
            || !child_templates[child].shares_allowance(sources[child])
            || !sources[child].owns(children[child].scope)
        {
            return Err(Exhaustion::ScopeMismatch);
        }
    }
    Ok(())
}

fn build_replacements(
    parent: &ComposableTemplate,
    child_template: &ComposableTemplate,
    child: usize,
    available_ticks: usize,
    imported_ports: &[[NodeId; MAX_PORTS]; 4],
    destination: &mut DecisionManager,
    replacements: &mut [NodeId; MAX_INPUTS],
) -> Result<(), Exhaustion> {
    let child_width = child_template.width();
    let (offset_x, offset_y) = child_offset(child, child_width)?;
    let offset_x = isize::try_from(offset_x).map_err(|_| Exhaustion::IdentifierSpace)?;
    let offset_y = isize::try_from(offset_y).map_err(|_| Exhaustion::IdentifierSpace)?;
    for tick in 0..parent.horizon() {
        for ring in 0..child_template.ring_len() {
            let source_variable = usize::from(child_template.exterior_variable(tick, ring)?);
            let (x, y) = child_template.ring_coordinate(ring)?;
            let global_x = offset_x + isize::from(x);
            let global_y = offset_y + isize::from(y);
            replacements[source_variable] = if inside(global_x, global_y, parent.width()) {
                if tick >= available_ticks {
                    NodeId::FALSE
                } else {
                    internal_port(child_template, global_x, global_y, tick, imported_ports)?
                }
            } else {
                let parent_ring = parent.ring_index_of(
                    i16::try_from(global_x).map_err(|_| Exhaustion::IdentifierSpace)?,
                    i16::try_from(global_y).map_err(|_| Exhaustion::IdentifierSpace)?,
                )?;
                destination.variable(parent.exterior_variable(tick, parent_ring)?)?
            };
        }
    }
    Ok(())
}

fn internal_port(
    child_template: &ComposableTemplate,
    global_x: isize,
    global_y: isize,
    tick: usize,
    imported_ports: &[[NodeId; MAX_PORTS]; 4],
) -> Result<NodeId, Exhaustion> {
    let width = child_template.width();
    let width_signed = isize::try_from(width).map_err(|_| Exhaustion::IdentifierSpace)?;
    let sibling = usize::from(global_y >= width_signed) * 2 + usize::from(global_x >= width_signed);
    let local_x = usize::try_from(global_x).map_err(|_| Exhaustion::IdentifierSpace)? % width;
    let local_y = usize::try_from(global_y).map_err(|_| Exhaustion::IdentifierSpace)? % width;
    let port = child_template.boundary_index(local_y * width + local_x)?;
    Ok(imported_ports[sibling][tick * child_template.boundary_len() + port])
}

fn assemble_parent_boundary(
    parent: &ComposableTemplate,
    child_template: &ComposableTemplate,
    tick: usize,
    imported_ports: &[[NodeId; MAX_PORTS]; 4],
    result: &mut BoundaryCellContract,
) -> Result<(), Exhaustion> {
    let child_width = child_template.width();
    for parent_port in 0..parent.boundary_len() {
        let parent_cell = parent.boundary_cell(parent_port)?;
        let x = parent_cell % parent.width();
        let y = parent_cell / parent.width();
        let child = usize::from(y >= child_width) * 2 + usize::from(x >= child_width);
        let local_cell = (y % child_width) * child_width + x % child_width;
        let child_port = child_template.boundary_index(local_cell)?;
        result.boundary[tick * parent.boundary_len() + parent_port] =
            imported_ports[child][tick * child_template.boundary_len() + child_port];
    }
    Ok(())
}

fn capture_parent_outgoing(
    parent: &ComposableTemplate,
    tick: usize,
    representation: CountRepresentation,
    destination: &mut DecisionManager,
    result: &mut BoundaryCellContract,
) -> Result<(), Exhaustion> {
    for ring in 0..parent.ring_len() {
        let observation = parent.observation(ring)?;
        let mut inputs = [NodeId::FALSE; 3];
        for (index, &cell) in observation.iter().enumerate() {
            let port = parent.boundary_index(usize::from(cell))?;
            inputs[index] = result.boundary[tick * parent.boundary_len() + port];
        }
        result.outgoing[result.outgoing_len] =
            v2_count(destination, &inputs[..observation.len()], representation)?;
        result.outgoing_len += 1;
    }
    Ok(())
}

fn import_terminals(
    parent: &ComposableTemplate,
    child_templates: [&ComposableTemplate; 4],
    sources: [&DecisionManager; 4],
    children: [&BoundaryCellContract; 4],
    imported_ports: &[[NodeId; MAX_PORTS]; 4],
    destination: &mut DecisionManager,
    result: &mut BoundaryCellContract,
) -> Result<(), Exhaustion> {
    let child_width = child_templates[0].width();
    for child in 0..4 {
        let mut replacements = [NodeId::FALSE; MAX_INPUTS];
        build_replacements(
            parent,
            child_templates[child],
            child,
            parent.horizon(),
            imported_ports,
            destination,
            &mut replacements,
        )?;
        let cell_len = child_width * child_width;
        let mut imported = [NodeId::FALSE; MAX_CELLS];
        destination.import_substituted(
            sources[child],
            children[child].scope,
            &children[child].terminal[..cell_len],
            &replacements[..child_templates[child].ring_len() * parent.horizon()],
            &mut imported[..cell_len],
        )?;
        let (offset_x, offset_y) = child_offset(child, child_width)?;
        for (cell, root) in imported[..cell_len].iter().copied().enumerate() {
            let x = offset_x + cell % child_width;
            let y = offset_y + cell / child_width;
            result.terminal[y * parent.width() + x] = root;
        }
    }
    Ok(())
}

fn child_offset(child: usize, width: usize) -> Result<(usize, usize), Exhaustion> {
    Ok((
        (child % 2)
            .checked_mul(width)
            .ok_or(Exhaustion::IdentifierSpace)?,
        (child / 2)
            .checked_mul(width)
            .ok_or(Exhaustion::IdentifierSpace)?,
    ))
}

fn inside(x: isize, y: isize, width: usize) -> bool {
    usize::try_from(x).is_ok_and(|x| x < width) && usize::try_from(y).is_ok_and(|y| y < width)
}

#[cfg(test)]
#[path = "composition_tests.rs"]
mod tests;
