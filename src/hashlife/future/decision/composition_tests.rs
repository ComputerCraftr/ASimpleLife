use crate::RequiredExt;
use crate::hashlife::future::decision::composition::{compose_children, transform_contract};
use crate::hashlife::future::decision::contract::{
    ContractVersion, MAX_CELLS, SynchronousStateSemantics, TerminalEncoding,
};
use crate::hashlife::future::decision::manager::{
    DecisionLimits, DecisionManager, Exhaustion, HARD_MAX_SCRATCH_BYTES, ManagerBundle,
    ScratchBudget,
};
use crate::hashlife::future::decision::template::{
    ComposableTemplate, ContractTemplate, CountRepresentation, VariableOrder,
};
use crate::symmetry::D4Symmetry;

fn child_initial(parent: u64, child: usize) -> u64 {
    let mut result = 0;
    for local_y in 0..2 {
        for local_x in 0..2 {
            let parent_x = (child % 2) * 2 + local_x;
            let parent_y = (child / 2) * 2 + local_y;
            let bit = (parent >> (parent_y * 4 + parent_x)) & 1;
            result |= bit << (local_y * 2 + local_x);
        }
    }
    result
}

fn template(
    width: u8,
    horizon: u8,
    order: VariableOrder,
    scratch: &mut ScratchBudget,
) -> ComposableTemplate {
    ContractTemplate::new_composable(width, horizon, order, scratch)
        .or_invariant("composable template")
}

fn manager(scratch: &mut ScratchBudget) -> DecisionManager {
    DecisionManager::new(DecisionLimits::DIAGNOSTIC, scratch)
        .or_invariant("composable decision manager")
}

fn exact_2_to_4(horizon: u8, representation: CountRepresentation) {
    let mut ledger =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("shared composition ledger");
    let parent_template = template(
        4,
        horizon,
        VariableOrder::PerimeterWithTimeCopies,
        &mut ledger,
    );
    let child_template = template(
        2,
        horizon,
        VariableOrder::PerimeterWithTimeCopies,
        &mut ledger,
    );
    let initial = 0b1010_0110_1101_0011_u64;
    let mut source = manager(&mut ledger);
    let child0 = child_template
        .build(&[child_initial(initial, 0)], representation, &mut source)
        .or_invariant("northwest child contract");
    let child1 = child_template
        .build(&[child_initial(initial, 1)], representation, &mut source)
        .or_invariant("northeast child contract");
    let child2 = child_template
        .build(&[child_initial(initial, 2)], representation, &mut source)
        .or_invariant("southwest child contract");
    let child3 = child_template
        .build(&[child_initial(initial, 3)], representation, &mut source)
        .or_invariant("southeast child contract");
    let mut destination = manager(&mut ledger);
    let monolithic = parent_template
        .build(&[initial], representation, &mut destination)
        .or_invariant("monolithic parent contract");
    let composed = compose_children(
        &parent_template,
        [&child_template; 4],
        [&source; 4],
        [&child0, &child1, &child2, &child3],
        representation,
        &mut destination,
    )
    .or_invariant("composed parent contract");
    assert!(
        monolithic
            .equivalent_to(&composed, &destination)
            .or_invariant("owned composed equivalence")
    );
    assert_eq!(
        monolithic.identity.version,
        ContractVersion::BoundaryCellsV2
    );
    assert_eq!(monolithic.identity.radius, 1);
    assert_eq!(
        monolithic.identity.terminal_encoding,
        TerminalEncoding::BooleanCellState
    );
    assert_eq!(
        monolithic.identity.state_semantics,
        SynchronousStateSemantics::PreStepPortsPostHorizonTerminal
    );
}

#[test]
fn retained_template_scratch_is_released_on_drop() {
    let mut ledger =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("template charge ledger");
    let baseline = ledger.owned();
    {
        let _legacy = ContractTemplate::new(2, 1, VariableOrder::TimeMajorRowMajor, &mut ledger)
            .or_invariant("charged legacy template");
        let _composable = template(4, 2, VariableOrder::TimeMajorRowMajor, &mut ledger);
        assert!(ledger.owned() > baseline);
    }
    assert_eq!(ledger.owned(), baseline);

    let mut tight = ScratchBudget::new(1024).or_invariant("tight template charge ledger");
    let tight_baseline = tight.owned();
    assert!(matches!(
        ContractTemplate::new(2, 1, VariableOrder::TimeMajorRowMajor, &mut tight),
        Err(Exhaustion::ByteBudget)
    ));
    assert_eq!(tight.owned(), tight_baseline);
}

#[test]
fn contract_charge_releases_and_cross_template_assignment_is_rejected() {
    let mut ledger =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("contract ownership ledger");
    let first = template(2, 1, VariableOrder::TimeMajorRowMajor, &mut ledger);
    let second = template(2, 1, VariableOrder::MortonWithTimeCopies, &mut ledger);
    let mut decision = manager(&mut ledger);
    let contract = first
        .build(&[1], CountRepresentation::BooleanCircuit, &mut decision)
        .or_invariant("charged boundary contract");
    let retained_with_contract = ledger.owned();
    let wrong_assignment = second
        .assignment(&[[0, 0]])
        .or_invariant("cross-template assignment");
    assert_eq!(
        contract.evaluate_terminal(&decision, 0, &wrong_assignment),
        Err(Exhaustion::ScopeMismatch)
    );
    drop(contract);
    assert!(ledger.owned() < retained_with_contract);
}

#[test]
fn templates_reject_managers_from_a_separate_allowance() {
    let mut template_budget =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("template allowance");
    let mut manager_budget =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("foreign manager allowance");
    let composable = template(2, 1, VariableOrder::TimeMajorRowMajor, &mut template_budget);
    let legacy =
        ContractTemplate::new(2, 1, VariableOrder::TimeMajorRowMajor, &mut template_budget)
            .or_invariant("legacy allowance template");
    let mut foreign = manager(&mut manager_budget);
    assert!(matches!(
        composable.build(&[0], CountRepresentation::BooleanCircuit, &mut foreign),
        Err(Exhaustion::ScopeMismatch)
    ));
    assert!(matches!(
        legacy.build(0, CountRepresentation::BooleanCircuit, &mut foreign),
        Err(Exhaustion::ScopeMismatch)
    ));
}

#[test]
fn exact_composition_2_to_4_matches_monolithic_at_horizons_one_and_two() {
    for horizon in [1, 2] {
        for representation in [
            CountRepresentation::BooleanCircuit,
            CountRepresentation::SmallIntegerTerminals,
        ] {
            exact_2_to_4(horizon, representation);
        }
    }
}

#[test]
fn exhaustive_child_ports_cover_every_4x4_seam_and_corner_state() {
    use super::super::contract::MAX_PORTS;
    use super::super::manager::NodeId;
    let mut ledger = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("seam ledger");
    let child = template(2, 1, VariableOrder::TimeMajorRowMajor, &mut ledger);
    for initial in 0_u32..65_536 {
        let mut ports = [[NodeId::FALSE; MAX_PORTS]; 4];
        for (quadrant, child_ports) in ports.iter_mut().enumerate() {
            for local in 0..4 {
                let x = (quadrant % 2) * 2 + local % 2;
                let y = (quadrant / 2) * 2 + local / 2;
                let port = child
                    .boundary_index(local)
                    .or_invariant("2x2 boundary cell");
                child_ports[port] = if initial & (1 << (y * 4 + x)) == 0 {
                    NodeId::FALSE
                } else {
                    NodeId::TRUE
                };
            }
        }
        for quadrant in 0..4 {
            for ring in 0..child.ring_len() {
                let (x, y) = child
                    .ring_coordinate(ring)
                    .or_invariant("exterior neighbor");
                let x = i16::try_from((quadrant % 2) * 2).or_invariant("quadrant x") + x;
                let y = i16::try_from((quadrant / 2) * 2).or_invariant("quadrant y") + y;
                if !(0..4).contains(&x) || !(0..4).contains(&y) {
                    continue;
                }
                let index = u32::try_from(y * 4 + x).or_invariant("parent cell index");
                let expected = if initial & (1 << index) == 0 {
                    NodeId::FALSE
                } else {
                    NodeId::TRUE
                };
                assert_eq!(
                    super::internal_port(&child, isize::from(x), isize::from(y), 0, &ports)
                        .or_invariant("synchronous neighbor port"),
                    expected,
                );
            }
        }
    }
}

#[test]
fn transformed_contracts_are_functionally_d4_equivariant() {
    for width in [2_u8, 4] {
        for horizon in [1, 2] {
            for representation in [
                CountRepresentation::BooleanCircuit,
                CountRepresentation::SmallIntegerTerminals,
            ] {
                let mut ledger =
                    ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("D4 functional ledger");
                let template = template(
                    width,
                    horizon,
                    VariableOrder::PerimeterWithTimeCopies,
                    &mut ledger,
                );
                let initial = if horizon == 2 {
                    1
                } else if width == 2 {
                    0b1011
                } else {
                    0x4a31
                };
                let mut source_manager = manager(&mut ledger);
                let source = template
                    .build(&[initial], representation, &mut source_manager)
                    .or_invariant("D4 source contract");
                let mut source =
                    ManagerBundle::new(source_manager, source).or_invariant("D4 source bundle");
                source.compact().or_invariant("compact D4 source roots");
                for symmetry in D4Symmetry::ALL {
                    let transformed_initial =
                        transform_initial(initial, usize::from(width), symmetry);
                    let mut destination = manager(&mut ledger);
                    let monolithic = template
                        .build(&[transformed_initial], representation, &mut destination)
                        .or_invariant("D4 monolithic contract");
                    let mut monolithic = ManagerBundle::new(destination, monolithic)
                        .or_invariant("D4 monolithic bundle");
                    monolithic
                        .compact()
                        .or_invariant("compact D4 monolithic roots");
                    let transformed = transform_contract(
                        &template,
                        symmetry,
                        source.manager(),
                        source.published(),
                        monolithic.manager_mut(),
                    )
                    .or_invariant("D4 transformed contract");
                    assert!(
                        monolithic
                            .published()
                            .equivalent_to(&transformed, monolithic.manager())
                            .or_invariant("owned D4 equivalence"),
                        "width={width} horizon={horizon} representation={representation:?} symmetry={symmetry:?}"
                    );
                }
            }
        }
    }
}

fn transform_initial(initial: u64, width: usize, symmetry: D4Symmetry) -> u64 {
    let mut transformed = 0;
    for cell in 0..width * width {
        if initial & (1_u64 << cell) == 0 {
            continue;
        }
        let (x, y) = symmetry.transform_coords(cell % width, cell / width, width - 1);
        transformed |= 1_u64 << (y * width + x);
    }
    transformed
}

#[test]
fn composable_outputs_match_time_varying_concrete_exterior() {
    let initial = 0x4a31_u64;
    let exterior = [0x8_421_u64, 0x1_2482];
    for representation in [
        CountRepresentation::BooleanCircuit,
        CountRepresentation::SmallIntegerTerminals,
    ] {
        let mut ledger =
            ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("concrete differential ledger");
        let template = template(4, 2, VariableOrder::MortonWithTimeCopies, &mut ledger);
        let mut decision = manager(&mut ledger);
        let contract = template
            .build(&[initial], representation, &mut decision)
            .or_invariant("concrete differential contract");
        let assignment = template
            .assignment(&[[exterior[0], 0], [exterior[1], 0]])
            .or_invariant("time-varying assignment");
        let (expected_outgoing, expected_terminal) =
            crate::hashlife::future::decision::tests::concrete_contract(initial, &exterior, 4);
        for (index, expected) in expected_outgoing.into_iter().enumerate() {
            assert_eq!(
                contract
                    .evaluate_outgoing(&decision, index, &assignment)
                    .or_invariant("composable outgoing evaluation"),
                expected
            );
        }
        let after_one =
            crate::hashlife::future::decision::tests::concrete_contract(initial, &exterior[..1], 4)
                .1;
        for tick in 0..2 {
            let state = [initial, after_one][tick];
            for port in 0..template.boundary_len() {
                let cell = template
                    .boundary_cell(port)
                    .or_invariant("concrete boundary cell");
                assert_eq!(
                    contract
                        .evaluate_boundary(&decision, tick, port, &assignment)
                        .or_invariant("composable boundary evaluation"),
                    (state >> cell) & 1
                );
            }
        }
        for cell in 0..16 {
            assert_eq!(
                contract
                    .evaluate_terminal(&decision, cell, &assignment)
                    .or_invariant("composable terminal evaluation"),
                (expected_terminal >> cell) & 1
            );
        }
    }
}

#[test]
fn d4_permutations_cover_inputs_counts_boundary_ports_and_terminal_cells() {
    let mut ledger = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("D4 shared ledger");
    for width in [2, 4, 16] {
        for order in [
            VariableOrder::TimeMajorRowMajor,
            VariableOrder::MortonWithTimeCopies,
            VariableOrder::PerimeterWithTimeCopies,
        ] {
            let template = template(width, 2, order, &mut ledger);
            for symmetry in D4Symmetry::ALL {
                let forward = template
                    .d4_permutation(symmetry)
                    .or_invariant("forward D4 permutation");
                let inverse = template
                    .d4_permutation(symmetry.inverse())
                    .or_invariant("inverse D4 permutation");
                assert_inverse(&forward.inputs, &inverse.inputs, forward.input_len);
                assert_inverse(&forward.outgoing, &inverse.outgoing, forward.outgoing_len);
                assert_inverse(&forward.ports, &inverse.ports, forward.port_len);
                assert_inverse(&forward.terminal, &inverse.terminal, forward.terminal_len);

                for (cell, &destination) in
                    forward.terminal[..forward.terminal_len].iter().enumerate()
                {
                    let expected = symmetry.transform_coords(
                        cell % usize::from(width),
                        cell / usize::from(width),
                        usize::from(width) - 1,
                    );
                    assert_eq!(
                        usize::from(destination),
                        expected.1 * usize::from(width) + expected.0
                    );
                }
            }
        }
    }
}

fn assert_inverse(forward: &[u16], inverse: &[u16], len: usize) {
    let mut seen = [false; MAX_CELLS];
    for (source, &destination) in forward.iter().take(len).enumerate() {
        let destination = usize::from(destination);
        assert!(destination < len);
        assert!(!seen[destination]);
        seen[destination] = true;
        assert_eq!(usize::from(inverse[destination]), source);
    }
}

#[test]
fn composable_templates_and_limb_inputs_are_checked() {
    let mut ledger =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("checked-input ledger");
    for (width, horizon) in [(1, 1), (17, 1), (2, 0), (2, 3)] {
        assert!(matches!(
            ContractTemplate::new_composable(
                width,
                horizon,
                VariableOrder::TimeMajorRowMajor,
                &mut ledger
            ),
            Err(Exhaustion::IdentifierSpace)
        ));
    }
    let wide = template(16, 1, VariableOrder::TimeMajorRowMajor, &mut ledger);
    let mut decision = manager(&mut ledger);
    assert!(matches!(
        wide.build(&[0; 3], CountRepresentation::BooleanCircuit, &mut decision),
        Err(Exhaustion::IdentifierSpace)
    ));
    let narrow = template(3, 1, VariableOrder::TimeMajorRowMajor, &mut ledger);
    let mut narrow_manager = manager(&mut ledger);
    assert!(matches!(
        narrow.build(
            &[1_u64 << 9],
            CountRepresentation::BooleanCircuit,
            &mut narrow_manager
        ),
        Err(Exhaustion::IdentifierSpace)
    ));
}

#[test]
fn composition_rejects_stale_scope_and_semantic_mismatch() {
    let mut ledger = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("failure-case ledger");
    let child_template = template(2, 1, VariableOrder::TimeMajorRowMajor, &mut ledger);
    let parent_template = template(4, 1, VariableOrder::TimeMajorRowMajor, &mut ledger);
    let mut sources = [
        manager(&mut ledger.clone()),
        manager(&mut ledger.clone()),
        manager(&mut ledger.clone()),
        manager(&mut ledger.clone()),
    ];
    let [first, second, third, fourth] = &mut sources;
    let child0 = child_template
        .build(&[1], CountRepresentation::BooleanCircuit, first)
        .or_invariant("failure child zero");
    let child1 = child_template
        .build(&[2], CountRepresentation::BooleanCircuit, second)
        .or_invariant("failure child one");
    let child2 = child_template
        .build(&[4], CountRepresentation::BooleanCircuit, third)
        .or_invariant("failure child two");
    let child3 = child_template
        .build(&[8], CountRepresentation::BooleanCircuit, fourth)
        .or_invariant("failure child three");
    let mut destination = manager(&mut ledger);
    assert_eq!(
        child0.equivalent_to(&child1, first),
        Err(Exhaustion::ScopeMismatch)
    );
    assert!(matches!(
        transform_contract(
            &child_template,
            D4Symmetry::Identity,
            second,
            &child0,
            &mut destination
        ),
        Err(Exhaustion::ScopeMismatch)
    ));
    assert_eq!(
        compose_children(
            &parent_template,
            [&child_template; 4],
            [&*second, &*first, &*third, &*fourth],
            [&child0, &child1, &child2, &child3],
            CountRepresentation::BooleanCircuit,
            &mut destination,
        )
        .err(),
        Some(Exhaustion::ScopeMismatch)
    );
    assert_eq!(
        compose_children(
            &parent_template,
            [&child_template; 4],
            [&*first, &*second, &*third, &*fourth],
            [&child0, &child1, &child2, &child3],
            CountRepresentation::SmallIntegerTerminals,
            &mut destination,
        )
        .err(),
        Some(Exhaustion::ScopeMismatch)
    );
}
