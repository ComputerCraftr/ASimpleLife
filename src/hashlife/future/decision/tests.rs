use super::manager::{
    DecisionManager, Exhaustion, HARD_MAX_NODES, HARD_MAX_OPERATIONS, HARD_MAX_SCRATCH_BYTES,
    ScratchBudget,
};
use super::template::SymbolicContract;
use super::{
    ContractTemplate, CountRepresentation, DecisionLimits, ExperimentCase, VariableOrder,
    run_8x8_experiment,
};
use crate::RequiredExt;

const BLOCK: u64 = (1_u64 << 18) | (1_u64 << 19) | (1_u64 << 26) | (1_u64 << 27);
const BLOCK_PLUS_ISOLATED: u64 = BLOCK | (1_u64 << 45);

pub(super) fn concrete_contract(initial: u64, exterior: &[u64], width: usize) -> (Vec<u64>, u64) {
    let width_i16 = i16::try_from(width).or_invariant("reference width fits i16");
    let mut tile = initial;
    let ring = concrete_ring(width);
    let mut outgoing = Vec::new();
    outgoing
        .try_reserve_exact(ring.len() * exterior.len())
        .or_invariant("reference observation allocation");
    for &boundary in exterior {
        for &(x, y) in &ring {
            let mut count = 0_u64;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && nx < width_i16 && ny < width_i16 {
                        let row = usize::try_from(ny).or_invariant("nonnegative reference y");
                        let column = usize::try_from(nx).or_invariant("nonnegative reference x");
                        count += (tile >> (row * width + column)) & 1;
                    }
                }
            }
            outgoing.push(count);
        }
        let mut next = 0_u64;
        for y in 0..width {
            for x in 0..width {
                let mut neighbors = 0_u32;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let local_x = i16::try_from(x).or_invariant("reference x fits i16");
                        let local_y = i16::try_from(y).or_invariant("reference y fits i16");
                        let (nx, ny) = (local_x + dx, local_y + dy);
                        let alive = if nx >= 0 && ny >= 0 && nx < width_i16 && ny < width_i16 {
                            let row = usize::try_from(ny).or_invariant("nonnegative reference y");
                            let column =
                                usize::try_from(nx).or_invariant("nonnegative reference x");
                            tile & (1_u64 << (row * width + column)) != 0
                        } else {
                            let ring_index = ring
                                .iter()
                                .position(|&point| point == (nx, ny))
                                .or_invariant("neighbor lies in reference ring");
                            boundary & (1_u64 << ring_index) != 0
                        };
                        neighbors += u32::from(alive);
                    }
                }
                let index = y * width + x;
                let alive = tile & (1_u64 << index) != 0;
                if neighbors == 3 || (alive && neighbors == 2) {
                    next |= 1_u64 << index;
                }
            }
        }
        tile = next;
    }
    (outgoing, tile)
}

fn concrete_ring(width: usize) -> Vec<(i16, i16)> {
    let width = i16::try_from(width).or_invariant("reference width fits i16");
    let capacity = usize::try_from(4 * width + 4).or_invariant("reference ring size");
    let mut ring = Vec::new();
    ring.try_reserve_exact(capacity)
        .or_invariant("reference ring allocation");
    for y in -1..=width {
        for x in -1..=width {
            if x == -1 || y == -1 || x == width || y == width {
                ring.push((x, y));
            }
        }
    }
    ring
}

fn new_template_and_manager(
    width: u8,
    horizon: u8,
    order: VariableOrder,
) -> (ContractTemplate, DecisionManager) {
    let mut scratch =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("diagnostic scratch budget");
    let template = ContractTemplate::new(width, horizon, order, &mut scratch)
        .or_invariant("diagnostic contract template");
    let manager = DecisionManager::new(DecisionLimits::DIAGNOSTIC, &mut scratch)
        .or_invariant("diagnostic decision manager");
    (template, manager)
}

#[test]
fn packed_h2_matches_the_symbolic_oracle_with_independent_time_inputs() {
    use crate::hashlife::future::packed_h2::{self, INPUTS, PackedH2, RING};

    let (template, mut manager) = new_template_and_manager(8, 2, VariableOrder::TimeMajorRowMajor);
    let initial = u64::MAX ^ (1 << 11);
    let symbolic = template
        .build(initial, CountRepresentation::BooleanCircuit, &mut manager)
        .or_invariant("bounded H2 symbolic reference");
    let mut packed = PackedH2::new();
    packed
        .build(initial, packed_h2::bounds().build_work)
        .or_invariant("bounded packed H2 reference");
    for sample in 0_u64..256 {
        let boundary = [
            crate::hashing::mix64(sample),
            crate::hashing::mix64(sample + 256),
        ];
        let input: [bool; INPUTS] =
            std::array::from_fn(|i| boundary[i / RING] & (1 << (i % RING)) != 0);
        let expected = packed.evaluate(&input);
        let assignment = template
            .assignment(&boundary)
            .or_invariant("valid symbolic assignment");
        for (port, &value) in expected[..2 * RING].iter().enumerate() {
            assert_eq!(
                symbolic
                    .evaluate_outgoing(&manager, port, &assignment)
                    .or_invariant("symbolic outgoing count"),
                u64::from(value),
            );
        }
        for (cell, &value) in expected[2 * RING..].iter().enumerate() {
            assert_eq!(
                symbolic
                    .evaluate_terminal(&manager, cell, &assignment)
                    .or_invariant("symbolic terminal bit"),
                u64::from(value),
            );
        }
    }
}

fn check_contract(
    template: &ContractTemplate,
    manager: &DecisionManager,
    contract: &SymbolicContract,
    initial: u64,
    exterior: &[u64],
    width: usize,
) {
    let assignment = template
        .assignment(exterior)
        .or_invariant("reference assignment");
    let (expected_outgoing, expected_terminal) = concrete_contract(initial, exterior, width);
    assert_eq!(contract.outgoing_len(), expected_outgoing.len());
    for (index, expected) in expected_outgoing.into_iter().enumerate() {
        assert_eq!(
            contract
                .evaluate_outgoing(manager, index, &assignment)
                .or_invariant("scoped outgoing evaluation"),
            expected
        );
    }
    for cell in 0..contract.terminal_len() {
        assert_eq!(
            contract
                .evaluate_terminal(manager, cell, &assignment)
                .or_invariant("scoped terminal evaluation"),
            (expected_terminal >> cell) & 1
        );
    }
}

fn check_exhaustive_reference(horizon: u8, representation: CountRepresentation) {
    let (template, mut manager) =
        new_template_and_manager(2, horizon, VariableOrder::TimeMajorRowMajor);
    assert_eq!(template.ring_len(), 12);
    for initial in 0_u64..16 {
        let contract = template
            .build(initial, representation, &mut manager)
            .or_invariant("bounded exhaustive reference contract");
        for boundary in 0_u64..4_096 {
            let exterior = [boundary, boundary];
            check_contract(
                &template,
                &manager,
                &contract,
                initial,
                &exterior[..usize::from(horizon)],
                2,
            );
        }
    }
    assert!(manager.node_count() <= HARD_MAX_NODES);
    assert!(manager.operation_count() <= HARD_MAX_OPERATIONS);
}

#[test]
fn exhaustive_2x2_one_step_proves_arbitrary_boundary_sequences_by_composition() {
    for representation in [
        CountRepresentation::BooleanCircuit,
        CountRepresentation::SmallIntegerTerminals,
    ] {
        check_exhaustive_reference(1, representation);
    }
}

#[test]
fn horizon_two_repeated_boundary_regression_matches_concrete_life() {
    for representation in [
        CountRepresentation::BooleanCircuit,
        CountRepresentation::SmallIntegerTerminals,
    ] {
        check_exhaustive_reference(2, representation);
    }
}

#[test]
fn independent_boundary_time_copies_and_all_orders_match_concrete_life() {
    for order in [
        VariableOrder::TimeMajorRowMajor,
        VariableOrder::MortonWithTimeCopies,
        VariableOrder::PerimeterWithTimeCopies,
    ] {
        for representation in [
            CountRepresentation::BooleanCircuit,
            CountRepresentation::SmallIntegerTerminals,
        ] {
            let (template, mut manager) = new_template_and_manager(2, 2, order);
            let contract = template
                .build(0x6, representation, &mut manager)
                .or_invariant("independent-time contract");
            check_contract(&template, &manager, &contract, 0x6, &[0x249, 0x924], 2);
        }
    }
}

#[test]
fn nonstructural_8x8_pair_has_identical_exact_root_vectors() {
    for horizon in [1, 2] {
        for representation in [
            CountRepresentation::BooleanCircuit,
            CountRepresentation::SmallIntegerTerminals,
        ] {
            let (template, mut manager) =
                new_template_and_manager(8, horizon, VariableOrder::PerimeterWithTimeCopies);
            let base = template
                .build(BLOCK, representation, &mut manager)
                .or_invariant("base 8x8 contract");
            let first_operations = manager.operation_count();
            let equivalent = template
                .build(BLOCK_PLUS_ISOLATED, representation, &mut manager)
                .or_invariant("nonstructural 8x8 contract");
            let shared_operations = manager.operation_count() - first_operations;
            assert!(shared_operations < first_operations);
            assert!(
                base.equivalent_to(&equivalent, &manager)
                    .or_invariant("owned contract equivalence")
            );
            for exterior in [[0, 0], [0x123_456_789, 0xabc_def_012]] {
                check_contract(
                    &template,
                    &manager,
                    &base,
                    BLOCK,
                    &exterior[..usize::from(horizon)],
                    8,
                );
            }
        }
    }
}

#[test]
fn root_identity_is_rejected_across_manager_and_contract_scopes() {
    let mut first_scratch =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("first scoped scratch");
    let first_template =
        ContractTemplate::new(2, 1, VariableOrder::TimeMajorRowMajor, &mut first_scratch)
            .or_invariant("first scoped template");
    let mut first_manager = DecisionManager::new(DecisionLimits::DIAGNOSTIC, &mut first_scratch)
        .or_invariant("first scoped manager");
    let first = first_template
        .build(0x6, CountRepresentation::BooleanCircuit, &mut first_manager)
        .or_invariant("first scoped contract");

    let mut second_scratch =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("second scoped scratch");
    let second_template =
        ContractTemplate::new(2, 1, VariableOrder::TimeMajorRowMajor, &mut second_scratch)
            .or_invariant("second scoped template");
    let mut second_manager = DecisionManager::new(DecisionLimits::DIAGNOSTIC, &mut second_scratch)
        .or_invariant("second scoped manager");
    let second = second_template
        .build(
            0x6,
            CountRepresentation::BooleanCircuit,
            &mut second_manager,
        )
        .or_invariant("second scoped contract");
    assert_eq!(
        first.equivalent_to(&second, &first_manager),
        Err(Exhaustion::ScopeMismatch)
    );
    let assignment = first_template
        .assignment(&[0])
        .or_invariant("scoped assignment");
    assert_eq!(
        first.evaluate_outgoing(&second_manager, 0, &assignment),
        Err(Exhaustion::ScopeMismatch)
    );

    let mismatched = ContractTemplate::new(
        2,
        2,
        VariableOrder::MortonWithTimeCopies,
        &mut second_scratch,
    )
    .or_invariant("mismatched template");
    assert!(matches!(
        mismatched.build(
            0x6,
            CountRepresentation::BooleanCircuit,
            &mut second_manager
        ),
        Err(Exhaustion::ScopeMismatch)
    ));
}

#[test]
fn legacy_assignment_is_bound_to_its_template_order() {
    let mut scratch =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("assignment identity scratch");
    let first = ContractTemplate::new(2, 1, VariableOrder::TimeMajorRowMajor, &mut scratch)
        .or_invariant("first assignment template");
    let second = ContractTemplate::new(2, 1, VariableOrder::MortonWithTimeCopies, &mut scratch)
        .or_invariant("second assignment template");
    let mut manager = DecisionManager::new(DecisionLimits::DIAGNOSTIC, &mut scratch)
        .or_invariant("assignment identity manager");
    let contract = first
        .build(1, CountRepresentation::BooleanCircuit, &mut manager)
        .or_invariant("assignment identity contract");
    let wrong = second
        .assignment(&[0])
        .or_invariant("wrong-order assignment");
    assert_eq!(
        contract.evaluate_terminal(&manager, 0, &wrong),
        Err(Exhaustion::ScopeMismatch)
    );
}

#[test]
fn warm_contract_probes_spend_credits_without_reexpanding_apply_nodes() {
    let (template, mut manager) =
        new_template_and_manager(8, 1, VariableOrder::PerimeterWithTimeCopies);
    let first = template
        .build(
            BLOCK,
            CountRepresentation::SmallIntegerTerminals,
            &mut manager,
        )
        .or_invariant("cold accounting contract");
    let operations_before = manager.operation_count();
    let expansions_before = manager.expanded_apply_count();
    let warm = template
        .build(
            BLOCK,
            CountRepresentation::SmallIntegerTerminals,
            &mut manager,
        )
        .or_invariant("warm accounting contract");
    assert!(
        first
            .equivalent_to(&warm, &manager)
            .or_invariant("owned warm equivalence")
    );
    assert!(manager.operation_count() > operations_before);
    assert_eq!(manager.expanded_apply_count(), expansions_before);
}

#[test]
fn hard_caps_reject_oversized_or_exhausted_work_without_success() {
    let oversized = DecisionLimits {
        max_nodes: HARD_MAX_NODES + 1,
        max_operations: HARD_MAX_OPERATIONS,
        max_scratch_bytes: HARD_MAX_SCRATCH_BYTES,
    };
    let mut scratch =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("hard-cap test scratch");
    assert!(DecisionManager::new(oversized, &mut scratch).is_err());

    let limited = DecisionLimits {
        max_nodes: HARD_MAX_NODES,
        max_operations: 1,
        max_scratch_bytes: HARD_MAX_SCRATCH_BYTES,
    };
    let mut scratch =
        ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("operation-cap test scratch");
    let template = ContractTemplate::new(2, 1, VariableOrder::TimeMajorRowMajor, &mut scratch)
        .or_invariant("operation-cap template");
    let mut manager =
        DecisionManager::new(limited, &mut scratch).or_invariant("operation-cap manager");
    assert!(matches!(
        template.build(0, CountRepresentation::BooleanCircuit, &mut manager),
        Err(Exhaustion::OperationBudget)
    ));
    let exhausted_operations = manager.operation_count();
    assert_eq!(exhausted_operations, 1);
    assert!(matches!(
        template.build(0, CountRepresentation::BooleanCircuit, &mut manager),
        Err(Exhaustion::OperationBudget)
    ));
    assert_eq!(manager.operation_count(), exhausted_operations);

    let report = run_8x8_experiment(ExperimentCase {
        initial: BLOCK,
        horizon: 2,
        order: VariableOrder::TimeMajorRowMajor,
        representation: CountRepresentation::BooleanCircuit,
    });
    assert!(report.nodes <= HARD_MAX_NODES);
    assert!(report.operations <= HARD_MAX_OPERATIONS);
    assert!(report.expanded_apply_operations <= report.operations);
    assert!(report.scratch_bytes <= HARD_MAX_SCRATCH_BYTES);
    if report.result.is_err() {
        assert_eq!(report.logical_outputs, 0);
    }
}

#[test]
fn selected_8x8_cases_preserve_baseline_work_and_improve_eager_storage() {
    use CountRepresentation::{BooleanCircuit, SmallIntegerTerminals};
    use VariableOrder::{MortonWithTimeCopies, PerimeterWithTimeCopies, TimeMajorRowMajor};

    const CANDIDATES: [(VariableOrder, CountRepresentation); 6] = [
        (TimeMajorRowMajor, BooleanCircuit),
        (TimeMajorRowMajor, SmallIntegerTerminals),
        (MortonWithTimeCopies, BooleanCircuit),
        (MortonWithTimeCopies, SmallIntegerTerminals),
        (PerimeterWithTimeCopies, BooleanCircuit),
        (PerimeterWithTimeCopies, SmallIntegerTerminals),
    ];
    // Former eager manager baseline: nodes, operations, expanded applies, outputs.
    const H1: [(usize, usize, usize, usize); 6] = [
        (602, 12_587, 2_238, 136),
        (442, 4_258, 1_111, 100),
        (608, 12_671, 2_266, 136),
        (443, 4_285, 1_120, 100),
        (552, 12_659, 2_262, 136),
        (416, 4_231, 1_102, 100),
    ];
    const H2: [(usize, usize, usize, usize); 6] = [
        (8_917, 83_360, 23_868, 208),
        (4_817, 30_325, 9_486, 136),
        (10_790, 99_788, 29_344, 208),
        (6_567, 40_288, 12_807, 136),
        (8_761, 91_460, 26_568, 208),
        (5_544, 37_216, 11_783, 136),
    ];
    const EAGER_SCRATCH_BYTES_64: usize = 5_402_160;

    assert_eq!(HARD_MAX_NODES, 65_536);
    assert_eq!(HARD_MAX_OPERATIONS, 1_000_000);
    assert_eq!(HARD_MAX_SCRATCH_BYTES, 8 * 1024 * 1024);
    for (horizon, baseline, expected_winner) in [(1, H1, 5), (2, H2, 1)] {
        let mut winner = None;
        for (ordinal, ((order, representation), expected)) in
            CANDIDATES.into_iter().zip(baseline).enumerate()
        {
            let report = run_8x8_experiment(ExperimentCase {
                initial: BLOCK,
                horizon,
                order,
                representation,
            });
            assert_eq!(report.result, Ok(()), "H{horizon}, candidate {ordinal}");
            assert_eq!(
                (
                    report.nodes,
                    report.operations,
                    report.expanded_apply_operations,
                    report.logical_outputs,
                ),
                expected,
                "H{horizon}, candidate {ordinal}"
            );
            if usize::BITS == 64 {
                assert!(report.scratch_bytes < EAGER_SCRATCH_BYTES_64);
            }
            let key = (
                report.result.is_err(),
                report.operations,
                EAGER_SCRATCH_BYTES_64,
                ordinal,
            );
            winner = Some(winner.map_or(key, |previous| key.min(previous)));
        }
        assert_eq!(
            winner.map(|(_, _, _, ordinal)| ordinal),
            Some(expected_winner)
        );
    }
}
