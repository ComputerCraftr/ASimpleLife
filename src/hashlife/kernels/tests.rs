use super::{
    KernelFlavor, KernelOperation, KernelSet, SIMD_BATCH_LANES, SimdPackedBatch,
    VECTOR_BREAK_EVEN_LANES, accounting, contracts, detect_kernel_flavor, must_cast, u64x8,
};
use crate::RequiredExt as _;
use contracts::{D4CandidateBatch, D4PrefixBatch, DedupBatch, FingerprintBatch, PopulationBatch};

fn active_mask(active_lanes: usize) -> u8 {
    u8::try_from((1_u16 << active_lanes) - 1).or_invariant("eight-lane active mask should fit u8")
}

// Independently map a 3x3 occupancy chart to its four overlapping 2x2 crops.
fn presence_oracle(mask: usize) -> u8 {
    let mut result = 0_u8;
    for crop_y in 0..2 {
        for crop_x in 0..2 {
            let mut live = false;
            for dy in 0..2 {
                for dx in 0..2 {
                    let index = (crop_y + dy) * 3 + crop_x + dx;
                    live |= (mask & (1 << index)) != 0;
                }
            }
            result |= u8::from(live) << (2 * crop_y + crop_x);
        }
    }
    result
}

#[test]
fn vector_contract_matches_scalar_for_full_and_partial_waves() {
    let mut seen_inputs = [false; 512];
    let mut seen_outputs = [false; 16];
    let native = detect_kernel_flavor();
    let kernels = [
        KernelSet::with_flavor(KernelFlavor::Scalar),
        KernelSet::with_flavor(KernelFlavor::Portable),
        *KernelSet::selected(),
        KernelSet::with_flavor(native),
    ];

    for active_lanes in 0..=SIMD_BATCH_LANES {
        for phase in 0..64 {
            let mut words = [[0_u64; SIMD_BATCH_LANES]; 9];
            for (word, lanes) in words.iter_mut().enumerate() {
                for (lane, value) in lanes.iter_mut().enumerate() {
                    let input = 8 * phase + lane;
                    *value = if lane >= active_lanes {
                        u64::MAX // Poison every inactive input, including active=0.
                    } else if input & (1 << word) != 0 {
                        [1, 1 << 63, 1 << 32, u64::MAX][(phase + lane + word) % 4]
                    } else {
                        0
                    };
                }
            }
            let batch = SimdPackedBatch {
                active_lanes,
                active_mask: active_mask(active_lanes),
                populations: words.map(must_cast),
            };
            for kernel in &kernels {
                let (actual, work) = kernel.evaluate(&batch);
                assert_eq!(work.operation, Some(KernelOperation::OutputPresence));
                assert_eq!(work.candidate_lanes, active_lanes);
                let vector = active_lanes >= VECTOR_BREAK_EVEN_LANES;
                let scalar = !vector || kernel.tile_flavor == KernelFlavor::Scalar;
                assert_eq!(work.scalar_lanes, if scalar { active_lanes } else { 0 });
                assert_eq!(
                    work.portable_vector_lanes,
                    if vector && kernel.tile_flavor == KernelFlavor::Portable {
                        active_lanes
                    } else {
                        0
                    }
                );
                assert_eq!(
                    work.native_avx2_lanes,
                    if vector && kernel.tile_flavor == KernelFlavor::Avx2 {
                        active_lanes
                    } else {
                        0
                    }
                );
                assert_eq!(
                    work.native_neon_lanes,
                    if vector && kernel.tile_flavor == KernelFlavor::Neon {
                        active_lanes
                    } else {
                        0
                    }
                );
                for (lane, result) in actual.lanes.iter().enumerate() {
                    let expected = if lane < active_lanes {
                        let input = 8 * phase + lane;
                        let output = presence_oracle(input);
                        seen_inputs[input] = true;
                        seen_outputs[usize::from(output)] = true;
                        output
                    } else {
                        0
                    };
                    assert_eq!(
                        result.output_nonzero_mask, expected,
                        "flavor={:?} active={active_lanes} phase={phase} lane={lane}",
                        kernel.tile_flavor
                    );
                }
            }
        }
    }
    assert!(seen_inputs.into_iter().all(|seen| seen));
    assert!(seen_outputs.into_iter().all(|seen| seen));
}

#[test]
fn structural_fingerprint_contract_matches_scalar_and_ignores_poisoned_tail() {
    for active_lanes in 1..=SIMD_BATCH_LANES {
        let batch = FingerprintBatch {
            levels: std::array::from_fn(|lane| {
                if lane < active_lanes {
                    u32::try_from(lane).or_invariant("kernel lane exceeded u32")
                } else {
                    u32::MAX
                }
            }),
            words: std::array::from_fn(|word| {
                std::array::from_fn(|lane| {
                    if lane < active_lanes {
                        (u64::try_from(word).or_invariant("kernel word exceeded u64") << 48)
                            .wrapping_add(
                                u64::try_from(lane)
                                    .or_invariant("kernel lane exceeded u64")
                                    .wrapping_mul(0x9e37_79b9),
                            )
                    } else {
                        u64::MAX - u64::try_from(word).or_invariant("kernel word exceeded u64")
                    }
                })
            }),
            active_lanes,
        };
        let expected = contracts::scalar_fingerprints(&batch);
        let (actual, accounting) = KernelSet::selected().fingerprints(&batch);
        assert_eq!(&actual[..active_lanes], &expected[..active_lanes]);
        assert!(actual[active_lanes..].iter().all(|&value| value == 0));
        assert_eq!(accounting.operation, Some(KernelOperation::Fingerprint));
    }
}

#[test]
fn control_match_contract_handles_collisions_and_poisoned_tags() {
    let control = [7, 3, 7, 9, 0x80, 3, 4, 7, 1, 2, 3, 4, 5, 6, 7, 8];
    let tags = [7, 3, 0x80, 0xff, 0xaa, 0xaa, 0xaa, 0xaa];
    for active_lanes in 1..=SIMD_BATCH_LANES {
        let expected = contracts::scalar_control_matches(&control, &tags, active_lanes);
        let (actual, accounting) =
            KernelSet::selected().control_matches(&control, &tags, active_lanes);
        assert_eq!(
            actual, expected,
            "control match mismatch active_lanes={active_lanes}"
        );
        assert_eq!(accounting.operation, Some(KernelOperation::ControlMatch));
        if accounting.native_avx2_lanes + accounting.native_neon_lanes == 0 {
            assert_eq!(accounting.swar_control_groups, 1);
            assert_eq!(accounting.portable_vector_lanes, active_lanes);
        } else {
            assert_eq!(accounting.swar_control_groups, 0);
            assert_eq!(
                accounting.native_avx2_control_groups + accounting.native_neon_control_groups,
                1
            );
        }
    }
}

#[test]
fn d4_prefix_contract_selects_exact_prefix_winner_and_lowest_tie() {
    assert!(
        !KernelSet::with_flavor(KernelFlavor::Scalar).supports_native_d4_prefix(),
        "forced scalar kernels must bypass semantic-prefix construction"
    );
    let batch = D4PrefixBatch {
        words: [[9, 7, 3, 3, 8, 6, 4, 5], [0, 0, 8, 8, 0, 0, 0, 0]],
        complete: false,
        ..D4PrefixBatch::default()
    };
    let expected = contracts::scalar_d4_prefix(&batch);
    let (actual, accounting) = KernelSet::selected().compare_d4_prefixes(&batch);
    assert_eq!(actual, expected);
    assert_eq!(actual.transform, crate::symmetry::D4Symmetry::Rotate180);
    assert_eq!(actual.inverse, actual.transform.inverse());
    assert_eq!(actual.unresolved_mask, (1 << 2) | (1 << 3));
    assert!(!actual.exact);
    assert_eq!(
        accounting.operation,
        Some(KernelOperation::D4SemanticPrefix)
    );
    let native_lanes = accounting.native_avx2_lanes + accounting.native_neon_lanes;
    assert_eq!(accounting.native_d4_candidate_lanes, 0);
    assert_eq!(
        accounting.native_d4_prefix_compare_lanes,
        if native_lanes == 0 { 0 } else { 8 }
    );
    assert_eq!(accounting.native_d4_exact_winner_lanes, 0);

    let complete = D4PrefixBatch {
        complete: true,
        ..batch
    };
    let (actual, accounting) = KernelSet::selected().compare_d4_prefixes(&complete);
    assert!(actual.exact);
    assert_eq!(actual.transform, crate::symmetry::D4Symmetry::Rotate180);
    assert_eq!(
        accounting.native_d4_exact_winner_lanes,
        usize::from(accounting.native_avx2_lanes + accounting.native_neon_lanes != 0)
    );

    let all_symmetric = D4PrefixBatch {
        words: [[0x55aa; 8], [0xaa55; 8]],
        complete: true,
        ..D4PrefixBatch::default()
    };
    let (actual, _) = KernelSet::selected().compare_d4_prefixes(&all_symmetric);
    assert!(actual.exact);
    assert_eq!(actual.unresolved_mask, u8::MAX);
    assert_eq!(actual.transform, crate::symmetry::D4Symmetry::Identity);
    assert_eq!(actual.inverse, crate::symmetry::D4Symmetry::Identity);
}

#[test]
fn d4_candidate_contract_constructs_every_orientation_without_ordering_ids() {
    let oriented_children = std::array::from_fn(|candidate| {
        std::array::from_fn(|child| {
            u32::try_from(candidate * 100 + child * 7 + 1).or_invariant("D4 fixture exceeds u32")
        })
    });
    let batch = D4CandidateBatch {
        oriented_children,
        permutations: crate::symmetry::D4Symmetry::ALL.map(|symmetry| {
            symmetry
                .quadrant_perm()
                .map(|slot| u8::try_from(slot).or_invariant("quadrant exceeds u8"))
        }),
        ..D4CandidateBatch::default()
    };
    let expected = contracts::scalar_d4_candidates(&batch);

    for flavor in [KernelFlavor::Scalar, KernelFlavor::Neon, KernelFlavor::Avx2] {
        let (actual, accounting) = KernelSet::with_flavor(flavor).construct_d4_candidates(&batch);
        assert_eq!(
            actual, expected,
            "D4 candidate construction mismatch for {flavor:?}"
        );
        for (index, symmetry) in crate::symmetry::D4Symmetry::ALL.into_iter().enumerate() {
            assert_eq!(
                actual.children[index],
                symmetry
                    .quadrant_perm()
                    .map(|slot| batch.oriented_children[index][slot]),
                "D4 candidate permutation mismatch for {symmetry:?}"
            );
        }
        if flavor == KernelFlavor::Scalar {
            assert_eq!(accounting.native_d4_candidate_lanes, 0);
            assert_eq!(accounting.scalar_lanes, 8);
        }
    }

    let (_, selected_accounting) = KernelSet::selected().construct_d4_candidates(&batch);
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if KernelSet::selected().supports_native_d4_prefix() {
        assert_eq!(
            selected_accounting.native_d4_candidate_lanes, 8,
            "the selected native kernel must account for all eight constructed candidates"
        );
    }
}

#[test]
fn d4_candidate_active_lane_contract_ignores_poisoned_tails() {
    let reordered = [
        crate::symmetry::D4Symmetry::MirrorXRotate270,
        crate::symmetry::D4Symmetry::Rotate180,
        crate::symmetry::D4Symmetry::Identity,
        crate::symmetry::D4Symmetry::MirrorX,
        crate::symmetry::D4Symmetry::Rotate270,
        crate::symmetry::D4Symmetry::MirrorXRotate90,
        crate::symmetry::D4Symmetry::Rotate90,
        crate::symmetry::D4Symmetry::MirrorXRotate180,
    ];
    for active_lanes in [0, 3, 4, 7, 8] {
        let mut batch = D4CandidateBatch {
            active_lanes,
            transforms: reordered,
            oriented_children: std::array::from_fn(|lane| {
                std::array::from_fn(|child| {
                    u32::try_from(lane * 100 + child + 1).or_invariant("D4 fixture exceeds u32")
                })
            }),
            permutations: [[u8::MAX; 4]; 8],
        };
        for (lane, transform) in reordered.iter().take(active_lanes).enumerate() {
            batch.permutations[lane] = transform
                .quadrant_perm()
                .map(|slot| u8::try_from(slot).or_invariant("quadrant exceeds u8"));
        }

        let expected = contracts::scalar_d4_candidates(&batch);
        let (scalar, scalar_accounting) =
            KernelSet::with_flavor(KernelFlavor::Scalar).construct_d4_candidates(&batch);
        let (selected, selected_accounting) = KernelSet::selected().construct_d4_candidates(&batch);
        assert_eq!(scalar, expected, "scalar mismatch lanes={active_lanes}");
        assert_eq!(selected, expected, "selected mismatch lanes={active_lanes}");
        assert!(
            expected.children[active_lanes..]
                .iter()
                .all(|children| *children == [0; 4])
        );
        assert_eq!(scalar_accounting.scalar_lanes, active_lanes);
        let native_lanes =
            selected_accounting.native_avx2_lanes + selected_accounting.native_neon_lanes;
        if KernelSet::selected().supports_native_d4_prefix() && active_lanes >= 4 {
            assert_eq!(native_lanes, active_lanes);
            assert_eq!(selected_accounting.native_d4_candidate_lanes, active_lanes);
        } else {
            assert_eq!(native_lanes, 0);
            assert_eq!(selected_accounting.scalar_lanes, active_lanes);
        }
    }
}

#[test]
fn d4_prefix_active_lane_contract_maps_original_transforms() {
    use crate::symmetry::D4Symmetry::{
        Identity, MirrorX, MirrorXRotate90, MirrorXRotate180, MirrorXRotate270, Rotate90,
        Rotate180, Rotate270,
    };

    let reordered = [
        Rotate270,
        MirrorX,
        Rotate90,
        Identity,
        MirrorXRotate270,
        Rotate180,
        MirrorXRotate90,
        MirrorXRotate180,
    ];
    let cases = [
        D4PrefixBatch {
            active_lanes: 0,
            words: [[0; 8], [0; 8]],
            transforms: reordered,
            complete: true,
        },
        D4PrefixBatch {
            active_lanes: 3,
            words: [[8, 2, 4, 0, 0, 0, 0, 0], [0; 8]],
            transforms: reordered,
            complete: false,
        },
        D4PrefixBatch {
            active_lanes: 4,
            words: [[1, 9, 7, 1, 0, 0, 0, 0], [3, 0, 0, 3, 0, 0, 0, 0]],
            transforms: reordered,
            complete: false,
        },
        D4PrefixBatch {
            active_lanes: 7,
            words: [[5, 4, 3, 2, 7, 8, 1, 0], [0; 8]],
            transforms: reordered,
            complete: false,
        },
        D4PrefixBatch {
            active_lanes: 8,
            words: [[11; 8], [13; 8]],
            transforms: reordered,
            complete: true,
        },
    ];

    for batch in cases {
        let expected = contracts::scalar_d4_prefix(&batch);
        let (scalar, scalar_accounting) =
            KernelSet::with_flavor(KernelFlavor::Scalar).compare_d4_prefixes(&batch);
        let (selected, selected_accounting) = KernelSet::selected().compare_d4_prefixes(&batch);
        assert_eq!(scalar, expected, "scalar mismatch for {batch:?}");
        assert_eq!(selected, expected, "selected mismatch for {batch:?}");
        assert_eq!(scalar_accounting.scalar_lanes, batch.active_lanes);
        let native_lanes =
            selected_accounting.native_avx2_lanes + selected_accounting.native_neon_lanes;
        if KernelSet::selected().supports_native_d4_prefix() && batch.active_lanes >= 4 {
            assert_eq!(native_lanes, batch.active_lanes);
            assert_eq!(
                selected_accounting.native_d4_prefix_compare_lanes,
                batch.active_lanes
            );
            assert_eq!(
                selected_accounting.native_d4_exact_winner_lanes,
                usize::from(expected.exact)
            );
        } else {
            assert_eq!(native_lanes, 0);
            assert_eq!(selected_accounting.scalar_lanes, batch.active_lanes);
        }
    }

    assert_eq!(contracts::scalar_d4_prefix(&cases[0]).unresolved_mask, 0);
    assert!(!contracts::scalar_d4_prefix(&cases[0]).exact);
    let reordered_tie = contracts::scalar_d4_prefix(&cases[2]);
    assert_eq!(reordered_tie.transform, Identity);
    assert_eq!(reordered_tie.unresolved_mask, (1 << 0) | (1 << 3));
    let full_tie = contracts::scalar_d4_prefix(&cases[4]);
    assert_eq!(full_tie.transform, Identity);
    assert_eq!(full_tie.unresolved_mask, u8::MAX);
}

#[test]
fn population_contract_matches_cross_limb_and_saturation_oracle() {
    let mut batch = PopulationBatch {
        ..PopulationBatch::default()
    };
    for lane in 0..SIMD_BATCH_LANES {
        let lane_word = u64::try_from(lane).or_invariant("kernel lane exceeded u64");
        batch.lo[0][lane] = u64::MAX - lane_word;
        batch.lo[1][lane] = lane_word + 1;
        batch.hi[2][lane] = if lane % 2 == 0 { u64::MAX } else { 4 };
        batch.hi[3][lane] = if lane % 2 == 0 { 1 } else { 8 };
    }
    batch.saturated[1][5] = 1;
    for active_lanes in 1..=SIMD_BATCH_LANES {
        batch.active_lanes = active_lanes;
        let expected = contracts::scalar_population(&batch);
        let (actual, accounting) = KernelSet::selected().aggregate_population(&batch);
        assert_eq!(actual, expected, "population mismatch lanes={active_lanes}");
        assert_eq!(accounting.operation, Some(KernelOperation::Population));
    }
}

#[test]
fn base_transition_contract_matches_scalar_for_entire_four_by_four_state_space() {
    for base in (0..=u32::from(u16::MAX)).step_by(SIMD_BATCH_LANES) {
        let boards = std::array::from_fn(|lane| {
            u16::try_from(base + u32::try_from(lane).unwrap_or(u32::MAX)).unwrap_or(u16::MAX)
        });
        let expected = contracts::scalar_base_transition(&boards, SIMD_BATCH_LANES);
        let (actual, accounting) = KernelSet::selected().base_transition(&boards, SIMD_BATCH_LANES);
        assert_eq!(actual, expected, "base transition mismatch base={base}");
        let (scalar, _) =
            KernelSet::with_flavor(KernelFlavor::Scalar).base_transition(&boards, SIMD_BATCH_LANES);
        assert_eq!(scalar, expected, "scalar transition mismatch base={base}");
        assert_eq!(accounting.operation, Some(KernelOperation::BaseTransition));
    }
}

#[test]
fn base_transition_native_and_scalar_charge_identical_logical_work() {
    let boards = [0x6996_u16; SIMD_BATCH_LANES];
    for active_lanes in 0..=SIMD_BATCH_LANES {
        let (scalar_result, scalar) =
            KernelSet::with_flavor(KernelFlavor::Scalar).base_transition(&boards, active_lanes);
        let (selected_result, selected) =
            KernelSet::selected().base_transition(&boards, active_lanes);
        assert_eq!(selected_result, scalar_result);
        assert!(
            selected_result[active_lanes..]
                .iter()
                .all(|&value| value == 0)
        );
        assert_eq!(scalar.primitive_work, selected.primitive_work);
        assert_eq!(
            scalar.primitive_work,
            accounting::base_transition(active_lanes)
        );
    }
}

#[test]
fn every_kernel_emits_native_scalar_equivalent_primitive_work() {
    let scalar = KernelSet::with_flavor(KernelFlavor::Scalar);
    let selected = *KernelSet::selected();
    let active_lanes = SIMD_BATCH_LANES;
    let simd = SimdPackedBatch {
        active_lanes,
        active_mask: u8::MAX,
        populations: [u64x8::splat(1); 9],
    };
    let fingerprint = FingerprintBatch {
        active_lanes,
        ..FingerprintBatch::default()
    };
    let d4_prefix = D4PrefixBatch::default();
    let d4_candidate = D4CandidateBatch::default();
    let population = PopulationBatch {
        active_lanes,
        ..PopulationBatch::default()
    };
    let dedup = DedupBatch {
        active_lanes,
        ..DedupBatch::default()
    };
    let control = [0_u8; 16];
    let tags = [0_u8; SIMD_BATCH_LANES];

    let pairs = [
        (scalar.evaluate(&simd).1, selected.evaluate(&simd).1),
        (
            scalar.fingerprints(&fingerprint).1,
            selected.fingerprints(&fingerprint).1,
        ),
        (
            scalar.control_matches(&control, &tags, active_lanes).1,
            selected.control_matches(&control, &tags, active_lanes).1,
        ),
        (
            scalar.compare_d4_prefixes(&d4_prefix).1,
            selected.compare_d4_prefixes(&d4_prefix).1,
        ),
        (
            scalar.construct_d4_candidates(&d4_candidate).1,
            selected.construct_d4_candidates(&d4_candidate).1,
        ),
        (
            scalar.aggregate_population(&population).1,
            selected.aggregate_population(&population).1,
        ),
        (
            scalar
                .base_transition(&[0_u16; SIMD_BATCH_LANES], active_lanes)
                .1,
            selected
                .base_transition(&[0_u16; SIMD_BATCH_LANES], active_lanes)
                .1,
        ),
        (scalar.dedup(&dedup).1, selected.dedup(&dedup).1),
    ];
    for (scalar, native) in pairs {
        assert_eq!(scalar.operation, native.operation);
        assert_eq!(scalar.primitive_work, native.primitive_work);
        assert!(
            scalar
                .primitive_work
                .checked_total()
                .is_some_and(|total| total > 0)
        );
    }
}

#[test]
fn scalar_equivalent_costs_have_explicit_edge_values() {
    assert_eq!(
        accounting::output_presence(SIMD_BATCH_LANES),
        crate::hashlife::work::PrimitiveWorkV1 {
            logical_scalar_arithmetic: 72,
            logical_boolean: 184,
            logical_compare: 64,
            word_load_64: 128,
            ..crate::hashlife::work::PrimitiveWorkV1::default()
        }
    );

    let tied_prefix = D4PrefixBatch::default();
    assert_eq!(
        accounting::d4_prefix(&tied_prefix),
        crate::hashlife::work::PrimitiveWorkV1 {
            logical_scalar_arithmetic: 17,
            logical_boolean: 47,
            logical_compare: 60,
            word_load_64: 60,
            ..crate::hashlife::work::PrimitiveWorkV1::default()
        }
    );
    let complete_prefix = D4PrefixBatch {
        complete: true,
        ..tied_prefix
    };
    assert_eq!(
        accounting::d4_prefix(&complete_prefix),
        crate::hashlife::work::PrimitiveWorkV1 {
            logical_scalar_arithmetic: 16,
            logical_boolean: 47,
            logical_compare: 59,
            word_load_64: 60,
            ..crate::hashlife::work::PrimitiveWorkV1::default()
        }
    );

    assert_eq!(
        accounting::dedup(&DedupBatch {
            active_lanes: SIMD_BATCH_LANES,
            ..DedupBatch::default()
        }),
        crate::hashlife::work::PrimitiveWorkV1 {
            logical_boolean: 7,
            logical_compare: 35,
            word_load_64: 70,
            copy_word: 7,
            ..crate::hashlife::work::PrimitiveWorkV1::default()
        }
    );
}

#[test]
fn dedup_contract_requires_fingerprint_and_full_key_equality() {
    let batch = DedupBatch {
        fingerprints: [11, 11, 12, 11, 99, 99, 99, 0],
        words: [
            [1, 1, 1, 1, 5, 5, 5, u64::MAX],
            [2, 2, 2, 2, 6, 6, 6, u64::MAX],
            [3, 3, 3, 9, 7, 7, 7, u64::MAX],
            [4, 4, 4, 4, 8, 8, 9, u64::MAX],
        ],
        active_lanes: 7,
    };
    let expected = contracts::scalar_dedup(&batch);
    let (actual, accounting) = KernelSet::selected().dedup(&batch);
    assert_eq!(actual, expected);
    assert_eq!(actual[1], 0);
    assert_eq!(
        actual[3],
        u8::MAX,
        "full key mismatch must defeat hash collision"
    );
    assert_eq!(actual[5], 4);
    assert_eq!(actual[6], u8::MAX);
    assert_eq!(
        actual[7],
        u8::MAX,
        "inactive poison lane must remain untouched"
    );
    assert_eq!(accounting.operation, Some(KernelOperation::Dedup));
}

#[test]
fn native_break_even_keeps_short_batches_scalar() {
    let batch = FingerprintBatch {
        active_lanes: VECTOR_BREAK_EVEN_LANES - 1,
        ..FingerprintBatch::default()
    };
    let (_, accounting) = KernelSet::selected().fingerprints(&batch);
    assert_eq!(accounting.scalar_lanes, VECTOR_BREAK_EVEN_LANES - 1);
    assert_eq!(
        accounting.native_avx2_lanes + accounting.native_neon_lanes,
        0
    );
}

#[test]
fn selected_kernel_reports_only_work_executed_by_its_actual_path() {
    let batch = SimdPackedBatch {
        active_lanes: SIMD_BATCH_LANES,
        active_mask: u8::MAX,
        populations: [u64x8::splat(1); 9],
    };
    let selected = *KernelSet::selected();
    let (_, accounting) = selected.evaluate(&batch);
    assert_eq!(accounting.candidate_lanes, SIMD_BATCH_LANES);
    assert_eq!(
        accounting.candidate_lanes,
        accounting.portable_vector_lanes
            + accounting.scalar_lanes
            + accounting.native_avx2_lanes
            + accounting.native_neon_lanes,
        "kernel counters must partition every candidate lane exactly once"
    );
    if selected.uses_portable_tiles() {
        assert_eq!(accounting.portable_vector_lanes, SIMD_BATCH_LANES);
    } else if selected.flavor != KernelFlavor::Scalar {
        assert_eq!(
            accounting.native_avx2_lanes + accounting.native_neon_lanes,
            SIMD_BATCH_LANES,
            "a supported full native wave must not be attributed to scheduler or scalar work"
        );
    }
}

#[test]
fn d4_candidate_rejects_invalid_active_permutation_before_native_gather() {
    let mut batch = D4CandidateBatch {
        active_lanes: 4,
        ..D4CandidateBatch::default()
    };
    batch.permutations[1][2] = 4;
    for flavor in [KernelFlavor::Scalar, KernelFlavor::Neon, KernelFlavor::Avx2] {
        let result = std::panic::catch_unwind(|| {
            KernelSet::with_flavor(flavor).construct_d4_candidates(&batch)
        });
        assert!(
            result.is_err(),
            "invalid active permutation accepted by {flavor:?}"
        );
    }
}

#[test]
fn native_batches_reject_excess_active_lanes() {
    let fingerprints = FingerprintBatch {
        active_lanes: 9,
        ..FingerprintBatch::default()
    };
    let population = PopulationBatch {
        active_lanes: 9,
        ..PopulationBatch::default()
    };
    for flavor in [KernelFlavor::Scalar, KernelFlavor::Neon, KernelFlavor::Avx2] {
        assert!(
            std::panic::catch_unwind(|| KernelSet::with_flavor(flavor).fingerprints(&fingerprints))
                .is_err()
        );
        assert!(
            std::panic::catch_unwind(
                || KernelSet::with_flavor(flavor).aggregate_population(&population)
            )
            .is_err()
        );
    }
}

#[test]
fn portable_request_preserves_non_tile_dispatch() {
    // An SSE4.1-only x86 CPU has no native AVX2 backend. AVX-512 machines
    // still have the AVX2 backend in a baseline distribution build.
    for native in [KernelFlavor::Scalar, KernelFlavor::Avx2, KernelFlavor::Neon] {
        let auto = KernelSet::for_request(None, native);
        let portable = KernelSet::for_request(Some("portable"), native);
        let forced = KernelSet::for_request(Some("scalar"), native);
        assert_eq!(auto.tile_flavor, native);
        assert_eq!(auto.flavor, native);
        assert_eq!(portable.flavor, native);
        assert!(portable.uses_portable_tiles());
        assert_eq!(forced.flavor, KernelFlavor::Scalar);
        assert_eq!(forced.tile_flavor, KernelFlavor::Scalar);
    }
}
