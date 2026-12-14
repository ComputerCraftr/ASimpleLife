use super::{
    CELLS, GuardedPlacement, NodeId, SIDE, SOURCE_BIT, SourceBinding, VALUE_READ_BOUND, local,
    normalize_guarded_corners, normalize_isolated_pair, solve, solve_with_memo, transpose_words,
};
use crate::RequiredExt;

pub(in crate::hashlife::scheduler::packed_parent) const BLINKER_WORDS: [u64; 16] = [
    0x0000_0038_0000_0000,
    0x0000_1010_1000_0000,
    0x0000_0038_0000_0000,
    0x0000_1010_1000_0000,
    0,
    0xc000_0000_0000_0000,
    0x0100_0000_0000_0000,
    0,
    0x0000_0038_0000_0000,
    0x0000_1010_1000_0000,
    0x0000_0038_0000_0000,
    0x0000_1010_1000_0000,
    0,
    0,
    0,
    0,
];

#[test]
fn four_corner_aliases_preserve_full_next_state_in_every_port_context() {
    let base = [13_usize, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
    let ports = [(2, 1), (6, 1), (2, 4), (6, 4), (2, 7), (6, 7)];
    let corners = [(11, 11), (19, 11), (11, 19), (19, 19)];
    let set = |words: &mut [u64; 16], x: usize, y: usize| {
        words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
    };
    let mut baseline = None;
    for context in 0..64 {
        for mask in 0..16 {
            let mut words = [0_u64; 16];
            for i in base {
                set(&mut words, 11 + i % 9, 11 + i / 9);
            }
            for (i, (x, y)) in ports.into_iter().enumerate() {
                if context & (1 << i) != 0 {
                    set(&mut words, 11 + x, 11 + y);
                }
            }
            for (i, (x, y)) in corners.into_iter().enumerate() {
                if mask & (1 << i) != 0 {
                    set(&mut words, x, y);
                }
            }
            let (normalized, _) = normalize_guarded_corners(words);
            if context == 0 {
                if let Some(first) = baseline {
                    assert_eq!(normalized, first);
                } else {
                    baseline = Some(normalized);
                }
            }
            for marked in 0..2 {
                let board = |tiles: [u64; 16]| -> [u8; CELLS] {
                    std::array::from_fn(|i| {
                        let x = i % SIDE;
                        let y = i / SIDE;
                        if i == SOURCE_BIT {
                            return marked;
                        }
                        u8::from(tiles[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0)
                    })
                };
                let original = board(words);
                let replacement = board(normalized);
                for y in 1..SIDE - 1 {
                    for x in 1..SIDE - 1 {
                        assert_eq!(local(&original, x, y), local(&replacement, x, y));
                    }
                }
            }
        }
    }
}

#[test]
fn isolated_source_pair_is_exact_for_all_contexts_and_rejects_bad_halo() {
    let base = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
    let ports = [(2, 1), (6, 1), (2, 4), (6, 4), (2, 7), (6, 7)];
    let set = |words: &mut [u64; 16], x: usize, y: usize| {
        words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
    };
    for context in 0..64 {
        let mut words = [0_u64; 16];
        for i in base {
            set(&mut words, 11 + i % 9, 11 + i / 9);
        }
        for (i, (x, y)) in ports.into_iter().enumerate() {
            if context & (1 << i) != 0 {
                set(&mut words, 11 + x, 11 + y);
            }
        }
        let (normalized, changed) = normalize_isolated_pair(words);
        assert!(changed);
        let mut transpose_memo = None;
        let mut transpose_binding = SourceBinding {
            owner: NodeId::ZERO,
            epoch: 7,
            level: 5,
            exponent: 2,
            words,
        };
        let first = solve_with_memo(
            transpose_binding,
            NodeId::ZERO,
            7,
            GuardedPlacement::identity(),
            VALUE_READ_BOUND,
            &mut transpose_memo,
        );
        transpose_binding.words = transpose_words(normalized, 4);
        let direct = solve(
            transpose_binding,
            NodeId::ZERO,
            7,
            GuardedPlacement::identity(),
            VALUE_READ_BOUND,
        );
        let transported = solve_with_memo(
            transpose_binding,
            NodeId::ZERO,
            7,
            GuardedPlacement::identity(),
            VALUE_READ_BOUND,
            &mut transpose_memo,
        );
        assert_eq!(first.is_some(), direct.is_some());
        assert_eq!(direct.is_some(), transported.is_some());
        if let (Some((expected, _)), Some((actual, receipt))) = (direct, transported) {
            assert_eq!(actual, expected);
            assert!(receipt.memo_hit && receipt.transposed_hit);
        }
        for (first_words, second_words) in [(words, normalized), (normalized, words)] {
            let mut memo = None;
            let mut binding = SourceBinding {
                owner: NodeId::ZERO,
                epoch: 7,
                level: 5,
                exponent: 2,
                words: first_words,
            };
            let first = solve_with_memo(
                binding,
                NodeId::ZERO,
                7,
                GuardedPlacement::identity(),
                VALUE_READ_BOUND,
                &mut memo,
            );
            binding.words = second_words;
            let second = solve_with_memo(
                binding,
                NodeId::ZERO,
                7,
                GuardedPlacement::identity(),
                VALUE_READ_BOUND,
                &mut memo,
            );
            assert_eq!(first.is_some(), second.is_some());
            if let (Some((left, first_receipt)), Some((right, second_receipt))) = (first, second) {
                assert!(!first_receipt.memo_hit);
                assert!(second_receipt.memo_hit);
                assert_eq!(left, right);
            } else {
                assert!(memo.is_none());
            }
        }
        if [0, 3, 5, 10, 16, 19].contains(&context) {
            let mut memo = None;
            let mut binding = SourceBinding {
                owner: NodeId::ZERO,
                epoch: 7,
                level: 5,
                exponent: 2,
                words,
            };
            let (first, first_receipt) = solve_with_memo(
                binding,
                NodeId::ZERO,
                7,
                GuardedPlacement::identity(),
                VALUE_READ_BOUND,
                &mut memo,
            )
            .or_invariant("donor admission");
            assert!(!first_receipt.memo_hit);
            binding.words = normalized;
            let (second, second_receipt) = solve_with_memo(
                binding,
                NodeId::ZERO,
                7,
                GuardedPlacement::identity(),
                VALUE_READ_BOUND,
                &mut memo,
            )
            .or_invariant("normalized donor");
            assert!(second_receipt.memo_hit);
            assert_eq!(first, second);
            let mut opposed = GuardedPlacement::identity();
            opposed.seam.swap(0, 1);
            assert!(
                solve_with_memo(
                    binding,
                    NodeId::ZERO,
                    7,
                    opposed,
                    VALUE_READ_BOUND,
                    &mut memo
                )
                .is_none()
            );
            let mut backward = GuardedPlacement::identity();
            backward.forward_time = false;
            let mut observer = GuardedPlacement::identity();
            observer.observer_to = 1;
            let mut observer_outside = GuardedPlacement::identity();
            observer_outside.observer_from = 24;
            let mut rule = GuardedPlacement::identity();
            rule.birth_mask ^= 1;
            let mut survival = GuardedPlacement::identity();
            survival.survival_mask ^= 1;
            let mut duplicate = GuardedPlacement::identity();
            duplicate.seam[1] = 0;
            let mut outside = GuardedPlacement::identity();
            outside.seam[0] = 24;
            for invalid in [
                backward,
                observer,
                observer_outside,
                rule,
                survival,
                duplicate,
                outside,
            ] {
                assert!(
                    solve_with_memo(
                        binding,
                        NodeId::ZERO,
                        7,
                        invalid,
                        VALUE_READ_BOUND,
                        &mut memo
                    )
                    .is_none()
                );
            }
            assert!(
                solve_with_memo(
                    binding,
                    NodeId::from(true),
                    7,
                    GuardedPlacement::identity(),
                    VALUE_READ_BOUND,
                    &mut memo
                )
                .is_none()
            );
            assert!(
                solve_with_memo(
                    binding,
                    NodeId::ZERO,
                    8,
                    GuardedPlacement::identity(),
                    VALUE_READ_BOUND,
                    &mut memo
                )
                .is_none()
            );
            assert!(
                solve_with_memo(
                    binding,
                    NodeId::ZERO,
                    7,
                    GuardedPlacement::identity(),
                    VALUE_READ_BOUND - 1,
                    &mut memo
                )
                .is_none()
            );
            binding.epoch = 8;
            let (_, stale_receipt) = solve_with_memo(
                binding,
                NodeId::ZERO,
                8,
                GuardedPlacement::identity(),
                VALUE_READ_BOUND,
                &mut memo,
            )
            .or_invariant("epoch miss");
            assert!(!stale_receipt.memo_hit);
        }
        for marked in 0..2 {
            let board = |tiles: [u64; 16]| -> [u8; CELLS] {
                std::array::from_fn(|i| {
                    let x = i % SIDE;
                    let y = i / SIDE;
                    if i == SOURCE_BIT {
                        return marked;
                    }
                    u8::from(tiles[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0)
                })
            };
            let original = board(words);
            let replacement = board(normalized);
            for y in 1..SIDE - 1 {
                for x in 1..SIDE - 1 {
                    assert_eq!(local(&original, x, y), local(&replacement, x, y));
                }
            }
        }
        let mut bad = words;
        set(&mut bad, 13, 11);
        set(&mut bad, 13, 12);
        assert!(!normalize_isolated_pair(bad).1);
        assert_eq!(normalize_isolated_pair(bad).0, bad);
        let mut bad_normalized = normalized;
        set(&mut bad_normalized, 13, 11);
        set(&mut bad_normalized, 13, 12);
        assert_ne!(
            normalize_isolated_pair(bad).0,
            normalize_isolated_pair(bad_normalized).0
        );
    }
}

#[test]
fn bounded_deep_source_binding_and_positive_dual_readout() {
    let binding = SourceBinding {
        owner: NodeId::ZERO,
        epoch: 7,
        level: 5,
        exponent: 2,
        words: BLINKER_WORDS,
    };
    let placement = GuardedPlacement::identity();
    let (actual, receipt) = solve(binding, NodeId::ZERO, 7, placement, VALUE_READ_BOUND)
        .or_invariant("admitted four-tick source");
    assert_eq!(
        (receipt.readout_f0, receipt.readout_f1, receipt.derivative),
        (0, 1, 1)
    );
    assert_eq!(
        (
            receipt.source_variables,
            receipt.demand_factors,
            receipt.max_demand_width
        ),
        (81, 84, 49)
    );
    assert_eq!(
        (
            receipt.demand_reads,
            receipt.successor_factors,
            receipt.successor_reads
        ),
        (1512, 1464, 13176)
    );
    assert!(receipt.reused_nonempty > 0 && receipt.transports == 24);
    let mut board = [[false; 32]; 32];
    for y in 0..32 {
        for x in 0..32 {
            board[y][x] =
                BLINKER_WORDS[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
        }
    }
    for _ in 0..4 {
        board = std::array::from_fn(|y: usize| {
            std::array::from_fn(|x: usize| {
                let mut count = 0;
                for (ny, row) in board
                    .iter()
                    .enumerate()
                    .take((y + 2).min(32))
                    .skip(y.saturating_sub(1))
                {
                    for (nx, alive) in row
                        .iter()
                        .enumerate()
                        .take((x + 2).min(32))
                        .skip(x.saturating_sub(1))
                    {
                        count += usize::from(*alive && (x != nx || y != ny));
                    }
                }
                count == 3 || (count == 2 && board[y][x])
            })
        });
    }
    for y in 0..16 {
        for x in 0..16 {
            let bit = actual[(y / 8) * 2 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
            assert_eq!(bit, board[y + 8][x + 8]);
        }
    }
    assert!(solve(binding, NodeId::from(true), 7, placement, VALUE_READ_BOUND).is_none());
    assert!(solve(binding, NodeId::ZERO, 8, placement, VALUE_READ_BOUND).is_none());
    assert!(solve(binding, NodeId::ZERO, 7, placement, VALUE_READ_BOUND - 1).is_none());
    let mut bad = placement;
    bad.seam.swap(0, 1);
    assert!(solve(binding, NodeId::ZERO, 7, bad, VALUE_READ_BOUND).is_none());
    bad = placement;
    bad.birth_mask ^= 1;
    assert!(solve(binding, NodeId::ZERO, 7, bad, VALUE_READ_BOUND).is_none());
    bad = placement;
    bad.forward_time = false;
    assert!(solve(binding, NodeId::ZERO, 7, bad, VALUE_READ_BOUND).is_none());
}

#[test]
fn bounded_deep_readout_restores_projective_degree_two_gauge() {
    fn multiply(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
        [
            a[0] * b[0] + a[1] * b[2] + a[2] * b[1],
            a[0] * b[1] + a[1] * b[0] + a[1] * b[2] + a[2] * b[1] + a[2] * b[2],
            a[0] * b[2] + a[1] * b[1] + a[2] * b[0] + a[2] * b[2],
        ]
    }
    let binding = SourceBinding {
        owner: NodeId::ZERO,
        epoch: 7,
        level: 5,
        exponent: 2,
        words: BLINKER_WORDS,
    };
    let (_, receipt) = solve(
        binding,
        NodeId::ZERO,
        7,
        GuardedPlacement::identity(),
        VALUE_READ_BOUND,
    )
    .or_invariant("admitted four-tick source");
    assert_eq!((receipt.readout_f0, receipt.readout_f1), (0, 1));
    let v = [3, -1, 1];
    let rho = [0, 1, 0];
    let rho_inverse = [-1, 0, 1];
    let coefficient = multiply(v, v);
    let gauged_v = multiply(rho, v);
    let gauged = multiply(gauged_v, gauged_v);
    assert_eq!(coefficient, [7, -7, 8]);
    assert_eq!(gauged, [-7, 1, 15]);
    assert_ne!(gauged, coefficient);
    assert_eq!(
        multiply(multiply(rho_inverse, rho_inverse), gauged),
        coefficient
    );
}
