//! Independent combined bounded-constraint and spatial-frame regressions.
use super::separator_dispatch_tests::reference_centre;
#[cfg(feature = "authoritative-d4")]
use super::separator_dispatch_tests::{CHILDREN, build_parent, exact_centre};
#[cfg(feature = "authoritative-d4")]
use super::*;
use crate::RequiredExt;
#[cfg(feature = "authoritative-d4")]
use crate::hashlife::future::runtime::ExecutionProfile;

#[cfg(feature = "authoritative-d4")]
#[test]
fn constraint_crop_resident_frames_reuse_without_reopening_children() {
    use super::super::discovery::POISON_DEPENDENCY_EXPANSION;
    use super::faq_four_tick::POISON_FAQ_PACKED;
    use crate::hashlife::future::POISON_FUTURE_ACQUISITION;
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            POISON_DEPENDENCY_EXPANSION.with(|f| f.set(false));
            POISON_FUTURE_ACQUISITION.with(|f| f.set(false));
            POISON_FAQ_PACKED.with(|f| f.set(false));
        }
    }
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::StructuralOnly;
    engine.future_state.experimental.h2_empty_guard = false;
    engine
        .future_state
        .experimental
        .constraint_separator
        .enabled = true;
    let source = build_parent(&mut engine, CHILDREN);
    let frames = Symmetry::ALL.map(|frame| engine.transform_node(source, frame));
    let reference = engine.advance_pow2(source, 1);
    assert!(!engine.allocation_failed());
    assert_eq!(
        exact_centre(&engine, reference),
        reference_centre(CHILDREN, 2)
    );
    assert_eq!(engine.stats.scheduler.constraint_separator.hits, 1);
    let outputs = Symmetry::ALL.map(|frame| engine.transform_node(reference, frame));
    let canonical = engine.node_columns.identity_ref(reference).raw();
    let before = engine.stats;
    let guard = Guard;
    POISON_DEPENDENCY_EXPANSION.with(|f| f.set(true));
    POISON_FUTURE_ACQUISITION.with(|f| f.set(true));
    POISON_FAQ_PACKED.with(|f| f.set(true));
    // The first query in each frame may materialize the transported result.
    // The second pass checks the resident, already adapted entry.
    for pass in 0..2 {
        #[cfg(feature = "future-memory-audit")]
        let child_reads_before = engine.node_columns.quadrant_reads();
        for (index, (source, expected)) in frames.into_iter().zip(outputs).enumerate() {
            #[cfg(feature = "future-memory-audit")]
            let before_frame = engine.node_columns.quadrant_reads();
            let result = engine.advance_pow2(source, 1);
            #[cfg(feature = "future-memory-audit")]
            eprintln!(
                "pass {pass} frame {index} opened {} child rows",
                engine.node_columns.quadrant_reads() - before_frame
            );
            let _ = index;
            assert_eq!(result, expected);
            assert_eq!(engine.node_columns.identity_ref(result).raw(), canonical);
            assert_eq!(
                engine.node_columns.identity_ref(result).frame(),
                engine.node_columns.identity_ref(expected).frame()
            );
        }
        #[cfg(feature = "future-memory-audit")]
        {
            let opened = engine.node_columns.quadrant_reads() - child_reads_before;
            eprintln!("pass {pass} opened {opened} child rows");
            if pass == 1 {
                assert_eq!(opened, 0, "resident adapted results must not open children");
            }
        }
        let _ = pass;
    }
    drop(guard);
    assert!(!engine.allocation_failed());
    assert_eq!(
        engine.stats.scheduler.constraint_separator.hits,
        before.scheduler.constraint_separator.hits
    );
    assert_eq!(
        engine.stats.scheduler.constraint_separator.attempts,
        before.scheduler.constraint_separator.attempts
    );
    assert_eq!(
        engine.stats.scheduler.scheduler_tasks,
        before.scheduler.scheduler_tasks
    );
    assert!(
        engine.stats.result_cache.jump_result_cache_hits
            >= before.result_cache.jump_result_cache_hits + 16
    );
}

#[test]
fn pointed_and_marked_responses_do_not_merge_equal_observations_with_distinct_crops() {
    use super::constraint_separator::{self, Limits};
    use super::faq_four_tick::{self, Demand};
    let ports = [(5_u8, 4_u8), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)];
    let mut a = [0_u64; 4];
    let mut b = [0_u64; 4];
    for (target, cells) in [
        (&mut a, [(4, 4), (5, 4), (4, 5), (5, 5)]),
        (&mut b, [(10, 10), (11, 10), (10, 11), (11, 11)]),
    ] {
        for (x, y) in cells {
            target[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
    }
    let demand = Demand {
        frame: 0,
        seam: [0, 1, 2, 3, 4, 5],
        marks: [(6, 7), (8, 7)],
        weights: [3, 3],
    };
    let mut witness = false;
    for frame in 0..8 {
        let mut responses = [None, None];
        for (index, source) in [a, b].into_iter().enumerate() {
            let mut physical = [0_u64; 4];
            for y in 0..16_u8 {
                for x in 0..16_u8 {
                    let bit = source[usize::from(y / 8) * 2 + usize::from(x / 8)]
                        & (1_u64 << (usize::from(y % 8) * 8 + usize::from(x % 8)))
                        != 0;
                    let (px, py) = super::deep_constraint::faq_ai::point(frame, (x, y))
                        .or_invariant("valid bounded fixture");
                    if bit {
                        physical[usize::from(py / 8) * 2 + usize::from(px / 8)] |=
                            1_u64 << (usize::from(py % 8) * 8 + usize::from(px % 8));
                    }
                }
            }
            let framed = Demand {
                frame,
                marks: [(6, 7), (8, 7)].map(|p| {
                    super::deep_constraint::faq_ai::point(frame, p)
                        .or_invariant("valid bounded fixture")
                }),
                ..demand
            };
            let observed = faq_four_tick::solve(framed, 10_000, |x, y| {
                physical[usize::from(y / 8) * 2 + usize::from(x / 8)]
                    & (1_u64 << (usize::from(y % 8) * 8 + usize::from(x % 8)))
                    != 0
            })
            .or_invariant("valid bounded fixture");
            for assignment in 0_u8..64 {
                if !(2..=4).contains(&assignment.count_ones()) {
                    continue;
                }
                let mut board = physical;
                for (port, &(x, y)) in ports.iter().enumerate() {
                    let (px, py) = super::deep_constraint::faq_ai::point(frame, (x, y))
                        .or_invariant("valid bounded fixture");
                    let slot = &mut board[usize::from(py / 8) * 2 + usize::from(px / 8)];
                    let mask = 1_u64 << (usize::from(py % 8) * 8 + usize::from(px % 8));
                    if assignment & (1 << port) != 0 {
                        *slot |= mask
                    } else {
                        *slot &= !mask
                    };
                }
                let (actual, _) = constraint_separator::solve(board, &[], Limits::exact())
                    .or_invariant("valid bounded fixture");
                let expected = reference_centre(board, 2);
                assert_eq!(actual, expected, "frame {frame}, inlet {assignment}");
                let live = framed.marks.map(|(x, y)| {
                    u32::from(
                        actual & (1_u64 << (usize::from(y - 4) * 8 + usize::from(x - 4))) != 0,
                    )
                });
                let sum = 3 * (live[0] + live[1]);
                let coefficient: u8 = ((sum * sum.saturating_sub(1) / 2) % 25)
                    .try_into()
                    .or_invariant("bounded coefficient");
                assert_eq!(
                    observed.coefficients[usize::from(assignment)][0],
                    coefficient
                );
                if assignment == 3 {
                    responses[index] = Some((actual, coefficient));
                }
            }
        }
        let (left, right) = (
            responses[0].or_invariant("valid bounded fixture"),
            responses[1].or_invariant("valid bounded fixture"),
        );
        assert_eq!(left.1, right.1, "same marked coefficient");
        assert_ne!(
            left.0, right.0,
            "full centered response distinguishes the sources"
        );
        witness = true;
    }
    assert!(witness);
}

#[cfg(all(feature = "authoritative-d4", feature = "future-memory-audit"))]
#[test]
fn stable_block_crop_reuses_first_framed_hits_without_child_reads() {
    use super::super::discovery::POISON_DEPENDENCY_EXPANSION;
    use super::faq_four_tick::POISON_FAQ_PACKED;
    use crate::hashlife::future::POISON_FUTURE_ACQUISITION;
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            POISON_DEPENDENCY_EXPANSION.with(|f| f.set(false));
            POISON_FUTURE_ACQUISITION.with(|f| f.set(false));
            POISON_FAQ_PACKED.with(|f| f.set(false));
        }
    }
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::StructuralOnly;
    engine.future_state.experimental.h2_empty_guard = false;
    engine
        .future_state
        .experimental
        .constraint_separator
        .enabled = true;
    let mut words = [0_u64; 4];
    for (x, y) in [
        (7_usize, 7_usize),
        (8, 7),
        (7, 8),
        (8, 8),
        (0, 0),
        (15, 2),
        (0, 13),
    ] {
        words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
    }
    let source = build_parent(&mut engine, words);
    let frames = Symmetry::ALL.map(|frame| engine.transform_node(source, frame));
    for i in 0..8 {
        for j in 0..i {
            assert_ne!(frames[i], frames[j]);
        }
    }
    let result = engine.advance_pow2(source, 1);
    assert_eq!(exact_centre(&engine, result), reference_centre(words, 2));
    assert_eq!(engine.stats.scheduler.constraint_separator.hits, 1);
    // The result is a centered block, so every D4 action fixes it. Do not
    // prepare any oriented result entries before querying the input frames.
    assert_eq!(exact_centre(&engine, result), 0x0000_0018_1800_0000);
    let baseline = engine.stats;
    let opens = engine.node_columns.quadrant_reads();
    let guard = Guard;
    POISON_DEPENDENCY_EXPANSION.with(|f| f.set(true));
    POISON_FUTURE_ACQUISITION.with(|f| f.set(true));
    POISON_FAQ_PACKED.with(|f| f.set(true));
    for root in frames {
        assert_eq!(engine.advance_pow2(root, 1), result);
    }
    drop(guard);
    assert_eq!(engine.node_columns.quadrant_reads(), opens);
    assert_eq!(
        engine.stats.scheduler.constraint_separator.hits,
        baseline.scheduler.constraint_separator.hits
    );
    assert_eq!(
        engine.stats.scheduler.scheduler_tasks,
        baseline.scheduler.scheduler_tasks
    );
    assert!(
        engine.stats.result_cache.jump_result_cache_hits
            >= baseline.result_cache.jump_result_cache_hits + 8
    );
}
