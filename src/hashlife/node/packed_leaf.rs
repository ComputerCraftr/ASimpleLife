#[cfg(test)]
use super::BitGrid;
use super::{HashLifeEngine, NodeId, RequiredExt};

impl HashLifeEngine {
    pub(in crate::hashlife) fn packed_level_two_mask(&self, node: NodeId) -> u16 {
        #[cfg(test)]
        record_packed_acquisition();
        let prefix = self.canonical_prefix(self.node_columns.identity_ref(node));
        debug_assert!(prefix.complete && prefix.bit_len == 16);
        let morton = u16::try_from(prefix.words[0] >> 48)
            .or_invariant("complete level-two Morton prefix")
            .reverse_bits();
        // In each byte, swap the two middle pairs to get row-major order.
        (morton & 0xc3c3) | ((morton & 0x0c0c) << 2) | ((morton & 0x3030) >> 2)
    }

    pub(in crate::hashlife) fn packed_level_three_word(&self, node: NodeId) -> u64 {
        #[cfg(test)]
        record_packed_acquisition();
        let prefix = self.canonical_prefix(self.node_columns.identity_ref(node));
        debug_assert!(prefix.complete && prefix.bit_len == 64);
        let morton = prefix.words[0].reverse_bits();
        // Move address bits [x0,y0,x1,y1,x2,y2] to [x0,x1,x2,y0,y1,y2].
        let swap = |word: u64, shift: u32, mask: u64| {
            let moved = (word ^ (word >> shift)) & mask;
            word ^ moved ^ (moved << shift)
        };
        let columns = swap(morton, 2, 0x0c0c_0c0c_0c0c_0c0c);
        let columns = swap(columns, 8, 0x0000_ff00_0000_ff00);
        swap(columns, 4, 0x00f0_00f0_00f0_00f0)
    }
}

#[cfg(test)]
thread_local! {
    #[cfg(feature = "experimental-future")]
    pub(in crate::hashlife) static CELL_READS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    static PACKED_ACQUISITIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REJECT_COORDINATE_UNPACKING: std::cell::Cell<bool> = const {
        std::cell::Cell::new(false)
    };
    static REJECT_PACKED_ACQUISITION: std::cell::Cell<bool> = const {
        std::cell::Cell::new(false)
    };
}

#[cfg(test)]
fn record_packed_acquisition() {
    REJECT_PACKED_ACQUISITION.with(|reject| {
        assert!(!reject.get(), "a resident result reopened a packed tile");
    });
    PACKED_ACQUISITIONS.with(|count| count.set(count.get() + 1));
}

#[cfg(test)]
pub(super) fn assert_coordinate_unpacking_allowed() {
    #[cfg(feature = "experimental-future")]
    CELL_READS.with(|n| n.set(n.get() + 1));
    REJECT_COORDINATE_UNPACKING.with(|reject| {
        assert!(
            !reject.get(),
            "base tiles must use the complete packed shape"
        );
    });
}

#[cfg(test)]
mod tests {
    use super::{
        BitGrid, HashLifeEngine, NodeId, PACKED_ACQUISITIONS, REJECT_COORDINATE_UNPACKING,
        REJECT_PACKED_ACQUISITION, RequiredExt,
    };
    use crate::hashlife::future::runtime::ExecutionProfile;
    use crate::hashlife::session::HashLifeSession;

    const COLD_SEEDS: [u64; 2] = [0x5be0_cd19_137e_2179, 0xa54f_f53a_5f1d_36f1];

    fn center_tick(bits: u16) -> u8 {
        (0..4).fold(0, |result, cell| {
            let corner = cell % 2 + 4 * (cell / 2);
            let neighbors: u16 = [0, 1, 2, 4, 6, 8, 9, 10]
                .map(|port| (bits >> (corner + port)) & 1)
                .into_iter()
                .sum();
            let alive = (bits >> (corner + 5)) & 1 != 0;
            result | (u8::from(neighbors == 3 || (alive && neighbors == 2)) << cell)
        })
    }

    #[test]
    fn packed_simd_handoff_checks_all_level_two_shapes_through_the_interner() {
        const LANES: usize = crate::hashlife::SIMD_BATCH_LANES;
        let mut engine = HashLifeEngine::default();
        let nibbles: [NodeId; 16] = std::array::from_fn(|bits| {
            engine.intern_level_one_mask(u8::try_from(bits).or_invariant("one nibble"))
        });
        let empty = engine.empty(2);
        assert_eq!(engine.unpack_level_two_mask(empty), 0);
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(true));
        for first in (0..=usize::from(u16::MAX)).step_by(LANES) {
            let words = std::array::from_fn(|lane| {
                u16::try_from(first + lane).or_invariant("one complete level-two tile")
            });
            let sources = words.map(|bits| {
                let mut masks = [0; 4];
                for y in 0..4 {
                    for x in 0..4 {
                        let cell = usize::from((bits >> (4 * y + x)) & 1);
                        masks[x / 2 + 2 * (y / 2)] |= cell << (x % 2 + 2 * (y % 2));
                    }
                }
                let [nw, ne, sw, se] = masks.map(|mask| nibbles[mask]);
                engine.join(nw, ne, sw, se)
            });
            let actual = engine.base_transition_batch(sources, LANES);
            for ((source, bits), result) in sources.into_iter().zip(words).zip(actual) {
                assert_eq!(engine.level2_to_4x4_mask(source), bits);
                assert_eq!(result, nibbles[usize::from(center_tick(bits))]);
            }
        }
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(false));
        assert_eq!(engine.take_allocation_failure(), None);
    }

    #[test]
    fn packed_level_three_inlet_matches_physical_word_order() {
        let mut engine = HashLifeEngine::default();
        let tile_node = crate::hashlife::scheduler::packed_parent::tile_node;
        let basis = (0..64).map(|bit| 1_u64 << bit);
        let dense = (0..512_u64).map(|value| value.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for word in basis.chain(dense) {
            let node = tile_node(&mut engine, word, 8);
            assert_eq!(engine.packed_level_three_word(node), word);
        }
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn packed_leaf_intern_hit_invalidates_completed_mark() {
        let mut engine = HashLifeEngine::default();
        let existing = engine.intern_level_one_mask(0b1001);
        let count = engine.node_count();
        while engine.poll_incremental_mark().is_none() {}
        assert!(!engine.node_columns.is_marked(existing.index()));
        assert_eq!(engine.intern_level_one_mask(0b1001), existing);
        assert_eq!(engine.node_count(), count);
        assert!(engine.last_collection.pending_mark.is_none());
        engine.record_retained_root(existing);
        while engine.poll_incremental_mark().is_none() {}
        assert!(engine.node_columns.is_marked(existing.index()));
    }

    #[cfg(feature = "parent-miss-kernel")]
    #[test]
    fn public_session_parent_misses_preserve_resident_state() -> Result<(), String> {
        use crate::bitgrid::BitGrid;
        use crate::engine::{SimulationBackend, SimulationSession};
        use crate::hashlife::GridExtractionPolicy;
        struct RejectUnpacking;
        impl Drop for RejectUnpacking {
            fn drop(&mut self) {
                REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(false));
            }
        }
        let cells: Vec<_> = (0_i64..32)
            .flat_map(|y| {
                (0_i64..32).filter_map(move |x| {
                    (((x * 17 + y * 29 + x * y * 3) % 11) < 4).then_some((x, y))
                })
            })
            .collect();
        let grid = BitGrid::from_cells(&cells);
        let expected = crate::life::step_grid(&grid);
        let fresh = SimulationSession::new();
        assert_eq!(
            fresh.planned_backend_from_metrics(cells.len(), 32, 1),
            SimulationBackend::SimdChunk
        );
        let mut session = SimulationSession::new();
        session
            .try_load_hashlife_state(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        assert_eq!(
            session.planned_backend_from_session_metrics(cells.len(), 32, 1),
            SimulationBackend::SimdChunk
        );
        let before = session.hashlife_runtime_stats();
        let full_before = session.hashlife_sample_materializations();
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(true));
        let guard = RejectUnpacking;
        session
            .advance_hashlife_root(1)
            .map_err(|e| format!("advance: {e:?}"))?;
        let cold = session.hashlife_runtime_stats();
        assert!(
            cold.scheduler.packed_parent_word_kernel_lanes
                > before.scheduler.packed_parent_word_kernel_lanes
        );
        assert_eq!(session.hashlife_sample_materializations(), full_before);
        assert!(session.hashlife_loaded());
        drop(guard);
        let actual = session
            .sample_hashlife_state_grid(GridExtractionPolicy::FullGridIfUnder {
                max_population: u128::MAX,
                max_chunks: usize::MAX,
                max_bounds_span: i64::MAX,
            })
            .map_err(|e| format!("extract: {e:?}"))?;
        let mut actual_cells = actual.live_cells();
        let mut expected_cells = expected.live_cells();
        actual_cells.sort_unstable();
        expected_cells.sort_unstable();
        assert_eq!(actual_cells, expected_cells);
        session
            .try_load_hashlife_state(&grid)
            .map_err(|e| format!("reload: {e:?}"))?;
        REJECT_PACKED_ACQUISITION.with(|reject| reject.set(true));
        let plan = session.planned_backend_from_session_metrics(cells.len(), 32, 1);
        REJECT_PACKED_ACQUISITION.with(|reject| reject.set(false));
        if cfg!(feature = "authoritative-d4") && plan == SimulationBackend::SimdChunk {
            return Ok(());
        }
        assert_eq!(
            plan,
            SimulationBackend::HashLife,
            "only an exact resident hit should select HashLife"
        );
        let warm_before = session.hashlife_runtime_stats();
        let warm_materializations = session.hashlife_sample_materializations();
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(true));
        let warm_guard = RejectUnpacking;
        session
            .advance_hashlife_root(1)
            .map_err(|e| format!("warm advance: {e:?}"))?;
        let warm_after = session.hashlife_runtime_stats();
        assert_eq!(
            session.hashlife_sample_materializations(),
            warm_materializations
        );
        drop(warm_guard);
        assert!(
            warm_after.result_cache.jump_result_cache_hits
                > warm_before.result_cache.jump_result_cache_hits
        );
        assert_eq!(
            warm_after.scheduler.packed_parent_word_kernel_lanes,
            warm_before.scheduler.packed_parent_word_kernel_lanes
        );
        Ok(())
    }

    #[cfg(feature = "parent-miss-kernel")]
    #[test]
    fn tiny_public_hashlife_parent_miss_matches_life() -> Result<(), String> {
        use crate::bitgrid::BitGrid;
        use crate::engine::SimulationSession;
        use crate::hashlife::GridExtractionPolicy;
        let cells: Vec<_> = (0_i64..8)
            .flat_map(|y| {
                (0_i64..8)
                    .filter_map(move |x| ((x * 11 + y * 17 + x * y * 5) % 7 < 3).then_some((x, y)))
            })
            .collect();
        let grid = BitGrid::from_cells(&cells);
        let expected = crate::life::step_grid(&grid);
        let mut session = SimulationSession::new();
        session
            .try_load_hashlife_state(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        let before = session.hashlife_runtime_stats();
        session
            .advance_hashlife_root(1)
            .map_err(|e| format!("advance: {e:?}"))?;
        let after = session.hashlife_runtime_stats();
        assert!(
            after.scheduler.packed_parent_word_kernel_lanes
                > before.scheduler.packed_parent_word_kernel_lanes
        );
        let actual = session
            .sample_hashlife_state_grid(GridExtractionPolicy::FullGridIfUnder {
                max_population: u128::MAX,
                max_chunks: usize::MAX,
                max_bounds_span: i64::MAX,
            })
            .map_err(|e| format!("extract: {e:?}"))?;
        let mut got = actual.live_cells();
        let mut want = expected.live_cells();
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want);
        Ok(())
    }

    #[test]
    fn public_cold_misses_use_native_base_lanes_without_leaf_reads() -> Result<(), String> {
        for seed in COLD_SEEDS {
            let request = serde_json::json!({
                "schemaVersion": 1,
                "profile": "interface8",
                "warmPrefix": false,
                "allocationAuditScope": "d4-joint-v1",
                "case": {
                    "name": "packed-base-cold",
                    "family": "cold",
                    "seed": seed,
                    "workload": {"kind": "seeded-soup", "side": 32, "generations": 128}
                }
            });
            let before = PACKED_ACQUISITIONS.with(std::cell::Cell::get);
            REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(true));
            // The public benchmark runs a HashLifeSession and checks its full
            // output against independent neighbor counts outside solver work.
            let report =
                crate::hashlife::future::runtime::measure_request_json(&request.to_string());
            REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(false));
            let report: serde_json::Value =
                serde_json::from_str(&report?).map_err(|error| error.to_string())?;
            let measurement = &report["measurement"];
            let path = &measurement["pathReceipt"];
            let base = path["baseTransitionLanes"]
                .as_u64()
                .or_invariant("base lanes");
            let native = path["nativeBaseTransitionLanes"]
                .as_u64()
                .or_invariant("native base lanes");
            assert!(base > 0);
            if crate::hashlife::kernels::KernelSet::selected().is_scalar() {
                assert_eq!(native, 0);
            } else {
                assert!((4..=base).contains(&native), "seed {seed:#x}: {path}");
            }
            assert_eq!(measurement["fullGridMaterializations"], 0);
            assert!(PACKED_ACQUISITIONS.with(std::cell::Cell::get) > before);
            println!("seed {seed:#x}: {native}/{base} native base lanes, no cell unpacking");
        }
        Ok(())
    }

    #[test]
    fn resident_public_advance_skips_packed_acquisition_and_base_dispatch() {
        let mut session = HashLifeSession::new();
        let seed = crate::generators::random_soup(32, 32, 35, COLD_SEEDS[0]);
        session.try_load_grid(&seed).or_invariant("cold grid loads");
        session
            .advance_root(64)
            .or_invariant("cold advance succeeds");
        let expected = session.sample_grid().or_invariant("cold result");
        session
            .try_load_grid(&seed)
            .or_invariant("same source loads");
        let before = session.runtime_stats();
        assert!(before.simd.kernel.base_transition_kernel_lanes > 0);
        REJECT_PACKED_ACQUISITION.with(|reject| reject.set(true));
        session
            .advance_root(64)
            .or_invariant("resident advance succeeds");
        REJECT_PACKED_ACQUISITION.with(|reject| reject.set(false));
        let after = session.runtime_stats();
        assert!(
            after.result_cache.jump_result_cache_hits > before.result_cache.jump_result_cache_hits
        );
        assert_eq!(
            after.simd.kernel.base_transition_kernel_lanes,
            before.simd.kernel.base_transition_kernel_lanes
        );
        assert_eq!(session.sample_grid(), Ok(expected));
    }

    #[test]
    fn packed_leaf_public_advance_retries_after_cancellation_and_denial() {
        use crate::hashlife::{HashLifeAdvanceError, HashLifeLimits};
        use std::sync::{Arc, atomic::AtomicBool};

        let seed = crate::generators::random_soup(32, 32, 35, COLD_SEEDS[1]);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&seed).or_invariant("source loads");
        let cancel = Arc::new(AtomicBool::new(true));
        assert!(matches!(
            session.advance_root_cancellable(64, &cancel),
            Err(HashLifeAdvanceError::Cancelled {
                completed_generations: 0,
                ..
            })
        ));
        let limits = session.limits();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: 0,
            hard_memory_bytes: 0,
        });
        assert!(matches!(
            session.advance_root(64),
            Err(HashLifeAdvanceError::MemoryBudgetExceeded {
                completed_generations: 0,
                ..
            })
        ));
        assert_eq!(session.generation(), 0);
        session.set_limits(limits);
        assert_eq!(session.sample_grid(), Ok(seed.clone()));
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(true));
        session.advance_root(64).or_invariant("retry succeeds");
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(false));
        assert!(
            session
                .runtime_stats()
                .simd
                .kernel
                .base_transition_kernel_lanes
                > 0
        );
        let mut expected = seed;
        for _ in 0..64 {
            expected = crate::life::step_grid(&expected);
        }
        assert_eq!(session.sample_grid(), Ok(expected));
    }

    #[test]
    fn packed_leaves_drive_the_public_scheduler_and_leave_guard_hits_alone() {
        let seed = BitGrid::from_cells(&[
            (-5, 2),
            (-4, 3),
            (-6, 4),
            (-5, 4),
            (-4, 4),
            (1, -1),
            (2, -1),
            (3, -1),
            (2, 0),
            (3, 1),
        ]);
        let expected = crate::life::step_grid(&seed);
        let mut session = HashLifeSession::new();
        session.future_cutover_controls(true, false, false, false, true, false);
        session
            .try_load_grid(&seed)
            .or_invariant("public source loads");
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(true));
        let before = PACKED_ACQUISITIONS.with(std::cell::Cell::get);
        session.advance_root(1).or_invariant("public advance");
        assert!(PACKED_ACQUISITIONS.with(std::cell::Cell::get) > before);
        assert_eq!(session.sample_grid(), Ok(expected));

        let mut guarded = HashLifeSession::new();
        guarded
            .load_macrocell_reader(&b"[M2]\n#R B3/S23\n$$..*$...*$....*$\n4 1 0 0 1\n"[..])
            .or_invariant("two aligned certified tiles load");
        let before = PACKED_ACQUISITIONS.with(std::cell::Cell::get);
        guarded
            .advance_root(2)
            .or_invariant("certified public advance");
        assert_eq!(PACKED_ACQUISITIONS.with(std::cell::Cell::get), before);
        let measured = guarded
            .future_measurement(
                ExecutionProfile::StructuralOnly,
                "packed-leaf-guard",
                0,
                &[],
            )
            .or_invariant("public guard receipt");
        assert!(measured.cutover_counters.h2_empty_guard_hits > 0);
        assert_eq!(measured.cutover_counters.h2_table_builds, 0);
        assert_eq!(guarded.sample_grid(), Ok(BitGrid::empty()));
        REJECT_COORDINATE_UNPACKING.with(|reject| reject.set(false));
    }
}
