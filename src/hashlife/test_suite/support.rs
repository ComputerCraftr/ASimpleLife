use crate::RequiredExt;
use crate::bitgrid::{BitGrid, Coord};
use crate::generators::{pattern_by_name, random_soup};
use crate::hashlife::{
    HashLifeDiagnosticSummary, HashLifeEngine, HashLifeRuntimeStats, HashLifeStats,
};
use crate::life::{GameOfLife, step_grid};
use crate::normalize::normalize;

pub(crate) const SMALL_SOUP_DIM: Coord = 24;
pub(crate) const MEDIUM_SOUP_DIM: Coord = 48;
pub(crate) const LARGE_SOUP_DIM: Coord = 64;
pub(crate) const XL_SOUP_DIM: Coord = 96;
pub(crate) const SMALL_SOUP_FILL: u32 = 20;
pub(crate) const MEDIUM_SOUP_FILL: u32 = 22;
pub(crate) const DEEP_SOUP_FILL: u32 = 24;

pub(crate) const GEN_SINGLE_STEP: u64 = 1;
pub(crate) const GEN_STEP0_STRESS: u64 = 1;
pub(crate) const GEN_POWER_OF_TWO_SMALL: u64 = 64;
pub(crate) const GEN_POWER_OF_TWO: u64 = 256;
pub(crate) const GEN_SEGMENTED_REMAINDER: u64 = 253;
pub(crate) const GEN_MEDIUM_PRIME: u64 = 269;
pub(crate) const GEN_LARGE_PRIME: u64 = 509;
pub(crate) const GEN_MIRROR_REUSE: u64 = 16;
pub(crate) const GEN_BLINKER_EVEN: u64 = 1_000;
pub(crate) const GEN_BLINKER_ODD: u64 = 1_001;
pub(crate) const GEN_SNAPSHOT: u64 = 4_096;
pub(crate) const GEN_RESUME_DELTA: u64 = 1_024;
pub(crate) const GEN_DEEP_DIAGNOSTIC: u64 = 3_000_000;
pub(crate) const GEN_STRUCTURED_PROMOTION_DIAGNOSTIC: u64 = 1_000_000;
pub(crate) const GEN_STRUCTURED_TUNING_DIAGNOSTIC: u64 = 8_192;
pub(crate) const GEN_STRUCTURED_PROMOTION_REGRESSION: u64 = 262_144;
pub(crate) const GEN_GUN_PERIOD_MULTIPLE: u64 = 10_000_020;
pub(crate) const GEN_SPARSE_SESSION_REGRESSION: u64 = 1_000_000;
pub(crate) const GEN_SPARSE_SESSION_COVERAGE: u64 = 262_144;
pub(crate) const DEEP_RUN_REPETITIONS: usize = 3;

pub(crate) const SYMMETRY_GATE_DEFAULT_LEVEL: u32 = 8;
pub(crate) const SYMMETRY_GATE_DEFAULT_POPULATION: u64 = 4_096;
pub(crate) const SYMMETRY_GATE_WIDE_LEVEL: u32 = 12;
pub(crate) const SYMMETRY_GATE_WIDE_POPULATION: u64 = 65_536;
pub(crate) const SYMMETRY_GATE_UNGATED_LEVEL: u32 = u32::MAX;
pub(crate) const SYMMETRY_GATE_UNGATED_POPULATION: u64 = u64::MAX;

pub(crate) const STEP0_GLIDER_OFFSET_X: Coord = 160;
pub(crate) const STEP0_GLIDER_OFFSET_Y: Coord = 24;
pub(crate) const STEP0_BLINKER_OFFSET_X: Coord = 24;
pub(crate) const STEP0_BLINKER_OFFSET_Y: Coord = 160;
pub(crate) const STRUCTURED_MIRROR_OFFSET_X: Coord = 256;
pub(crate) const STRUCTURED_MIRROR_OFFSET_Y: Coord = 0;
pub(crate) const STRUCTURED_GLIDER_OFFSET_X: Coord = 128;
pub(crate) const STRUCTURED_GLIDER_OFFSET_Y: Coord = 128;

pub(crate) const SEED_CACHE_BASELINE: u64 = 0xA5A5_5A5A_DEAD_BEEF;
pub(crate) const SEED_CACHE_VARIANT: u64 = 0x0DDC_0FFE_EE11_2233;
pub(crate) const SEED_FINGERPRINT_FAST_PATH: u64 = 0xF1A5_C0DE_1234_5678;
pub(crate) const SEED_GC_REBUILD: u64 = 0xBAD5_EED5_2468_ACE0;
pub(crate) const SEED_PACKED_JUMP_ROUNDTRIP: u64 = 0xA55A_5AA5_FACE_CAFE;
pub(crate) const SEED_CANONICAL_RESULT_INSERT: u64 = 0x1357_9BDF_2468_ACE0;
pub(crate) const SEED_JUMP_RESULT_INSERT: u64 = 0x1122_3344_5566_7788;
pub(crate) const SEED_ORIENTED_RESULT_CACHE: u64 = 0x0DDC_0FFE_EE11_BAAD;
pub(crate) const SEED_CANONICAL_PACKED_CACHE: u64 = 0xA0B1_C2D3_E4F5_1020;
pub(crate) const SEED_IDENTITY_CANONICALIZATION: u64 = 0x9A12_BC34_DE56_F078;
pub(crate) const SEED_GATE_BLOCKED_PROBE: u64 = 0xCAF0_F00D_BAAD_F00D;
pub(crate) const SEED_DIRECT_PARENT_WINNER: u64 = 0xD1EC_7CA1_100F_EEDE;
pub(crate) const SEED_PACKED_TRANSFORM_PARITY: u64 = 0xC001_CAFE_FEED_FACE;
pub(crate) const SEED_PACKED_ROOT_PARITY: u64 = 0x0F0F_F0F0_AAAA_5555;
pub(crate) const SEED_CANONICAL_SYMMETRY_PARITY: u64 = 0xABCD_EF01_2345_6789;
pub(crate) const SEED_SINGLE_STEP_SOUP: u64 = 0xD1B5_4A32_D192_ED03;
pub(crate) const SEED_POWER_OF_TWO_SOUP: u64 = 0xDEAD_BEEF_CAFE_BABE;
pub(crate) const SEED_PRIME_JUMP_SOUP: u64 = 0x1234_5678_9ABC_DEF0;
pub(crate) const SEED_OVERLAP_BATCH_PARITY: u64 = 0x0BAD_F00D_CAFE_1234;
pub(crate) const SEED_CANONICAL_OVERLAP_PARITY: u64 = 0x0ACE_F00D_BAAD_C0DE;
pub(crate) const SEED_OVERLAP_BATCH_DEDUPE: u64 = 0x1234_5678_0BAD_F00D;
pub(crate) const SEED_JUMP_BATCH_DEDUPE: u64 = 0xFACE_FEED_0BAD_F00D;
pub(crate) const SEED_CHILD_KEY_PARITY: u64 = 0xACED_BEEF_1234_5678;
pub(crate) const SEED_STEP0_STRESS: u64 = 0xBAD5_EED5_1234_5678;
pub(crate) const SEED_STEP0_SMALL_BATCH: u64 = 0xFACE_FEED_1234_5678;
pub(crate) const SEED_RECURSIVE_SIMD: u64 = 0x1234_5678_AAAA_5555;

pub(crate) fn assert_normalized_grids_eq(label: &str, actual: &BitGrid, expected: &BitGrid) {
    let actual_normalized = normalize(actual);
    let expected_normalized = normalize(expected);
    assert_eq!(
        actual_normalized.0, expected_normalized.0,
        "{label}: normalized grids differ\nactual_origin={:?} expected_origin={:?}\nactual={:?}\nexpected={:?}",
        actual_normalized.1, expected_normalized.1, actual_normalized.0, expected_normalized.0
    );
}

pub(crate) fn assert_grids_eq(label: &str, actual: &BitGrid, expected: &BitGrid) {
    assert_eq!(
        actual,
        expected,
        "{label}: absolute cell states differ\nactual_bounds={:?} expected_bounds={:?}\nactual={actual:?}\nexpected={expected:?}",
        actual.bounds(),
        expected.bounds(),
    );
}

pub(crate) fn assert_hashlife_probe_ok(label: &str, ok: bool, stats: HashLifeRuntimeStats) {
    assert!(ok, "{label}: verification probe failed\nstats={stats:?}");
}

pub(crate) fn assert_hashlife_runtime_stat(
    label: &str,
    stats: HashLifeRuntimeStats,
    predicate: bool,
) {
    assert!(
        predicate,
        "{label}: runtime invariant failed\nstats={stats:?}"
    );
}

pub(crate) fn assert_hashlife_matches_stepper(grid: BitGrid, generations: u64) {
    let mut game = GameOfLife::new(grid.clone());
    for _ in 0..generations {
        game.step_with_changes();
    }

    let advanced = crate::hashlife::HashLifeEngine::default().advance(&grid, generations);
    assert_grids_eq(
        &format!("HashLife vs stepper mismatch at generations={generations}"),
        &advanced,
        game.grid(),
    );
}

pub(crate) fn grid_from_mask(width: Coord, height: Coord, mask: u32) -> BitGrid {
    let mut cells = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let bit = u32::try_from(y * width + x).or_invariant("grid mask index exceeded u32");
            if (mask >> bit) & 1 == 1 {
                cells.push((x, y));
            }
        }
    }
    BitGrid::from_cells(&cells)
}

pub(crate) fn mirror_grid_x(grid: &BitGrid) -> BitGrid {
    let (min_x, _, max_x, _) = grid.bounds().or_invariant("grid should be non-empty");
    let mirrored = grid
        .live_cells()
        .into_iter()
        .map(|(x, y)| (max_x - (x - min_x), y))
        .collect::<Vec<_>>();
    BitGrid::from_cells(&mirrored)
}

pub(crate) fn build_hashlife_structured_symmetry_grid() -> BitGrid {
    let mut cells = pattern_by_name("gosper_glider_gun")
        .or_invariant("required value")
        .live_cells();
    cells.extend(
        mirror_grid_x(&pattern_by_name("gosper_glider_gun").or_invariant("required value"))
            .translated(STRUCTURED_MIRROR_OFFSET_X, STRUCTURED_MIRROR_OFFSET_Y)
            .live_cells(),
    );
    cells.extend(
        pattern_by_name("glider")
            .or_invariant("required value")
            .translated(STRUCTURED_GLIDER_OFFSET_X, STRUCTURED_GLIDER_OFFSET_Y)
            .live_cells(),
    );
    BitGrid::from_cells(&cells)
}

pub(crate) fn build_hashlife_step0_stress_grid() -> BitGrid {
    let mut cells = random_soup(
        XL_SOUP_DIM,
        XL_SOUP_DIM,
        MEDIUM_SOUP_FILL,
        SEED_STEP0_STRESS,
    )
    .live_cells();
    cells.extend(
        pattern_by_name("glider")
            .or_invariant("required value")
            .translated(STEP0_GLIDER_OFFSET_X, STEP0_GLIDER_OFFSET_Y)
            .live_cells(),
    );
    cells.extend(
        pattern_by_name("blinker")
            .or_invariant("required value")
            .translated(STEP0_BLINKER_OFFSET_X, STEP0_BLINKER_OFFSET_Y)
            .live_cells(),
    );
    BitGrid::from_cells(&cells)
}

pub(crate) fn print_hashlife_summary(
    label: &str,
    elapsed: std::time::Duration,
    summary: HashLifeDiagnosticSummary,
) {
    eprintln!(
        "{} total_us={} nodes={} retained_roots={} nodes_match_intern={} dependency_stalls={} jump_result_hit_rate={:.3} jump_result_misses={} oriented_result_hit_rate={:.3} root_result_hit_rate={:.3} jump_presence_hit_rate={:.3} overlap_hit_rate={:.3} overlap_local_reuse_rate={:.3} symmetry_gate_allow_rate={:.3} symmetry_gate_canonical_cache_bypasses={} structural_fast_path_hit_rate={:.3} canonical_node_cache_hit_rate={:.3} canonical_packed_cache_hit_rate={:.3} canonical_oriented_cache_hit_rate={:.3} direct_parent_winner_hit_rate={:.3} direct_parent_cached_result_hits={} direct_parent_winner_fallbacks={} blocked_symmetry_scan_fallbacks={} admitted_symmetry_scan_fallbacks={} total_symmetry_scan_fallbacks={} symmetry_jump_result_hits={} simd_lane_coverage={:.3} scalar_commit_ratio={:.3} probes_per_scheduler_task={:.3} recursive_overlap_batch_rate={:.3} gc_reclaim_ratio={:.3} gc_compact_ratio={:.3} gc_transient_pressure_entries_before={} gc_canonical_cache_entries_before={} gc_skipped_with_transient_growth={} canonical_packed_cache_entries={} canonical_oriented_cache_entries={} direct_parent_cache_entries={} structural_fast_path_cache_entries={} packed_structural_fast_path_cache_entries={} oriented_result_cache_entries={} packed_transform_intern_entries={} packed_d4_misses={} packed_inverse_transform_hits={} packed_recursive_transform_hits={} packed_recursive_transform_misses={} packed_overlap_outputs={} packed_result_materializations={} session_full_grid_materializations={} embedded_result_full_extractions={} clipped_viewport_extractions={} checkpoint_cell_materializations={} oracle_confirmation_materializations={} transformed_node_materializations={} gc_reason={} gc_runs={} gc_skips={}",
        label,
        elapsed.as_micros(),
        summary.overview.total_nodes,
        summary.overview.retained_roots,
        summary.overview.nodes_match_intern,
        summary.overview.dependency_stalls,
        summary.cache_rates.jump_result_hit_rate,
        summary.cache_rates.jump_result_miss_count,
        summary.cache_rates.oriented_result_hit_rate,
        summary.cache_rates.root_result_hit_rate,
        summary.cache_rates.jump_presence_hit_rate,
        summary.cache_rates.overlap_hit_rate,
        summary.cache_rates.overlap_local_reuse_rate,
        summary.cache_rates.symmetry_gate_allow_rate,
        summary.cache_rates.symmetry_gate_canonical_cache_bypasses,
        summary.cache_rates.structural_fast_path_hit_rate,
        summary.cache_rates.canonical_node_cache_hit_rate,
        summary.cache_rates.canonical_packed_cache_hit_rate,
        summary.cache_rates.canonical_oriented_cache_hit_rate,
        summary.cache_rates.direct_parent_winner_hit_rate,
        summary.cache_rates.direct_parent_cached_result_hits,
        summary.cache_rates.direct_parent_winner_fallbacks,
        summary.fallbacks.blocked_symmetry_scan_fallbacks,
        summary.fallbacks.admitted_symmetry_scan_fallbacks,
        summary.fallbacks.total_symmetry_scan_fallbacks,
        summary.fallbacks.symmetry_jump_result_hits,
        summary.work_rates.simd_lane_coverage,
        summary.work_rates.scalar_commit_ratio,
        summary.work_rates.probes_per_scheduler_task,
        summary.work_rates.recursive_overlap_batch_rate,
        summary.gc.gc_reclaim_ratio,
        summary.gc.gc_compact_ratio,
        summary.gc.gc_transient_pressure_entries_before,
        summary.gc.gc_canonical_cache_entries_before,
        summary.gc.gc_skipped_with_transient_growth,
        summary.cache_sizes.canonical_packed_cache_entries,
        summary.cache_sizes.canonical_oriented_cache_entries,
        summary.cache_sizes.direct_parent_cache_entries,
        summary.cache_sizes.structural_fast_path_cache_entries,
        summary
            .cache_sizes
            .packed_structural_fast_path_cache_entries,
        summary.cache_sizes.oriented_result_cache_entries,
        summary.cache_sizes.packed_transform_intern_entries,
        summary.transforms.packed_d4_canonicalization_misses,
        summary.transforms.packed_inverse_transform_hits,
        summary.transforms.packed_recursive_transform_hits,
        summary.transforms.packed_recursive_transform_misses,
        summary.transforms.packed_overlap_outputs_produced,
        summary.transforms.packed_cache_result_materializations,
        summary.materializations.session_full_grid_materializations,
        summary.materializations.embedded_result_full_extractions,
        summary.materializations.clipped_viewport_extractions,
        summary.materializations.checkpoint_cell_materializations,
        summary
            .materializations
            .oracle_confirmation_materializations,
        summary.materializations.transformed_node_materializations,
        summary.gc.gc_reason,
        summary.gc.gc_runs,
        summary.gc.gc_skips
    );
}

pub(crate) fn print_hashlife_gate_comparison(
    label: &str,
    mode: &str,
    elapsed: std::time::Duration,
    summary: HashLifeDiagnosticSummary,
) {
    eprintln!(
        "{} mode={} total_us={} jump_result_hit_rate={:.3} oriented_result_hit_rate={:.3} root_result_hit_rate={:.3} jump_presence_hit_rate={:.3} symmetry_gate_allow_rate={:.3} symmetry_gate_canonical_cache_bypasses={} structural_fast_path_hit_rate={:.3} canonical_node_cache_hit_rate={:.3} canonical_packed_cache_hit_rate={:.3} canonical_oriented_cache_hit_rate={:.3} direct_parent_winner_hit_rate={:.3} direct_parent_cached_result_hits={} direct_parent_winner_fallbacks={} blocked_symmetry_scan_fallbacks={} admitted_symmetry_scan_fallbacks={} total_symmetry_scan_fallbacks={} symmetry_jump_result_hits={} probes_per_scheduler_task={:.3} simd_lane_coverage={:.3} overlap_hit_rate={:.3} gc_reason={} gc_runs={} gc_transient_pressure_entries_before={} gc_canonical_cache_entries_before={} canonical_packed_cache_entries={} canonical_oriented_cache_entries={} direct_parent_cache_entries={} structural_fast_path_cache_entries={} packed_structural_fast_path_cache_entries={} oriented_result_cache_entries={}",
        label,
        mode,
        elapsed.as_micros(),
        summary.cache_rates.jump_result_hit_rate,
        summary.cache_rates.oriented_result_hit_rate,
        summary.cache_rates.root_result_hit_rate,
        summary.cache_rates.jump_presence_hit_rate,
        summary.cache_rates.symmetry_gate_allow_rate,
        summary.cache_rates.symmetry_gate_canonical_cache_bypasses,
        summary.cache_rates.structural_fast_path_hit_rate,
        summary.cache_rates.canonical_node_cache_hit_rate,
        summary.cache_rates.canonical_packed_cache_hit_rate,
        summary.cache_rates.canonical_oriented_cache_hit_rate,
        summary.cache_rates.direct_parent_winner_hit_rate,
        summary.cache_rates.direct_parent_cached_result_hits,
        summary.cache_rates.direct_parent_winner_fallbacks,
        summary.fallbacks.blocked_symmetry_scan_fallbacks,
        summary.fallbacks.admitted_symmetry_scan_fallbacks,
        summary.fallbacks.total_symmetry_scan_fallbacks,
        summary.fallbacks.symmetry_jump_result_hits,
        summary.work_rates.probes_per_scheduler_task,
        summary.work_rates.simd_lane_coverage,
        summary.cache_rates.overlap_hit_rate,
        summary.gc.gc_reason,
        summary.gc.gc_runs,
        summary.gc.gc_transient_pressure_entries_before,
        summary.gc.gc_canonical_cache_entries_before,
        summary.cache_sizes.canonical_packed_cache_entries,
        summary.cache_sizes.canonical_oriented_cache_entries,
        summary.cache_sizes.direct_parent_cache_entries,
        summary.cache_sizes.structural_fast_path_cache_entries,
        summary
            .cache_sizes
            .packed_structural_fast_path_cache_entries,
        summary.cache_sizes.oriented_result_cache_entries,
    );
}

pub(crate) fn assert_stepper_matches_single_step(grid: &BitGrid) {
    let advanced = crate::hashlife::HashLifeEngine::default().advance(grid, 1);
    assert_normalized_grids_eq(
        "single-step HashLife result should match scalar stepper",
        &advanced,
        &step_grid(grid),
    );
}

impl HashLifeEngine {
    pub(crate) fn with_symmetry_gate_for_tests(max_level: u32, max_population: u64) -> Self {
        let mut oracle = Self {
            symmetry_gate_override: Some((max_level, max_population)),
            ..Self::default()
        };
        oracle.clear_transient_state(false);
        oracle.stats = HashLifeStats::default();
        oracle
    }
}
