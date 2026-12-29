#[path = "split_arena_fixture.rs"]
mod split_arena_fixture;

use asl_proof_import::gc_pool_address;

#[test]
fn pool_word_address_is_source_derived() -> Result<(), String> {
    let source = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let columns = include_str!("../../src/hashlife/arena/prepared_columns.rs");
    let block = include_str!("../../src/hashlife/arena/block_pool.rs");
    let hol = gc_pool_address::translate_block(&source, columns, block)?;
    assert!(hol.contains("rust_gc_pool_tile_index word = (word div 3)"));
    assert!(hol.contains("rust_gc_pool_tile_lane word = (word mod 3)"));
    assert!(hol.contains("rust_gc_population_read"));
    assert!(hol.contains("rust_gc_population_write"));
    Ok(())
}

#[test]
fn segment_offsets_are_source_derived() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/arena/prepared_segment.rs");
    let hol = asl_proof_import::gc_pool_layout::translate(source)?;
    assert!(hol.contains("rust_gc_pool_offset_generations"));
    assert!(hol.contains("rust_gc_pool_offset_mark_words"));
    Ok(())
}

#[test]
fn packed_child_operations_are_source_derived() -> Result<(), String> {
    let arena = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let handles = include_str!("../../src/hashlife/handles.rs");
    let hol = asl_proof_import::gc_pool_packed::translate(&arena, handles)?;
    assert!(hol.contains("rust_gc_packed_row"));
    assert!(hol.contains("rust_gc_packed_read"));
    assert!(hol.contains("rust_gc_packed_write"));
    assert!(hol.contains("rust_gc_byte_read"));
    assert!(hol.contains("rust_gc_byte_write"));
    assert!(hol.contains("rust_gc_identity_flags"));
    assert!(hol.contains("rust_gc_identity_frame"));
    Ok(())
}

#[test]
fn wrong_identity_flag_mask_is_refused() {
    let result = asl_proof_import::gc_pool_packed::translate(
        include_str!("../fixtures/gc/identity-flags-wrong.rs.fixture"),
        include_str!("../../src/hashlife/handles.rs"),
    );
    assert!(matches!(result, Err(reason) if reason == "identity flag mask changed"));
}

#[test]
fn shape_word_coverage_guard_is_source_bound() -> Result<(), String> {
    let hol = asl_proof_import::gc_shape_coverage::translate(include_str!(
        "../../src/hashlife/gc/shape_mark.rs"
    ))?;
    assert!(hol.contains("rust_gc_shape_words_needed"));
    assert!(hol.contains("rust_gc_shape_words_proceed"));
    let bad = asl_proof_import::gc_shape_coverage::translate(include_str!(
        "../fixtures/gc/shape-short-guard.rs.fixture"
    ));
    assert!(matches!(bad, Err(reason) if reason == "shape coverage initialization guard"));
    let bad = asl_proof_import::gc_shape_coverage::translate(include_str!(
        "../fixtures/gc/shape-wrong-publication.rs.fixture"
    ));
    assert!(matches!(bad, Err(reason) if reason == "shape coverage constructor publication"));
    let bad = asl_proof_import::gc_shape_coverage::translate(include_str!(
        "../fixtures/gc/shape-shadowed-snapshot.rs.fixture"
    ));
    assert!(matches!(bad, Err(reason) if reason == "shape coverage constructor publication"));
    let bad = asl_proof_import::gc_shape_coverage::translate(include_str!(
        "../fixtures/gc/shape-wrong-resume.rs.fixture"
    ));
    assert!(matches!(bad, Err(reason) if reason == "shape coverage resume and publication"));
    Ok(())
}

#[test]
fn epoch_transfer_guards_are_source_bound() -> Result<(), String> {
    let arena = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let hol = asl_proof_import::gc_pool_epoch::translate(&arena)?;
    assert!(hol.contains("rust_gc_pool_next_epoch"));
    Ok(())
}

#[test]
fn block_pool_index_is_bound_to_actual_source() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/arena/block_pool.rs");
    let hol = gc_pool_address::verify_block_index(source)?;
    assert!(hol.contains("rust_gc_block_index header_blocks tiles_per_block index = (header_blocks + (index div tiles_per_block))"));
    assert!(hol.contains("rust_gc_block_lane tiles_per_block index = (index mod tiles_per_block)"));
    Ok(())
}

#[test]
fn block_pool_wrong_lane_is_refused() {
    let source = include_str!("../fixtures/gc/block-index-wrong.rs.fixture");
    assert_eq!(
        gc_pool_address::verify_block_index(source).err().as_deref(),
        Some("unsupported BlockPool Index implementation")
    );
}

#[test]
fn segment_tail_limit_uses_checked_source() -> Result<(), String> {
    let source = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let hol = gc_pool_address::translate_segment_limit(&source)?;
    assert!(hol.contains("tile_count * 3"));
    assert!(hol.contains("words div 8"));
    Ok(())
}

#[test]
fn segment_tail_wrong_factor_is_refused() {
    let source = include_str!("../fixtures/gc/segment-tail-wrong.rs.fixture");
    assert_eq!(
        gc_pool_address::translate_segment_limit(source)
            .err()
            .as_deref(),
        Some("changed checked segment limit")
    );
}

#[test]
fn split_block_fingerprint_checks_actual_sources() -> Result<(), String> {
    let arena = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let block = include_str!("../../src/hashlife/arena/block_pool.rs");
    asl_proof_import::gc_directory::verify_block_fingerprint(&arena, block)?;
    let wrong = include_str!("../fixtures/gc/block-index-wrong.rs.fixture");
    assert!(asl_proof_import::gc_directory::verify_block_fingerprint(&arena, wrong).is_err());
    Ok(())
}

#[test]
fn bounded_segment_claim_uses_actual_source() -> Result<(), String> {
    let arena = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let columns = include_str!("../../src/hashlife/arena/prepared_columns.rs");
    let hol = gc_pool_address::translate_segment_claim(&arena, columns)?;
    assert!(hol.contains("rust_gc_bounded_segment_claim"));
    assert!(hol.contains("(23 * 4096)"));
    Ok(())
}

#[test]
fn bounded_segment_claim_rejects_wrong_boundary() -> Result<(), String> {
    let arena = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let wrong = include_str!("../fixtures/gc/segment-claim-wrong.rs.fixture");
    assert_eq!(
        gc_pool_address::translate_segment_claim(&arena, wrong)
            .err()
            .as_deref(),
        Some("changed segment claim guard")
    );
    Ok(())
}

#[test]
fn split_publication_source_is_checked() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/arena/prepared_columns.rs");
    let hol = gc_pool_address::translate_split_publication(source)?;
    assert!(hol.contains("rust_gc_split_publish_guard"));
    Ok(())
}

#[test]
fn split_publication_rejects_stale_epoch_guard() {
    let wrong = include_str!("../fixtures/gc/publication-stale-epoch.rs.fixture");
    assert_eq!(
        gc_pool_address::translate_split_publication(wrong)
            .err()
            .as_deref(),
        Some("changed pooled freshness guard")
    );
}

#[test]
fn shape_claim_source_is_checked() -> Result<(), String> {
    let source = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let hol = asl_proof_import::gc_pool_shape::translate(&source)?;
    assert!(hol.contains("rust_gc_shape_claim"));
    Ok(())
}

#[test]
fn shape_claim_wrong_boundary_is_refused() {
    let source = include_str!("../fixtures/gc/shape-claim-wrong.rs.fixture");
    assert_eq!(
        asl_proof_import::gc_pool_shape::translate(source)
            .err()
            .as_deref(),
        Some("changed shape pool claim")
    );
}

#[test]
fn shape_read_wrong_bound_is_refused() {
    let source = include_str!("../fixtures/gc/shape-read-wrong.rs.fixture");
    assert_eq!(
        asl_proof_import::gc_pool_shape::verify_shape_access(source)
            .err()
            .as_deref(),
        Some("changed shape pool read guard")
    );
}

#[test]
fn pool_init_macro_is_source_checked() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/arena/prepared_segment.rs");
    let hol = asl_proof_import::gc_pool_init::translate(source)?;
    assert!(hol.contains("rust_gc_pool_init_progress"));
    Ok(())
}

#[test]
fn pool_init_wrong_progress_is_refused() {
    let source = include_str!("../fixtures/gc/pool-init-wrong.rs.fixture");
    assert_eq!(
        asl_proof_import::gc_pool_init::translate(source)
            .err()
            .as_deref(),
        Some("changed pooled initialization macro")
    );
}

#[test]
fn pooled_init_routes_match_publication() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/arena/prepared_segment.rs");
    let arena = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let hol = asl_proof_import::gc_pool_routes::translate(source, &arena)?;
    assert!(hol.contains("rust_gc_initialized_intervals"));
    Ok(())
}

#[test]
fn pooled_init_routes_reject_wrong_segment_size() {
    let segment = include_str!("../../src/hashlife/arena/prepared_segment.rs");
    let wrong_arena = include_str!("../fixtures/gc/arena-constants-wrong.rs.fixture");
    assert_eq!(
        asl_proof_import::gc_pool_routes::translate(segment, wrong_arena)
            .err()
            .as_deref(),
        Some("pooled segment constants changed")
    );
}

#[test]
fn split_pool_address_is_source_derived() -> Result<(), String> {
    let source = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let columns = include_str!("../../src/hashlife/arena/prepared_columns.rs");
    let block = include_str!("../../src/hashlife/arena/block_pool.rs");
    let hol = gc_pool_address::translate_block(&source, columns, block)?;
    assert!(hol.contains("tile_count * 3 - (tile_count * 3) div 8"));
    assert!(hol.contains("rust_gc_population_read"));
    let wrong = include_str!("../fixtures/gc/block-index-wrong.rs.fixture");
    assert!(gc_pool_address::translate_block(&source, columns, wrong).is_err());
    Ok(())
}

#[test]
fn source_spare_activation_checks_loader_handoff() -> Result<(), String> {
    let block = include_str!("../../src/hashlife/arena/block_pool.rs");
    let grid = include_str!("../../src/hashlife/session/grid_preparation.rs");
    let build = include_str!("../../src/hashlife/session/grid_preparation/build.rs");
    let output = asl_proof_import::gc_pool_spare::translate(block, grid, build)?;
    assert!(output.contains("rust_gc_spare_activate"));
    assert!(output.contains("rust_gc_init_step"));
    assert!(output.contains("definition rust_gc_block_index"));
    let wrong = include_str!("../fixtures/gc/block-index-wrong.rs.fixture");
    assert!(asl_proof_import::gc_pool_spare::translate(wrong, grid, build).is_err());
    Ok(())
}

#[test]
fn split_repack_binds_quadrants_and_packed_lanes() -> Result<(), String> {
    let arena = split_arena_fixture::assemble(include_str!("../../src/hashlife/arena.rs"))?;
    let block = include_str!("../../src/hashlife/arena/block_pool.rs");
    asl_proof_import::gc_pool_repack::verify_split_repack(&arena, block)?;
    let wrong = include_str!("../fixtures/gc/block-index-wrong.rs.fixture");
    assert!(asl_proof_import::gc_pool_repack::verify_split_repack(&arena, wrong).is_err());
    Ok(())
}

#[test]
fn active_shape_marker_is_source_bound() -> Result<(), String> {
    asl_proof_import::gc_shape_active::translate(include_str!(
        "../../src/hashlife/gc/shape_mark.rs"
    ))
    .map(drop)
}

#[test]
fn pooled_publication_dispatch_is_source_bound() -> Result<(), String> {
    asl_proof_import::gc_publication::translate(
        include_str!("../../src/hashlife.rs"),
        include_str!("../../src/hashlife/arena/storage.rs"),
    )?;
    Ok(())
}
