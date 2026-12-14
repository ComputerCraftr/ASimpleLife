#[path = "../proof_rust_import/spatial/spatial_method.rs"]
mod spatial_method;
#[path = "../proof_rust_import/spatial/spatial_overlap.rs"]
mod spatial_overlap;

#[test]
fn projected_overlap_and_phase_geometry_is_source_bound() -> Result<(), String> {
    let simd = include_str!("../../src/hashlife/simd.rs");
    let builders = include_str!("../../src/hashlife/simd/builders.rs");
    let flush = include_str!("../../src/hashlife/scheduler/flush.rs");
    let original = spatial_overlap::translate(simd, builders, flush)?;
    assert!(original.contains("rust_spatial_phase_quads"));
    for (before, after) in [
        (
            "[nw_ne, ne_nw, nw_se, ne_sw]",
            "[nw_ne, ne_nw, nw_se, ne_se]",
        ),
        ("[_, nw_ne, nw_sw, nw_se]", "[_, nw_ne, nw_se, nw_sw]"),
        (
            "self.node_columns.quadrants(nw)[3],",
            "self.node_columns.quadrants(nw)[2],",
        ),
        (
            "resolved_join_2[unique].or_invariant",
            "resolved_join_3[unique].or_invariant",
        ),
    ] {
        let changed = simd.replacen(before, after, 1);
        assert_ne!(changed, simd, "missing {before}");
        assert!(
            spatial_overlap::translate(&changed, builders, flush).is_err(),
            "{before}"
        );
    }
    let changed = builders.replacen(
        "centered_lanes[lane][index] = node",
        "centered_lanes[lane][index] = NodeId::ZERO",
        1,
    );
    assert_ne!(changed, builders);
    assert!(spatial_overlap::translate(simd, &changed, flush).is_err());
    let changed = flush.replacen("[0, 1, 3, 4]", "[0, 2, 3, 4]", 1);
    assert_ne!(changed, flush);
    assert_ne!(
        spatial_overlap::translate(simd, builders, &changed)
            .ok()
            .as_deref(),
        Some(original.as_str())
    );
    let changed = flush.replacen("nw: next_children[3]", "nw: next_children[0]", 1);
    assert_ne!(changed, flush);
    assert!(spatial_overlap::translate(simd, builders, &changed).is_err());
    let changed = flush.replacen("centered[quad[3]]", "centered[quad[2]]", 1);
    assert_ne!(changed, flush);
    assert!(spatial_overlap::translate(simd, builders, &changed).is_err());
    Ok(())
}
