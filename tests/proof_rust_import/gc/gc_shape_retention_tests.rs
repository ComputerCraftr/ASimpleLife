#[test]
fn shape_retention_imports_the_live_source() -> Result<(), String> {
    let source = include_str!("../../../src/probe_table/shape_handle.rs");
    let imported = crate::lowering::gc_shape_retention::translate(
        source,
        include_str!("../../../src/probe_table.rs"),
        include_str!("../../../src/hashlife/session/collection/shape_reclaim.rs"),
    )?;
    assert!(imported.contains("rust_shape_cleanup_mask"));
    assert!(imported.contains("rust_shape_probe"));
    Ok(())
}
