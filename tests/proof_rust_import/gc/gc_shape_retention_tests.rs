#[test]
fn shape_retention_imports_the_live_source() -> Result<(), String> {
    let source = crate::proof_donors::SHAPE_HANDLE.source;
    let imported = crate::lowering::gc_shape_retention::translate(
        source,
        crate::proof_donors::PROBE_TABLE.source,
        crate::proof_donors::SHAPE_RECLAIM.source,
    )?;
    assert!(imported.contains("rust_shape_cleanup_mask"));
    assert!(imported.contains("rust_shape_probe"));
    Ok(())
}
