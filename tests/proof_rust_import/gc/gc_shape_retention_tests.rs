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

#[test]
fn shape_retention_tag_rejects_source_mutations() -> Result<(), String> {
    let table = crate::proof_donors::SHAPE_HANDLE.source;
    let controls = crate::proof_donors::PROBE_TABLE.source;
    let reclaim = crate::proof_donors::SHAPE_RECLAIM.source;
    let original = crate::lowering::gc_shape_retention::translate(table, controls, reclaim)?;
    assert!(original.contains("definition rust_shape_tag"));
    let formatted = controls.replacen(
        "((hash >> 57) as u8) & 0x7f",
        "(( hash >> 57 ) as u8) & 0x7f",
        1,
    );
    assert_ne!(formatted, controls);
    assert_eq!(
        original,
        crate::lowering::gc_shape_retention::translate(table, &formatted, reclaim)?
    );
    for (before, after) in [
        ("fn tag(hash: u64) -> u8", "fn tag(hash: i64) -> u8"),
        ("fn tag(hash: u64) -> u8", "fn tag(hash: u64) -> i8"),
        ("((hash >> 57) as u8) & 0x7f", "((hash >> 56) as u8) & 0x7f"),
        ("((hash >> 57) as u8) & 0x7f", "((hash >> 57) as i8) & 0x7f"),
        ("((hash >> 57) as u8) & 0x7f", "((hash >> 57) as u8) & 0xff"),
    ] {
        let changed = controls.replacen(before, after, 1);
        assert_ne!(changed, controls, "missing tag mutant: {before}");
        assert!(
            crate::lowering::gc_shape_retention::translate(table, &changed, reclaim).is_err(),
            "accepted tag mutant: {after}"
        );
    }
    let duplicated =
        format!("{controls}\n#[inline] fn tag(hash: u64) -> u8 {{ ((hash >> 57) as u8) & 0x7f }}");
    assert!(crate::lowering::gc_shape_retention::translate(table, &duplicated, reclaim).is_err());
    Ok(())
}
