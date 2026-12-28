use super::lowering;

#[test]
fn parent_ordered_import_checks_control_and_renaming() -> Result<(), String> {
    let source = crate::proof_donors::MARKED_PARENT.source;
    let original = lowering::marked_parent_ordered::update(source)?;
    let renamed = include_str!("fixtures/parent_renamed.fixture");
    assert_eq!(original, lowering::marked_parent_ordered::update(renamed)?);
    for bad in [
        include_str!("fixtures/parent_bad_index.fixture"),
        include_str!("fixtures/parent_bad_hit.fixture"),
    ] {
        assert!(lowering::marked_parent_ordered::update(bad).is_err());
    }
    Ok(())
}
