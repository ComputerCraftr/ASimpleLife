use super::lowering;

#[test]
fn miter_tri_import_tracks_boolean_semantics_and_renaming() -> Result<(), String> {
    let actual =
        include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter.rs");
    let original = lowering::miter_tri::translate(actual)?;
    let renamed = include_str!("fixtures/miter_tri_renamed.fixture");
    assert_eq!(original, lowering::miter_tri::translate(renamed)?);
    let wrong = include_str!("fixtures/miter_tri_wrong.fixture");
    assert_ne!(original, lowering::miter_tri::translate(wrong)?);
    Ok(())
}
