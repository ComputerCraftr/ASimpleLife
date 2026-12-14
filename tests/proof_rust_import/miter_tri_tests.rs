use super::lowering;

#[test]
fn miter_tri_import_tracks_boolean_semantics_and_renaming() -> Result<(), String> {
    let actual =
        include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter.rs");
    let original = lowering::miter_tri::translate(actual)?;
    let renamed = include_str!("fixtures/miter_tri_renamed.fixture");
    assert_eq!(original, lowering::miter_tri::translate(renamed)?);
    let guarded = include_str!("fixtures/miter_tri_guarded.fixture");
    assert!(lowering::miter_tri::translate(guarded).is_err());
    let wrong = include_str!("fixtures/miter_tri_wrong.fixture");
    assert_ne!(original, lowering::miter_tri::translate(wrong)?);
    Ok(())
}

#[test]
fn miter_evaluator_helper_arms_are_source_checked() -> Result<(), String> {
    lowering::miter_dispatch::replay_rules(include_str!(
        "../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter.rs"
    ))?;
    lowering::miter_dispatch::check(include_str!(
        "../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter.rs"
    ))?;
    assert!(
        lowering::miter_dispatch::replay_rules(include_str!(
        "../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter.rs"
    ))?;
    lowering::miter_dispatch::check(include_str!("fixtures/miter_bad_dispatch.fixture"))
            .is_err()
    );
    Ok(())
}
