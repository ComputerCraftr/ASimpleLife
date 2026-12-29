use super::lowering;

#[test]
fn miter_tri_import_tracks_boolean_semantics_and_renaming() -> Result<(), String> {
    let actual = crate::proof_donors::COMPACT_MITER.source;
    let original = lowering::miter_tri::translate(actual)?;
    let renamed = include_str!("fixtures/miter_tri_renamed.rs.fixture");
    assert_eq!(original, lowering::miter_tri::translate(renamed)?);
    let guarded = include_str!("fixtures/miter_tri_guarded.rs.fixture");
    assert!(lowering::miter_tri::translate(guarded).is_err());
    let wrong = include_str!("fixtures/miter_tri_wrong.rs.fixture");
    assert_ne!(original, lowering::miter_tri::translate(wrong)?);
    Ok(())
}

#[test]
fn miter_evaluator_helper_arms_are_source_checked() -> Result<(), String> {
    let source = crate::proof_donors::COMPACT_MITER.source;
    lowering::miter_dispatch::replay_rules(source)?;
    lowering::miter_dispatch::check(source)?;
    assert!(
        lowering::miter_dispatch::check(include_str!("fixtures/miter_bad_dispatch.rs.fixture"))
            .is_err()
    );
    Ok(())
}

#[test]
fn packet_precision_import_rejects_wrong_scale() -> Result<(), String> {
    let actual = crate::proof_donors::HERMITE_WIRE.source;
    let generated = lowering::packet_precision::translate(actual)?;
    assert!(generated.contains("549755813888"));
    assert!(
        lowering::packet_precision::translate(include_str!(
            "fixtures/packet_bad_precision.rs.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn packet_verifier_import_tracks_choices_and_binding() -> Result<(), String> {
    let actual = crate::proof_donors::HERMITE_WIRE.source;
    let expected = lowering::packet_verifier::translate(actual)?;
    assert_eq!(
        expected,
        lowering::packet_verifier::translate(include_str!(
            "fixtures/packet_verifier_renamed.rs.fixture"
        ))?
    );
    assert_eq!(
        expected,
        lowering::packet_verifier::translate(include_str!(
            "fixtures/packet_verifier_crate.rs.fixture"
        ))?
    );
    assert!(
        lowering::packet_verifier::translate(include_str!(
            "fixtures/packet_verifier_wrong.rs.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn correlated_verifier_binding_rejects_wrong_joint_receiver() -> Result<(), String> {
    let actual = crate::proof_donors::CORRELATED.source;
    let original = lowering::packet_correlated::translate(actual)?;
    assert_eq!(
        original,
        lowering::packet_correlated::translate(include_str!(
            "fixtures/correlated_verifier_renamed.rs.fixture"
        ))?
    );
    assert!(
        lowering::packet_correlated::translate(include_str!(
            "fixtures/correlated_verifier_wrong.rs.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn packet_recovery_source_binding_covers_actual_loop() -> Result<(), String> {
    let actual = crate::proof_donors::HERMITE_WIRE.source;
    let definitions = lowering::packet_recovery::translate(actual)?;
    assert!(definitions.contains("rust_packet_recover"));
    assert_eq!(
        definitions,
        lowering::packet_recovery::translate(include_str!(
            "fixtures/packet_recovery_renamed.rs.fixture"
        ))?
    );
    assert!(
        lowering::packet_recovery::translate(include_str!(
            "fixtures/packet_recovery_wrong.rs.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn packet_product_imports_real_source() -> Result<(), String> {
    lowering::packet_product::translate(crate::proof_donors::HERMITE_WIRE.source).map(|_| ())
}

#[test]
fn periodic_monge_source_imports_actual_callers() -> Result<(), String> {
    lowering::periodic_source::translate(
        crate::proof_donors::PERIODIC_SOURCE.source,
        crate::proof_donors::MORTON.source,
    )?;
    lowering::monge_session::translate(crate::proof_donors::FAQ_SESSION.source)?;
    lowering::monge_session::retained_key(crate::proof_donors::MONGE_COST.source)?;
    Ok(())
}

#[test]
fn canonical_prefix_parent_imports_real_source() -> Result<(), String> {
    lowering::d4_prefix_parent::translate(crate::proof_donors::HASHLIFE.source).map(|_| ())
}
