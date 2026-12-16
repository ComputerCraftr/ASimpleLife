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
    let source =
        include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter.rs");
    lowering::miter_dispatch::replay_rules(source)?;
    lowering::miter_dispatch::check(source)?;
    assert!(
        lowering::miter_dispatch::check(include_str!("fixtures/miter_bad_dispatch.fixture"))
            .is_err()
    );
    Ok(())
}

#[test]
fn packet_precision_import_rejects_wrong_scale() -> Result<(), String> {
    let actual = include_str!(
        "../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire.rs"
    );
    let generated = lowering::packet_precision::translate(actual)?;
    assert!(generated.contains("549755813888"));
    assert!(
        lowering::packet_precision::translate(include_str!(
            "fixtures/packet_bad_precision.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn packet_verifier_import_tracks_choices_and_binding() -> Result<(), String> {
    let actual = include_str!(
        "../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire.rs"
    );
    let expected = lowering::packet_verifier::translate(actual)?;
    assert_eq!(
        expected,
        lowering::packet_verifier::translate(include_str!(
            "fixtures/packet_verifier_renamed.fixture"
        ))?
    );
    assert_eq!(
        expected,
        lowering::packet_verifier::translate(include_str!(
            "fixtures/packet_verifier_crate.fixture"
        ))?
    );
    assert!(
        lowering::packet_verifier::translate(include_str!(
            "fixtures/packet_verifier_wrong.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn correlated_verifier_binding_rejects_wrong_joint_receiver() -> Result<(), String> {
    let actual = include_str!(
        "../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire/correlated.rs"
    );
    let original = lowering::packet_correlated::translate(actual)?;
    assert_eq!(
        original,
        lowering::packet_correlated::translate(include_str!(
            "fixtures/correlated_verifier_renamed.fixture"
        ))?
    );
    assert!(
        lowering::packet_correlated::translate(include_str!(
            "fixtures/correlated_verifier_wrong.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn packet_recovery_source_binding_covers_actual_loop() -> Result<(), String> {
    let actual = include_str!(
        "../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire.rs"
    );
    let definitions = lowering::packet_recovery::translate(actual)?;
    assert!(definitions.contains("rust_packet_recover"));
    assert_eq!(
        definitions,
        lowering::packet_recovery::translate(include_str!(
            "fixtures/packet_recovery_renamed.fixture"
        ))?
    );
    assert!(
        lowering::packet_recovery::translate(include_str!(
            "fixtures/packet_recovery_wrong.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn packet_product_imports_real_source() -> Result<(), String> {
    lowering::packet_product::translate(include_str!(
        "../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire.rs"
    ))
    .map(|_| ())
}

#[test]
fn periodic_monge_source_imports_actual_callers() -> Result<(), String> {
    lowering::periodic_source::translate(
        include_str!("../../src/hashlife/session/periodic_source.rs"),
        include_str!("../../src/hashlife/morton.rs"),
    )?;
    lowering::monge_session::translate(include_str!("../../src/hashlife/session/faq_demand.rs"))?;
    lowering::monge_session::retained_key(include_str!(
        "../../src/hashlife/session/monge_cost.rs"
    ))?;
    Ok(())
}

#[test]
fn canonical_prefix_parent_imports_real_source() -> Result<(), String> {
    lowering::d4_prefix_parent::translate(include_str!("../../src/hashlife.rs")).map(|_| ())
}
