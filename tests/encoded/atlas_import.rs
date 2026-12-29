#[test]
fn atlas_arithmetic_is_lowered_from_the_rust_donor() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/disconnected_atlas.rs");
    let generated = asl_proof_import::atlas_arithmetic::translate(source)?;
    assert!(generated.contains("rust_atlas_destination source shift"));
    assert!(generated.contains("rust_atlas_step value mark weight"));
    Ok(())
}

#[test]
fn atlas_import_accepts_alpha_renaming_and_rejects_unsupported_operators() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/disconnected_atlas.rs");
    let renamed = include_str!("fixtures/atlas_alpha.rs.fixture");
    let unsupported = include_str!("fixtures/atlas_unsupported.rs.fixture");
    assert_eq!(
        asl_proof_import::atlas_arithmetic::translate(source)?,
        asl_proof_import::atlas_arithmetic::translate(renamed)?
    );
    assert!(asl_proof_import::atlas_arithmetic::translate(unsupported).is_err());
    Ok(())
}

#[test]
fn atlas_trace_import_binds_both_orders_and_rejects_bad_reverse() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/disconnected_atlas.rs");
    let renamed = include_str!("fixtures/atlas_alpha.rs.fixture");
    let unsupported = include_str!("fixtures/atlas_unsupported.rs.fixture");
    assert_eq!(
        asl_proof_import::atlas_trace::translate(source)?,
        asl_proof_import::atlas_trace::translate(renamed)?
    );
    assert!(asl_proof_import::atlas_trace::translate(unsupported).is_err());
    Ok(())
}

#[test]
fn atlas_admission_import_checks_renamed_predicates() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/disconnected_atlas.rs");
    let renamed = include_str!("fixtures/atlas_alpha.rs.fixture");
    let unsupported = include_str!("fixtures/atlas_unsupported.rs.fixture");
    assert_eq!(
        asl_proof_import::atlas_admission::translate(source)?,
        asl_proof_import::atlas_admission::translate(renamed)?
    );
    assert!(asl_proof_import::atlas_admission::translate(unsupported).is_err());
    Ok(())
}

#[test]
fn atlas_caller_import_rejects_unchecked_publication() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/disconnected_atlas.rs");
    let unsupported = include_str!("fixtures/atlas_caller_bad.rs.fixture");
    let result = asl_proof_import::atlas_caller::translate(source)?;
    assert!(result.contains("rust_atlas_readout"));
    assert!(asl_proof_import::atlas_caller::translate(unsupported).is_err());
    Ok(())
}

#[test]
fn atlas_bind_import_rejects_unchecked_source() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/disconnected_atlas.rs");
    let unsupported = include_str!("fixtures/atlas_bind_bad.rs.fixture");
    let result = asl_proof_import::atlas_bind::translate(source)?;
    assert!(result.contains("rust_atlas_bind"));
    assert!(asl_proof_import::atlas_bind::translate(unsupported).is_err());
    Ok(())
}
