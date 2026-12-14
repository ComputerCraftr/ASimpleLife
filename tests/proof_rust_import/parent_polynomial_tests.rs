use super::lowering;

#[test]
fn polynomial_import_checks_types_and_lowers_indices() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/parent_polynomial.rs");
    let actual = lowering::parent_polynomial::translate(source)?;
    assert_eq!(
        actual,
        lowering::parent_polynomial::translate(include_str!(
            "fixtures/polynomial_renamed.fixture"
        ))?
    );
    assert!(
        lowering::parent_polynomial::translate(include_str!(
            "fixtures/polynomial_bad_type.fixture"
        ))
        .is_err()
    );
    assert_ne!(
        actual,
        lowering::parent_polynomial::translate(include_str!(
            "fixtures/polynomial_changed_index.fixture"
        ))?
    );
    for bad in [
        include_str!("fixtures/polynomial_unsafe_unused.fixture"),
        include_str!("fixtures/polynomial_unsafe_index.fixture"),
        include_str!("fixtures/polynomial_unsafe_divisor.fixture"),
    ] {
        assert!(lowering::parent_polynomial::translate(bad).is_err());
    }
    Ok(())
}
