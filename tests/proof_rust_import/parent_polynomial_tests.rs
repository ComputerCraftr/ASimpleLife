use super::lowering;

#[test]
fn polynomial_import_checks_types_and_lowers_indices() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/parent_polynomial.rs");
    let actual = lowering::parent_polynomial::translate_lanes(source)?;
    assert!(lowering::parent_polynomial::translate(source)?.starts_with(&actual));
    assert_eq!(
        actual,
        lowering::parent_polynomial::translate_lanes(include_str!(
            "fixtures/polynomial_renamed.fixture"
        ))?
    );
    assert!(
        lowering::parent_polynomial::translate_lanes(include_str!(
            "fixtures/polynomial_bad_type.fixture"
        ))
        .is_err()
    );
    assert_ne!(
        actual,
        lowering::parent_polynomial::translate_lanes(include_str!(
            "fixtures/polynomial_changed_index.fixture"
        ))?
    );
    for bad in [
        include_str!("fixtures/polynomial_unsafe_unused.fixture"),
        include_str!("fixtures/polynomial_unsafe_index.fixture"),
        include_str!("fixtures/polynomial_unsafe_divisor.fixture"),
    ] {
        assert!(lowering::parent_polynomial::translate_lanes(bad).is_err());
    }
    assert!(
        lowering::parent_polynomial::translate_cauchy(include_str!(
            "fixtures/polynomial_bad_cauchy_guard.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn matrix_power_rejects_wrong_nonfinal_square() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/parent_polynomial.rs");
    lowering::parent_matrix_power::translate_source(source)?;
    assert!(
        lowering::parent_matrix_power::translate_source(include_str!(
            "fixtures/parent_matrix_bad_square.fixture"
        ))
        .is_err()
    );
    Ok(())
}
