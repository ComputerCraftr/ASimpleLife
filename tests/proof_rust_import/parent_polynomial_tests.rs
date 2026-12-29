use super::lowering;

#[test]
fn polynomial_import_checks_types_and_lowers_indices() -> Result<(), String> {
    let source = crate::proof_donors::PARENT_POLYNOMIAL.source;
    let actual = lowering::parent_polynomial::translate_lanes(source)?;
    assert!(
        lowering::parent_polynomial::translate(source, crate::proof_donors::MARKED_PARENT.source)?
            .starts_with(&actual)
    );
    assert_eq!(
        actual,
        lowering::parent_polynomial::translate_lanes(include_str!(
            "fixtures/polynomial_renamed.rs.fixture"
        ))?
    );
    assert!(
        lowering::parent_polynomial::translate_lanes(include_str!(
            "fixtures/polynomial_bad_type.rs.fixture"
        ))
        .is_err()
    );
    assert_ne!(
        actual,
        lowering::parent_polynomial::translate_lanes(include_str!(
            "fixtures/polynomial_changed_index.rs.fixture"
        ))?
    );
    for bad in [
        include_str!("fixtures/polynomial_unsafe_unused.rs.fixture"),
        include_str!("fixtures/polynomial_unsafe_index.rs.fixture"),
        include_str!("fixtures/polynomial_unsafe_divisor.rs.fixture"),
    ] {
        assert!(lowering::parent_polynomial::translate_lanes(bad).is_err());
    }
    assert!(
        lowering::parent_polynomial::translate_cauchy(include_str!(
            "fixtures/polynomial_bad_cauchy_guard.rs.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn matrix_power_rejects_wrong_nonfinal_square() -> Result<(), String> {
    let source = crate::proof_donors::PARENT_POLYNOMIAL.source;
    lowering::parent_matrix_power::translate_source(source)?;
    assert!(
        lowering::parent_matrix_power::translate_source(include_str!(
            "fixtures/parent_matrix_bad_square.rs.fixture"
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn parent_jets_import_checks_case_shape_tick_and_renaming() -> Result<(), String> {
    let polynomial = crate::proof_donors::PARENT_POLYNOMIAL.source;
    let parent = crate::proof_donors::MARKED_PARENT.source;
    let original = lowering::parent_polynomial::translate_jets(polynomial, parent)?;
    let renamed = include_str!("fixtures/parent_jets_renamed.rs.fixture");
    let parent_fixture = include_str!("fixtures/parent_jets_parent.rs.fixture");
    assert_eq!(
        original,
        lowering::parent_polynomial::translate_jets(renamed, parent_fixture)?
    );
    let wrong = include_str!("fixtures/parent_jets_wrong_tick.rs.fixture");
    assert!(lowering::parent_polynomial::translate_jets(wrong, parent_fixture).is_err());
    Ok(())
}
