#[path = "proof_rust_import/monge_receiver.rs"]
mod monge_receiver;

#[test]
fn one_tick_receiver_rejects_guard_geometry_and_factor_mutations() -> Result<(), String> {
    let binding = include_str!("../src/hashlife/scheduler/packed_parent/deep_constraint/faq_ai.rs");
    let factors = include_str!("../src/hashlife/scheduler/packed_parent/deep_constraint/monge.rs");
    let original = monge_receiver::translate(binding, factors)?;
    assert_eq!(
        original,
        monge_receiver::translate(&binding.replace("\r\n", "\n"), factors)?
    );
    assert_eq!(
        original,
        monge_receiver::translate(
            &binding.replace("\r\n", "\n").replace('\n', "\r\n"),
            &factors.replace("\r\n", "\n").replace('\n', "\r\n"),
        )?
    );
    for (before, after) in [
        (
            "demand.seam != [0, 1, 2, 3, 4, 5]",
            "demand.seam == [0, 1, 2, 3, 4, 5]",
        ),
        (
            "x.abs_diff(u).max(y.abs_diff(v)) == 1",
            "x.abs_diff(u).max(y.abs_diff(v)) == 2",
        ),
    ] {
        let mutant = binding.replacen(before, after, 1);
        assert_ne!(mutant, binding);
        assert!(monge_receiver::translate(&mutant, factors).is_err());
    }
    for (before, after) in [
        ("let next = *plane & carry;", "let next = *plane | carry;"),
        (
            "two_or_three & (planes[0] | alive)",
            "two_or_three & (planes[0] & alive)",
        ),
    ] {
        let mutant = factors.replacen(before, after, 1);
        assert_ne!(mutant, factors);
        assert!(monge_receiver::translate(binding, &mutant).is_err());
    }
    for (before, after) in [
        ("(6, 6), (7, 6), (7, 8)", "(6, 6), (8, 6), (7, 8)"),
        ("0xf0f0, 0xaaaa", "0xf0f1, 0xaaaa"),
    ] {
        let source = if before.starts_with('(') {
            binding
        } else {
            factors
        };
        let mutant = source.replacen(before, after, 1);
        assert_ne!(mutant, source);
        let projected = if before.starts_with('(') {
            monge_receiver::translate(&mutant, factors)?
        } else {
            monge_receiver::translate(binding, &mutant)?
        };
        assert_ne!(original, projected);
    }
    Ok(())
}
