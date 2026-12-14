#[path = "../proof_rust_import/mod.rs"]
#[allow(
    dead_code,
    reason = "Only the FAQ publication importer is exercised here"
)]
mod import;

#[test]
fn response_import_tracks_published_trace_and_rejects_unsafe_flow() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = import::faq_response::translate(source)?;
    assert!(original.contains("definition rust_faq_response_arrays"));
    let altered = source.replacen("trace([pair[1], pair[0]])", "trace([pair[0], pair[1]])", 1);
    assert_ne!(source, altered);
    assert_ne!(original, import::faq_response::translate(&altered)?);
    for (before, after) in [
        ("forward: [255; 64]", "forward: [0; 64]"),
        ("forward: [255; 64]", "forward: [255; 63]"),
        ("for assignment in 0_u8..64", "for assignment in 0_u8..63"),
        (
            "out.coefficients[usize::from(assignment)] = pair",
            "out.coefficients[usize::from(assignment)] = [0; 2]",
        ),
        ("trace(pair)", "trace([pair[1], pair[0]])"),
        ("out.reverse[usize::from(assignment)]", "out.reverse[0]"),
        ("if !valid_chart(demand)", "if valid_chart(demand)"),
    ] {
        let changed = source.replace(before, after);
        assert_ne!(changed, source);
        assert!(
            import::faq_response::translate(&changed).is_err(),
            "{before}"
        );
    }
    Ok(())
}
