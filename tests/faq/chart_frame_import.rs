#[path = "../proof_rust_import/faq/chart_frame.rs"]
mod chart_frame;

const POINT: &str =
    include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint/faq_ai.rs");
const CHART: &str = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");

#[test]
fn source_frame_and_chart_guard_are_checked() -> Result<(), String> {
    let original = chart_frame::render(POINT, CHART)?;
    assert!(original.contains("definition rust_chart_point"));
    assert!(original.contains("definition rust_valid_chart"));
    let formatting = POINT.replacen("frame >= 8", "frame /* frame */ >= 8", 1);
    assert_eq!(original, chart_frame::render(&formatting, CHART)?);
    let renamed = POINT.replace("frame", "chart_index");
    assert_eq!(original, chart_frame::render(&renamed, CHART)?);
    for (before, after) in [
        ("frame >= 8", "frame >= 7"),
        ("x = 15 - x", "x = 14 - x"),
        ("(x, y) = (15 - y, x)", "(x, y) = (15 - x, y)"),
        ("0..frame / 2", "0..frame / 3"),
        ("fn point(", "#[cfg(test)] fn point("),
    ] {
        let mutant = POINT.replacen(before, after, 1);
        assert_ne!(mutant, POINT);
        assert!(chart_frame::render(&mutant, CHART).is_err());
    }
    for (before, after) in [
        (
            "demand.seam == [0, 1, 2, 3, 4, 5]",
            "demand.seam == [0, 1, 2, 3, 5, 4]",
        ),
        ("point(demand.frame, (6, 7))", "point(demand.frame, (6, 8))"),
        ("Some(demand.marks[1])", "Some(demand.marks[0])"),
        ("marks: [(u8, u8); 2]", "marks: [(u8, u8); 3]"),
        ("fn valid_chart(", "#[cfg(test)] fn valid_chart("),
    ] {
        let mutant = CHART.replacen(before, after, 1);
        assert_ne!(mutant, CHART);
        assert!(chart_frame::render(POINT, &mutant).is_err());
    }
    Ok(())
}
