#[path = "../proof_rust_import/bf/bf_ram.rs"]
mod bf_ram;
#[path = "../proof_rust_import/bf/bf_read.rs"]
#[allow(dead_code, reason = "The RAM importer reuses the source reader")]
mod bf_read;

#[test]
fn ram_writer_and_physical_chart_reject_mutations() -> Result<(), String> {
    let layout = include_str!("../../src/bf/qft_board/layout.rs");
    let otca = include_str!("../../src/bf/qft_board/otca.rs");
    let read = include_str!("../../src/bf/qft_read.rs");
    let original = bf_ram::translate(layout, otca, read)?;
    assert!(original.contains("rust_bf_writer_state"));
    assert!(original.contains("rust_bf_initial_ram_guard"));
    assert!(original.contains("rust_bf_write_input"));
    for (before, after) in [
        ("for slot in [3, 4, 5]", "for slot in [3, 4]"),
        ("for slot in [3, 4, 5]", "for slot in [3, 4, 4]"),
        ("239 + 16 * slot", "239 + 15 * slot"),
        (
            "rect != [-376, -529, 968, 2314]",
            "rect != [-375, -529, 968, 2314]",
        ),
        (
            "cells.get(&point) != Some(&6)",
            "cells.get(&point) != Some(&7)",
        ),
        ("u16::from(input) >> (15 - bit)", "u16::from(input) >> bit"),
        (
            "(337 + 16 * bit + dx, 239 + 3 * 16)",
            "(337 + 16 * bit + dx, 239 + 4 * 16)",
        ),
        ("for dx in 0..2", "for dx in 0..1"),
    ] {
        let changed = layout.replacen(before, after, 1);
        assert_ne!(changed, layout, "missing {before}");
        assert!(bf_ram::translate(&changed, otca, read).is_err(), "{before}");
    }
    for (before, after) in [
        ("[-376, -529, 968, 2314]", "[-375, -529, 968, 2314]"),
        ("let adjusted_top = top - 7;", "let adjusted_top = top - 6;"),
        ("for level in 12..=23", "for level in 12..=22"),
        ("(y % 2) * 2 + x % 2", "(x % 2) * 2 + y % 2"),
        ("(x / 2, y / 2)", "(x / 2, y / 3)"),
        ("children[0], children[1]", "children[1], children[0]"),
        ("u32::from(state) * 16", "u32::from(state) * 15"),
        ("(-1, 1, 4)", "(-1, 1, 2)"),
        (
            "const TEMPLATE_NODES: u32 = 5725",
            "const TEMPLATE_NODES: u32 = 5724",
        ),
        ("x - left", "x + left"),
        ("y - adjusted_top", "y + adjusted_top"),
    ] {
        let changed = otca.replacen(before, after, 1);
        assert_ne!(changed, otca, "missing {before}");
        assert!(
            bf_ram::translate(layout, &changed, read).is_err(),
            "{before}"
        );
    }
    let changed = read.replacen("u16::from(!a)", "u16::from(a)", 1);
    assert_ne!(changed, read);
    assert!(bf_ram::translate(layout, otca, &changed).is_err());
    Ok(())
}
