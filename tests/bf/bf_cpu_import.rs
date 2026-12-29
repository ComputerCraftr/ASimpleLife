use asl_proof_import::bf_cpu;

#[test]
fn source_opcodes_and_guards_are_authenticated() -> Result<(), String> {
    let source = include_str!("../../src/bf/qftasm.rs");
    let original = bf_cpu::translate(source)?;
    assert!(original.contains("MNZ 128 B1 4"));
    assert!(original.contains("MNZ 128 1 5"));
    assert!(original.contains("MNZ 128 65534 0"));
    assert!(original.contains("(loop_pc + 2, 128, loop_pc + 4 + body_words + 2 - 1)"));
    let fallback = r#"_ => return Err("QFTASM lowering requires primitive parsed BF IR".into()),"#;
    let shadowed = source
        .replace(fallback, "")
        .replace("match node {", &format!("match node {{ {fallback}"));
    assert!(bf_cpu::translate(&shadowed).is_err());
    for (before, after) in [
        ("pub fn emit_qftasm", "fn emit_qftasm"),
        ("pub fn emit_qftasm", "pub unsafe fn emit_qftasm"),
        ("while let Some(frame)", "'outer: while let Some(frame)"),
        ("BfIr::Input =>", "BfIr::Input if false =>"),
        ("BfIr::Loop(body) =>", "BfIr::Loop(body) if false =>"),
        ("BfIr::Output =>", "BfIr::Output if false =>"),
        ("_ => return Err", "_ if false => return Err"),
        ("} => {", "} if false => {"),
        ("end - 1", "end - 2"),
        ("code[exit]", "code[branch]"),
        ("MNZ B1 {} 0", "MNZ A1 {} 0"),
        ("MNZ 128 A3 A1", "MNZ 128 A4 A1"),
        ("unique.len() > 1024", "unique.len() > 2048"),
        ("{i}. {op}", "{op}"),
        ("MNZ 128 B1 4", "MNZ 128 B1 5"),
        ("n.rem_euclid(64)", "n.rem_euclid(63)"),
        ("n.rem_euclid(256)", "n.rem_euclid(255)"),
        ("ANT A1 65472 1", "ANT A1 65471 1"),
        ("ANT B1 65280 A1", "ANT B1 65279 A1"),
        ("next: next + 1", "next: next + 2"),
        ("body_start - 1", "body_start - 2"),
        ("top - 1", "top - 2"),
        ("MNZ 128 1 5", "MNZ 128 1 4"),
        ("MNZ 128 65534 0", "MNZ 128 65533 0"),
        (
            "if inputs != 1 || outputs != 1",
            "if inputs != 1 && outputs != 1",
        ),
        (
            "code.push(\"MNZ 0 0 0\".into())",
            "code.push(\"MNZ 1 0 0\".into())",
        ),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(
            bf_cpu::translate(&mutant).ok().as_deref(),
            Some(original.as_str())
        );
    }
    Ok(())
}
