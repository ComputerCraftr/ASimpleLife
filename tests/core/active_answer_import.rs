#[path = "../proof_rust_import/scheduler/active_answer.rs"]
mod active_answer;

#[test]
fn flat_answer_packing_and_feature_variants_reject_mutations() -> Result<(), String> {
    let active = include_str!("../../src/hashlife/active_index.rs");
    let dense = include_str!("../../src/hashlife/active_index/dense.rs");
    let manifest = include_str!("../../Cargo.toml");
    let original = active_answer::translate(active, dense, manifest)?;
    assert!(original.contains("rust_flat_replace"));
    for (before, after) in [
        (
            "u16::from(child.frame() as u8) << (i * 3)",
            "u16::from(child.frame() as u8) << (i * 2)",
        ),
        (
            "((self.frames ^ other.frames) >> (3 * i)) & 7 == 0",
            "((self.frames ^ other.frames) >> (3 * i)) & 3 == 0",
        ),
        ("step_exp: key.step_exp,", "step_exp: key.structural.level,"),
    ] {
        let changed = active.replacen(before, after, 1);
        assert_ne!(changed, active, "{before}");
        assert!(
            active_answer::translate(&changed, dense, manifest).is_err(),
            "{before}"
        );
    }
    for (before, after) in [
        (
            "u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])",
            "u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])",
        ),
        ("u64::from(value[1]) << 32", "u64::from(value[1]) << 31"),
        (
            "u16::from(key.symmetry_admitted) << 12",
            "u16::from(key.symmetry_admitted) << 11",
        ),
        (
            "(value.symmetry as u16) << 13",
            "(value.symmetry as u16) << 12",
        ),
        ("frames: self.flags & 0x0fff", "frames: self.flags & 0x07ff"),
        ("self.flags & 0x1fff", "self.flags & 0x0fff"),
        (
            "self.result_children = value.packed.children",
            "self.result_children = [super::super::NodeId::ZERO; 4]",
        ),
        (
            "load_fingerprint(row.fingerprint) == fingerprint && row.key() == *key",
            "row.key() == *key",
        ),
        (
            "self.rows[id as usize].replace_value(value)",
            "self.rows[id as usize].value()",
        ),
    ] {
        let changed = dense.replacen(before, after, 1);
        assert_ne!(changed, dense, "{before}");
        assert!(
            active_answer::translate(active, &changed, manifest).is_err(),
            "{before}"
        );
    }
    let changed = manifest.replacen(
        "pressure-flat-answer = [\"pressure-compact-answer\"]",
        "pressure-flat-answer = []",
        1,
    );
    assert_ne!(changed, manifest);
    assert!(active_answer::translate(active, dense, &changed).is_err());
    Ok(())
}
