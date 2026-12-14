#[path = "../proof_rust_import/d4/d4_shape_bytes.rs"]
mod d4_shape_bytes;

#[test]
fn shape_bytes_reject_endian_frame_and_feature_mutants() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/handles.rs");
    let expected = d4_shape_bytes::translate(source)?;
    assert!(expected.contains("rust_shape_widen"));
    for (before, after) in [
        (
            "type CanonicalShapeWord = [u8; 5];",
            "type CanonicalShapeWord = [u8; 4];",
        ),
        (
            "type CanonicalShapeWord = u32;",
            "type CanonicalShapeWord = u64;",
        ),
        ("value.to_le_bytes()", "value.to_be_bytes()"),
        ("Self::from_raw(1)", "Self::from_raw(2)"),
        (
            "u32::from_le_bytes([a, b, c, d])",
            "u32::from_be_bytes([a, b, c, d])",
        ),
        ("self.0[4] = frame as u8", "self.0[3] = frame as u8"),
        (
            "super::Symmetry::ALL[usize::from(self.0[4])]",
            "super::Symmetry::ALL[usize::from(self.0[3])]",
        ),
        (
            "u64::from_le_bytes([a, b, c, d, frame, 0, 0, 0])",
            "u64::from_le_bytes([a, b, c, d, 0, frame, 0, 0])",
        ),
        (
            "u32::try_from(value).map(Self::from_raw)",
            "u32::try_from(value).map(|_| Self::from_raw(0))",
        ),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source, "missing {before}");
        assert!(d4_shape_bytes::translate(&changed).is_err(), "{before}");
    }
    Ok(())
}
