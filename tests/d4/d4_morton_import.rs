#[path = "../proof_rust_import/d4/d4_morton.rs"]
mod d4_morton;
#[path = "../support/donor_mutation.rs"]
mod donor_mutation;

const SHAPES: &str = include_str!("../../src/hashlife/canonical/shapes.rs");

#[test]
fn packed_frame_import_tracks_masks_and_rejects_index_and_caller_mutants() -> Result<(), String> {
    let reference = d4_morton::translate(SHAPES)?;
    for text in [SHAPES, &donor_mutation::alternate_endings(SHAPES)] {
        assert_eq!(d4_morton::translate(text)?, reference);
        let mutate = |a, b| donor_mutation::mutate_once(text, a, b);
        assert_ne!(
            d4_morton::translate(&mutate(
                "0x1111_1111_1111_1111_u64",
                "0x1111_1111_1111_1110_u64"
            ))?,
            reference
        );
        for (a, b) in [
            ("3 - input", "3 - output"),
            ("reordered |=", "reordered ^="),
            ("16, 0x0000", "22, 0x0000"),
            ("shape.frame();", "shape.frame().inverse();"),
            ("meta.key.level <= 3", "meta.key.level < 3"),
            ("physical, 0", "word, 0"),
        ] {
            assert!(d4_morton::translate(&mutate(a, b)).is_err(), "{a}");
        }
    }
    Ok(())
}
