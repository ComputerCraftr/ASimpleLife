use crate::lowering::gc_shape_tail::*;

mod tests {
    use super::translate;
    const ROWS: &str = include_str!("../../../src/hashlife/shape_rows.rs");
    const TRIM: &str = include_str!("../../../src/hashlife/gc/shape_trim.rs");
    const GC: &str = include_str!("../../../src/hashlife/gc.rs");
    #[test]
    fn rejects_tail_and_publication_mutations() {
        assert!(translate(ROWS, TRIM, GC).is_ok());
        assert!(
            translate(
                &ROWS.replace(
                    "COMPACT_FIRST_ROWS: usize = 32",
                    "COMPACT_FIRST_ROWS: usize = 64"
                ),
                TRIM,
                GC
            )
            .is_err()
        );
        assert!(
            translate(
                &ROWS.replace(
                    "COMPACT_ROWS_PER_SEGMENT: usize = 4096",
                    "COMPACT_ROWS_PER_SEGMENT: usize = 2048"
                ),
                TRIM,
                GC
            )
            .is_err()
        );
        assert!(translate(&ROWS.replace("*budget -= 1;", "*budget -= 2;"), TRIM, GC).is_err());
        assert!(
            translate(
                &ROWS.replace(
                    "segment.capacity() * std::mem::size_of::<T>()",
                    "segment.len() * std::mem::size_of::<T>()"
                ),
                TRIM,
                GC
            )
            .is_err()
        );
        assert!(
            translate(
                ROWS,
                &TRIM.replace("GC_SLICE_UNITS, budget", "0, budget"),
                GC
            )
            .is_err()
        );
        assert!(
            translate(
                ROWS,
                TRIM,
                &GC.replace(
                    "self.trim_rebuilt_shape_tail();",
                    "self.discard_epoch_bound_state();"
                )
            )
            .is_err()
        );
    }
}
