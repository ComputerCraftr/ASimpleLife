//! Production geometry is lowered from the same factor builder that runs.
use asl_proof_import::parent_extinction_geometry::{Geometry, extract, translate};

const SOURCE: &str =
    include_str!("../../src/hashlife/scheduler/packed_parent/parent_extinction/shared_exterior.rs");

#[test]
fn parent_extinction_lowers_both_receiver_geometries() -> Result<(), String> {
    let geometries = extract(SOURCE)?;
    let _generated = translate(SOURCE, include_str!("../../src/hashlife/morton.rs"))?;
    assert_eq!(
        geometries,
        [
            Geometry {
                start: 4,
                end: 12,
                middle: 8,
                ports: [(7, 3), (8, 3), (3, 12), (12, 12)]
            },
            Geometry {
                start: 8,
                end: 24,
                middle: 16,
                ports: [(15, 7), (16, 7), (7, 24), (24, 24)]
            },
        ]
    );
    Ok(())
}

#[test]
fn parent_extinction_refuses_unrecognized_geometry_dispatch() {
    const CHANGED: &str = r#"
        fn construct() {
            let (start, end, middle, ports) = match level {
                4 => (4, 12, 8, [(7, 3), (8, 3), (3, 12), (12, 12)]),
                5 => (8, 24, 16, [(15, 7), (16, 7), (7, 24), (24, 24)]),
                _ => (0, 0, 0, [(0, 0), (0, 0), (0, 0), (0, 0)]),
            };
        }
    "#;
    assert!(extract(CHANGED).is_err());
}
