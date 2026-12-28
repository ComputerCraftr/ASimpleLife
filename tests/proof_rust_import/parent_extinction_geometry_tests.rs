//! Production geometry is lowered from the same factor builder that runs.
use asl_proof_import::parent_extinction_geometry::{Geometry, extract, translate};

const SOURCE: &str = crate::proof_donors::PARENT_EXTINCTION_SHARED_EXTERIOR.source;

#[test]
fn parent_extinction_lowers_both_receiver_geometries() -> Result<(), String> {
    let geometries = extract(SOURCE)?;
    let _generated = translate(SOURCE, crate::proof_donors::MORTON.source)?;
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
    const CHANGED: &str = concat!(include_str!("fixtures/changed_geometry.rs.fixture"), "    ");
    assert!(extract(CHANGED).is_err());
}
