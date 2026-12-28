//! Acceptance of the checked-out physical packet source.
use asl_proof_import::packet_source;

const SOURCE: &str = crate::proof_donors::WIDE_MITER_SOURCE.source;

#[test]
fn packet_source_imports_production_port_geometry() -> Result<(), String> {
    let (independent, correlated) = packet_source::extract_ports(SOURCE)?;
    assert_eq!(independent, [9, 14, 49, 54]);
    assert_eq!(correlated, [9, 10, 49, 54]);
    Ok(())
}
