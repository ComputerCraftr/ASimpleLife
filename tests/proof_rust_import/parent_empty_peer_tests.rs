//! Lower the actual empty-peer decision used by the experimental scheduler.
use asl_proof_import::parent_empty_peer;

const SOURCE: &str = crate::proof_donors::PARENT_EMPTY_PEER.source;

const CALLER: &str = crate::proof_donors::PARENT_EXTINCTION.source;

#[test]
fn parent_empty_peer_imports_actual_budgeted_decision() -> Result<(), String> {
    let _lowered = parent_empty_peer::translate(SOURCE, CALLER)?;
    Ok(())
}

#[test]
fn parent_empty_peer_rejects_unknown_shape() {
    const UNSUPPORTED: &str = "fn check() { Some(true); }";
    assert!(parent_empty_peer::translate(UNSUPPORTED, CALLER).is_err());
}
