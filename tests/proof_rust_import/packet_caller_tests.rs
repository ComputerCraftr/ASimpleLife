//! Acceptance of the checked-out packet caller and both scheduler paths.
use asl_proof_import::packet_caller;

#[test]
fn packet_caller_imports_real_scheduler_paths() -> Result<(), String> {
    let caller = include_str!("../../src/hashlife/scheduler/discovery/parent_miter.rs");
    let publisher = include_str!("../../src/hashlife/scheduler/discovery/constraint_wave.rs");
    let step0 = include_str!("../../src/hashlife/scheduler/discovery/step0.rs");
    let recursive = include_str!("../../src/hashlife/scheduler/discovery.rs");
    packet_caller::translate(caller, publisher, step0, recursive).map(|_| ())
}

#[test]
fn source_reuse_imports_transactional_row_update() -> Result<(), String> {
    asl_proof_import::source_reuse::translate(include_str!(
        "../../src/hashlife/canonical/shape_index.rs"
    ))
    .map(|_| ())
}

#[test]
fn source_append_imports_index_rollback() -> Result<(), String> {
    asl_proof_import::source_reuse::translate_append(include_str!(
        "../../src/hashlife/canonical/shapes.rs"
    ))
    .map(|_| ())
}
