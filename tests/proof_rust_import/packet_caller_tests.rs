//! Acceptance of the checked-out packet caller and both scheduler paths.
use asl_proof_import::packet_caller;

#[test]
fn packet_caller_imports_real_scheduler_paths() -> Result<(), String> {
    let caller = crate::proof_donors::PARENT_MITER.source;
    let publisher = crate::proof_donors::CONSTRAINT_WAVE.source;
    let step0 = crate::proof_donors::STEP0.source;
    let recursive = crate::proof_donors::DISCOVERY.source;
    packet_caller::translate(caller, publisher, step0, recursive).map(|_| ())
}

#[test]
fn source_reuse_imports_transactional_row_update() -> Result<(), String> {
    asl_proof_import::source_reuse::translate(crate::proof_donors::SHAPE_INDEX.source).map(|_| ())
}

#[test]
fn source_append_imports_index_rollback() -> Result<(), String> {
    asl_proof_import::source_reuse::translate_append(crate::proof_donors::SHAPES.source).map(|_| ())
}

#[test]
fn packed_scalar_source_import() -> Result<(), String> {
    asl_proof_import::d4_packed_scalar::translate(crate::proof_donors::D4_TILE.source).map(|_| ())
}

#[test]
fn packed_singleton_dispatch_source_import() -> Result<(), String> {
    asl_proof_import::d4_packed_scalar::translate_dispatch(
        crate::proof_donors::KERNELS.source,
        crate::proof_donors::SHAPES.source,
    )
}
