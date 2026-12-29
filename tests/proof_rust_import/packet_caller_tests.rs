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

#[test]
fn source_publication_rejects_changed_prefix_constructor() {
    let source = crate::proof_donors::SHAPES.source;
    let changed = source.replacen(
        "1..=3 => SemanticPrefix::parent",
        "1..=2 => SemanticPrefix::parent",
        1,
    );
    assert_ne!(changed, source);
    assert_eq!(
        asl_proof_import::source_reuse::translate_append(&changed),
        Err("changed physical prefix constructor".to_owned())
    );
}

#[test]
fn source_publication_rejects_changed_stored_high_word() {
    let source = crate::proof_donors::HASHLIFE.source;
    let changed = source.replacen("self.words[0]", "self.words[1]", 1);
    assert_ne!(changed, source);
    assert_eq!(
        asl_proof_import::d4_prefix_parent::translate(&changed),
        Err("changed stored prefix projection".to_owned())
    );
}

#[test]
fn source_publication_imports_both_stored_prefix_variants() -> Result<(), String> {
    asl_proof_import::d4_prefix_parent::translate(crate::proof_donors::HASHLIFE.source).map(|_| ())
}

#[test]
fn source_publication_rejects_ineligible_owner_blocks() {
    let source = crate::proof_donors::SHAPES.source;
    for owner in [
        "#[cfg(any())]\nimpl HashLifeEngine {",
        "impl<T> HashLifeEngine {",
        "impl OtherTrait for HashLifeEngine {",
    ] {
        let changed = source.replacen("impl HashLifeEngine {", owner, 1);
        assert_ne!(changed, source);
        assert_eq!(
            asl_proof_import::source_reuse::translate_append(&changed),
            Err("missing authoritative prefix constructor".to_owned())
        );
    }
}
