use asl_proof_import::d4_compare;

#[test]
fn imports_the_checked_framed_comparison_from_production_source() -> Result<(), String> {
    let shapes = include_str!("../../src/hashlife/canonical/shapes.rs");
    let adapters = include_str!("../../src/hashlife/canonical/d4_adapters.rs");
    let simd = include_str!("../../src/hashlife/simd.rs");
    let translation = d4_compare::translate(shapes, adapters, simd)?;
    assert!(translation.contains("rust_compare_lazy_pair"));
    assert!(translation.contains("rust_compare_eager_pair"));
    assert!(translation.contains("rust_compare_key_fields"));
    Ok(())
}
