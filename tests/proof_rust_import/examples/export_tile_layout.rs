//! Export the existing source-checked tile-layout lowering for the shared importer.

fn main() -> Result<(), String> {
    let source = include_str!("../../../src/hashlife/tile_layout.rs");
    let hol = asl_proof_import::tile_layout::translate(source)?;
    print!("{hol}");
    Ok(())
}
