//! Check the shared local packing operations before translating their callers.
use syn::parse_quote;

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let expected: syn::File = parse_quote! {
        pub(super) const fn slot(side: usize, x: usize, y: usize) -> usize {
            assert!(side > 0 && side <= usize::MAX / side && x / 8 < side && y / 8 < side);
            (y / 8) * side + x / 8
        }
        pub(super) const fn bit(x: usize, y: usize) -> usize {
            (y % 8) * 8 + x % 8
        }
    };
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) || file.items != expected.items {
        return Err("changed bounded row-major chart layout".into());
    }
    Ok(r#"
abbreviation rust_tile_slot :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_tile_slot side x y \<equiv> (y div 8) * side + x div 8"
abbreviation rust_tile_bit :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_tile_bit x y \<equiv> (y mod 8) * 8 + x mod 8"
"#
    .into())
}
