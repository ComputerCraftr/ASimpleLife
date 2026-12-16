//! Check the shared local packing operations before translating their callers.
use syn::parse_quote;

const SOURCE: &str = include_str!("../../src/hashlife/tile_layout.rs");

fn perimeter(file: &mut syn::File) -> Result<syn::Expr, String> {
    let Some(syn::Item::Fn(f)) = file.items.pop() else {
        return Err("missing perimeter helper".into());
    };
    let sig: syn::Signature =
        parse_quote!(const fn perimeter(last: usize, x: usize, y: usize) -> usize);
    if f.sig != sig || f.vis != parse_quote!(pub(super)) || !f.attrs.is_empty() {
        return Err("changed perimeter signature".into());
    }
    super::block_expr(&f.block).cloned()
}

pub(super) fn port_nodes(call: &syn::Expr, names: &[String]) -> Result<Vec<super::Node>, String> {
    let syn::Expr::Call(c) = call else {
        return Err("expected perimeter specialization".into());
    };
    let args = c.args.iter().collect::<Vec<_>>();
    let [syn::Expr::Lit(last), _, _] = args.as_slice() else {
        return Err("expected a fixed halo width and both axes".into());
    };
    let syn::Lit::Int(last) = &last.lit else {
        return Err("invalid halo width".into());
    };
    let u = syn::parse_str::<syn::Ident>(&names[0]).map_err(|e| e.to_string())?;
    let v = syn::parse_str::<syn::Ident>(&names[1]).map_err(|e| e.to_string())?;
    let expected: syn::Expr = parse_quote!(crate::hashlife::tile_layout::perimeter(#last, #u, #v));
    if call != &expected || !last.suffix().is_empty() {
        return Err("changed physical perimeter call".into());
    }
    let mut file = syn::parse_file(SOURCE).map_err(|e| e.to_string())?;
    let body = perimeter(&mut file)?;
    super::build(
        &body,
        &["x".into(), "y".into()],
        Some(last.base10_parse().map_err(|e| e.to_string())?),
    )
}

pub fn translate(source: &str) -> Result<String, String> {
    if source != SOURCE {
        return Err("staged tile layout differs from compiled donor".into());
    }
    let mut file = syn::parse_file(source).map_err(|error| error.to_string())?;
    perimeter(&mut file)?;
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
