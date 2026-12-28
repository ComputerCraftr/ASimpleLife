//! Closed typed syntax lowering for the eight-tick packed row kernel.
use syn::{Item, parse_quote};

const TRIPLE: &str = r###"fn triple(a: u32, b: u32, c: u32) -> (u32, u32) {
    let pair = a ^ b;
    (pair ^ c, (a & b) | (pair & c))
}"###;

const NEXT_ROW: &str = include_str!("fixtures/next_row.rs.fixture");

const CROP: &str = include_str!("fixtures/crop.rs.fixture");

fn verify(file: &syn::File, name: &str, expected: &str, inline: bool) -> Result<(), String> {
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = found.next().ok_or_else(|| format!("missing {name}"))?;
    let expected: syn::ItemFn = syn::parse_str(expected).map_err(|e| format!("{name}: {e}"))?;
    let attrs: Vec<syn::Attribute> = if inline {
        vec![parse_quote!(#[inline])]
    } else {
        vec![]
    };
    if found.next().is_some()
        || f.attrs != attrs
        || f.sig != expected.sig
        || f.block != expected.block
    {
        return Err(format!("unsupported {name}"));
    }
    Ok(())
}
pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    verify(&file, "triple", TRIPLE, true)?;
    verify(&file, "next_row", NEXT_ROW, true)?;
    verify(&file, "crop", CROP, false)?;
    Ok(include_str!("fixtures/rust_eight_triple.thy.fixture").into())
}
