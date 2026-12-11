//! Fail-closed extraction of the Rust D4 composition matrix.
//!
//! This is only an importer component, not an occurrence or Life proof.
use quote::ToTokens;
use syn::{Expr, ImplItem, Item, Stmt};

const NAMES: [&str; 8] = [
    "Identity",
    "Rotate90",
    "Rotate180",
    "Rotate270",
    "MirrorX",
    "MirrorXRotate90",
    "MirrorXRotate180",
    "MirrorXRotate270",
];

fn tokens<T: ToTokens>(value: &T) -> String {
    value.to_token_stream().to_string()
}

/// Extract the actual 64 table entries after validating their Rust context.
pub fn import_composition(source: &str) -> Result<[[u8; 8]; 8], String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if !file.attrs.is_empty() {
        return Err("unsupported symmetry file attributes".into());
    }
    let mut enums = file.items.iter().filter_map(|item| match item {
        Item::Enum(item) if item.ident == "D4Symmetry" => Some(item),
        _ => None,
    });
    let en = enums.next().ok_or("missing symmetry enum")?;
    if enums.next().is_some()
        || !en.attrs.iter().all(|attr| attr.path().is_ident("derive"))
        || en.variants.len() != 8
        || en.variants.iter().zip(NAMES).any(|(variant, expected)| {
            variant.ident != expected
                || !variant.attrs.is_empty()
                || !matches!(variant.fields, syn::Fields::Unit)
                || variant.discriminant.is_some()
        })
    {
        return Err("unsupported symmetry enum".into());
    }
    let mut methods = file.items.iter().filter_map(|item| match item {
        Item::Impl(imp) if tokens(&imp.self_ty) == "D4Symmetry" => Some(imp),
        _ => None,
    });
    let imp = methods.next().ok_or("missing symmetry implementation")?;
    if methods.next().is_some() || !imp.attrs.is_empty() || imp.trait_.is_some() {
        return Err("ambiguous symmetry implementation".into());
    }
    let mut thens = imp.items.iter().filter_map(|item| match item {
        ImplItem::Fn(item) if item.sig.ident == "then" => Some(item),
        _ => None,
    });
    let method = thens.next().ok_or("missing composition method")?;
    // Visibility belongs to the function rather than the signature.
    let signature: syn::Signature = syn::parse_quote!(const fn then(self, next: Self) -> Self);
    if thens.next().is_some()
        || !method.attrs.is_empty()
        || tokens(&method.sig) != tokens(&signature)
        || tokens(&method.vis) != "pub (crate)"
        || method.block.stmts.len() != 3
    {
        return Err("unsupported composition method".into());
    }
    let Stmt::Item(Item::Const(table)) = &method.block.stmts[0] else {
        return Err("missing composition table".into());
    };
    let table_ty: syn::Type = syn::parse_quote!([[D4Symmetry; 8]; 8]);
    if table.ident != "COMPOSE" || !table.attrs.is_empty() || tokens(&table.ty) != tokens(&table_ty)
    {
        return Err("unsupported composition table".into());
    }
    let expected_use: syn::ItemUse = syn::parse_quote!(
        use D4Symmetry::*;
    );
    let Stmt::Item(Item::Use(use_item)) = &method.block.stmts[1] else {
        return Err("missing composition namespace".into());
    };
    if tokens(use_item) != tokens(&expected_use) {
        return Err("unsupported composition namespace".into());
    }
    let expected_tail: Expr = syn::parse_quote!(COMPOSE[self as usize][next as usize]);
    let Stmt::Expr(tail, None) = &method.block.stmts[2] else {
        return Err("missing composition result".into());
    };
    if tokens(tail) != tokens(&expected_tail) {
        return Err("unsupported composition indexing".into());
    }
    let Expr::Array(rows) = table.expr.as_ref() else {
        return Err("unsupported table rows".into());
    };
    if rows.elems.len() != 8 {
        return Err("invalid composition row count".into());
    }
    let mut result = [[0_u8; 8]; 8];
    for (row, expression) in rows.elems.iter().enumerate() {
        let Expr::Array(cells) = expression else {
            return Err("unsupported composition row".into());
        };
        if cells.elems.len() != 8 {
            return Err("invalid composition column count".into());
        }
        for (column, expression) in cells.elems.iter().enumerate() {
            let Expr::Path(path) = expression else {
                return Err("unsupported composition entry".into());
            };
            if path.qself.is_some()
                || path.path.leading_colon.is_some()
                || path.path.segments.len() != 1
            {
                return Err("unsupported composition entry namespace".into());
            }
            let segment = &path.path.segments[0];
            if !matches!(segment.arguments, syn::PathArguments::None) {
                return Err("unsupported composition entry arguments".into());
            }
            let index = NAMES
                .iter()
                .position(|name| segment.ident == *name)
                .ok_or("unknown symmetry entry")?;
            result[row][column] = u8::try_from(index).map_err(|_| "invalid symmetry index")?;
        }
    }
    Ok(result)
}

/// Render the extracted table as typed HOL data for a later checked bridge.
pub fn render_composition(source: &str) -> Result<String, String> {
    let table = import_composition(source)?;
    let rows = table.map(|row| {
        let entries = row.map(|entry| entry.to_string()).join(", ");
        format!("[{entries}]")
    });
    Ok(format!(
        "definition rust_d4_composition_table :: \"nat list list\" where\n  \"rust_d4_composition_table = [{}]\"\n",
        rows.join(", ")
    ))
}
