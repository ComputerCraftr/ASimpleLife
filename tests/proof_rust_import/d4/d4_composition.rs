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
        use D4Symmetry::{
            Identity, MirrorX, MirrorXRotate90, MirrorXRotate180, MirrorXRotate270, Rotate90,
            Rotate180, Rotate270,
        };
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

/// Extract the enum-valued `ALL` array used by the occurrence table.
pub fn import_all(source: &str) -> Result<[u8; 8], String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let constants: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(imp)
                if tokens(&imp.self_ty) == "D4Symmetry"
                    && imp.attrs.is_empty()
                    && imp.trait_.is_none() =>
            {
                Some(imp)
            }
            _ => None,
        })
        .flat_map(|imp| imp.items.iter())
        .filter_map(|item| match item {
            ImplItem::Const(item) if item.ident == "ALL" => Some(item),
            _ => None,
        })
        .collect();
    let [item] = constants.as_slice() else {
        return Err("ambiguous symmetry ALL".into());
    };
    let expected_type: syn::Type = syn::parse_quote!([Self; 8]);
    if !item.attrs.is_empty()
        || tokens(&item.ty) != tokens(&expected_type)
        || tokens(&item.vis) != "pub (crate)"
    {
        return Err("unsupported symmetry ALL declaration".into());
    }
    let Expr::Array(array) = &item.expr else {
        return Err("unsupported symmetry ALL expression".into());
    };
    if array.elems.len() != 8 {
        return Err("invalid symmetry ALL length".into());
    }
    let mut values = [0; 8];
    for (slot, expr) in values.iter_mut().zip(&array.elems) {
        let Expr::Path(path) = expr else {
            return Err("unsupported symmetry ALL value".into());
        };
        if path.qself.is_some()
            || path.path.leading_colon.is_some()
            || path.path.segments.len() != 2
            || path.path.segments[0].ident != "Self"
            || path
                .path
                .segments
                .iter()
                .any(|p| !matches!(p.arguments, syn::PathArguments::None))
        {
            return Err("unsupported symmetry ALL path".into());
        }
        let index = NAMES
            .iter()
            .position(|name| path.path.segments[1].ident == *name)
            .ok_or("unknown symmetry ALL value")?;
        *slot = u8::try_from(index).map_err(|_| "invalid symmetry ALL index")?;
    }
    Ok(values)
}

/// Extract the implementation's enum-to-integer fingerprint mapping.
pub fn import_fingerprint(source: &str) -> Result<[u64; 8], String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if !file.attrs.is_empty() {
        return Err("unsupported hashlife source attributes".into());
    }
    let expected_use: syn::ItemUse = syn::parse_quote!(
        use crate::symmetry::D4Symmetry as Symmetry;
    );
    if file
        .items
        .iter()
        .filter(
            |item| matches!(item, Item::Use(use_item) if tokens(use_item) == tokens(&expected_use)),
        )
        .count()
        != 1
    {
        return Err("missing unique D4 symmetry import".into());
    }
    let mut found = Vec::new();
    for item in &file.items {
        let Item::Impl(imp) = item else { continue };
        if tokens(&imp.self_ty) != "Symmetry" || imp.trait_.is_some() {
            continue;
        }
        for member in &imp.items {
            if let ImplItem::Fn(method) = member
                && method.sig.ident == "fingerprint_code"
            {
                if !imp.attrs.is_empty() {
                    return Err("configured fingerprint implementation".into());
                }
                found.push(method);
            }
        }
    }
    let [method] = found.as_slice() else {
        return Err("ambiguous fingerprint implementation".into());
    };
    let signature: syn::Signature = syn::parse_quote!(const fn fingerprint_code(self) -> u64);
    if !method.attrs.is_empty()
        || tokens(&method.sig) != tokens(&signature)
        || !matches!(method.vis, syn::Visibility::Inherited)
        || method.block.stmts.len() != 1
    {
        return Err("unsupported fingerprint signature".into());
    }
    let Stmt::Expr(Expr::Match(selection), None) = &method.block.stmts[0] else {
        return Err("unsupported fingerprint body".into());
    };
    if !selection.attrs.is_empty()
        || !matches!(selection.expr.as_ref(), Expr::Path(p) if p.path.is_ident("self"))
        || selection.arms.len() != 8
    {
        return Err("unsupported fingerprint match".into());
    }
    let mut values = [None; 8];
    for arm in &selection.arms {
        if !arm.attrs.is_empty() {
            return Err("unsupported fingerprint arm".into());
        }
        let syn::Pat::Path(pattern) = &arm.pat else {
            return Err("unsupported fingerprint pattern".into());
        };
        if pattern.qself.is_some()
            || pattern.path.leading_colon.is_some()
            || pattern.path.segments.len() != 2
            || pattern.path.segments[0].ident != "Self"
            || pattern
                .path
                .segments
                .iter()
                .any(|p| !matches!(p.arguments, syn::PathArguments::None))
        {
            return Err("unsupported fingerprint variant".into());
        }
        let index = NAMES
            .iter()
            .position(|name| pattern.path.segments[1].ident == *name)
            .ok_or("unknown fingerprint variant")?;
        let Expr::Lit(literal) = arm.body.as_ref() else {
            return Err("unsupported fingerprint value".into());
        };
        let syn::Lit::Int(integer) = &literal.lit else {
            return Err("noninteger fingerprint value".into());
        };
        if !literal.attrs.is_empty() || !integer.suffix().is_empty() {
            return Err("unsupported fingerprint literal".into());
        }
        let value = integer.base10_parse::<u64>().map_err(|e| e.to_string())?;
        if values[index].replace(value).is_some() {
            return Err("duplicate fingerprint arm".into());
        }
    }
    values
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "incomplete fingerprint".to_string())?
        .try_into()
        .map_err(|_| "invalid fingerprint length".into())
}

/// Emit source-derived order and fingerprint values as separate typed HOL data.
pub fn render_codes(symmetry: &str, hashlife: &str) -> Result<String, String> {
    let all = import_all(symmetry)?
        .map(|value| value.to_string())
        .join(", ");
    let codes = import_fingerprint(hashlife)?
        .map(|value| value.to_string())
        .join(", ");
    Ok(format!(
        "definition rust_d4_all :: \"nat list\" where\n  \"rust_d4_all = [{all}]\"\n\ndefinition rust_d4_fingerprints :: \"nat list\" where\n  \"rust_d4_fingerprints = [{codes}]\"\n"
    ))
}
