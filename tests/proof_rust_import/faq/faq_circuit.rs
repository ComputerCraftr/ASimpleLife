//! Fail-closed source lowering of the FAQ packed Life-factor circuit.
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Pat, Stmt};

fn local_name(local: &syn::Local) -> Result<(String, &Expr), String> {
    let Pat::Ident(id) = &local.pat else {
        return Err("FAQ local pattern".into());
    };
    if !local.attrs.is_empty()
        || !id.attrs.is_empty()
        || id.by_ref.is_some()
        || id.mutability.is_some()
        || id.subpat.is_some()
    {
        return Err("FAQ local binding".into());
    }
    let init = local.init.as_ref().ok_or("FAQ local initializer")?;
    if init.diverge.is_some() {
        return Err("FAQ local else".into());
    }
    Ok((id.ident.to_string(), &init.expr))
}

pub fn translate(source: &str) -> Result<String, String> {
    if source.len() > 1_000_000 {
        return Err("FAQ source too large".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured FAQ module".into());
    }
    let expected_uses: [syn::ItemUse; 3] = [
        syn::parse_quote!(
            use super::deep_constraint::faq_ai::point;
        ),
        syn::parse_quote!(
            use crate::bitgrid::Coord;
        ),
        syn::parse_quote!(
            use crate::hashlife::NodeId;
        ),
    ];
    let actual_uses: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Use(u) => Some(u),
            _ => None,
        })
        .collect();
    if !actual_uses.into_iter().eq(expected_uses.iter()) {
        return Err("unsupported FAQ imports".into());
    }
    let expected_attribute: syn::Attribute = syn::parse_quote!(#[cfg(test)]);
    let expected_static: syn::ItemStatic = syn::parse_quote! {
        pub(in crate::hashlife) static POISON_FAQ_PACKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    };
    for item in &file.items {
        let name = match item {
            Item::Const(x) => Some(&x.ident),
            Item::Static(x) => Some(&x.ident),
            Item::Type(x) => Some(&x.ident),
            Item::Struct(x) => Some(&x.ident),
            Item::Enum(x) => Some(&x.ident),
            Item::Union(x) => Some(&x.ident),
            Item::Trait(x) => Some(&x.ident),
            Item::Mod(x) => Some(&x.ident),
            _ => None,
        };
        if name.is_some_and(|n| n == "u64" || n == "next_cell") {
            return Err("shadowed FAQ binding".into());
        }
        match item {
            Item::Macro(m) => {
                if m.attrs != [expected_attribute.clone()]
                    || m.ident.is_some()
                    || m.semi_token.is_some()
                    || !m.mac.path.is_ident("thread_local")
                    || !matches!(m.mac.delimiter, syn::MacroDelimiter::Brace(_))
                    || syn::parse2::<syn::ItemStatic>(m.mac.tokens.clone())
                        .ok()
                        .as_ref()
                        != Some(&expected_static)
                {
                    return Err("unsupported FAQ macro".into());
                }
            }
            Item::ExternCrate(_) | Item::ForeignMod(_) | Item::Verbatim(_) => {
                return Err("unsupported FAQ namespace".into());
            }
            _ => (),
        }
    }
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "next_cell" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("missing FAQ next_cell")?;
    let sig: syn::Signature =
        syn::parse_quote!(fn next_cell(center: u64, neighbours: [u64; 8]) -> u64);
    if fs.next().is_some()
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig != sig
    {
        return Err("unsupported FAQ next_cell signature".into());
    }
    let [
        Stmt::Local(initial),
        Stmt::Expr(Expr::ForLoop(loop_), None),
        Stmt::Local(result_local),
        Stmt::Expr(result, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("unsupported FAQ next_cell body".into());
    };
    let Pat::Tuple(pattern) = &initial.pat else {
        return Err("FAQ plane tuple required".into());
    };
    let Some(init) = &initial.init else {
        return Err("FAQ planes initializer required".into());
    };
    let Expr::Tuple(values) = init.expr.as_ref() else {
        return Err("FAQ plane values required".into());
    };
    if !initial.attrs.is_empty() || !pattern.attrs.is_empty() || init.diverge.is_some() || !values.attrs.is_empty() || pattern.elems.len() != 4 || values.elems.len() != 4 || !values.elems.iter().all(|e| matches!(e, Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit, syn::Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(0)))) { return Err("unsupported FAQ initial planes".into()); }
    let mut env = BTreeMap::new();
    let mut names = Vec::new();
    for (pat, hol) in pattern.elems.iter().zip(["a", "b", "c", "d"]) {
        let Pat::Ident(id) = pat else {
            return Err("unsupported FAQ plane".into());
        };
        let name = id.ident.to_string();
        if !id.attrs.is_empty()
            || id.by_ref.is_some()
            || id.mutability.is_none()
            || id.subpat.is_some()
            || ["center", "neighbours"].contains(&name.as_str())
            || env.insert(name.clone(), hol.into()).is_some()
        {
            return Err("ambiguous FAQ plane".into());
        }
        names.push(name);
    }
    let Pat::Ident(binder) = loop_.pat.as_ref() else {
        return Err("FAQ loop binder".into());
    };
    let name = binder.ident.to_string();
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !binder.attrs.is_empty()
        || binder.by_ref.is_some()
        || binder.mutability.is_some()
        || binder.subpat.is_some()
        || ["center", "neighbours"].contains(&name.as_str())
        || env.insert(name, "input".into()).is_some()
        || !matches!(loop_.expr.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("neighbours"))
    {
        return Err("unsupported FAQ neighbor loop".into());
    }
    let mut lets = Vec::new();
    for statement in &loop_.body.stmts {
        match statement {
            Stmt::Local(local) => {
                let (name, init) = local_name(local)?;
                if env.contains_key(&name) || ["center", "neighbours"].contains(&name.as_str()) {
                    return Err("shadowed FAQ local".into());
                }
                let value = super::candidate_fold::expression_no_fields(init, &env)?;
                let next = format!("v{}", lets.len());
                lets.push(format!("{next} = {value}"));
                env.insert(name, next);
            }
            Stmt::Expr(Expr::Binary(binary), Some(_)) if binary.attrs.is_empty() => {
                let Expr::Path(path) = binary.left.as_ref() else {
                    return Err("FAQ update target".into());
                };
                let name = path.path.get_ident().ok_or("FAQ update path")?.to_string();
                if !path.attrs.is_empty() || path.qself.is_some() || !names.contains(&name) {
                    return Err("FAQ update binding".into());
                }
                let op = match binary.op {
                    BinOp::BitAndAssign(_) => "AND",
                    BinOp::BitOrAssign(_) => "OR",
                    BinOp::BitXorAssign(_) => "XOR",
                    _ => return Err("unsupported FAQ update".into()),
                };
                let rhs = super::candidate_fold::expression_no_fields(&binary.right, &env)?;
                let next = format!("v{}", lets.len());
                lets.push(format!("{next} = ({} {op} {rhs})", env[&name]));
                env.insert(name, next);
            }
            _ => return Err("unsupported FAQ loop statement".into()),
        }
    }
    let updated = names
        .iter()
        .map(|n| env[n].clone())
        .collect::<Vec<_>>()
        .join(", ");
    let add = if lets.is_empty() {
        format!("({updated})")
    } else {
        format!("(let {} in ({updated}))", lets.join("; "))
    };
    let mut output_env = BTreeMap::from([("center".to_owned(), "center".to_owned())]);
    for (name, hol) in names.iter().zip(["a", "b", "c", "d"]) {
        output_env.insert(name.clone(), hol.into());
    }
    let (out_name, out_expr) = local_name(result_local)?;
    if output_env.contains_key(&out_name) || out_name == "neighbours" {
        return Err("FAQ result shadow".into());
    }
    let output = super::candidate_fold::expression_no_fields(out_expr, &output_env)?;
    output_env.insert(out_name, "out_value".into());
    let result = super::candidate_fold::expression_no_fields(result, &output_env)?;
    Ok(format!(
        r#"definition rust_faq_add_planes :: "(64 word \<times> 64 word \<times> 64 word \<times> 64 word) \<Rightarrow> 64 word \<Rightarrow> (64 word \<times> 64 word \<times> 64 word \<times> 64 word)" where
  "rust_faq_add_planes state input = (case state of (a,b,c,d) \<Rightarrow> {add})"

definition rust_faq_next_cell :: "64 word \<Rightarrow> 64 word list \<Rightarrow> 64 word" where
  "rust_faq_next_cell center neighbours = (case foldl rust_faq_add_planes (0,0,0,0) neighbours of (a,b,c,d) \<Rightarrow> (let out_value = {output} in {result}))"
"#
    ))
}
