//! Check the evaluator's helper-call arms. This does not prove loop or input semantics.
use syn::{Expr, Item, Pat, Stmt};

pub fn check(source: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "evaluate" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("missing evaluator")?;
    if fs.next().is_some() || !f.attrs.is_empty() {
        return Err("ambiguous evaluator".into());
    }
    let [
        Stmt::Local(values),
        Stmt::Expr(Expr::ForLoop(each), None),
        Stmt::Expr(_, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("evaluator body".into());
    };
    let Pat::Ident(values_name) = &values.pat else {
        return Err("evaluator values binding".into());
    };
    let [_, _, Stmt::Expr(Expr::Assign(store), Some(_))] = each.body.stmts.as_slice() else {
        return Err("evaluator loop".into());
    };
    let Expr::Match(dispatch) = store.right.as_ref() else {
        return Err("evaluator match".into());
    };
    if !dispatch.attrs.is_empty() || dispatch.arms.len() != 7 {
        return Err("evaluator arms".into());
    }
    let values_name = &values_name.ident;
    for (arm, name, helper, arity) in [
        (&dispatch.arms[4], "Not", "tri_not", 1),
        (&dispatch.arms[5], "And", "tri_and", 2),
        (&dispatch.arms[6], "Xor", "tri_xor", 2),
    ] {
        if !arm.attrs.is_empty() {
            return Err("configured evaluator arm".into());
        }
        let Pat::TupleStruct(p) = &arm.pat else {
            return Err("gate pattern".into());
        };
        if !p.attrs.is_empty()
            || !super::syntax_path::plain_path(&p.path, &["Gate", name])
            || p.elems.len() != arity
        {
            return Err("gate variant".into());
        }
        let mut args = Vec::new();
        for elem in &p.elems {
            let Pat::Ident(ident) = elem else {
                return Err("gate binding".into());
            };
            if !ident.attrs.is_empty()
                || ident.by_ref.is_some()
                || ident.mutability.is_some()
                || ident.subpat.is_some()
                || args.contains(&ident.ident)
                || ident.ident == *values_name
            {
                return Err("ambiguous gate binding".into());
            }
            args.push(ident.ident.clone());
        }
        let helper = syn::parse_str::<syn::Ident>(helper).map_err(|e| e.to_string())?;
        let first = &args[0];
        let expected: Expr = if arity == 1 {
            syn::parse_quote!(#helper(#values_name[usize::from(#first)]))
        } else {
            let second = &args[1];
            syn::parse_quote!(#helper(#values_name[usize::from(#first)], #values_name[usize::from(#second)]))
        };
        if *arm.body != expected {
            return Err("gate helper call changed".into());
        }
    }
    Ok(())
}

/// Extract the two accepted token/value pairs. Only the split case may
/// have an extra guard. Dropping that guard in the HOL relation is a
/// conservative overapproximation for the zero-soundness argument.
pub fn replay_rules(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "verify_inner" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("missing certificate verifier")?;
    if functions.next().is_some() || !f.attrs.is_empty() {
        return Err("ambiguous certificate verifier".into());
    }
    let mut loops = f.block.stmts.iter().filter_map(|stmt| match stmt {
        Stmt::Expr(Expr::While(w), None) => Some(w),
        _ => None,
    });
    let w = loops.next().ok_or("missing certificate loop")?;
    if loops.next().is_some() || !w.attrs.is_empty() {
        return Err("ambiguous certificate loop".into());
    }
    let Some(Stmt::Expr(Expr::Match(m), None)) = w.body.stmts.last() else {
        return Err("missing certificate decision".into());
    };
    let [leaf, split, refuse] = m.arms.as_slice() else {
        return Err("unsupported certificate cases".into());
    };
    let pair: Expr = syn::parse_quote!((token, value));
    let reject: Expr = syn::parse_quote!(return Verification::Rejected);
    let unit: Expr = syn::parse_quote!(());
    if !m.attrs.is_empty()
        || *m.expr != pair
        || m.arms.iter().any(|a| !a.attrs.is_empty())
        || *leaf.body != unit
        || !matches!(split.body.as_ref(), Expr::Block(_))
        || !matches!(&refuse.pat,Pat::Wild(w) if w.attrs.is_empty())
        || *refuse.body != reject
    {
        return Err("unsupported certificate dispatch".into());
    }
    let mut definitions = String::new();
    let Pat::Guard(branch) = &split.pat else {
        return Err("missing split guard".into());
    };
    if !branch.attrs.is_empty() {
        return Err("configured split guard".into());
    }
    for (name, pattern) in [("leaf", &leaf.pat), ("split", branch.pat.as_ref())] {
        let Pat::Tuple(pat) = pattern else {
            return Err("token and tri required".into());
        };
        let [Pat::Lit(token), Pat::Path(value)] = pat.elems.iter().collect::<Vec<_>>()[..] else {
            return Err("literal certificate cases required".into());
        };
        let syn::Lit::Int(token_id) = &token.lit else {
            return Err("numeric token required".into());
        };
        if !pat.attrs.is_empty()
            || !token.attrs.is_empty()
            || !value.attrs.is_empty()
            || value.qself.is_some()
            || !token_id.suffix().is_empty()
        {
            return Err("unsupported proof pattern".into());
        }
        let number = token_id.base10_parse::<u8>().map_err(|e| e.to_string())?;
        let tri = super::miter_tri::variant(&value.path).ok_or("unknown verification value")?;
        let symbol = super::miter_tri::SYMBOLS[tri];
        definitions.push_str(&format!(
            r#"definition rust_miter_{name} where
  "rust_miter_{name} (token::nat) v = (token = {number} \<and> v = {symbol})"
"#
        ));
    }
    Ok(definitions)
}
