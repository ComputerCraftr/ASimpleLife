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
