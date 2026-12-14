//! Source-directed import of the closed-action scalar lookup and fold.
use quote::ToTokens;
use syn::{BinOp, Expr, Item, Pat, Stmt};

fn path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
fn ident(pat: &Pat) -> Option<String> {
    match pat {
        Pat::Ident(i)
            if i.attrs.is_empty()
                && i.by_ref.is_none()
                && i.mutability.is_none()
                && i.subpat.is_none() =>
        {
            Some(i.ident.to_string())
        }
        _ => None,
    }
}

pub fn translate(source: &str) -> Result<String, String> {
    super::sat_phases::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "advance_scalar" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("SAT scalar lookup missing")?;
    let expected: syn::Signature =
        syn::parse_quote!(fn advance_scalar(tiles: [u64; 4], odd: bool) -> Option<[u64; 4]>);
    if functions.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig.to_token_stream().to_string() != expected.to_token_stream().to_string()
    {
        return Err("SAT scalar signature".into());
    }
    let [
        Stmt::Local(initial),
        Stmt::Expr(Expr::ForLoop(loop_), None),
        Stmt::Expr(Expr::Call(result), None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("SAT scalar body".into());
    };
    let Pat::Ident(powered) = &initial.pat else {
        return Err("SAT scalar local".into());
    };
    let init = initial.init.as_ref().ok_or("SAT scalar initializer")?;
    if !initial.attrs.is_empty()
        || !powered.attrs.is_empty()
        || powered.by_ref.is_some()
        || powered.mutability.is_none()
        || powered.subpat.is_some()
        || init.diverge.is_some()
        || !path(&init.expr, "tiles")
    {
        return Err("SAT scalar initial value".into());
    }
    let powered_name = powered.ident.to_string();
    if ["tiles", "odd", "PHASES"].contains(&powered_name.as_str()) {
        return Err("SAT scalar shadow".into());
    }
    let tile = ident(&loop_.pat).ok_or("SAT scalar loop binder")?;
    let Expr::Reference(reference) = loop_.expr.as_ref() else {
        return Err("SAT scalar iteration".into());
    };
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !reference.attrs.is_empty()
        || reference.mutability.is_none()
        || !path(&reference.expr, &powered_name)
        || ["tiles", "odd", "PHASES", &powered_name].contains(&tile.as_str())
    {
        return Err("SAT scalar loop scope".into());
    }
    let [Stmt::Local(found), Stmt::Expr(Expr::If(select), None)] = loop_.body.stmts.as_slice()
    else {
        return Err("SAT scalar loop body".into());
    };
    let Pat::Reference(deref) = &found.pat else {
        return Err("SAT lookup reference".into());
    };
    let Pat::Tuple(tuple) = deref.pat.as_ref() else {
        return Err("SAT lookup pair".into());
    };
    if !found.attrs.is_empty()
        || !deref.attrs.is_empty()
        || deref.mutability.is_some()
        || !tuple.attrs.is_empty()
        || tuple.elems.len() != 2
        || !matches!(&tuple.elems[0], Pat::Wild(w) if w.attrs.is_empty())
    {
        return Err("SAT lookup pattern".into());
    }
    let alternate = ident(&tuple.elems[1]).ok_or("SAT alternate binder")?;
    if ["tiles", "odd", "PHASES", &powered_name, &tile].contains(&alternate.as_str()) {
        return Err("SAT lookup shadow".into());
    }
    let initializer = found.init.as_ref().ok_or("SAT lookup initializer")?;
    let Expr::Try(try_) = initializer.expr.as_ref() else {
        return Err("SAT lookup propagation".into());
    };
    let Expr::MethodCall(find) = try_.expr.as_ref() else {
        return Err("SAT find".into());
    };
    let Expr::MethodCall(iter) = find.receiver.as_ref() else {
        return Err("SAT iter".into());
    };
    if initializer.diverge.is_some()
        || !try_.attrs.is_empty()
        || !find.attrs.is_empty()
        || find.method != "find"
        || find.turbofish.is_some()
        || find.args.len() != 1
        || !iter.attrs.is_empty()
        || iter.method != "iter"
        || iter.turbofish.is_some()
        || !iter.args.is_empty()
        || !path(&iter.receiver, "PHASES")
    {
        return Err("SAT lookup chain".into());
    }
    let Expr::Closure(closure) = &find.args[0] else {
        return Err("SAT lookup closure".into());
    };
    if !closure.attrs.is_empty()
        || closure.lifetimes.is_some()
        || closure.constness.is_some()
        || closure.asyncness.is_some()
        || closure.capture.is_some()
        || closure.inputs.len() != 1
        || !matches!(closure.output, syn::ReturnType::Default)
    {
        return Err("SAT lookup closure signature".into());
    }
    let Pat::Tuple(key_tuple) = &closure.inputs[0] else {
        return Err("SAT lookup key pair".into());
    };
    if !key_tuple.attrs.is_empty()
        || key_tuple.elems.len() != 2
        || !matches!(&key_tuple.elems[1], Pat::Wild(w) if w.attrs.is_empty())
    {
        return Err("SAT lookup key pattern".into());
    }
    let key = ident(&key_tuple.elems[0]).ok_or("SAT lookup key")?;
    if ["tiles", "odd", "PHASES", &powered_name, &tile, &alternate].contains(&key.as_str()) {
        return Err("SAT lookup key shadow".into());
    }
    let Expr::Binary(equal) = closure.body.as_ref() else {
        return Err("SAT lookup comparison".into());
    };
    if !equal.attrs.is_empty()
        || !matches!(equal.op, BinOp::Eq(_))
        || !(path(&equal.left, &key) && path(&equal.right, &tile)
            || path(&equal.left, &tile) && path(&equal.right, &key))
    {
        return Err("SAT lookup equality".into());
    }
    if !select.attrs.is_empty() || select.else_branch.is_some() || !path(&select.cond, "odd") {
        return Err("SAT phase select".into());
    }
    let [Stmt::Expr(Expr::Assign(update), Some(_))] = select.then_branch.stmts.as_slice() else {
        return Err("SAT phase update".into());
    };
    let Expr::Unary(deref_tile) = update.left.as_ref() else {
        return Err("SAT tile dereference".into());
    };
    if !update.attrs.is_empty()
        || !deref_tile.attrs.is_empty()
        || !matches!(deref_tile.op, syn::UnOp::Deref(_))
        || !path(&deref_tile.expr, &tile)
        || !path(&update.right, &alternate)
    {
        return Err("SAT alternate update".into());
    }
    if !result.attrs.is_empty()
        || !path(&result.func, "Some")
        || result.args.len() != 1
        || !path(&result.args[0], &powered_name)
    {
        return Err("SAT scalar result".into());
    }
    Ok(r#"definition rust_sat_advance_tile :: "64 word \<Rightarrow> bool \<Rightarrow> 64 word option" where
  "rust_sat_advance_tile tile is_odd = (case List.find (\<lambda>p. fst p = tile) rust_sat_phases of None \<Rightarrow> None | Some p \<Rightarrow> Some (if is_odd then snd p else tile))"

definition rust_sat_advance_scalar :: "64 word list \<Rightarrow> bool \<Rightarrow> 64 word list option" where
  "rust_sat_advance_scalar tiles is_odd = foldr (\<lambda>tile acc. case (rust_sat_advance_tile tile is_odd, acc) of (Some value, Some rest) \<Rightarrow> Some (value # rest) | _ \<Rightarrow> None) tiles (Some [])"
"#.into())
}
