//! Source-directed scalar and packed dispatch, time guard and bounded crop lowering.
use super::crop::{Value, binding, statement, word};
use quote::ToTokens;
use std::collections::BTreeMap;
use syn::{Expr, Item, Lit, Stmt};

fn path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
fn number(expr: &Expr) -> Option<u64> {
    match expr {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            Lit::Int(n) if n.suffix().is_empty() => n.base10_parse().ok(),
            _ => None,
        },
        _ => None,
    }
}
fn args(call: &syn::ExprCall, function: &str, names: &[&str]) -> bool {
    call.attrs.is_empty()
        && path(&call.func, function)
        && call.args.len() == names.len()
        && call
            .args
            .iter()
            .zip(names)
            .all(|(arg, name)| path(arg, name))
}

pub fn translate(source: &str) -> Result<String, String> {
    super::sat_scalar::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut powered = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "powered_tiles" => Some(f),
        _ => None,
    });
    let f = powered.next().ok_or("SAT powered function missing")?;
    let expected: syn::Signature = syn::parse_quote!(fn powered_tiles(tiles: [u64;4], ticks: u64, scalar: bool) -> Option<[u64;4]>);
    if powered.next().is_some()
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig.to_token_stream().to_string() != expected.to_token_stream().to_string()
    {
        return Err("SAT powered signature".into());
    }
    let [Stmt::Local(odd), Stmt::Expr(Expr::If(choice), None)] = f.block.stmts.as_slice() else {
        return Err("SAT powered body".into());
    };
    let (odd_name, mutable) = binding(&odd.pat)?;
    if !odd.attrs.is_empty() || mutable || ["tiles", "ticks", "scalar"].contains(&odd_name.as_str())
    {
        return Err("SAT odd binding".into());
    }
    let init = odd.init.as_ref().ok_or("SAT odd initializer")?;
    let Expr::Binary(compare) = init.expr.as_ref() else {
        return Err("SAT odd comparison".into());
    };
    let Expr::Binary(mask) = compare.left.as_ref() else {
        return Err("SAT odd mask".into());
    };
    if init.diverge.is_some()
        || !compare.attrs.is_empty()
        || !matches!(compare.op, syn::BinOp::Ne(_))
        || number(&compare.right) != Some(0)
        || !mask.attrs.is_empty()
        || !matches!(mask.op, syn::BinOp::BitAnd(_))
        || !path(&mask.left, "ticks")
        || number(&mask.right) != Some(1)
    {
        return Err("SAT odd expression".into());
    }
    if !choice.attrs.is_empty() || !path(&choice.cond, "scalar") {
        return Err("SAT scalar dispatch".into());
    }
    let [Stmt::Expr(Expr::Call(scalar), None)] = choice.then_branch.stmts.as_slice() else {
        return Err("SAT scalar dispatch body".into());
    };
    let Some((_, otherwise)) = &choice.else_branch else {
        return Err("SAT packed dispatch missing".into());
    };
    let Expr::Block(other) = otherwise.as_ref() else {
        return Err("SAT packed dispatch body".into());
    };
    let [Stmt::Expr(Expr::Call(packed), None)] = other.block.stmts.as_slice() else {
        return Err("SAT packed dispatch call".into());
    };
    if !other.attrs.is_empty()
        || other.label.is_some()
        || !args(scalar, "advance_scalar", &["tiles", &odd_name])
        || !args(packed, "advance_packed", &["tiles", &odd_name])
    {
        return Err("SAT powered dispatch calls".into());
    }
    let mut centers = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "centered_crop" => Some(f),
        _ => None,
    });
    let f = centers.next().ok_or("SAT crop missing")?;
    let expected: syn::Signature = syn::parse_quote!(fn centered_crop(tiles: [u64;4], ticks: u64, scalar: bool) -> Option<u64>);
    if centers.next().is_some()
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || !matches!(&f.vis, syn::Visibility::Restricted(v) if v.path.is_ident("super"))
        || f.sig.to_token_stream().to_string() != expected.to_token_stream().to_string()
    {
        return Err("SAT crop signature".into());
    }
    let [
        Stmt::Expr(Expr::If(guard), None),
        Stmt::Local(advanced),
        Stmt::Local(crop),
        Stmt::Expr(Expr::ForLoop(loop_), None),
        Stmt::Expr(Expr::Call(result), None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("SAT crop body".into());
    };
    if !guard.attrs.is_empty()
        || guard.else_branch.is_some()
        || !matches!(guard.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Return(r), Some(_))] if r.attrs.is_empty() && matches!(r.expr.as_deref(), Some(e) if path(e, "None")))
    {
        return Err("SAT time guard".into());
    }
    let Expr::Unary(not) = guard.cond.as_ref() else {
        return Err("SAT time guard negation".into());
    };
    let Expr::MethodCall(contains) = not.expr.as_ref() else {
        return Err("SAT time guard contains".into());
    };
    let Expr::Paren(group) = contains.receiver.as_ref() else {
        return Err("SAT time guard range group".into());
    };
    let Expr::Range(range) = group.expr.as_ref() else {
        return Err("SAT time guard range".into());
    };
    if !not.attrs.is_empty()
        || !matches!(not.op, syn::UnOp::Not(_))
        || !contains.attrs.is_empty()
        || contains.method != "contains"
        || contains.turbofish.is_some()
        || contains.args.len() != 1
        || !matches!(&contains.args[0], Expr::Reference(r) if r.attrs.is_empty() && r.mutability.is_none() && path(&r.expr,"ticks"))
        || !group.attrs.is_empty()
        || !range.attrs.is_empty()
        || !matches!(range.limits, syn::RangeLimits::Closed(_))
    {
        return Err("SAT time range syntax".into());
    }
    let lo = number(range.start.as_deref().ok_or("SAT lower time")?).ok_or("SAT lower literal")?;
    let hi = number(range.end.as_deref().ok_or("SAT upper time")?).ok_or("SAT upper literal")?;
    if lo > hi {
        return Err("SAT empty time range".into());
    }
    let (advanced_name, advanced_mutable) = binding(&advanced.pat)?;
    let init = advanced.init.as_ref().ok_or("SAT advanced initializer")?;
    let Expr::Try(try_) = init.expr.as_ref() else {
        return Err("SAT advanced propagation".into());
    };
    let Expr::Call(call) = try_.expr.as_ref() else {
        return Err("SAT powered call".into());
    };
    if !advanced.attrs.is_empty()
        || advanced_mutable
        || init.diverge.is_some()
        || !try_.attrs.is_empty()
        || !args(call, "powered_tiles", &["tiles", "ticks", "scalar"])
        || ["tiles", "ticks", "scalar"].contains(&advanced_name.as_str())
    {
        return Err("SAT advanced binding".into());
    }
    let (crop_name, crop_mutable) = binding(&crop.pat)?;
    let crop_init = crop.init.as_ref().ok_or("SAT crop initializer")?;
    let initial = number(&crop_init.expr).ok_or("SAT crop initial literal")?;
    if !crop.attrs.is_empty()
        || !crop_mutable
        || crop_init.diverge.is_some()
        || ["tiles", "ticks", "scalar", &advanced_name].contains(&crop_name.as_str())
    {
        return Err("SAT crop binding".into());
    }
    let (loop_name, loop_mutable) = binding(&loop_.pat)?;
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || loop_mutable
        || ["tiles", "ticks", "scalar", &advanced_name, &crop_name].contains(&loop_name.as_str())
        || !matches!(loop_.expr.as_ref(), Expr::Range(r) if r.attrs.is_empty() && matches!(r.limits, syn::RangeLimits::HalfOpen(_)) && r.start.as_deref().and_then(number) == Some(0) && r.end.as_deref().and_then(number) == Some(8))
    {
        return Err("SAT crop bounds".into());
    }
    let mut env = BTreeMap::from([
        (advanced_name, (Value::Children, false)),
        (
            crop_name.clone(),
            (Value::Word(format!("({initial} :: 64 word)")), true),
        ),
    ]);
    for y in 0..8 {
        let old: Vec<String> = env.keys().cloned().collect();
        env.insert(loop_name.clone(), (Value::Number(y), false));
        for inner in &loop_.body.stmts {
            statement(inner, &mut env)?;
        }
        env.retain(|name, _| old.contains(name));
    }
    if !args(result, "Some", &[&crop_name]) {
        return Err("SAT crop result".into());
    }
    let term = word(env.get(&crop_name).ok_or("SAT missing crop")?.0.clone())?;
    Ok(format!(
        r#"definition rust_sat_crop :: "64 word \<Rightarrow> 64 word \<Rightarrow> 64 word \<Rightarrow> 64 word \<Rightarrow> 64 word" where
  "rust_sat_crop c0 c1 c2 c3 = {term}"

definition rust_sat_dispatch_center :: "64 word list \<Rightarrow> 64 word \<Rightarrow> bool \<Rightarrow> 64 word option" where
  "rust_sat_dispatch_center tiles ticks scalar = (if length tiles \<noteq> 4 \<or> unat ticks < {lo} \<or> unat ticks > {hi} then None else case (if scalar then rust_sat_advance_scalar else rust_sat_advance_packed_model) tiles ((ticks AND 1) \<noteq> 0) of None \<Rightarrow> None | Some next \<Rightarrow> Some (rust_sat_crop (next!0) (next!1) (next!2) (next!3)))"

definition rust_sat_scalar_center :: "64 word list \<Rightarrow> 64 word \<Rightarrow> 64 word option" where
  "rust_sat_scalar_center tiles ticks = (if length tiles \<noteq> 4 \<or> unat ticks < {lo} \<or> unat ticks > {hi} then None else case rust_sat_advance_scalar tiles ((ticks AND 1) \<noteq> 0) of None \<Rightarrow> None | Some next \<Rightarrow> Some (rust_sat_crop (next!0) (next!1) (next!2) (next!3)))"
"#
    ))
}
