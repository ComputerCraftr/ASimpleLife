//! Typed import of the experimental candidate's horizon guard, loop, and crop.
use super::center_full::{condition, path};
use syn::{Expr, Item, Lit, Pat, Stmt};

pub fn translate(source: &str) -> Result<String, String> {
    let crop = super::crop::translate_candidate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "separator_center_16_candidate" => Some(f),
        _ => None,
    });
    let function = functions.next().ok_or("candidate center missing")?;
    if functions.next().is_some() {
        return Err("ambiguous candidate center".into());
    }
    let [guard, tick_loop, _init, _crop, _output] = function.block.stmts.as_slice() else {
        return Err("unsupported candidate center".into());
    };
    let Stmt::Expr(Expr::If(branch), _) = guard else {
        return Err("candidate tick guard required".into());
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || branch.then_branch.stmts.len() != 1
        || !matches!(&branch.then_branch.stmts[0], Stmt::Expr(Expr::Return(r), _) if r.attrs.is_empty() && matches!(r.expr.as_deref(), Some(e) if path(e, "None")))
    {
        return Err("unsupported candidate guard".into());
    }
    let guard = condition(&branch.cond)?;
    let Stmt::Expr(Expr::ForLoop(f), _) = tick_loop else {
        return Err("candidate tick loop required".into());
    };
    if !f.attrs.is_empty()
        || f.label.is_some()
        || !matches!(&*f.pat, Pat::Wild(p) if p.attrs.is_empty())
        || !matches!(&*f.expr, Expr::Range(r) if r.attrs.is_empty() && matches!(r.limits, syn::RangeLimits::HalfOpen(_))
            && matches!(r.start.as_deref(), Some(Expr::Lit(l)) if l.attrs.is_empty() && matches!(&l.lit, Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(0)))
            && matches!(r.end.as_deref(), Some(e) if path(e, "ticks")))
    {
        return Err("unsupported candidate tick bounds".into());
    }
    let [Stmt::Expr(Expr::Assign(assign), Some(_))] = f.body.stmts.as_slice() else {
        return Err("candidate tick assignment required".into());
    };
    if !assign.attrs.is_empty()
        || !path(&assign.left, "children")
        || !matches!(assign.right.as_ref(), Expr::Call(c) if c.attrs.is_empty() && path(&c.func, "joined_step") && c.args.len() == 1 && c.args.first().is_some_and(|a| path(a, "children")))
    {
        return Err("unsupported candidate tick step".into());
    }
    Ok(format!(
        r#"{crop}
fun rust_candidate_ticks :: "nat \<Rightarrow> 64 word list \<Rightarrow> 64 word list" where
  "rust_candidate_ticks 0 children = children"
| "rust_candidate_ticks (Suc n) children = rust_candidate_ticks n (rust_candidate_joined_step children)"

definition rust_candidate_center :: "64 word list \<Rightarrow> 8 word \<Rightarrow> 64 word option" where
  "rust_candidate_center children ticks = (if length children \<noteq> 4 \<or> {guard} then None else
    (let next = rust_candidate_ticks (unat ticks) children in Some (rust_candidate_crop (next ! 0) (next ! 1) (next ! 2) (next ! 3))))"
"#
    ))
}
