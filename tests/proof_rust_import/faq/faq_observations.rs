//! Source-directed extraction of marked observation selection.
use super::faq_cone::{Value, iter_values, natural};
use super::faq_forward::{loop_stmt, single_index};
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Pat, Stmt};

pub type Selection = (usize, usize, usize);
fn path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
fn comparison(expr: &Expr, vars: &BTreeMap<String, Value>) -> Result<bool, String> {
    let Expr::Binary(b) = expr else {
        return Err("FAQ observation comparison".into());
    };
    if !b.attrs.is_empty() {
        return Err("FAQ observation comparison attrs".into());
    }
    let lhs = natural(&b.left, vars)?;
    let rhs = natural(&b.right, vars)?;
    match b.op {
        BinOp::Eq(_) => Ok(lhs == rhs),
        BinOp::Ne(_) => Ok(lhs != rhs),
        _ => Err("FAQ observation comparison operator".into()),
    }
}
fn condition(expr: &Expr, vars: &BTreeMap<String, Value>) -> Result<bool, String> {
    let Expr::Binary(b) = expr else {
        return Err("FAQ observation condition".into());
    };
    if !b.attrs.is_empty() {
        return Err("FAQ observation condition attrs".into());
    }
    let lhs = comparison(&b.left, vars)?;
    let rhs = comparison(&b.right, vars)?;
    match b.op {
        BinOp::Or(_) => Ok(lhs || rhs),
        BinOp::And(_) => Ok(lhs && rhs),
        _ => Err("FAQ observation logical operator".into()),
    }
}
fn marked_loop(expr: &Expr) -> bool {
    let Expr::MethodCall(enumerate) = expr else {
        return false;
    };
    let Expr::MethodCall(iter) = enumerate.receiver.as_ref() else {
        return false;
    };
    enumerate.attrs.is_empty()
        && enumerate.method == "enumerate"
        && enumerate.turbofish.is_none()
        && enumerate.args.is_empty()
        && iter.attrs.is_empty()
        && iter.method == "into_iter"
        && iter.turbofish.is_none()
        && iter.args.is_empty()
        && path(&iter.receiver, "MARKS")
}
pub fn import_selections(source: &str) -> Result<Vec<Vec<Selection>>, String> {
    super::faq_forward::import_factors(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let f = file
        .items
        .iter()
        .find_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "observe" => Some(f),
            _ => None,
        })
        .ok_or("FAQ observe")?;
    let [Stmt::Item(Item::Const(marks)), ..] = f.block.stmts.as_slice() else {
        return Err("FAQ marks".into());
    };
    let Expr::Array(array) = marks.expr.as_ref() else {
        return Err("FAQ marks array".into());
    };
    let marks = array
        .elems
        .iter()
        .map(|expr| {
            let Expr::Tuple(pair) = expr else {
                return Err("FAQ mark pair".to_owned());
            };
            if !pair.attrs.is_empty() || pair.elems.len() != 2 {
                return Err("FAQ mark pair shape".into());
            }
            Ok((
                natural(&pair.elems[0], &BTreeMap::new())?,
                natural(&pair.elems[1], &BTreeMap::new())?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let starts: Vec<_> = f
        .block
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match s {
            Stmt::Local(l) if matches!(&l.pat,Pat::Ident(p) if p.ident=="observations") => Some(i),
            _ => None,
        })
        .collect();
    let [start] = starts.as_slice() else {
        return Err("FAQ observations binding".into());
    };
    let Stmt::Local(initial) = &f.block.stmts[*start] else {
        return Err("FAQ observations local".into());
    };
    let Pat::Ident(id) = &initial.pat else {
        return Err("FAQ observations pattern".into());
    };
    let init = initial.init.as_ref().ok_or("FAQ observations init")?;
    let Expr::Repeat(rows) = init.expr.as_ref() else {
        return Err("FAQ observation rows".into());
    };
    let Expr::Repeat(row) = rows.expr.as_ref() else {
        return Err("FAQ observation row".into());
    };
    if !initial.attrs.is_empty()
        || !id.attrs.is_empty()
        || id.ident != "observations"
        || id.mutability.is_none()
        || id.by_ref.is_some()
        || id.subpat.is_some()
        || init.diverge.is_some()
        || !rows.attrs.is_empty()
        || !row.attrs.is_empty()
        || natural(&rows.len, &BTreeMap::new())? != 2
        || natural(&row.len, &BTreeMap::new())? != 2
        || !matches!(row.expr.as_ref(),Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Int(n) if n.suffix()=="u64" && n.base10_parse::<u64>().ok()==Some(0)))
    {
        return Err("FAQ observation array shape".into());
    }
    let tick = loop_stmt(f.block.stmts.get(start + 1).ok_or("FAQ tick loop")?, "tick")?;
    let [
        _,
        _,
        Stmt::Expr(Expr::If(branch), None),
        Stmt::Expr(Expr::Assign(current), Some(_)),
    ] = tick.body.stmts.as_slice()
    else {
        return Err("FAQ observation tick body".into());
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || !current.attrs.is_empty()
        || !path(&current.left, "current")
        || !path(&current.right, "next")
    {
        return Err("FAQ observation transition".into());
    }
    let [Stmt::Expr(Expr::ForLoop(loop_), None)] = branch.then_branch.stmts.as_slice() else {
        return Err("FAQ observation loop".into());
    };
    let Pat::Tuple(outer) = loop_.pat.as_ref() else {
        return Err("FAQ observation loop pattern".into());
    };
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !outer.attrs.is_empty()
        || outer.elems.len() != 2
        || !matches!(&outer.elems[0],Pat::Ident(i) if i.ident=="i" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
        || !matches!(&outer.elems[1],Pat::Tuple(p) if p.attrs.is_empty() && p.elems.len()==2 && matches!(&p.elems[0],Pat::Ident(x) if x.ident=="x" && x.attrs.is_empty() && x.by_ref.is_none() && x.mutability.is_none() && x.subpat.is_none()) && matches!(&p.elems[1],Pat::Ident(y) if y.ident=="y" && y.attrs.is_empty() && y.by_ref.is_none() && y.mutability.is_none() && y.subpat.is_none()))
        || !marked_loop(&loop_.expr)
    {
        return Err("FAQ observation loop source".into());
    }
    let [Stmt::Expr(Expr::Assign(assign), Some(_))] = loop_.body.stmts.as_slice() else {
        return Err("FAQ observation assignment".into());
    };
    let Expr::Index(column) = assign.left.as_ref() else {
        return Err("FAQ observation column".into());
    };
    let Expr::Index(row) = column.expr.as_ref() else {
        return Err("FAQ observation row".into());
    };
    if !assign.attrs.is_empty()
        || !column.attrs.is_empty()
        || !row.attrs.is_empty()
        || !path(&row.expr, "observations")
    {
        return Err("FAQ observation target".into());
    }
    let mut selections = vec![Vec::new(); 5];
    let mut vars = BTreeMap::new();
    for tick_value in iter_values(&tick.expr, &vars, &[])? {
        let Value::Nat(tick_value) = tick_value else {
            return Err("FAQ observation tick".into());
        };
        vars.insert("tick".to_owned(), Value::Nat(tick_value));
        if !condition(&branch.cond, &vars)? {
            continue;
        }
        for (i, (x, y)) in marks.iter().copied().enumerate() {
            vars.insert(
                "i".to_owned(),
                Value::Nat(u64::try_from(i).map_err(|_| "FAQ observation index")?),
            );
            vars.insert("x".to_owned(), Value::Nat(x));
            vars.insert("y".to_owned(), Value::Nat(y));
            let r = usize::try_from(natural(&row.index, &vars)?)
                .map_err(|_| "FAQ observation row overflow")?;
            let c = usize::try_from(natural(&column.index, &vars)?)
                .map_err(|_| "FAQ observation column overflow")?;
            if r >= 2 || c >= 2 {
                return Err("FAQ observation bounds".into());
            }
            let src = single_index(&assign.right, "next", &vars, 256)?;
            let t = usize::try_from(tick_value).map_err(|_| "FAQ observation tick overflow")?;
            selections
                .get_mut(t)
                .ok_or("FAQ observation tick bounds")?
                .push((r, c, src));
        }
    }
    Ok(selections)
}
pub fn translate(source: &str) -> Result<String, String> {
    let selections = import_selections(source)?;
    let rows = selections
        .iter()
        .map(|row| {
            format!(
                "[{}]",
                row.iter()
                    .map(|(a, b, c)| format!("({a}, {b}, {c})"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!(
        "definition rust_faq_observation_sources :: \"(nat \\<times> nat \\<times> nat) list list\" where\n  \"rust_faq_observation_sources = [{rows}]\"\n"
    ))
}
