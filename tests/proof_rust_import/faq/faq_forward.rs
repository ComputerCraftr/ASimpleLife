//! Bounded source-directed extraction of the FAQ forward factor addresses.
use super::faq_cone::{Value, cells, iter_values, natural};
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Pat, Stmt};

type Vars = BTreeMap<String, Value>;
pub type Factor = (usize, usize, [Option<usize>; 8]);

fn path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
pub(super) fn loop_stmt<'a>(stmt: &'a Stmt, name: &str) -> Result<&'a syn::ExprForLoop, String> {
    let Stmt::Expr(Expr::ForLoop(loop_), None) = stmt else {
        return Err("FAQ forward loop".into());
    };
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !matches!(loop_.pat.as_ref(),Pat::Ident(p) if p.ident==name && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none())
    {
        return Err("FAQ forward loop binder".into());
    }
    Ok(loop_)
}
fn literal(expr: &Expr, suffix: &str) -> Option<u64> {
    match expr {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            syn::Lit::Int(n) if n.suffix() == suffix => n.base10_parse().ok(),
            _ => None,
        },
        _ => None,
    }
}
pub(super) fn initialized_array(stmt: &Stmt, name: &str, size: u64) -> Result<(), String> {
    let Stmt::Local(local) = stmt else {
        return Err("FAQ forward array local".into());
    };
    let Pat::Ident(id) = &local.pat else {
        return Err("FAQ forward array binder".into());
    };
    let init = local.init.as_ref().ok_or("FAQ forward array init")?;
    let Expr::Repeat(array) = init.expr.as_ref() else {
        return Err("FAQ forward array repeat".into());
    };
    if !local.attrs.is_empty()
        || !id.attrs.is_empty()
        || id.ident != name
        || id.mutability.is_none()
        || id.by_ref.is_some()
        || id.subpat.is_some()
        || init.diverge.is_some()
        || !array.attrs.is_empty()
        || literal(&array.expr, "u64") != Some(0)
        || literal(&array.len, "") != Some(size)
    {
        return Err("FAQ forward array shape".into());
    }
    Ok(())
}
pub(super) fn single_index(
    expr: &Expr,
    array: &str,
    vars: &Vars,
    limit: usize,
) -> Result<usize, String> {
    let Expr::Index(index) = expr else {
        return Err("FAQ forward index".into());
    };
    if !index.attrs.is_empty() || !path(&index.expr, array) {
        return Err("FAQ forward indexed array".into());
    }
    let index =
        usize::try_from(natural(&index.index, vars)?).map_err(|_| "FAQ forward index overflow")?;
    if index >= limit {
        return Err("FAQ forward index bounds".into());
    }
    Ok(index)
}
fn tuple(expr: &Expr, vars: &Vars) -> Result<(u64, u64), String> {
    let Expr::Tuple(t) = expr else {
        return Err("FAQ forward tuple".into());
    };
    if !t.attrs.is_empty() || t.elems.len() != 2 {
        return Err("FAQ forward tuple arity".into());
    }
    Ok((natural(&t.elems[0], vars)?, natural(&t.elems[1], vars)?))
}
fn values(loop_: &syn::ExprForLoop, vars: &Vars) -> Result<Vec<u64>, String> {
    iter_values(&loop_.expr, vars, &[])?
        .into_iter()
        .map(|v| match v {
            Value::Nat(n) => Ok(n),
            _ => Err("FAQ forward loop value".into()),
        })
        .collect()
}
fn variable(vars: &mut Vars, name: &str, value: u64) {
    vars.insert(name.to_owned(), Value::Nat(value));
}
fn variable_value(vars: &Vars, name: &str) -> Result<u64, String> {
    match vars.get(name) {
        Some(Value::Nat(n)) => Ok(*n),
        _ => Err("FAQ forward variable".into()),
    }
}

pub fn import_factors(source: &str) -> Result<Vec<Vec<Factor>>, String> {
    let support = super::faq_cone::import_support(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let f = file
        .items
        .iter()
        .find_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "observe" => Some(f),
            _ => None,
        })
        .ok_or("FAQ observe")?;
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
        return Err("FAQ observations scope".into());
    };
    let tick = loop_stmt(f.block.stmts.get(start + 1).ok_or("FAQ tick loop")?, "tick")?;
    let [next_init, y_stmt, _observe, publish] = tick.body.stmts.as_slice() else {
        return Err("FAQ tick body".into());
    };
    if !matches!(publish, Stmt::Expr(Expr::Assign(a),Some(_)) if a.attrs.is_empty() && path(&a.left,"current") && path(&a.right,"next"))
    {
        return Err("changed simultaneous tick publication".into());
    }
    initialized_array(next_init, "next", 256)?;
    let y = loop_stmt(y_stmt, "y")?;
    let [x_stmt] = y.body.stmts.as_slice() else {
        return Err("FAQ y body".into());
    };
    let x = loop_stmt(x_stmt, "x")?;
    let [
        Stmt::Expr(Expr::If(skip), None),
        neighbours,
        n_init,
        dy_stmt,
        Stmt::Expr(Expr::Assign(output), Some(_)),
    ] = x.body.stmts.as_slice()
    else {
        return Err("FAQ factor body".into());
    };
    let Expr::Unary(skip_not) = skip.cond.as_ref() else {
        return Err("FAQ support guard".into());
    };
    if !skip.attrs.is_empty()
        || skip.else_branch.is_some()
        || !skip_not.attrs.is_empty()
        || !matches!(skip_not.op, syn::UnOp::Not(_))
        || !matches!(skip.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Continue(c),Some(_))] if c.attrs.is_empty() && c.label.is_none())
    {
        return Err("FAQ factor skip".into());
    }
    initialized_array(neighbours, "neighbours", 8)?;
    let Stmt::Local(n_local) = n_init else {
        return Err("FAQ counter local".into());
    };
    let Pat::Ident(n) = &n_local.pat else {
        return Err("FAQ counter binding".into());
    };
    let n_init = n_local.init.as_ref().ok_or("FAQ counter init")?;
    if !n_local.attrs.is_empty()
        || !n.attrs.is_empty()
        || n.ident != "n"
        || n.mutability.is_none()
        || n.by_ref.is_some()
        || n.subpat.is_some()
        || n_init.diverge.is_some()
    {
        return Err("FAQ counter scope".into());
    }
    let dy = loop_stmt(dy_stmt, "dy")?;
    let [dx_stmt] = dy.body.stmts.as_slice() else {
        return Err("FAQ dy body".into());
    };
    let dx = loop_stmt(dx_stmt, "dx")?;
    let [Stmt::Expr(Expr::If(select), None)] = dx.body.stmts.as_slice() else {
        return Err("FAQ neighbour select".into());
    };
    let Expr::Binary(compare) = select.cond.as_ref() else {
        return Err("FAQ neighbour comparison".into());
    };
    if !select.attrs.is_empty()
        || select.else_branch.is_some()
        || !compare.attrs.is_empty()
        || !matches!(compare.op, BinOp::Eq(_) | BinOp::Ne(_))
    {
        return Err("FAQ neighbour condition".into());
    }
    let [
        Stmt::Expr(Expr::Assign(neighbour), Some(_)),
        Stmt::Expr(Expr::Binary(increment), Some(_)),
    ] = select.then_branch.stmts.as_slice()
    else {
        return Err("FAQ neighbour writes".into());
    };
    if !neighbour.attrs.is_empty()
        || !increment.attrs.is_empty()
        || !path(&increment.left, "n")
        || !matches!(increment.op, BinOp::AddAssign(_))
    {
        return Err("FAQ neighbour counter update".into());
    }
    let Expr::Call(call) = output.right.as_ref() else {
        return Err("FAQ factor call".into());
    };
    if !output.attrs.is_empty()
        || !call.attrs.is_empty()
        || !path(&call.func, "next_cell")
        || call.args.len() != 2
        || !path(&call.args[1], "neighbours")
    {
        return Err("FAQ factor operation".into());
    }
    let mut factors: Vec<Vec<Factor>> = vec![Vec::new(); 5];
    let mut vars = Vars::new();
    let mut work = 0_usize;
    for tv in values(tick, &vars)? {
        variable(&mut vars, "tick", tv);
        for yv in values(y, &vars)? {
            variable(&mut vars, "y", yv);
            for xv in values(x, &vars)? {
                variable(&mut vars, "x", xv);
                work = work.checked_add(1).ok_or("FAQ factor work overflow")?;
                if work > 100_000 {
                    return Err("FAQ factor work bound".into());
                }
                let (t, cell) = cells(&skip_not.expr, &vars)?;
                if !support[t][cell] {
                    continue;
                }
                let initial = natural(&n_init.expr, &vars)?;
                variable(&mut vars, "n", initial);
                let mut addresses = [None; 8];
                for dyv in values(dy, &vars)? {
                    variable(&mut vars, "dy", dyv);
                    for dxv in values(dx, &vars)? {
                        work = work.checked_add(1).ok_or("FAQ factor work overflow")?;
                        if work > 100_000 {
                            return Err("FAQ factor work bound".into());
                        }
                        variable(&mut vars, "dx", dxv);
                        let lhs = tuple(&compare.left, &vars)?;
                        let rhs = tuple(&compare.right, &vars)?;
                        let selected = if matches!(compare.op, BinOp::Ne(_)) {
                            lhs != rhs
                        } else {
                            lhs == rhs
                        };
                        if selected {
                            let index = single_index(&neighbour.left, "neighbours", &vars, 8)?;
                            let source = single_index(&neighbour.right, "current", &vars, 256)?;
                            addresses[index] = Some(source);
                            let value = variable_value(&vars, "n")?
                                .checked_add(natural(&increment.right, &vars)?)
                                .ok_or("FAQ counter overflow")?;
                            variable(&mut vars, "n", value);
                        }
                    }
                }
                let dst = single_index(&output.left, "next", &vars, 256)?;
                let center = single_index(&call.args[0], "current", &vars, 256)?;
                let time = usize::try_from(tv).map_err(|_| "FAQ tick overflow")?;
                factors
                    .get_mut(time)
                    .ok_or("FAQ tick bounds")?
                    .push((dst, center, addresses));
                vars.remove("n");
                vars.remove("dx");
                vars.remove("dy");
            }
            vars.remove("x");
        }
        vars.remove("y");
    }
    Ok(factors)
}

pub fn translate(source: &str) -> Result<String, String> {
    let factors = import_factors(source)?;
    let rows = factors
        .iter()
        .map(|row| {
            format!(
                "[{}]",
                row.iter()
                    .map(|(dst, center, ns)| format!(
                        "({dst}, {center}, [{}])",
                        ns.iter()
                            .map(|v| match v {
                                Some(i) => format!("Some {i}"),
                                None => "None".to_owned(),
                            })
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!(
        "definition rust_faq_factors :: \"(nat \\<times> nat \\<times> nat option list) list list\" where\n  \"rust_faq_factors = [{rows}]\"\n"
    ))
}
