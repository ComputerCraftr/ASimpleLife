//! Checked finite execution of the source's backward FAQ support construction.
use quote::ToTokens;
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Pat, Stmt};

#[derive(Clone, Copy)]
pub(super) enum Value {
    Nat(u64),
    Pair(u64, u64),
}

fn path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
pub(super) fn natural(expr: &Expr, vars: &BTreeMap<String, Value>) -> Result<u64, String> {
    super::lower_expression(
        expr,
        |expr| match expr {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Lit(l) if l.attrs.is_empty() => Ok(vec![]),
            Expr::Path(p)
                if p.attrs.is_empty() && p.qself.is_none() && p.path.get_ident().is_some() =>
            {
                Ok(vec![])
            }
            Expr::Call(c)
                if c.attrs.is_empty()
                    && c.args.len() == 1
                    && matches!(c.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.to_token_stream().to_string() == "usize :: from") =>
            {
                Ok(vec![&c.args[0]])
            }
            _ => Err("unsupported FAQ cone expression".into()),
        },
        |expr, values: Vec<u64>| match expr {
            Expr::Paren(_) | Expr::Call(_) => Ok(values[0]),
            Expr::Path(p) => match vars.get(&p.path.segments[0].ident.to_string()) {
                Some(Value::Nat(n)) => Ok(*n),
                _ => Err("unknown FAQ cone number".into()),
            },
            Expr::Lit(l) => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => {
                    n.base10_parse::<u64>().map_err(|e| e.to_string())
                }
                _ => Err("FAQ cone literal".into()),
            },
            Expr::Binary(b) => match b.op {
                BinOp::Add(_) => values[0].checked_add(values[1]),
                BinOp::Sub(_) => values[0].checked_sub(values[1]),
                BinOp::Mul(_) => values[0].checked_mul(values[1]),
                BinOp::Div(_) => values[0].checked_div(values[1]),
                BinOp::Rem(_) => values[0].checked_rem(values[1]),
                _ => None,
            }
            .ok_or("FAQ cone arithmetic".into()),
            _ => Err("unsupported FAQ cone value".into()),
        },
    )
}
pub(super) fn cells(expr: &Expr, vars: &BTreeMap<String, Value>) -> Result<(usize, usize), String> {
    let Expr::Index(cell) = expr else {
        return Err("FAQ cone cell".into());
    };
    let Expr::Index(row) = cell.expr.as_ref() else {
        return Err("FAQ cone row".into());
    };
    if !cell.attrs.is_empty() || !row.attrs.is_empty() || !path(&row.expr, "required") {
        return Err("FAQ cone array".into());
    }
    let tick = usize::try_from(natural(&row.index, vars)?).map_err(|_| "FAQ cone tick overflow")?;
    let position =
        usize::try_from(natural(&cell.index, vars)?).map_err(|_| "FAQ cone index overflow")?;
    if tick >= 5 || position >= 256 {
        return Err("FAQ cone index bounds".into());
    }
    Ok((tick, position))
}
pub(super) fn iter_values(
    expr: &Expr,
    vars: &BTreeMap<String, Value>,
    marks: &[Value],
) -> Result<Vec<Value>, String> {
    if path(expr, "MARKS") {
        return Ok(marks.to_vec());
    }
    if let Expr::Array(array) = expr {
        if !array.attrs.is_empty() || array.elems.len() > 256 {
            return Err("FAQ cone array iteration".into());
        }
        return array
            .elems
            .iter()
            .map(|e| natural(e, vars).map(Value::Nat))
            .collect();
    }
    let (expr, reverse) = if let Expr::MethodCall(method) = expr {
        if !method.attrs.is_empty()
            || method.method != "rev"
            || method.turbofish.is_some()
            || !method.args.is_empty()
        {
            return Err("FAQ cone loop method".into());
        }
        let Expr::Paren(group) = method.receiver.as_ref() else {
            return Err("FAQ cone reversed range".into());
        };
        if !group.attrs.is_empty() {
            return Err("FAQ cone range attrs".into());
        }
        (group.expr.as_ref(), true)
    } else {
        (expr, false)
    };
    let Expr::Range(range) = expr else {
        return Err("FAQ cone loop range".into());
    };
    if !range.attrs.is_empty() {
        return Err("FAQ cone range attrs".into());
    }
    let start = natural(range.start.as_deref().ok_or("FAQ cone start")?, vars)?;
    let end = natural(range.end.as_deref().ok_or("FAQ cone end")?, vars)?;
    let end = if matches!(range.limits, syn::RangeLimits::Closed(_)) {
        end.checked_add(1).ok_or("FAQ cone range overflow")?
    } else {
        end
    };
    if end < start || end - start > 256 {
        return Err("FAQ cone range bound".into());
    }
    let mut out: Vec<_> = (start..end).map(Value::Nat).collect();
    if reverse {
        out.reverse();
    }
    Ok(out)
}
fn bind(pat: &Pat, value: Value, vars: &mut BTreeMap<String, Value>) -> Result<(), String> {
    match (pat, value) {
        (Pat::Ident(id), Value::Nat(n))
            if id.attrs.is_empty()
                && id.mutability.is_none()
                && id.by_ref.is_none()
                && id.subpat.is_none() =>
        {
            if vars.insert(id.ident.to_string(), Value::Nat(n)).is_some() {
                return Err("FAQ cone shadow".into());
            };
            Ok(())
        }
        (Pat::Tuple(pair), Value::Pair(a, b)) if pair.attrs.is_empty() && pair.elems.len() == 2 => {
            let (Some(Pat::Ident(x)), Some(Pat::Ident(y))) =
                (pair.elems.first(), pair.elems.last())
            else {
                return Err("FAQ cone pair binding".into());
            };
            if !x.attrs.is_empty()
                || !y.attrs.is_empty()
                || x.mutability.is_some()
                || y.mutability.is_some()
                || x.by_ref.is_some()
                || y.by_ref.is_some()
                || x.subpat.is_some()
                || y.subpat.is_some()
                || vars.contains_key(&x.ident.to_string())
                || vars.contains_key(&y.ident.to_string())
                || x.ident == y.ident
            {
                return Err("FAQ cone pair scope".into());
            }
            vars.insert(x.ident.to_string(), Value::Nat(a));
            vars.insert(y.ident.to_string(), Value::Nat(b));
            Ok(())
        }
        _ => Err("unsupported FAQ cone binder".into()),
    }
}
fn execute(loops: &[&Stmt], marks: &[Value]) -> Result<[[bool; 256]; 5], String> {
    let mut result = [[false; 256]; 5];
    let mut pending: Vec<(&Stmt, BTreeMap<String, Value>)> =
        loops.iter().rev().map(|s| (*s, BTreeMap::new())).collect();
    let mut steps = 0_usize;
    while let Some((stmt, vars)) = pending.pop() {
        steps = steps.checked_add(1).ok_or("FAQ cone work overflow")?;
        if steps > 100_000 || pending.len() > 20_000 {
            return Err("FAQ cone work bound".into());
        }
        match stmt {
            Stmt::Expr(Expr::ForLoop(loop_), None)
                if loop_.attrs.is_empty() && loop_.label.is_none() =>
            {
                let values = iter_values(&loop_.expr, &vars, marks)?;
                for value in values.into_iter().rev() {
                    let mut local = vars.clone();
                    bind(&loop_.pat, value, &mut local)?;
                    for body in loop_.body.stmts.iter().rev() {
                        pending.push((body, local.clone()));
                    }
                }
            }
            Stmt::Expr(Expr::If(branch), None)
                if branch.attrs.is_empty() && branch.else_branch.is_none() =>
            {
                let (t, i) = cells(&branch.cond, &vars)?;
                if result[t][i] {
                    for body in branch.then_branch.stmts.iter().rev() {
                        pending.push((body, vars.clone()));
                    }
                }
            }
            Stmt::Expr(Expr::Assign(assign), Some(_)) if assign.attrs.is_empty() => {
                if !matches!(assign.right.as_ref(),Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Bool(b) if b.value))
                {
                    return Err("FAQ cone assignment value".into());
                }
                let (t, i) = cells(&assign.left, &vars)?;
                result[t][i] = true;
            }
            _ => return Err("unsupported FAQ cone statement".into()),
        }
    }
    Ok(result)
}
pub fn import_support(source: &str) -> Result<[[bool; 256]; 5], String> {
    super::faq_circuit::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    for item in &file.items {
        let name = match item {
            Item::Type(x) => Some(&x.ident),
            Item::Struct(x) => Some(&x.ident),
            Item::Enum(x) => Some(&x.ident),
            Item::Union(x) => Some(&x.ident),
            Item::Mod(x) => Some(&x.ident),
            _ => None,
        };
        if matches!(item, Item::Trait(_) | Item::Impl(_))
            || name.is_some_and(|n| n == "usize" || n == "u8" || n == "bool")
        {
            return Err("FAQ cone namespace".into());
        }
    }
    let mut functions = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "observe" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("FAQ observe missing")?;
    let expected: syn::Signature = syn::parse_quote!(fn observe<F: FnMut(u8, u8) -> bool>(demand: Demand, budget: usize, port_masks: [u64; 6], latent: Option<((u8, u8), u64)>, mut read: F) -> Option<Observations>);
    let mut signature = f.sig.clone();
    signature.inputs.pop_punct();
    if functions.next().is_some()
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || !matches!(&f.vis, syn::Visibility::Restricted(v) if v.path.is_ident("super"))
        || signature.to_token_stream().to_string() != expected.to_token_stream().to_string()
    {
        return Err("FAQ observe ambiguity".into());
    }
    for item in &f.block.stmts {
        if matches!(item, Stmt::Item(i) if !matches!(i, Item::Const(c) if c.ident == "MARKS" || c.ident == "PORTS"))
        {
            return Err("FAQ observe local namespace".into());
        }
    }
    let [
        Stmt::Item(Item::Const(marks)),
        Stmt::Item(Item::Const(_ports)),
        Stmt::Expr(Expr::If(_), None),
        Stmt::Local(initial),
        seed @ Stmt::Expr(Expr::ForLoop(_), None),
        propagation @ Stmt::Expr(Expr::ForLoop(_), None),
        ..,
    ] = f.block.stmts.as_slice()
    else {
        return Err("FAQ cone construction".into());
    };
    let expected_type: syn::Type = syn::parse_quote!([(u8, u8); 2]);
    if marks.ident != "MARKS"
        || !marks.attrs.is_empty()
        || marks.ty.to_token_stream().to_string() != expected_type.to_token_stream().to_string()
    {
        return Err("FAQ marks declaration".into());
    }
    let Expr::Array(array) = marks.expr.as_ref() else {
        return Err("FAQ marks array".into());
    };
    if !array.attrs.is_empty() || array.elems.len() != 2 {
        return Err("FAQ marks arity".into());
    }
    let mut values = Vec::new();
    for entry in &array.elems {
        let Expr::Tuple(pair) = entry else {
            return Err("FAQ mark pair".into());
        };
        if !pair.attrs.is_empty() || pair.elems.len() != 2 {
            return Err("FAQ mark arity".into());
        }
        let a = natural(&pair.elems[0], &BTreeMap::new())?;
        let b = natural(&pair.elems[1], &BTreeMap::new())?;
        if a > 255 || b > 255 {
            return Err("FAQ mark u8 bounds".into());
        }
        values.push(Value::Pair(a, b));
    }
    let Pat::Ident(id) = &initial.pat else {
        return Err("FAQ cone local".into());
    };
    let init = initial.init.as_ref().ok_or("FAQ cone initial value")?;
    let Expr::Repeat(rows) = init.expr.as_ref() else {
        return Err("FAQ cone rows".into());
    };
    let Expr::Repeat(row) = rows.expr.as_ref() else {
        return Err("FAQ cone row".into());
    };
    if !initial.attrs.is_empty()
        || !id.attrs.is_empty()
        || id.ident != "required"
        || id.mutability.is_none()
        || id.by_ref.is_some()
        || id.subpat.is_some()
        || init.diverge.is_some()
        || !rows.attrs.is_empty()
        || !row.attrs.is_empty()
        || natural(&rows.len, &BTreeMap::new())? != 5
        || natural(&row.len, &BTreeMap::new())? != 256
        || !matches!(row.expr.as_ref(),Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Bool(b) if !b.value))
    {
        return Err("FAQ cone initial array".into());
    }
    execute(&[seed, propagation], &values)
}

pub fn translate(source: &str) -> Result<String, String> {
    let rows = import_support(source)?;
    let output = rows
        .iter()
        .map(|row| {
            format!(
                "[{}]",
                row.iter()
                    .enumerate()
                    .filter_map(|(i, &v)| v.then_some(i.to_string()))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!(
        "definition rust_faq_required :: \"nat list list\" where\n  \"rust_faq_required = [{output}]\"\n"
    ))
}
