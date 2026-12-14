//! Bounded syntax-directed evaluation of the closed-action phase constant.
use quote::ToTokens;
use std::collections::{BTreeMap, BTreeSet};
use syn::{BinOp, Expr, Item, Pat, Stmt};

fn integer(expr: &Expr, vars: &BTreeMap<String, u64>) -> Result<u64, String> {
    super::h2_guard::expression(expr, vars, 64)
}

fn pair(expr: &Expr, vars: &BTreeMap<String, u64>) -> Result<(u64, u64), String> {
    let Expr::Tuple(tuple) = expr else {
        return Err("SAT pair required".into());
    };
    if !tuple.attrs.is_empty() || tuple.elems.len() != 2 {
        return Err("SAT pair arity".into());
    }
    Ok((
        integer(&tuple.elems[0], vars)?,
        integer(&tuple.elems[1], vars)?,
    ))
}

fn execute(
    stmt: &Stmt,
    vars: &mut BTreeMap<String, u64>,
    mutable: &mut BTreeSet<String>,
    rows: &mut [(u64, u64)],
    array: &str,
) -> Result<(), String> {
    match stmt {
        Stmt::Local(local) => {
            let Pat::Ident(id) = &local.pat else {
                return Err("SAT local pattern".into());
            };
            if !local.attrs.is_empty()
                || !id.attrs.is_empty()
                || id.by_ref.is_some()
                || id.subpat.is_some()
                || id.ident == array
            {
                return Err("SAT local binding".into());
            }
            let init = local.init.as_ref().ok_or("SAT missing initializer")?;
            if init.diverge.is_some() {
                return Err("SAT let-else".into());
            }
            let name = id.ident.to_string();
            if vars.contains_key(&name) {
                return Err("SAT local shadow".into());
            }
            let value = integer(&init.expr, vars)?;
            if id.mutability.is_some() {
                mutable.insert(name.clone());
            }
            vars.insert(name, value);
            Ok(())
        }
        Stmt::Expr(Expr::Assign(assign), Some(_)) if assign.attrs.is_empty() => {
            let Expr::Index(index) = assign.left.as_ref() else {
                return Err("SAT assignment target".into());
            };
            if !index.attrs.is_empty()
                || !matches!(index.expr.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(array))
            {
                return Err("SAT array target".into());
            }
            let offset =
                usize::try_from(integer(&index.index, vars)?).map_err(|_| "SAT index overflow")?;
            let value = pair(&assign.right, vars)?;
            *rows.get_mut(offset).ok_or("SAT index outside array")? = value;
            Ok(())
        }
        Stmt::Expr(Expr::Binary(binary), Some(_))
            if binary.attrs.is_empty() && matches!(binary.op, BinOp::AddAssign(_)) =>
        {
            let Expr::Path(path) = binary.left.as_ref() else {
                return Err("SAT counter target".into());
            };
            let name = path.path.get_ident().ok_or("SAT counter path")?.to_string();
            if !path.attrs.is_empty() || path.qself.is_some() || !mutable.contains(&name) {
                return Err("SAT immutable counter".into());
            }
            let amount = integer(&binary.right, vars)?;
            let old = *vars.get(&name).ok_or("SAT unknown counter")?;
            vars.insert(name, old.checked_add(amount).ok_or("SAT counter overflow")?);
            Ok(())
        }
        _ => Err("unsupported SAT constant statement".into()),
    }
}

pub fn translate(source: &str) -> Result<String, String> {
    if source.len() > 1_000_000 {
        return Err("SAT source too large".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured SAT module".into());
    }
    let mut declarations = file.items.iter().filter_map(|i| match i {
        Item::Const(c) if c.ident == "PHASES" => Some(c),
        _ => None,
    });
    let constant = declarations.next().ok_or("SAT phases missing")?;
    if declarations.next().is_some()
        || !constant.attrs.is_empty()
        || !matches!(constant.vis, syn::Visibility::Inherited)
    {
        return Err("SAT phases ambiguous".into());
    }
    let expected_type: syn::Type = syn::parse_quote!([(u64, u64); 10]);
    if constant.ty.to_token_stream().to_string() != expected_type.to_token_stream().to_string() {
        return Err("SAT phase type".into());
    }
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
            Item::Fn(x) => Some(&x.sig.ident),
            _ => None,
        };
        if name.is_some_and(|name| {
            ["u64", "usize", "bool", "Option", "Some", "None"]
                .iter()
                .any(|reserved| name == *reserved)
        }) {
            return Err("SAT namespace shadow".into());
        }
        match item {
            Item::Macro(_) | Item::ExternCrate(_) | Item::ForeignMod(_) | Item::Verbatim(_) => {
                return Err("unsupported SAT namespace".into());
            }
            Item::Use(u)
                if u.to_token_stream().to_string()
                    != quote::quote!(
                        use wide::u64x4;
                    )
                    .to_string() =>
            {
                return Err("SAT import".into());
            }
            _ => (),
        }
    }
    let Expr::Block(block) = constant.expr.as_ref() else {
        return Err("SAT constant block".into());
    };
    if !block.attrs.is_empty() || block.label.is_some() {
        return Err("SAT block attributes".into());
    }
    let Some(Stmt::Local(initial)) = block.block.stmts.first() else {
        return Err("SAT array initializer".into());
    };
    let Pat::Ident(id) = &initial.pat else {
        return Err("SAT array pattern".into());
    };
    if !initial.attrs.is_empty()
        || !id.attrs.is_empty()
        || id.mutability.is_none()
        || id.by_ref.is_some()
        || id.subpat.is_some()
    {
        return Err("SAT array binding".into());
    }
    let name = id.ident.to_string();
    let init = initial.init.as_ref().ok_or("SAT array init")?;
    if init.diverge.is_some() {
        return Err("SAT array let-else".into());
    }
    let Expr::Repeat(repeat) = init.expr.as_ref() else {
        return Err("SAT array repeat".into());
    };
    if !repeat.attrs.is_empty() || integer(&repeat.len, &BTreeMap::new())? != 10 {
        return Err("SAT array size".into());
    }
    let mut rows = vec![pair(&repeat.expr, &BTreeMap::new())?; 10];
    let mut vars = BTreeMap::new();
    let mut mutable = BTreeSet::new();
    let mut returned = false;
    for (position, stmt) in block.block.stmts.iter().enumerate().skip(1) {
        match stmt {
            Stmt::Expr(Expr::While(loop_), None) => {
                if !loop_.attrs.is_empty() || loop_.label.is_some() {
                    return Err("SAT loop attributes".into());
                }
                let Expr::Binary(test) = loop_.cond.as_ref() else {
                    return Err("SAT loop condition".into());
                };
                if !test.attrs.is_empty() || !matches!(test.op, BinOp::Lt(_)) {
                    return Err("SAT loop comparison".into());
                }
                let mut iterations = 0;
                while integer(&test.left, &vars)? < integer(&test.right, &vars)? {
                    if iterations >= 32 {
                        return Err("SAT loop bound".into());
                    }
                    let existing: BTreeSet<_> = vars.keys().cloned().collect();
                    for body in &loop_.body.stmts {
                        execute(body, &mut vars, &mut mutable, &mut rows, &name)?;
                    }
                    vars.retain(|key, _| existing.contains(key));
                    mutable.retain(|key| existing.contains(key));
                    iterations += 1;
                }
            }
            Stmt::Expr(Expr::Path(path), None)
                if position + 1 == block.block.stmts.len()
                    && path.attrs.is_empty()
                    && path.qself.is_none()
                    && path.path.is_ident(&name) =>
            {
                returned = true
            }
            _ => execute(stmt, &mut vars, &mut mutable, &mut rows, &name)?,
        }
    }
    if !returned {
        return Err("SAT phase result".into());
    }
    let entries = rows
        .iter()
        .map(|(a, b)| format!("({a}, {b})"))
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!(
        "definition rust_sat_phases :: \"(64 word \\<times> 64 word) list\" where\n  \"rust_sat_phases = [{entries}]\"\n"
    ))
}
