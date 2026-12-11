//! Syntax-directed import of the seven-mask candidate's mutable word fold.
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Pat, Stmt, UnOp};

pub(super) fn expression(expr: &Expr, env: &BTreeMap<String, String>) -> Result<String, String> {
    expression_impl(expr, env, true)
}

pub(super) fn expression_no_fields(
    expr: &Expr,
    env: &BTreeMap<String, String>,
) -> Result<String, String> {
    expression_impl(expr, env, false)
}

fn expression_impl(
    expr: &Expr,
    env: &BTreeMap<String, String>,
    allow_fields: bool,
) -> Result<String, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, UnOp::Not(_)) => {
                Ok(vec![&u.expr])
            }
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Path(p)
                if p.attrs.is_empty() && p.qself.is_none() && p.path.get_ident().is_some() =>
            {
                Ok(vec![])
            }
            Expr::Field(f)
                if allow_fields
                    && f.attrs.is_empty()
                    && matches!(f.base.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("h1")) =>
            {
                Ok(vec![])
            }
            _ => Err("unsupported candidate fold expression".into()),
        },
        |node, args: Vec<String>| match node {
            Expr::Paren(_) => Ok(args[0].clone()),
            Expr::Unary(_) => Ok(format!("(NOT {})", args[0])),
            Expr::Binary(b) => {
                let op = match b.op {
                    BinOp::BitAnd(_) => "AND",
                    BinOp::BitOr(_) => "OR",
                    BinOp::BitXor(_) => "XOR",
                    _ => return Err("unsupported candidate fold operation".into()),
                };
                Ok(format!("({} {op} {})", args[0], args[1]))
            }
            Expr::Path(p) => env
                .get(&p.path.segments[0].ident.to_string())
                .cloned()
                .ok_or_else(|| "unknown candidate fold variable".into()),
            Expr::Field(f) => match &f.member {
                syn::Member::Named(n) if n == "interior" => Ok("interior".into()),
                syn::Member::Named(n) if n == "outer" => Ok("outer".into()),
                _ => Err("unsupported H1 field".into()),
            },
            _ => Err("unsupported candidate fold value".into()),
        },
    )
}

pub fn translate(source: &str) -> Result<String, String> {
    super::candidate_geometry::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let tile = file
        .items
        .iter()
        .find_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "joined_tile" => Some(f),
            _ => None,
        })
        .ok_or("missing candidate tile")?;
    let Stmt::Local(planes) = &tile.block.stmts[1] else {
        return Err("missing candidate planes".into());
    };
    let Pat::Slice(pattern) = &planes.pat else {
        return Err("invalid candidate planes".into());
    };
    let names = pattern
        .elems
        .iter()
        .map(|p| match p {
            Pat::Ident(i) => Ok(i.ident.to_string()),
            _ => Err("invalid candidate plane"),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let Stmt::Expr(Expr::ForLoop(loop_), None) = &tile.block.stmts[3] else {
        return Err("missing candidate fold".into());
    };
    let Pat::Ident(binder) = loop_.pat.as_ref() else {
        return Err("invalid candidate fold binder".into());
    };
    let binder_name = binder.ident.to_string();
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !binder.attrs.is_empty()
        || binder.by_ref.is_some()
        || binder.mutability.is_some()
        || binder.subpat.is_some()
        || names.contains(&binder_name)
        || ["h1", "BORDER"].contains(&binder_name.as_str())
        || !matches!(loop_.expr.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("neighbors"))
    {
        return Err("unsupported candidate fold loop".into());
    }
    let mut env = BTreeMap::new();
    for (name, hol) in names.iter().zip(["a", "b", "c"]) {
        env.insert(name.clone(), hol.to_owned());
    }
    if env.insert(binder_name, "contribution".into()).is_some() {
        return Err("ambiguous candidate fold binder".into());
    }
    let mut lets = Vec::new();
    for statement in &loop_.body.stmts {
        match statement {
            Stmt::Local(local) => {
                let Pat::Ident(id) = &local.pat else {
                    return Err("invalid fold local".into());
                };
                let name = id.ident.to_string();
                if !local.attrs.is_empty()
                    || !id.attrs.is_empty()
                    || id.by_ref.is_some()
                    || id.mutability.is_some()
                    || id.subpat.is_some()
                    || env.contains_key(&name)
                    || name == "h1"
                {
                    return Err("ambiguous fold local".into());
                }
                let init = local
                    .init
                    .as_ref()
                    .ok_or("missing fold local initializer")?;
                if init.diverge.is_some() {
                    return Err("unsupported fold local else".into());
                }
                let value = expression(&init.expr, &env)?;
                let next = format!("v{}", lets.len());
                lets.push(format!("{next} = {value}"));
                env.insert(name, next);
            }
            Stmt::Expr(Expr::Binary(binary), Some(_)) if binary.attrs.is_empty() => {
                let Expr::Path(path) = binary.left.as_ref() else {
                    return Err("invalid fold target".into());
                };
                let Some(id) = path.path.get_ident() else {
                    return Err("invalid fold target".into());
                };
                let name = id.to_string();
                if !path.attrs.is_empty() || path.qself.is_some() || !names.contains(&name) {
                    return Err("unsupported fold target".into());
                }
                let op = match binary.op {
                    BinOp::BitAndAssign(_) => "AND",
                    BinOp::BitOrAssign(_) => "OR",
                    BinOp::BitXorAssign(_) => "XOR",
                    _ => return Err("unsupported fold assignment".into()),
                };
                let value = expression(&binary.right, &env)?;
                let next = format!("v{}", lets.len());
                lets.push(format!("{next} = ({} {op} {value})", env[&name]));
                env.insert(name, next);
            }
            _ => return Err("unsupported candidate fold statement".into()),
        }
    }
    let triple = names
        .iter()
        .map(|n| env[n].clone())
        .collect::<Vec<_>>()
        .join(", ");
    let add = if lets.is_empty() {
        format!("({triple})")
    } else {
        format!("(let {} in ({triple}))", lets.join("; "))
    };
    let Stmt::Expr(result, None) = &tile.block.stmts[4] else {
        return Err("missing candidate tile result".into());
    };
    let mut result_env = BTreeMap::new();
    for (name, hol) in names.iter().zip(["a", "b", "c"]) {
        result_env.insert(name.clone(), hol.to_owned());
    }
    // BORDER is a source-extracted constant; use the same value as the geometry importer.
    let border = file
        .items
        .iter()
        .find_map(|item| match item {
            Item::Const(c) if c.ident == "BORDER" => Some(&c.expr),
            _ => None,
        })
        .ok_or("missing border")?;
    let Expr::Lit(lit) = border.as_ref() else {
        return Err("invalid border".into());
    };
    let syn::Lit::Int(value) = &lit.lit else {
        return Err("invalid border".into());
    };
    result_env.insert(
        "BORDER".into(),
        format!(
            "({} :: 64 word)",
            value.base10_parse::<u64>().map_err(|e| e.to_string())?
        ),
    );
    let result = expression(result, &result_env)?;
    Ok(format!(
        "definition rust_candidate_add :: \"64 word \\<times> 64 word \\<times> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<times> 64 word \\<times> 64 word\" where\n  \"rust_candidate_add s contribution = (case s of (a,b,c) \\<Rightarrow> {add})\"\n\ndefinition rust_candidate_tile_result :: \"64 word \\<Rightarrow> 64 word \\<Rightarrow> (64 word \\<times> 64 word \\<times> 64 word) \\<Rightarrow> 64 word\" where\n  \"rust_candidate_tile_result interior outer s = (case s of (a,b,c) \\<Rightarrow> {result})\"\n\n\
definition rust_candidate_tile :: \"64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word\" where\n\
  \"rust_candidate_tile tile horizontal vertical diagonal = (let h1 = rust_scalar_h1 tile; counts = foldl rust_candidate_add (fst (snd h1)) (rust_candidate_neighbors horizontal vertical diagonal) in rust_candidate_tile_result (snd (snd h1)) (fst h1) counts)\"\n\n\
definition rust_candidate_joined_step :: \"64 word list \\<Rightarrow> 64 word list\" where\n\
  \"rust_candidate_joined_step children = map (\\<lambda>row. rust_candidate_tile (row ! 0) (row ! 1) (row ! 2) (row ! 3)) (rust_candidate_wiring children)\"\n"
    ))
}
