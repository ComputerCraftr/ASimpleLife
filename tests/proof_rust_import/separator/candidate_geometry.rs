//! Typed source extraction for the seven-mask candidate's actual bit wiring.
//! This does not import or prove its saturating fold, tick loop, or crop.
use quote::ToTokens;
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Pat, Stmt, UnOp};

fn tokens<T: ToTokens>(value: &T) -> String {
    value.to_token_stream().to_string()
}
#[derive(Clone)]
enum Value {
    Word(String),
    Number(u64),
}
fn word(value: &Value) -> String {
    match value {
        Value::Word(term) => term.clone(),
        Value::Number(n) => format!("({n} :: 64 word)"),
    }
}
fn expression(expr: &Expr, env: &BTreeMap<String, Value>) -> Result<Value, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, UnOp::Not(_)) => {
                Ok(vec![&u.expr])
            }
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Path(p)
                if p.attrs.is_empty()
                    && p.qself.is_none()
                    && p.path.leading_colon.is_none()
                    && p.path.segments.len() == 1
                    && matches!(p.path.segments[0].arguments, syn::PathArguments::None) =>
            {
                Ok(vec![])
            }
            Expr::Lit(l) if l.attrs.is_empty() => Ok(vec![]),
            _ => Err("unsupported candidate word expression".into()),
        },
        |node, args: Vec<Value>| match node {
            Expr::Paren(_) => Ok(args[0].clone()),
            Expr::Path(path) => env
                .get(&path.path.segments[0].ident.to_string())
                .cloned()
                .ok_or_else(|| "unknown candidate word binding".into()),
            Expr::Lit(lit) => match &lit.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() || n.suffix() == "u64" => Ok(
                    Value::Number(n.base10_parse::<u64>().map_err(|e| e.to_string())?),
                ),
                _ => Err("unsupported candidate word literal".into()),
            },
            Expr::Unary(_) => match args[0] {
                Value::Number(n) => Ok(Value::Number(!n)),
                Value::Word(_) => Err("candidate complement must be constant".into()),
            },
            Expr::Binary(binary) => match binary.op {
                BinOp::BitAnd(_) => match (&args[0], &args[1]) {
                    (Value::Number(a), Value::Number(b)) => Ok(Value::Number(a & b)),
                    (Value::Number(_), Value::Word(_)) | (Value::Word(_), Value::Number(_)) => Ok(
                        Value::Word(format!("({} AND {})", word(&args[0]), word(&args[1]))),
                    ),
                    _ => Err("candidate mask must be constant".into()),
                },
                BinOp::Shl(_) | BinOp::Shr(_) => {
                    let Value::Number(n) = args[1] else {
                        return Err("candidate shift must be constant".into());
                    };
                    if n >= 64 {
                        return Err("candidate shift out of bounds".into());
                    }
                    if let Value::Number(value) = args[0] {
                        return Ok(Value::Number(if matches!(binary.op, BinOp::Shl(_)) {
                            value << n
                        } else {
                            value >> n
                        }));
                    }
                    let op = if matches!(binary.op, BinOp::Shl(_)) {
                        "push_bit"
                    } else {
                        "drop_bit"
                    };
                    Ok(Value::Word(format!("({op} {n} {})", word(&args[0]))))
                }
                _ => Err("unsupported candidate word operator".into()),
            },
            _ => Err("unsupported candidate expression value".into()),
        },
    )
}
fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ItemFn, String> {
    let found: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == name => Some(f),
            _ => None,
        })
        .collect();
    let [function] = found.as_slice() else {
        return Err(format!("ambiguous candidate {name}"));
    };
    if function.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured candidate function".into());
    }
    Ok(function)
}
fn local_ident(local: &syn::Local) -> Result<(&syn::Ident, &Expr), String> {
    let Pat::Ident(pattern) = &local.pat else {
        return Err("unsupported candidate binding".into());
    };
    if !local.attrs.is_empty()
        || !pattern.attrs.is_empty()
        || pattern.by_ref.is_some()
        || pattern.subpat.is_some()
    {
        return Err("unsupported candidate binding".into());
    }
    let init = local.init.as_ref().ok_or("missing candidate initializer")?;
    if init.diverge.is_some() {
        return Err("unsupported candidate local else".into());
    }
    Ok((&pattern.ident, &init.expr))
}
pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured candidate file".into());
    }
    let test_attribute: syn::Attribute = syn::parse_quote!(#[cfg(test)]);
    for item in &file.items {
        let allowed = match item {
            Item::Use(_) => true,
            Item::Const(item) => {
                ["COL0", "COL7", "BORDER"].contains(&item.ident.to_string().as_str())
            }
            Item::Fn(item) if item.sig.ident == "four_tick_center" => {
                super::candidate_four_tick::translate(source)?;
                true
            }
            Item::Fn(item) => [
                "joined_tile",
                "joined_step",
                "separator_center_16_candidate",
            ]
            .contains(&item.sig.ident.to_string().as_str()),
            Item::Mod(item) => {
                item.ident == "tests"
                    && item.attrs.len() == 1
                    && tokens(&item.attrs[0]) == tokens(&test_attribute)
            }
            _ => false,
        };
        if !allowed {
            return Err("unsupported candidate namespace".into());
        }
    }
    let expected_use: syn::ItemUse = syn::parse_quote!(
        use crate::hashlife::kernels::scalar_h1;
    );
    let uses: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Use(item) => Some(item),
            _ => None,
        })
        .collect();
    if uses.len() != 1 || tokens(uses[0]) != tokens(&expected_use) {
        return Err("unsupported candidate imports".into());
    }
    let mut constants = BTreeMap::new();
    for name in ["COL0", "COL7", "BORDER"] {
        let found: Vec<_> = file
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Const(item) if item.ident == name => Some(item),
                _ => None,
            })
            .collect();
        let [item] = found.as_slice() else {
            return Err("ambiguous candidate constant".into());
        };
        if !item.attrs.is_empty()
            || !matches!(item.vis, syn::Visibility::Inherited)
            || !matches!(item.ty.as_ref(), syn::Type::Path(path) if path.path.is_ident("u64"))
        {
            return Err("unsupported candidate constant".into());
        }
        let Expr::Lit(lit) = item.expr.as_ref() else {
            return Err("unsupported candidate constant expression".into());
        };
        let syn::Lit::Int(n) = &lit.lit else {
            return Err("invalid candidate constant".into());
        };
        if !lit.attrs.is_empty() || !(n.suffix().is_empty() || n.suffix() == "u64") {
            return Err("unsupported candidate constant literal".into());
        }
        constants.insert(
            name.to_owned(),
            Value::Number(n.base10_parse::<u64>().map_err(|e| e.to_string())?),
        );
    }
    let step = function(&file, "joined_step")?;
    let step_sig: syn::Signature =
        syn::parse_quote!(fn joined_step(children: [u64; 4]) -> [u64; 4]);
    if tokens(&step.sig) != tokens(&step_sig)
        || !matches!(step.vis, syn::Visibility::Inherited)
        || step.block.stmts.len() != 2
    {
        return Err("unsupported candidate step signature or body".into());
    }
    let Stmt::Local(children) = &step.block.stmts[0] else {
        return Err("missing candidate destructure".into());
    };
    let Pat::Slice(pattern) = &children.pat else {
        return Err("unsupported candidate destructure".into());
    };
    if !children.attrs.is_empty()
        || !pattern.attrs.is_empty()
        || pattern.elems.len() != 4
        || !matches!(children.init.as_ref(), Some(init) if init.diverge.is_none() && matches!(init.expr.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("children")))
    {
        return Err("invalid candidate children".into());
    }
    let mut env = constants.clone();
    for (index, pattern) in pattern.elems.iter().enumerate() {
        let Pat::Ident(id) = pattern else {
            return Err("unsupported candidate child name".into());
        };
        if !id.attrs.is_empty()
            || id.by_ref.is_some()
            || id.mutability.is_some()
            || id.subpat.is_some()
            || ["joined_tile", "children", "scalar_h1"].contains(&id.ident.to_string().as_str())
            || env
                .insert(
                    id.ident.to_string(),
                    Value::Word(format!("(children ! {index})")),
                )
                .is_some()
        {
            return Err("ambiguous candidate child binding".into());
        }
    }
    let Stmt::Expr(Expr::Array(calls), None) = &step.block.stmts[1] else {
        return Err("unsupported candidate step result".into());
    };
    if !calls.attrs.is_empty() || calls.elems.len() != 4 {
        return Err("invalid candidate step result".into());
    }
    let mut rows = Vec::new();
    for entry in &calls.elems {
        let Expr::Call(call) = entry else {
            return Err("candidate tile call required".into());
        };
        if !call.attrs.is_empty()
            || call.args.len() != 4
            || !matches!(call.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("joined_tile"))
        {
            return Err("unsupported candidate tile call".into());
        }
        let values = call
            .args
            .iter()
            .map(|e| expression(e, &env).map(|v| word(&v)))
            .collect::<Result<Vec<_>, _>>()?;
        rows.push(format!("[{}]", values.join(", ")));
    }
    let tile = function(&file, "joined_tile")?;
    let tile_sig: syn::Signature = syn::parse_quote!(fn joined_tile(tile: u64, horizontal: u64, vertical: u64, diagonal: u64) -> u64);
    if tokens(&tile.sig) != tokens(&tile_sig)
        || !matches!(tile.vis, syn::Visibility::Inherited)
        || tile.block.stmts.len() != 5
    {
        return Err("unsupported candidate tile signature or body".into());
    }
    let Stmt::Local(h1) = &tile.block.stmts[0] else {
        return Err("missing candidate h1".into());
    };
    let (h1_name, h1_expr) = local_ident(h1)?;
    if h1_name != "h1"
        || !matches!(h1_expr, Expr::Call(c) if c.attrs.is_empty() && c.args.len() == 1 && matches!(c.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("scalar_h1")) && matches!(&c.args[0], Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("tile")))
    {
        return Err("unsupported candidate h1 binding".into());
    }
    let Stmt::Local(planes) = &tile.block.stmts[1] else {
        return Err("missing candidate planes".into());
    };
    if !planes.attrs.is_empty()
        || !matches!(&planes.pat, Pat::Slice(p) if p.attrs.is_empty() && p.elems.len() == 3)
        || !matches!(&planes.init, Some(init) if init.diverge.is_none() && matches!(init.expr.as_ref(), Expr::Field(field) if field.attrs.is_empty() && matches!(&field.member, syn::Member::Named(n) if n == "counts") && matches!(field.base.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("h1"))))
    {
        return Err("unsupported candidate planes".into());
    }
    let Pat::Slice(plane_pattern) = &planes.pat else {
        return Err("unsupported candidate planes".into());
    };
    let mut plane_names = std::collections::BTreeSet::new();
    for element in &plane_pattern.elems {
        let Pat::Ident(id) = element else {
            return Err("unsupported candidate plane binding".into());
        };
        let name = id.ident.to_string();
        if !id.attrs.is_empty()
            || id.by_ref.is_some()
            || id.mutability.is_none()
            || id.subpat.is_some()
            || [
                "tile",
                "horizontal",
                "vertical",
                "diagonal",
                "h1",
                "neighbors",
                "COL0",
                "COL7",
                "BORDER",
            ]
            .contains(&name.as_str())
            || !plane_names.insert(name)
        {
            return Err("ambiguous candidate plane binding".into());
        }
    }
    let Stmt::Local(neighbors) = &tile.block.stmts[2] else {
        return Err("missing candidate neighbor list".into());
    };
    let (neighbors_name, neighbors_expr) = local_ident(neighbors)?;
    if neighbors_name != "neighbors" {
        return Err("unsupported candidate neighbor binding".into());
    }
    let Expr::Array(neighbors) = neighbors_expr else {
        return Err("unsupported candidate neighbors".into());
    };
    if !neighbors.attrs.is_empty() || neighbors.elems.len() != 7 {
        return Err("candidate needs seven neighbors".into());
    }
    let mut env = constants;
    for (source, target) in [
        ("horizontal", "horizontal"),
        ("vertical", "vertical"),
        ("diagonal", "diagonal"),
    ] {
        env.insert(source.into(), Value::Word(target.into()));
    }
    let neighbors = neighbors
        .elems
        .iter()
        .map(|e| expression(e, &env).map(|v| word(&v)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!(
        concat!(
            "definition rust_candidate_wiring :: \"64 word list \\<Rightarrow> 64 word list list\" where\n",
            "  \"rust_candidate_wiring children = [{}]\"\n\n",
            "definition rust_candidate_neighbors :: \"64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word list\" where\n",
            "  \"rust_candidate_neighbors horizontal vertical diagonal = [{}]\"\n"
        ),
        rows.join(", "),
        neighbors.join(", ")
    ))
}
