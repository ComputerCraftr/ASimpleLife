//! Bounded source import of the ordered separator's centered crop suffix.

use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Lit, Pat, Stmt, UnOp};

#[derive(Clone)]
pub(super) enum Value {
    Number(u64),
    Word(String),
    Children,
}

fn path(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Path(p)
            if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() =>
        {
            Some(p.path.get_ident()?.to_string())
        }
        _ => None,
    }
}

fn number(value: Value) -> Result<u64, String> {
    match value {
        Value::Number(n) => Ok(n),
        _ => Err("constant index required".into()),
    }
}

pub(super) fn word(value: Value) -> Result<String, String> {
    match value {
        Value::Word(term) => Ok(term),
        Value::Number(n) => Ok(format!("({n} :: 64 word)")),
        _ => Err("word expression required".into()),
    }
}

fn expression(expr: &Expr, env: &BTreeMap<String, (Value, bool)>) -> Result<Value, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Path(_) | Expr::Lit(_) => Ok(vec![]),
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Unary(u) if u.attrs.is_empty() => Ok(vec![&u.expr]),
            Expr::Index(i) if i.attrs.is_empty() => Ok(vec![&i.expr, &i.index]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            _ => Err("unsupported crop expression".into()),
        },
        |expr, args| match expr {
            Expr::Path(_) => env
                .get(&path(expr).ok_or("unsupported crop path")?)
                .map(|(v, _)| v.clone())
                .ok_or("unknown crop binding".into()),
            Expr::Lit(lit) if lit.attrs.is_empty() => {
                let Lit::Int(value) = &lit.lit else {
                    return Err("integer required".into());
                };
                let n = value.base10_parse::<u64>().map_err(|e| e.to_string())?;
                match value.suffix() {
                    "" if n <= 2_147_483_647 => Ok(Value::Number(n)),
                    "u64" => Ok(Value::Word(format!("({n} :: 64 word)"))),
                    _ => Err("unsupported crop literal".into()),
                }
            }
            Expr::Paren(_) => args.into_iter().next().ok_or("missing crop operand".into()),
            Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, UnOp::Not(_)) => {
                Ok(Value::Word(format!("(NOT {})", word(args[0].clone())?)))
            }
            Expr::Index(i) if i.attrs.is_empty() => {
                if !matches!(args[0].clone(), Value::Children) {
                    return Err("unsupported crop array".into());
                }
                let n = number(args[1].clone())?;
                if n >= 4 {
                    return Err("crop child index out of range".into());
                }
                Ok(Value::Word(format!("c{n}")))
            }
            Expr::Binary(b) if b.attrs.is_empty() => {
                let left = args[0].clone();
                let right = args[1].clone();
                match b.op {
                    BinOp::Add(_) | BinOp::Mul(_) | BinOp::Div(_) | BinOp::Rem(_) => {
                        let (a, bval) = (number(left)?, number(right)?);
                        let result = match b.op {
                            BinOp::Add(_) => a.checked_add(bval),
                            BinOp::Mul(_) => a.checked_mul(bval),
                            BinOp::Div(_) => a.checked_div(bval),
                            _ => a.checked_rem(bval),
                        }
                        .ok_or("invalid index arithmetic")?;
                        if result > 2_147_483_647 {
                            return Err("crop index overflow".into());
                        }
                        Ok(Value::Number(result))
                    }
                    BinOp::Shl(_) | BinOp::Shr(_) => {
                        let n = number(right)?;
                        if n >= 64 {
                            return Err("crop shift out of range".into());
                        }
                        let op = if matches!(b.op, BinOp::Shl(_)) {
                            "push_bit"
                        } else {
                            "drop_bit"
                        };
                        Ok(Value::Word(format!("({op} {n} {})", word(left)?)))
                    }
                    BinOp::BitAnd(_) | BinOp::BitOr(_) | BinOp::BitXor(_) => {
                        if matches!((&left, &right), (Value::Number(_), Value::Number(_))) {
                            return Err("untyped crop bit operation".into());
                        }
                        let op = match b.op {
                            BinOp::BitAnd(_) => "AND",
                            BinOp::BitOr(_) => "OR",
                            _ => "XOR",
                        };
                        Ok(Value::Word(format!(
                            "({} {op} {})",
                            word(left)?,
                            word(right)?
                        )))
                    }
                    _ => Err("unsupported crop operator".into()),
                }
            }
            _ => Err("unsupported crop expression".into()),
        },
    )
}

pub(super) fn binding(pat: &Pat) -> Result<(String, bool), String> {
    match pat {
        Pat::Ident(p) if p.attrs.is_empty() && p.by_ref.is_none() && p.subpat.is_none() => {
            Ok((p.ident.to_string(), p.mutability.is_some()))
        }
        _ => Err("unsupported crop binding".into()),
    }
}

pub(super) fn statement(
    stmt: &Stmt,
    env: &mut BTreeMap<String, (Value, bool)>,
) -> Result<(), String> {
    match stmt {
        Stmt::Local(local) if local.attrs.is_empty() => {
            let (name, mutable) = binding(&local.pat)?;
            if env.contains_key(&name) {
                return Err("shadowed crop binding".into());
            }
            let init = local.init.as_ref().ok_or("crop initializer required")?;
            if init.diverge.is_some() {
                return Err("unsupported crop initializer".into());
            }
            let value = expression(&init.expr, env)?;
            env.insert(name, (value, mutable));
            Ok(())
        }
        Stmt::Expr(Expr::Binary(b), Some(_))
            if b.attrs.is_empty() && matches!(b.op, BinOp::BitOrAssign(_)) =>
        {
            let name = path(&b.left).ok_or("unsupported crop assignment")?;
            let (old, mutable) = env.get(&name).ok_or("unknown crop target")?;
            if !mutable {
                return Err("immutable crop target".into());
            }
            let value = format!(
                "({} OR {})",
                word(old.clone())?,
                word(expression(&b.right, env)?)?
            );
            env.insert(name, (Value::Word(value), true));
            Ok(())
        }
        _ => Err("unsupported crop statement".into()),
    }
}

pub fn translate(source: &str) -> Result<String, String> {
    translate_for(source, false)
}

pub(super) fn translate_candidate(source: &str) -> Result<String, String> {
    translate_for(source, true)
}

fn translate_for(source: &str, candidate: bool) -> Result<String, String> {
    if source.len() > 1_000_000 {
        return Err("separator source too large".into());
    }
    // Validate the surrounding module namespace and supported scalar donor.
    if candidate {
        super::candidate_geometry::translate(source)?;
    } else {
        super::separator::translate(source)?;
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("unsupported file attribute".into());
    }
    let name = if candidate {
        "separator_center_16_candidate"
    } else {
        "separator_center_16"
    };
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let function = functions.next().ok_or("crop donor missing")?;
    if functions.next().is_some() || function.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("ambiguous crop donor".into());
    }
    super::separator::check_scope(&function.block)?;
    let sig = &function.sig;
    if sig.constness.is_some()
        || sig.asyncness.is_some()
        || !matches!(sig.safety, syn::Safety::Default)
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || sig.inputs.len() != 2
    {
        return Err("unsupported crop signature".into());
    }
    let mut args = sig.inputs.iter();
    let Some(syn::FnArg::Typed(children)) = args.next() else {
        return Err("missing crop children".into());
    };
    let Some(syn::FnArg::Typed(ticks)) = args.next() else {
        return Err("missing crop ticks".into());
    };
    if !children.attrs.is_empty()
        || !ticks.attrs.is_empty()
        || !matches!(&*children.pat, Pat::Ident(p) if p.ident == "children" && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_some() && p.subpat.is_none())
        || !matches!(&*ticks.pat, Pat::Ident(p) if p.ident == "ticks" && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none())
        || !matches!(&*children.ty, syn::Type::Array(a) if matches!(&*a.elem, syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("u64"))
            && matches!(&a.len, Expr::Lit(e) if matches!(&e.lit, Lit::Int(n) if n.base10_parse::<u8>().ok() == Some(4))))
        || !matches!(&*ticks.ty, syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("u8"))
        || !matches!(&sig.output, syn::ReturnType::Type(_, ty) if matches!(&**ty, syn::Type::Path(p) if p.qself.is_none() && p.path.segments.len() == 1 && p.path.segments[0].ident == "Option" && matches!(&p.path.segments[0].arguments, syn::PathArguments::AngleBracketed(a) if a.args.len() == 1 && matches!(a.args.first(), Some(syn::GenericArgument::Type(syn::Type::Path(t))) if t.qself.is_none() && t.path.is_ident("u64")))))
    {
        return Err("crop input or result type mismatch".into());
    }
    let statements = &function.block.stmts;
    let mut starts = statements.iter().enumerate().filter_map(|(i, s)| match s {
        Stmt::Local(local) if matches!(&local.pat, Pat::Ident(p) if p.ident == "center") => Some(i),
        _ => None,
    });
    let start = starts.next().ok_or("crop initializer missing")?;
    if starts.next().is_some() || start + 3 != statements.len() {
        return Err("unsupported crop suffix".into());
    }
    let Stmt::Expr(Expr::ForLoop(crop_loop), _) = &statements[start + 1] else {
        return Err("crop loop required".into());
    };
    if !crop_loop.attrs.is_empty()
        || crop_loop.label.is_some()
        || !matches!(&*crop_loop.expr, Expr::Range(r) if r.attrs.is_empty() && matches!(r.limits, syn::RangeLimits::HalfOpen(_))
            && matches!(r.start.as_deref(), Some(Expr::Lit(e)) if e.attrs.is_empty() && matches!(&e.lit, Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(0)))
            && matches!(r.end.as_deref(), Some(Expr::Lit(e)) if e.attrs.is_empty() && matches!(&e.lit, Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(8))))
    {
        return Err("unsupported crop loop bounds".into());
    }
    let (loop_name, loop_mutable) = binding(&crop_loop.pat)?;
    if loop_mutable || loop_name == "children" || loop_name == "center" {
        return Err("unsupported crop loop variable".into());
    }
    let mut env = BTreeMap::from([("children".to_string(), (Value::Children, true))]);
    statement(&statements[start], &mut env)?;
    if !matches!(env.get("center"), Some((Value::Word(_), true))) {
        return Err("mutable word crop required".into());
    }
    for y in 0..8 {
        let previous: Vec<String> = env.keys().cloned().collect();
        env.insert(loop_name.clone(), (Value::Number(y), false));
        for inner in &crop_loop.body.stmts {
            statement(inner, &mut env)?;
        }
        env.retain(|name, _| previous.contains(name));
    }
    let Stmt::Expr(Expr::Call(call), None) = &statements[start + 2] else {
        return Err("crop return required".into());
    };
    if !call.attrs.is_empty()
        || !matches!(&*call.func, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("Some"))
        || call.args.len() != 1
        || !matches!(call.args.first(), Some(e) if path(e).as_deref() == Some("center"))
    {
        return Err("unsupported crop return".into());
    }
    let term = word(env.get("center").ok_or("crop output missing")?.0.clone())?;
    let name = if candidate {
        "rust_candidate_crop"
    } else {
        "rust_separator_crop"
    };
    Ok(format!(
        "definition {name} :: \"64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word\" where\n  \"{name} c0 c1 c2 c3 = {term}\"\n"
    ))
}
