//! Bounded symbolic import of the checked-out scalar packed-parent functions.

use std::collections::BTreeMap;
use syn::{BinOp, Expr, FnArg, Item, ItemFn, Lit, Pat, ReturnType, Stmt, Type};

#[derive(Clone)]
enum Value {
    Number(u64),
    Word { bits: u8, term: String },
    Children,
    Signature(String),
}

fn ident(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Path(path)
            if path.attrs.is_empty()
                && path.qself.is_none()
                && path.path.leading_colon.is_none()
                && path.path.segments.len() == 1 =>
        {
            let segment = path.path.segments.first()?;
            matches!(segment.arguments, syn::PathArguments::None).then(|| segment.ident.to_string())
        }
        _ => None,
    }
}

fn local_name(pat: &Pat) -> Result<(String, bool), String> {
    match pat {
        Pat::Ident(p) if p.attrs.is_empty() && p.by_ref.is_none() && p.subpat.is_none() => {
            Ok((p.ident.to_string(), p.mutability.is_some()))
        }
        _ => Err("unsupported parent binding".into()),
    }
}

fn integer(expr: &syn::ExprLit) -> Result<Value, String> {
    if !expr.attrs.is_empty() {
        return Err("literal attributes unsupported".into());
    }
    let Lit::Int(n) = &expr.lit else {
        return Err("integer required".into());
    };
    let value = n.base10_parse::<u64>().map_err(|e| e.to_string())?;
    match n.suffix() {
        "" if value <= 2_147_483_647 => Ok(Value::Number(value)),
        "u16" if value <= u64::from(u16::MAX) => Ok(Value::Word {
            bits: 16,
            term: format!("({value} :: 16 word)"),
        }),
        "u64" => Ok(Value::Word {
            bits: 64,
            term: format!("({value} :: 64 word)"),
        }),
        _ => Err("unsupported or out-of-range literal".into()),
    }
}

fn word(value: Value, bits: u8) -> Result<String, String> {
    match value {
        Value::Word { bits: actual, term } if actual == bits => Ok(term),
        Value::Number(n) if bits == 64 || (bits == 16 && n <= u64::from(u16::MAX)) => {
            Ok(format!("({n} :: {bits} word)"))
        }
        _ => Err("word type mismatch".into()),
    }
}

fn number(value: Value) -> Result<u64, String> {
    match value {
        Value::Number(n) => Ok(n),
        _ => Err("constant integer required".into()),
    }
}

fn path_is(path: &syn::Path, parts: &[&str]) -> bool {
    path.leading_colon.is_none()
        && path.segments.len() == parts.len()
        && path
            .segments
            .iter()
            .zip(parts)
            .all(|(s, p)| s.ident == *p && matches!(s.arguments, syn::PathArguments::None))
}

fn expression(expr: &Expr, env: &BTreeMap<String, (Value, bool)>) -> Result<Value, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Path(_) | Expr::Lit(_) => Ok(vec![]),
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Index(i) if i.attrs.is_empty() => Ok(vec![&i.expr, &i.index]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Cast(c) if c.attrs.is_empty() => Ok(vec![&c.expr]),
            Expr::Call(c) if c.attrs.is_empty() && c.args.len() == 1 => {
                Ok(vec![c.args.first().ok_or("missing argument")?])
            }
            Expr::Field(f) if f.attrs.is_empty() => Ok(vec![&f.base]),
            _ => Err("unsupported parent expression".into()),
        },
        |expr, args| match expr {
            Expr::Path(_) => env
                .get(&ident(expr).ok_or("unsupported path")?)
                .map(|(v, _)| v.clone())
                .ok_or("unknown binding".into()),
            Expr::Lit(lit) => integer(lit),
            Expr::Paren(_) => args
                .into_iter()
                .next()
                .ok_or("missing parenthesized operand".into()),
            Expr::Index(index) if index.attrs.is_empty() => {
                if !matches!(args[0].clone(), Value::Children) {
                    return Err("unsupported indexed value".into());
                }
                let i = number(args[1].clone())?;
                if i >= 4 {
                    return Err("child index out of bounds".into());
                }
                Ok(Value::Word {
                    bits: 16,
                    term: format!("c{i}"),
                })
            }
            Expr::Binary(binary) if binary.attrs.is_empty() => {
                let left = args[0].clone();
                let right = args[1].clone();
                match binary.op {
                    BinOp::Add(_) | BinOp::Mul(_) => {
                        let (a, b) = (number(left)?, number(right)?);
                        let n = match binary.op {
                            BinOp::Add(_) => a.checked_add(b),
                            _ => a.checked_mul(b),
                        }
                        .ok_or("constant overflow")?;
                        // The donor's unsuffixed loop arithmetic fits Rust's default i32 type.
                        if n > 2_147_483_647 {
                            return Err("index arithmetic overflow".into());
                        }
                        Ok(Value::Number(n))
                    }
                    BinOp::Shl(_) | BinOp::Shr(_) => {
                        let n = number(right)?;
                        let Value::Word { bits, term } = left else {
                            return Err("shifted value must be typed".into());
                        };
                        if n >= u64::from(bits) {
                            return Err("shift out of range".into());
                        }
                        let op = if matches!(binary.op, BinOp::Shl(_)) {
                            "push_bit"
                        } else {
                            "drop_bit"
                        };
                        Ok(Value::Word {
                            bits,
                            term: format!("({op} {n} {term})"),
                        })
                    }
                    BinOp::BitAnd(_) | BinOp::BitOr(_) | BinOp::BitXor(_) => {
                        let bits = match (&left, &right) {
                            (Value::Word { bits, .. }, _) | (_, Value::Word { bits, .. }) => *bits,
                            _ => return Err("untyped bit expression".into()),
                        };
                        let (a, b) = (word(left, bits)?, word(right, bits)?);
                        let op = match binary.op {
                            BinOp::BitAnd(_) => "AND",
                            BinOp::BitOr(_) => "OR",
                            _ => "XOR",
                        };
                        Ok(Value::Word {
                            bits,
                            term: format!("({a} {op} {b})"),
                        })
                    }
                    _ => Err("unsupported parent binary operator".into()),
                }
            }
            Expr::Cast(cast)
                if cast.attrs.is_empty()
                    && matches!(&*cast.ty, Type::Path(t) if t.qself.is_none() && t.path.is_ident("u16")) =>
            {
                let Value::Word { bits: 64, term } = args[0].clone() else {
                    return Err("unsupported cast".into());
                };
                Ok(Value::Word {
                    bits: 16,
                    term: format!("(ucast {term} :: 16 word)"),
                })
            }
            Expr::Call(call) if call.attrs.is_empty() && call.args.len() == 1 => {
                let Expr::Path(function) = &*call.func else {
                    return Err("unsupported call".into());
                };
                if !function.attrs.is_empty() || function.qself.is_some() {
                    return Err("unsupported function path".into());
                }
                let argument = args[0].clone();
                if path_is(&function.path, &["u64", "from"]) {
                    let term = word(argument, 16)?;
                    Ok(Value::Word {
                        bits: 64,
                        term: format!("(ucast {term} :: 64 word)"),
                    })
                } else if path_is(&function.path, &["packed_parent_tile"])
                    && matches!(argument, Value::Children)
                {
                    Ok(Value::Word {
                        bits: 64,
                        term: "(rust_parent_tile c0 c1 c2 c3)".into(),
                    })
                } else if path_is(
                    &function.path,
                    &["crate", "hashlife", "kernels", "scalar_h1"],
                ) {
                    Ok(Value::Signature(format!(
                        "(rust_scalar_h1 {})",
                        word(argument, 64)?
                    )))
                } else if path_is(&function.path, &["packed_parent_h1_observation"])
                    && matches!(argument, Value::Children)
                {
                    Ok(Value::Signature(
                        "(rust_parent_observation c0 c1 c2 c3)".into(),
                    ))
                } else {
                    Err("unsupported parent call".into())
                }
            }
            Expr::Field(field)
                if field.attrs.is_empty()
                    && matches!(&field.member, syn::Member::Named(n) if n == "interior") =>
            {
                let Value::Signature(term) = args[0].clone() else {
                    return Err("field on non-signature".into());
                };
                Ok(Value::Word {
                    bits: 64,
                    term: format!("(snd (snd {term}))"),
                })
            }
            _ => Err("unsupported parent expression".into()),
        },
    )
}

fn statement(stmt: &Stmt, env: &mut BTreeMap<String, (Value, bool)>) -> Result<(), String> {
    match stmt {
        Stmt::Local(local) if local.attrs.is_empty() => {
            let (name, mutable) = local_name(&local.pat)?;
            let init = local.init.as_ref().ok_or("initializer required")?;
            if init.diverge.is_some() || env.contains_key(&name) {
                return Err("unsupported local".into());
            }
            let value = expression(&init.expr, env)?;
            env.insert(name, (value, mutable));
            Ok(())
        }
        Stmt::Expr(Expr::Binary(binary), Some(_))
            if binary.attrs.is_empty() && matches!(binary.op, BinOp::BitOrAssign(_)) =>
        {
            let name = ident(&binary.left).ok_or("assignment target required")?;
            let (old, mutable) = env.get(&name).ok_or("unknown assignment")?;
            if !mutable {
                return Err("immutable assignment".into());
            }
            let Value::Word { bits, .. } = old else {
                return Err("word assignment required".into());
            };
            let bits = *bits;
            let left = word(old.clone(), bits)?;
            let right = word(expression(&binary.right, env)?, bits)?;
            env.insert(
                name,
                (
                    Value::Word {
                        bits,
                        term: format!("({left} OR {right})"),
                    },
                    true,
                ),
            );
            Ok(())
        }
        _ => Err("unsupported parent statement".into()),
    }
}

fn parse_function<'a>(items: &'a [Item], name: &str) -> Result<&'a ItemFn, String> {
    let mut matches = items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = matches.next().ok_or("parent donor missing")?;
    if matches.next().is_some() {
        return Err("duplicate parent donor".into());
    }
    let sig = &f.sig;
    if f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || sig.constness.is_some()
        || sig.asyncness.is_some()
        || !matches!(sig.safety, syn::Safety::Default)
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || sig.inputs.len() != 1
    {
        return Err("unsupported parent signature".into());
    }
    let Some(FnArg::Typed(arg)) = sig.inputs.first() else {
        return Err("missing parent argument".into());
    };
    if !arg.attrs.is_empty()
        || !matches!(&*arg.ty, Type::Array(a) if matches!(&*a.elem, Type::Path(p) if p.qself.is_none() && p.path.is_ident("u16")) && matches!(&a.len, Expr::Lit(n) if matches!(&n.lit, Lit::Int(i) if i.base10_parse::<u8>().ok() == Some(4))))
    {
        return Err("parent children must be [u16; 4]".into());
    }
    Ok(f)
}

fn lower(f: &ItemFn, expected: &str) -> Result<Value, String> {
    let Some(FnArg::Typed(arg)) = f.sig.inputs.first() else {
        return Err("missing argument".into());
    };
    let (name, mutable) = local_name(&arg.pat)?;
    if mutable {
        return Err("mutable parent argument".into());
    }
    let mut env = BTreeMap::from([(name, (Value::Children, false))]);
    let (last, initial) = f.block.stmts.split_last().ok_or("empty parent function")?;
    for stmt in initial {
        if let Stmt::Expr(Expr::ForLoop(loop_expr), _) = stmt {
            if !loop_expr.attrs.is_empty() || loop_expr.label.is_some() {
                return Err("unsupported loop".into());
            }
            let (name, mutable) = local_name(&loop_expr.pat)?;
            if mutable || env.contains_key(&name) {
                return Err("unsupported loop binding".into());
            }
            let Expr::Range(range) = &*loop_expr.expr else {
                return Err("fixed range required".into());
            };
            if !range.attrs.is_empty() || !matches!(range.limits, syn::RangeLimits::HalfOpen(_)) {
                return Err("unsupported range".into());
            }
            let start = number(expression(
                range.start.as_deref().ok_or("range start")?,
                &env,
            )?)?;
            let end = number(expression(range.end.as_deref().ok_or("range end")?, &env)?)?;
            if start > end || end > 64 {
                return Err("parent loop bound unsupported".into());
            }
            for index in start..end {
                let previous: Vec<String> = env.keys().cloned().collect();
                env.insert(name.clone(), (Value::Number(index), false));
                for inner in &loop_expr.body.stmts {
                    statement(inner, &mut env)?;
                }
                env.retain(|key, _| previous.contains(key));
            }
        } else {
            statement(stmt, &mut env)?;
        }
    }
    let Stmt::Expr(result, None) = last else {
        return Err("parent tail expression required".into());
    };
    let value = expression(result, &env)?;
    match (expected, &f.sig.output, &value) {
        ("u64", ReturnType::Type(_, ty), Value::Word { bits: 64, .. }) if matches!(&**ty, Type::Path(p) if p.path.is_ident("u64")) => {
            Ok(value)
        }
        ("u16", ReturnType::Type(_, ty), Value::Word { bits: 16, .. }) if matches!(&**ty, Type::Path(p) if p.path.is_ident("u16")) => {
            Ok(value)
        }
        ("signature", ReturnType::Type(_, ty), Value::Signature(_)) if matches!(&**ty, Type::Path(p) if path_is(&p.path, &["crate", "hashlife", "kernels", "H1Signature"])) => {
            Ok(value)
        }
        _ => Err("parent result type mismatch".into()),
    }
}

pub fn translate(source: &str) -> Result<String, String> {
    if source.len() > 1_000_000 {
        return Err("parent source too large".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("unsupported file attribute".into());
    }
    for item in &file.items {
        match item {
            Item::Use(u)
                if u.attrs.is_empty()
                    && u.leading_colon.is_none()
                    && matches!(&u.tree, syn::UseTree::Path(p) if p.ident == "super" && matches!(&*p.tree, syn::UseTree::Glob(_))) =>
                {}
            Item::Use(_)
            | Item::ExternCrate(_)
            | Item::Macro(_)
            | Item::ForeignMod(_)
            | Item::Verbatim(_) => return Err("unsupported parent namespace".into()),
            Item::Type(t) if t.ident == "u16" || t.ident == "u64" => {
                return Err("shadowed primitive".into());
            }
            Item::Struct(t) if t.ident == "u16" || t.ident == "u64" => {
                return Err("shadowed primitive".into());
            }
            Item::Enum(t) if t.ident == "u16" || t.ident == "u64" => {
                return Err("shadowed primitive".into());
            }
            Item::Union(t) if t.ident == "u16" || t.ident == "u64" => {
                return Err("shadowed primitive".into());
            }
            Item::Trait(t) if t.ident == "u16" || t.ident == "u64" => {
                return Err("shadowed primitive".into());
            }
            Item::TraitAlias(t) if t.ident == "u16" || t.ident == "u64" => {
                return Err("shadowed primitive".into());
            }
            Item::Mod(t) if t.ident == "u16" || t.ident == "u64" => {
                return Err("shadowed primitive".into());
            }
            _ => (),
        }
    }
    let tile = lower(parse_function(&file.items, "packed_parent_tile")?, "u64")?;
    let observation = lower(
        parse_function(&file.items, "packed_parent_h1_observation")?,
        "signature",
    )?;
    let crop = lower(parse_function(&file.items, "packed_parent_h1")?, "u16")?;
    let Value::Word { term: tile, .. } = tile else {
        return Err("tile result".into());
    };
    let Value::Signature(observation) = observation else {
        return Err("observation result".into());
    };
    let Value::Word { term: crop, .. } = crop else {
        return Err("crop result".into());
    };
    Ok(format!(
        "definition rust_parent_tile :: \"16 word \\<Rightarrow> 16 word \\<Rightarrow> 16 word \\<Rightarrow> 16 word \\<Rightarrow> 64 word\" where\n  \"rust_parent_tile c0 c1 c2 c3 = {tile}\"\n\ndefinition rust_parent_observation :: \"16 word \\<Rightarrow> 16 word \\<Rightarrow> 16 word \\<Rightarrow> 16 word \\<Rightarrow> 64 word \\<times> (64 word \\<times> 64 word \\<times> 64 word) \\<times> 64 word\" where\n  \"rust_parent_observation c0 c1 c2 c3 = {observation}\"\n\ndefinition rust_parent :: \"16 word \\<Rightarrow> 16 word \\<Rightarrow> 16 word \\<Rightarrow> 16 word \\<Rightarrow> 16 word\" where\n  \"rust_parent c0 c1 c2 c3 = {crop}\"\n"
    ))
}
