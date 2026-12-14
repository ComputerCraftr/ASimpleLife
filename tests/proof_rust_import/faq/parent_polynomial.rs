//! Typed, bounded lane lowering for the actual parent polynomial kernels.
use std::collections::BTreeMap;
use syn::{BinOp, Expr, FnArg, Item, Pat, Stmt};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Index,
    Value,
    Matrix,
    Jets,
    Literal,
}
#[derive(Clone)]
struct Term {
    kind: Kind,
    hol: String,
    lo: u64,
    hi: u64,
}
type Bindings = BTreeMap<String, Term>;

fn binding(pat: &Pat) -> Result<String, String> {
    match pat {
        Pat::Ident(p)
            if p.attrs.is_empty()
                && p.by_ref.is_none()
                && p.mutability.is_none()
                && p.subpat.is_none() =>
        {
            Ok(p.ident.to_string())
        }
        _ => Err("unsupported polynomial binding".into()),
    }
}
fn bind(env: &mut Bindings, name: String, term: Term) -> Result<(), String> {
    if env.insert(name, term).is_some() {
        return Err("ambiguous polynomial binding".into());
    }
    Ok(())
}

fn lower(expr: &Expr, env: &Bindings) -> Result<Term, String> {
    super::lower_expression::<Term>(
        expr,
        |e| {
            Ok(match e {
                Expr::Paren(p) if p.attrs.is_empty() => vec![p.expr.as_ref()],
                Expr::Binary(b) if b.attrs.is_empty() => vec![b.left.as_ref(), b.right.as_ref()],
                Expr::Index(i) if i.attrs.is_empty() => vec![i.expr.as_ref(), i.index.as_ref()],
                Expr::Path(_) | Expr::Lit(_) => vec![],
                _ => return Err("unsupported polynomial expression".into()),
            })
        },
        |e, args| match e {
            Expr::Paren(_) => Ok(args[0].clone()),
            Expr::Path(p)
                if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() =>
            {
                let name = p.path.get_ident().ok_or("polynomial path")?.to_string();
                env.get(&name)
                    .cloned()
                    .ok_or_else(|| "unbound polynomial name".into())
            }
            Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => {
                    let value = n.base10_parse::<u64>().map_err(|e| e.to_string())?;
                    Ok(Term {
                        kind: Kind::Literal,
                        hol: value.to_string(),
                        lo: value,
                        hi: value,
                    })
                }
                _ => Err("unsupported polynomial literal".into()),
            },
            Expr::Index(_) => {
                if !matches!(args[1].kind, Kind::Index | Kind::Literal) {
                    return Err("non-usize polynomial index".into());
                }
                let (kind, len) = match args[0].kind {
                    Kind::Matrix => (Kind::Value, 4),
                    Kind::Jets => (Kind::Matrix, 3),
                    _ => return Err("indexing non-array".into()),
                };
                if args[1].hi >= len {
                    return Err("polynomial index may exceed array".into());
                }
                Ok(Term {
                    kind,
                    hol: format!("({} ! {})", args[0].hol, args[1].hol),
                    lo: 0,
                    hi: 65536,
                })
            }
            Expr::Binary(b) => {
                let kind =
                    match (args[0].kind, args[1].kind) {
                        (Kind::Index, Kind::Index | Kind::Literal)
                        | (Kind::Literal, Kind::Index) => Kind::Index,
                        (Kind::Value, Kind::Value | Kind::Literal)
                        | (Kind::Literal, Kind::Value) => Kind::Value,
                        (Kind::Literal, Kind::Literal) => Kind::Literal,
                        _ => return Err("mixed polynomial arithmetic".into()),
                    };
                let op = match b.op {
                    BinOp::Add(_) => "+",
                    BinOp::Mul(_) => "*",
                    BinOp::Rem(_) => "mod",
                    BinOp::BitAnd(_) => "AND",
                    _ => return Err("unsupported polynomial operator".into()),
                };
                if matches!(b.op, BinOp::BitAnd(_)) && kind != Kind::Index {
                    return Err("non-index bit operation".into());
                }
                if matches!(b.op, BinOp::Rem(_)) && kind != Kind::Value {
                    return Err("non-value remainder".into());
                }
                let (lo, hi) = match b.op {
                    BinOp::Add(_) => (
                        args[0].lo.checked_add(args[1].lo),
                        args[0].hi.checked_add(args[1].hi),
                    ),
                    BinOp::Mul(_) => (
                        args[0].lo.checked_mul(args[1].lo),
                        args[0].hi.checked_mul(args[1].hi),
                    ),
                    BinOp::BitAnd(_) => (Some(0), Some(args[0].hi.min(args[1].hi))),
                    BinOp::Rem(_) if args[1].lo == 65537 && args[1].hi == 65537 => {
                        (Some(0), Some(args[0].hi.min(65536)))
                    }
                    BinOp::Rem(_) => return Err("unsupported or zero polynomial divisor".into()),
                    _ => return Err("unsupported interval operation".into()),
                };
                Ok(Term {
                    kind,
                    hol: format!("({} {op} {})", args[0].hol, args[1].hol),
                    lo: lo.ok_or("polynomial lower overflow")?,
                    hi: hi.ok_or("polynomial upper overflow")?,
                })
            }
            _ => Err("unsupported polynomial value".into()),
        },
    )
}

fn donor<'a>(
    file: &'a syn::File,
    name: &str,
    types: &[&str],
) -> Result<(&'a syn::ItemFn, Vec<String>), String> {
    let mut fs = file.items.iter().filter_map(|x| match x {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("polynomial function missing")?;
    if fs.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig.constness.is_some()
        || f.sig.asyncness.is_some()
        || !matches!(f.sig.safety, syn::Safety::Default)
        || f.sig.abi.is_some()
        || f.sig.variadic.is_some()
        || !f.sig.generics.params.is_empty()
        || f.sig.generics.where_clause.is_some()
        || f.sig.inputs.len() != types.len()
    {
        return Err("unsupported polynomial signature".into());
    }
    let mut names = Vec::new();
    for (arg, expected) in f.sig.inputs.iter().zip(types) {
        let FnArg::Typed(arg) = arg else {
            return Err("polynomial receiver".into());
        };
        let expected_type: syn::Type =
            syn::parse_str(expected).map_err(|e| format!("type: {e}"))?;
        if !arg.attrs.is_empty() || *arg.ty != expected_type {
            return Err("polynomial argument type".into());
        }
        let name = binding(&arg.pat)?;
        if names.contains(&name) {
            return Err("duplicate polynomial argument".into());
        }
        names.push(name);
    }
    let out: syn::ReturnType = syn::parse_quote!(-> Matrix);
    if f.sig.output != out {
        return Err("polynomial result type".into());
    }
    Ok((f, names))
}

fn body<'a>(f: &'a syn::ItemFn, env: &mut Bindings) -> Result<&'a Expr, String> {
    let [Stmt::Expr(Expr::Call(call), None)] = f.block.stmts.as_slice() else {
        return Err("expected array constructor".into());
    };
    let expected: syn::Path = syn::parse_quote!(std::array::from_fn);
    if !call.attrs.is_empty()
        || call.args.len() != 1
        || !matches!(call.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path == expected)
    {
        return Err("unsupported array constructor".into());
    }
    let Expr::Closure(c) = &call.args[0] else {
        return Err("expected lane closure".into());
    };
    if !c.attrs.is_empty()
        || c.inputs.len() != 1
        || c.asyncness.is_some()
        || c.constness.is_some()
        || c.capture.is_some()
        || c.lifetimes.is_some()
        || !matches!(c.output, syn::ReturnType::Default)
    {
        return Err("unsupported lane closure".into());
    }
    bind(
        env,
        binding(&c.inputs[0])?,
        Term {
            kind: Kind::Index,
            hol: "i".into(),
            lo: 0,
            hi: 3,
        },
    )?;
    if let Expr::Block(block) = c.body.as_ref() {
        if !block.attrs.is_empty() || block.label.is_some() {
            return Err("unsupported lane block".into());
        }
        let Some((tail, prefix)) = block.block.stmts.split_last() else {
            return Err("empty lane block".into());
        };
        for stmt in prefix {
            let Stmt::Local(local) = stmt else {
                return Err("unsupported lane statement".into());
            };
            if !local.attrs.is_empty() {
                return Err("configured lane local".into());
            }
            let initial = local.init.as_ref().ok_or("uninitialized lane local")?;
            if initial.diverge.is_some() {
                return Err("divergent lane local".into());
            }
            let term = lower(&initial.expr, env)?;
            bind(env, binding(&local.pat)?, term)?;
        }
        let Stmt::Expr(expr, None) = tail else {
            return Err("missing lane output".into());
        };
        Ok(expr)
    } else {
        Ok(&c.body)
    }
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured polynomial source".into());
    }
    super::check_rust_namespace(&file, &["u64", "usize", "std"])?;
    let mut modulus = file.items.iter().filter_map(|item| match item {
        Item::Const(c) if c.ident == "P" => Some(c),
        _ => None,
    });
    let p = modulus.next().ok_or("missing polynomial modulus")?;
    let expected: syn::ItemConst = syn::parse_quote!(
        const P: u64 = 65_537;
    );
    if modulus.next().is_some() || *p != expected {
        return Err("unsupported polynomial modulus".into());
    }
    for (name, ty) in [
        ("Matrix", syn::parse_quote!([u64; 4])),
        ("Jets", syn::parse_quote!([Matrix; 3])),
    ] {
        let mut aliases = file.items.iter().filter_map(|item| match item {
            Item::Type(t) if t.ident == name => Some(t),
            _ => None,
        });
        let alias = aliases.next().ok_or("missing polynomial array alias")?;
        if aliases.next().is_some()
            || !alias.attrs.is_empty()
            || !matches!(alias.vis, syn::Visibility::Inherited)
            || !alias.generics.params.is_empty()
            || *alias.ty != ty
        {
            return Err("unsupported polynomial array alias".into());
        }
    }
    let (multiply, mul_names) = donor(&file, "multiply", &["Matrix", "Matrix"])?;
    let mut mul = Bindings::new();
    bind(
        &mut mul,
        mul_names[0].clone(),
        Term {
            kind: Kind::Matrix,
            hol: "a".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut mul,
        mul_names[1].clone(),
        Term {
            kind: Kind::Matrix,
            hol: "b".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut mul,
        "P".into(),
        Term {
            kind: Kind::Value,
            hol: "65537".into(),
            lo: 65537,
            hi: 65537,
        },
    )?;
    let mul_expr = body(multiply, &mut mul)?;
    let mul_result = lower(mul_expr, &mul)?;
    if mul_result.kind != Kind::Value {
        return Err("multiply lane type".into());
    }
    let (evaluate, eval_names) = donor(&file, "evaluate", &["&Jets", "u64"])?;
    let mut eval = Bindings::new();
    bind(
        &mut eval,
        eval_names[0].clone(),
        Term {
            kind: Kind::Jets,
            hol: "a".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut eval,
        eval_names[1].clone(),
        Term {
            kind: Kind::Value,
            hol: "z".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut eval,
        "P".into(),
        Term {
            kind: Kind::Value,
            hol: "65537".into(),
            lo: 65537,
            hi: 65537,
        },
    )?;
    let eval_expr = body(evaluate, &mut eval)?;
    let eval_result = lower(eval_expr, &eval)?;
    if eval_result.kind != Kind::Value {
        return Err("evaluate lane type".into());
    }
    Ok(format!(
        r#"definition rust_parent_poly_multiply :: "nat list \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_poly_multiply a b i = {}"
definition rust_parent_poly_evaluate :: "nat list list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_poly_evaluate a z i = {}"
"#,
        mul_result.hol, eval_result.hol
    ))
}
