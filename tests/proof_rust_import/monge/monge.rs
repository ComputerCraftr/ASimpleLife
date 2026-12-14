//! Source-directed lowering of the four-tick latent assignment index.
//! Also import the two-completion minimum and both inclusive winner flags.
use std::collections::BTreeMap;
use syn::{BinOp, Expr, FnArg, Item, Pat, ReturnType, Stmt, Type};

fn lower(expr: &Expr, names: &BTreeMap<String, usize>) -> Result<String, String> {
    super::lower_expression::<String>(
        expr,
        |expr| match expr {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Path(_) | Expr::Lit(_) => Ok(vec![]),
            _ => Err("unsupported lane expression".into()),
        },
        |expr, operands| match expr {
            Expr::Paren(_) => match operands.as_slice() {
                [inner] => Ok(inner.clone()),
                _ => Err("missing Monge lane group operand".into()),
            },
            Expr::Path(p)
                if p.attrs.is_empty()
                    && p.qself.is_none()
                    && p.path.leading_colon.is_none()
                    && p.path.segments.len() == 1
                    && matches!(p.path.segments[0].arguments, syn::PathArguments::None) =>
            {
                let index = names
                    .get(&p.path.segments[0].ident.to_string())
                    .ok_or("unbound lane name")?;
                Ok(format!("a{index}"))
            }
            Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() || n.suffix() == "usize" => {
                    let n = n.base10_parse::<u64>().map_err(|e| e.to_string())?;
                    Ok(format!("({n} :: 64 word)"))
                }
                _ => Err("unsupported lane literal".into()),
            },
            Expr::Binary(b) if b.attrs.is_empty() => {
                let op = match b.op {
                    BinOp::Add(_) => "+",
                    BinOp::Mul(_) => "*",
                    _ => return Err("unsupported lane operation".into()),
                };
                match operands.as_slice() {
                    [left, right] => Ok(format!("({left} {op} {right})")),
                    _ => Err("missing Monge lane binary operands".into()),
                }
            }
            _ => Err("unsupported lane expression".into()),
        },
    )
}

/// Only the research-enabled/test donor is accepted; arbitrary cfgs fail closed.
pub(super) fn experimental_cfg(attrs: &[syn::Attribute]) -> bool {
    let expected: syn::Attribute =
        syn::parse_quote!(#[cfg(any(test, feature = "experimental-future"))]);
    attrs == [expected]
}

fn parameters<'a>(
    file: &'a syn::File,
    name: &str,
    ty: &str,
    arity: usize,
) -> Result<(&'a syn::ItemFn, BTreeMap<String, usize>), String> {
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured source".into());
    }
    let functions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == name => Some(f),
            _ => None,
        })
        .collect();
    let [f] = functions.as_slice() else {
        return Err("ambiguous Monge function".into());
    };
    let s = &f.sig;
    if !experimental_cfg(&f.attrs)
        || s.constness.is_some()
        || s.asyncness.is_some()
        || !matches!(s.safety, syn::Safety::Default)
        || s.abi.is_some()
        || s.variadic.is_some()
        || !s.generics.params.is_empty()
        || s.generics.where_clause.is_some()
        || s.inputs.len() != arity
    {
        return Err("unsupported Monge signature".into());
    }
    let mut names = BTreeMap::new();
    for (index, arg) in s.inputs.iter().enumerate() {
        let FnArg::Typed(arg) = arg else {
            return Err("receiver".into());
        };
        let Pat::Ident(p) = arg.pat.as_ref() else {
            return Err("lane pattern".into());
        };
        if !arg.attrs.is_empty()
            || !p.attrs.is_empty()
            || p.by_ref.is_some()
            || p.mutability.is_some()
            || p.subpat.is_some()
            || !matches!(arg.ty.as_ref(), Type::Path(t) if t.qself.is_none() && t.path.is_ident(ty))
            || names.insert(p.ident.to_string(), index).is_some()
        {
            return Err("lane argument".into());
        }
    }
    Ok((f, names))
}

pub fn lane_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let (f, names) = parameters(&file, "lane", "usize", 3)?;
    let s = &f.sig;
    if !matches!(&s.output, ReturnType::Type(_, t) if matches!(t.as_ref(), Type::Path(p) if p.qself.is_none() && p.path.is_ident("usize")))
    {
        return Err("lane output".into());
    }
    let [Stmt::Expr(expr, None)] = f.block.stmts.as_slice() else {
        return Err("lane body".into());
    };
    Ok(format!(
        "definition rust_monge_lane :: \"64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word\" where\n  \"rust_monge_lane a0 a1 a2 = {}\"\n",
        lower(expr, &names)?
    ))
}

pub fn elimination_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let (f, names) = parameters(&file, "eliminate", "u16", 2)?;
    let ReturnType::Type(_, out) = &f.sig.output else {
        return Err("missing output".into());
    };
    let Type::Tuple(types) = out.as_ref() else {
        return Err("expected tuple".into());
    };
    if types.elems.len() != 3
        || !types.elems.iter().zip(["u16", "bool", "bool"]).all(
            |(ty, name)| matches!(ty,Type::Path(p) if p.qself.is_none() && p.path.is_ident(name)),
        )
    {
        return Err("bad elimination types".into());
    }
    let [Stmt::Expr(Expr::Tuple(tuple), None)] = f.block.stmts.as_slice() else {
        return Err("expected elimination tuple".into());
    };
    if !tuple.attrs.is_empty() || tuple.elems.len() != 3 {
        return Err("bad elimination result".into());
    }
    let arg = |e: &Expr| -> Result<String, String> {
        if let Expr::Path(p) = e
            && p.attrs.is_empty()
            && p.qself.is_none()
            && let Some(id) = p.path.get_ident()
            && let Some(i) = names.get(&id.to_string())
        {
            return Ok(format!("v{i}"));
        }
        Err("unknown elimination input".into())
    };
    let Expr::MethodCall(call) = &tuple.elems[0] else {
        return Err("missing minimum".into());
    };
    if !call.attrs.is_empty()
        || call.method != "min"
        || call.turbofish.is_some()
        || call.args.len() != 1
    {
        return Err("unexpected projection".into());
    }
    let flag = |e: &Expr| -> Result<String, String> {
        let Expr::Binary(b) = e else {
            return Err("expected comparison".into());
        };
        if !b.attrs.is_empty() {
            return Err("configured comparison".into());
        }
        let op = match b.op {
            BinOp::Le(_) => r"\<le>",
            BinOp::Lt(_) => "<",
            _ => return Err("unsupported comparison".into()),
        };
        Ok(format!("{} {op} {}", arg(&b.left)?, arg(&b.right)?))
    };
    Ok(format!(
        r#"definition rust_monge_eliminate :: "nat \<Rightarrow> nat \<Rightarrow> nat \<times> bool \<times> bool" where
  "rust_monge_eliminate v0 v1 = (min {} {}, {}, {})"
"#,
        arg(&call.receiver)?,
        arg(&call.args[0])?,
        flag(&tuple.elems[1])?,
        flag(&tuple.elems[2])?
    ))
}

fn receiver_index(expr: &Expr, name: &str) -> Result<usize, String> {
    let Expr::Index(access) = expr else {
        return Err("expected receiver index".into());
    };
    if !access.attrs.is_empty()
        || !matches!(&*access.expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
    {
        return Err("unexpected receiver array".into());
    }
    match &*access.index {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            syn::Lit::Int(i) if i.suffix().is_empty() => i
                .base10_parse()
                .ok()
                .filter(|v| *v < 2)
                .ok_or("invalid mark".into()),
            _ => Err("unsupported receiver index".into()),
        },
        _ => Err("unbounded receiver index".into()),
    }
}

fn widen(expr: &Expr) -> Result<&Expr, String> {
    let Expr::Call(call) = expr else {
        return Err("missing u16 conversion".into());
    };
    if call.attrs.is_empty()
        && call.args.len() == 1
        && matches!(&*call.func,Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len()==2 && p.path.segments[0].ident=="u16" && p.path.segments[1].ident=="from" && p.path.segments.iter().all(|s|matches!(s.arguments,syn::PathArguments::None)))
    {
        Ok(&call.args[0])
    } else {
        Err("unsupported widening".into())
    }
}

fn selected_cost(expr: &Expr) -> Result<String, String> {
    let Expr::Binary(product) = expr else {
        return Err("missing receiver product".into());
    };
    let Expr::Binary(test) = widen(&product.left)? else {
        return Err("missing receiver test".into());
    };
    let Expr::Binary(mask) = &*test.left else {
        return Err("missing bit mask".into());
    };
    let Expr::Paren(group) = &*mask.left else {
        return Err("missing shift group".into());
    };
    let Expr::Binary(shift) = &*group.expr else {
        return Err("missing shift".into());
    };
    let literal = |e: &Expr, value: u64| matches!(e,Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Int(i) if i.suffix().is_empty() && i.base10_parse::<u64>().ok()==Some(value)));
    if !group.attrs.is_empty()
        || [product, test, mask, shift]
            .iter()
            .any(|b| !b.attrs.is_empty())
        || !matches!(product.op, BinOp::Mul(_))
        || !matches!(test.op, BinOp::Ne(_))
        || !matches!(mask.op, BinOp::BitAnd(_))
        || !matches!(shift.op, BinOp::Shr(_))
        || !literal(&test.right, 0)
        || !literal(&mask.right, 1)
        || !matches!(&*shift.right,Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("index"))
    {
        return Err("unsupported cost arithmetic".into());
    }
    let m = receiver_index(&shift.left, "factors")?;
    let w = receiver_index(widen(&product.right)?, "weights")?;
    Ok(format!("(if bit f{m} i then unat w{w} else 0)"))
}

pub fn cost_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "completion_cost" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("missing completion cost")?;
    let sig = &f.sig;
    let primitive = |ty: &Type, id: &str| matches!(ty,Type::Path(t) if t.qself.is_none() && t.path.is_ident(id));
    for (arg, (name, ty)) in
        sig.inputs
            .iter()
            .zip([("factors", "u64"), ("weights", "u8"), ("index", "usize")])
    {
        let FnArg::Typed(a) = arg else {
            return Err("unexpected cost receiver".into());
        };
        if !a.attrs.is_empty()
            || parameter(&a.pat)? != name
            || !(if ty == "usize" {
                primitive(&a.ty, ty)
            } else {
                matches!(a.ty.as_ref(),Type::Array(t) if primitive(&t.elem,ty) && is_number(&t.len,2))
            })
        {
            return Err("wrong cost argument".into());
        }
    }
    let [instrumentation, Stmt::Expr(Expr::Binary(sum), None)] = f.block.stmts.as_slice() else {
        return Err("missing test-only audit or sum".into());
    };
    let expected: Stmt = syn::parse_quote!(#[cfg(test)] completion_audit::count(););
    if *instrumentation != expected {
        return Err("changed test-only cost audit".into());
    }
    if functions.next().is_some()
        || !f.attrs.is_empty()
        || file.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || sig.inputs.len() != 3
        || sig.asyncness.is_some()
        || sig.constness.is_some()
        || sig.abi.is_some()
        || !matches!(sig.safety, syn::Safety::Default)
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || !matches!(&sig.output,ReturnType::Type(_,ty) if primitive(ty,"u16"))
        || !sum.attrs.is_empty()
        || !matches!(sum.op, BinOp::Add(_))
    {
        return Err("unsupported cost signature or sum".into());
    }
    Ok(format!(
        r#"definition rust_monge_cost :: "64 word \<Rightarrow> 64 word \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_monge_cost f0 f1 w0 w1 i = {} + {}"
"#,
        selected_cost(&sum.left)?,
        selected_cost(&sum.right)?
    ))
}

fn mode(expr: &Expr, callee: &str, factors: &syn::Ident, guarded: bool) -> Result<bool, String> {
    let Expr::Call(c) = expr else {
        return Err("expected solver call".into());
    };
    let name = |e: &Expr, id: &str| matches!(e,Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(id));
    if !c.attrs.is_empty()
        || !name(&c.func, callee)
        || c.args.len() != 3
        || !name(&c.args[0], "demand")
        || !name(&c.args[1], &factors.to_string())
    {
        return Err("changed fallback source or demand".into());
    }
    if name(&c.args[2], "guarded") {
        return Ok(guarded);
    }
    if let Expr::Lit(l) = &c.args[2]
        && l.attrs.is_empty()
        && let syn::Lit::Bool(value) = &l.lit
    {
        return Ok(value.value);
    }
    Err("unknown solver mode".into())
}

fn mode_pair(stmts: &[Stmt], callee: &str, guarded: bool) -> Result<String, String> {
    let [
        ..,
        Stmt::Local(factors),
        Stmt::Local(result),
        _,
        _,
        _,
        Stmt::Expr(_, _),
    ] = stmts
    else {
        return Err("expected solver tail".into());
    };
    let Pat::Ident(binding) = &factors.pat else {
        return Err("expected observation binding".into());
    };
    let init = result.init.as_ref().ok_or("missing projection")?;
    let Expr::Try(t) = &*init.expr else {
        return Err("missing propagation".into());
    };
    let Expr::MethodCall(call) = &*t.expr else {
        return Err("expected fallback".into());
    };
    if !factors.attrs.is_empty()
        || !binding.attrs.is_empty()
        || binding.by_ref.is_some()
        || binding.mutability.is_some()
        || binding.subpat.is_some()
        || binding.ident == "demand"
        || !result.attrs.is_empty()
        || init.diverge.is_some()
        || !t.attrs.is_empty()
        || !call.attrs.is_empty()
        || call.method != "or_else"
        || call.turbofish.is_some()
        || call.args.len() != 1
    {
        return Err("invalid fallback binding".into());
    }
    let Expr::Closure(fallback) = &call.args[0] else {
        return Err("missing fallback closure".into());
    };
    if !fallback.attrs.is_empty()
        || !fallback.inputs.is_empty()
        || fallback.capture.is_some()
        || fallback.constness.is_some()
        || fallback.asyncness.is_some()
        || fallback.lifetimes.is_some()
        || !matches!(fallback.output, ReturnType::Default)
    {
        return Err("unsupported fallback closure".into());
    }
    let flag = |e: &Expr| {
        mode(e, callee, &binding.ident, guarded).map(|v| if v { "True" } else { "False" })
    };
    Ok(format!(
        r"(case solve {} of None \<Rightarrow> solve {} | Some result \<Rightarrow> Some result)",
        flag(&call.receiver)?,
        flag(&fallback.body)?
    ))
}

pub fn fallback_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "solve" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("missing solve")?;
    if f.sig.inputs.iter().nth(1) != Some(&syn::parse_quote!(guarded: bool)) {
        return Err("missing schedule selector".into());
    }
    let [_, Stmt::Expr(Expr::If(branch), _), ..] = f.block.stmts.as_slice() else {
        return Err("missing carry sector".into());
    };
    if functions.next().is_some()
        || !experimental_cfg(&f.attrs)
        || file.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || !matches!(&*branch.cond,Expr::Field(field) if field.attrs.is_empty() && matches!(&field.member,syn::Member::Named(id) if id=="carry_sector") && matches!(&*field.base,Expr::Path(p) if p.qself.is_none() && p.attrs.is_empty() && p.path.is_ident("demand")))
    {
        return Err("unsupported sector choice".into());
    }
    Ok(format!(
        r#"definition rust_monge_attempt :: "bool \<Rightarrow> (bool \<Rightarrow> 'a option) \<Rightarrow> 'a option" where
  "rust_monge_attempt carry solve = (if carry then {} else {})"
definition rust_monge_direct :: "bool \<Rightarrow> (bool \<Rightarrow> 'a option) \<Rightarrow> 'a option" where
  "rust_monge_direct carry solve = (if carry then {} else {})"
"#,
        mode_pair(&branch.then_branch.stmts, "summarize_carry", true)?,
        mode_pair(&f.block.stmts, "summarize", true)?,
        mode_pair(&branch.then_branch.stmts, "summarize_carry", false)?,
        mode_pair(&f.block.stmts, "summarize", false)?
    ))
}

use super::monge_schedule::{binding, ident_expr, is_number, parameter, range_loop};

fn arguments<'a>(
    e: &'a Expr,
    callee: &str,
    count: usize,
) -> Result<&'a syn::punctuated::Punctuated<Expr, syn::Token![,]>, String> {
    if let Expr::Call(call) = e
        && call.attrs.is_empty()
        && ident_expr(&call.func).as_deref() == Some(callee)
        && call.args.len() == count
    {
        Ok(&call.args)
    } else {
        Err(format!("unexpected {callee} application"))
    }
}

fn physical_lane(e: &Expr, row: &str, col: &str, bit: u8) -> Result<(), String> {
    let a = arguments(e, "lane", 3)?;
    if ident_expr(&a[0]).as_deref() != Some(row)
        || ident_expr(&a[1]).as_deref() != Some(col)
        || !is_number(&a[2], bit)
    {
        return Err("changed physical completion labels".into());
    }
    Ok(())
}

fn witness_write(
    stmt: &Stmt,
    mask: &str,
    flag: &str,
    row: &str,
    col: &str,
    bit: u8,
) -> Result<(), String> {
    let Stmt::Expr(Expr::If(branch), _) = stmt else {
        return Err("missing witness test".into());
    };
    let [Stmt::Expr(Expr::Binary(store), Some(_))] = branch.then_branch.stmts.as_slice() else {
        return Err("missing witness store".into());
    };
    let Expr::Binary(shift) = store.right.as_ref() else {
        return Err("missing witness shift".into());
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || ident_expr(&branch.cond).as_deref() != Some(flag)
        || !store.attrs.is_empty()
        || !matches!(store.op, BinOp::BitOrAssign(_))
        || ident_expr(&store.left).as_deref() != Some(mask)
        || !shift.attrs.is_empty()
        || !matches!(shift.op, BinOp::Shl(_))
        || !is_number(&shift.left, 1)
    {
        return Err("changed witness write".into());
    }
    physical_lane(&shift.right, row, col, bit)
}

/// Set semantics for OR of one-hot bits. The lane proof separately bounds each
/// shift and the representation theorem checks that distinct labels do not alias.
pub fn witness_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "summarize" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("missing summary")?;
    guarded_rows(f)?;
    let [
        _,
        Stmt::Local(out),
        Stmt::Local(weights),
        _,
        _,
        _,
        _,
        _,
        Stmt::Local(mask),
        outer,
        Stmt::Expr(Expr::Call(result), None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("summary structure".into());
    };
    let (output, _) = binding(out, false)?;
    let (weights, _) = binding(weights, false)?;
    let (mask, zero) = binding(mask, true)?;
    let (row, [inner]) = range_loop(outer, 4)? else {
        return Err("witness outer loop".into());
    };
    let (
        col,
        [
            Stmt::Local(a),
            Stmt::Local(b),
            Stmt::Local(flags),
            left,
            right,
        ],
    ) = range_loop(inner, 4)?
    else {
        return Err("witness inner loop".into());
    };
    let mut names = vec![
        output.clone(),
        weights.clone(),
        mask.clone(),
        row.clone(),
        col.clone(),
    ];
    for (bit, local) in [(0, a), (1, b)] {
        let (name, expr) = binding(local, false)?;
        let args = arguments(expr, "completion_cost", 3)?;
        if ident_expr(&args[0]).as_ref() != Some(&output)
            || ident_expr(&args[1]).as_ref() != Some(&weights)
        {
            return Err("different observation or weights".into());
        }
        physical_lane(&args[2], &row, &col, bit)?;
        names.push(name);
    }
    let Pat::Tuple(t) = &flags.pat else {
        return Err("missing witness tuple".into());
    };
    let init = flags.init.as_ref().ok_or("missing witness call")?;
    let args = arguments(&init.expr, "eliminate", 2)?;
    if functions.next().is_some()
        || !experimental_cfg(&f.attrs)
        || file.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || !matches!(zero,Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Int(i) if i.suffix()=="u32" && i.base10_parse::<u32>().ok()==Some(0)))
        || !flags.attrs.is_empty()
        || !t.attrs.is_empty()
        || t.elems.len() != 3
        || !matches!(t.elems[0], Pat::Wild(_))
        || init.diverge.is_some()
        || ident_expr(&args[0]).as_ref() != Some(&names[5])
        || ident_expr(&args[1]).as_ref() != Some(&names[6])
    {
        return Err("changed witness operands".into());
    }
    for (bit, stmt) in [(0, left), (1, right)] {
        let flag = parameter(&t.elems[usize::from(bit) + 1])?;
        witness_write(stmt, &mask, &flag, &row, &col, bit)?;
        names.push(flag);
    }
    names.sort();
    if names.windows(2).any(|p| p[0] == p[1])
        || !result.attrs.is_empty()
        || ident_expr(&result.func).as_deref() != Some("Some")
        || result.args.len() != 1
        || !matches!(&result.args[0], Expr::Struct(s) if s.attrs.is_empty() && s.path.is_ident("CostResult") && s.fields.iter().any(|field|field.attrs.is_empty() && matches!(&field.member,syn::Member::Named(id) if id=="witnesses") && ident_expr(&field.expr).as_ref()==Some(&mask)))
    {
        return Err("witness publication".into());
    }
    Ok(
        r#"definition rust_monge_witnesses :: "(nat \<Rightarrow> nat) \<Rightarrow> nat set" where
  "rust_monge_witnesses cost = (\<Union>r<4. \<Union>c<4.
    let k = (r * 4 + c) * 2; flags = snd (rust_monge_eliminate (cost k) (cost (k+1)))
    in (if fst flags then {k} else {}) \<union> (if snd flags then {k+1} else {}))"
"#
        .into(),
    )
}

fn monge_call<'a>(e: &'a Expr, name: &str, arity: usize) -> Result<&'a syn::ExprCall, String> {
    let Expr::Call(call) = e else {
        return Err("missing Monge call".into());
    };
    let Expr::Path(path) = call.func.as_ref() else {
        return Err("indirect call".into());
    };
    if !call.attrs.is_empty()
        || !path.attrs.is_empty()
        || path.qself.is_some()
        || path.path.leading_colon.is_some()
        || path.path.segments.len() != 3
        || !path
            .path
            .segments
            .iter()
            .zip(["super", "monge", name])
            .all(|(s, n)| s.ident == n && matches!(s.arguments, syn::PathArguments::None))
        || call.args.len() != arity
    {
        return Err("wrong Monge call".into());
    }
    Ok(call)
}

fn borrowed(expr: &Expr, mutable: bool, name: &str) -> bool {
    matches!(expr,Expr::Reference(r) if r.attrs.is_empty() && r.mutability.is_some()==mutable && ident_expr(&r.expr).as_deref()==Some(name))
}

pub(super) fn guarded_rows(f: &syn::ItemFn) -> Result<(), String> {
    let [
        _,
        _,
        _,
        Stmt::Local(cell),
        Stmt::Local(probes),
        Stmt::Expr(Expr::If(guard), None),
        Stmt::Local(rows),
        ..,
    ] = f.block.stmts.as_slice()
    else {
        return Err("missing row selection".into());
    };
    let Some(syn::FnArg::Typed(mode)) = f.sig.inputs.last() else {
        return Err("missing solver mode".into());
    };
    let mode = parameter(&mode.pat)?;
    let (cell, _) = binding(cell, false)?;
    let (probes, zero) = binding(probes, true)?;
    let (_, expr) = binding(rows, false)?;
    let Expr::Binary(cond) = guard.cond.as_ref() else {
        return Err("missing guard".into());
    };
    let Expr::Unary(neg) = cond.right.as_ref() else {
        return Err("missing negated certificate".into());
    };
    let [Stmt::Expr(Expr::Return(ret), Some(_))] = guard.then_branch.stmts.as_slice() else {
        return Err("missing certificate refusal".into());
    };
    let cert = monge_call(&neg.expr, "certify", 1)?;
    let scan = monge_call(expr, "row_minima", 3)?;
    if !mode.is_empty()
        && mode != cell
        && mode != probes
        && cell != probes
        && is_number(zero, 0)
        && guard.attrs.is_empty()
        && guard.else_branch.is_none()
        && cond.attrs.is_empty()
        && matches!(cond.op, BinOp::And(_))
        && ident_expr(&cond.left).as_ref() == Some(&mode)
        && neg.attrs.is_empty()
        && matches!(neg.op, syn::UnOp::Not(_))
        && borrowed(&cert.args[0], false, &cell)
        && ret.attrs.is_empty()
        && ret.expr.as_deref().and_then(ident_expr).as_deref() == Some("None")
        && borrowed(&scan.args[0], false, &cell)
        && borrowed(&scan.args[1], true, &probes)
        && ident_expr(&scan.args[2]).as_ref() == Some(&mode)
    {
        Ok(())
    } else {
        Err("changed guarded scanner dispatch".into())
    }
}
