//! Typed, unrolled import of the scalar H1 bit circuit; not a Rust compiler.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use syn::{BinOp, Expr, FnArg, Item, Lit, Pat, ReturnType, Stmt, Type, UnOp};

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Op {
    Input,
    Const(u64),
    And(usize, usize),
    Or(usize, usize),
    Xor(usize, usize),
    Not(usize),
    Shl(usize, u32),
    Shr(usize, u32),
}

impl Op {
    fn remap(self, ids: &[usize]) -> Self {
        match self {
            Self::And(a, b) => Self::And(ids[a], ids[b]),
            Self::Or(a, b) => Self::Or(ids[a], ids[b]),
            Self::Xor(a, b) => Self::Xor(ids[a], ids[b]),
            Self::Not(a) => Self::Not(ids[a]),
            Self::Shl(a, n) => Self::Shl(ids[a], n),
            Self::Shr(a, n) => Self::Shr(ids[a], n),
            Self::Input | Self::Const(_) => self,
        }
    }
}

#[derive(Clone)]
enum Binding {
    Word { node: usize, mutable: bool },
    Array(Vec<usize>),
}

pub struct Program {
    nodes: Vec<Op>,
    output: [usize; 5],
}

enum Task<'a> {
    Visit(&'a Expr),
    Finish(&'a Expr),
}

fn bare_path(expr: &Expr) -> Option<String> {
    let Expr::Path(p) = expr else { return None };
    if !p.attrs.is_empty()
        || p.qself.is_some()
        || p.path.leading_colon.is_some()
        || p.path.segments.len() != 1
    {
        return None;
    }
    let segment = p.path.segments.first()?;
    if !matches!(segment.arguments, syn::PathArguments::None) {
        return None;
    }
    Some(segment.ident.to_string())
}

fn literal(expr: &Expr) -> Result<u64, String> {
    let Expr::Lit(value) = expr else {
        return Err("literal required".into());
    };
    if !value.attrs.is_empty() {
        return Err("literal attributes unsupported".into());
    }
    let Lit::Int(number) = &value.lit else {
        return Err("integer required".into());
    };
    if !number.suffix().is_empty() && number.suffix() != "u64" {
        return Err("unsupported literal type".into());
    }
    number.base10_parse().map_err(|e: syn::Error| e.to_string())
}

fn operands(expr: &Expr) -> Result<Vec<&Expr>, String> {
    match expr {
        Expr::Path(_) if bare_path(expr).is_some() => Ok(vec![]),
        Expr::Lit(_) => {
            literal(expr)?;
            Ok(vec![])
        }
        Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
        Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, UnOp::Not(_)) => Ok(vec![&u.expr]),
        Expr::Binary(b) if b.attrs.is_empty() => match b.op {
            BinOp::BitAnd(_) | BinOp::BitOr(_) | BinOp::BitXor(_) => Ok(vec![&b.left, &b.right]),
            BinOp::Shl(_) | BinOp::Shr(_) => {
                if literal(&b.right)? >= 64 {
                    return Err("shift out of range".into());
                }
                Ok(vec![&b.left])
            }
            _ => Err("unsupported word operation".into()),
        },
        _ => Err("unsupported H1 expression".into()),
    }
}

fn lower(
    expr: &Expr,
    bindings: &BTreeMap<String, Binding>,
    nodes: &mut Vec<Op>,
) -> Result<usize, String> {
    let mut tasks = vec![Task::Visit(expr)];
    let mut values = Vec::new();
    while let Some(task) = tasks.pop() {
        if tasks.len() + nodes.len() > 4096 {
            return Err("H1 program too large".into());
        }
        match task {
            Task::Visit(e) => {
                let children = operands(e)?;
                tasks.push(Task::Finish(e));
                for child in children.into_iter().rev() {
                    tasks.push(Task::Visit(child));
                }
            }
            Task::Finish(e) => {
                let count = operands(e)?.len();
                if values.len() < count {
                    return Err("bad lowering stack".into());
                }
                let args = values.split_off(values.len() - count);
                let node = match e {
                    Expr::Path(_) => {
                        let name = bare_path(e).ok_or("bad path")?;
                        let Some(Binding::Word { node, .. }) = bindings.get(&name) else {
                            return Err("unknown word binding".into());
                        };
                        values.push((*node, true));
                        continue;
                    }
                    Expr::Lit(_) => Op::Const(literal(e)?),
                    Expr::Paren(_) => {
                        values.push(args[0]);
                        continue;
                    }
                    Expr::Unary(_) => Op::Not(args[0].0),
                    Expr::Binary(b) => match b.op {
                        BinOp::BitAnd(_) => Op::And(args[0].0, args[1].0),
                        BinOp::BitOr(_) => Op::Or(args[0].0, args[1].0),
                        BinOp::BitXor(_) => Op::Xor(args[0].0, args[1].0),
                        BinOp::Shl(_) => Op::Shl(
                            args[0].0,
                            u32::try_from(literal(&b.right)?).map_err(|e| e.to_string())?,
                        ),
                        BinOp::Shr(_) => Op::Shr(
                            args[0].0,
                            u32::try_from(literal(&b.right)?).map_err(|e| e.to_string())?,
                        ),
                        _ => return Err("unsupported operator".into()),
                    },
                    _ => return Err("unsupported expression".into()),
                };
                let anchored = match e {
                    Expr::Lit(l) => matches!(&l.lit, Lit::Int(n) if n.suffix() == "u64"),
                    _ => args.iter().any(|(_, anchored)| *anchored),
                };
                nodes.push(node);
                values.push((nodes.len() - 1, anchored));
            }
        }
    }
    if values.len() != 1 {
        return Err("invalid expression stack".into());
    }
    let (result, anchored) = values.pop().ok_or("missing expression")?;
    if !anchored {
        return Err("unanchored integer expression".into());
    }
    Ok(result)
}

fn binding_name(pat: &Pat) -> Result<(String, bool), String> {
    let Pat::Ident(p) = pat else {
        return Err("identifier binding required".into());
    };
    if !p.attrs.is_empty() || p.by_ref.is_some() || p.subpat.is_some() {
        return Err("unsupported binding".into());
    }
    Ok((p.ident.to_string(), p.mutability.is_some()))
}

fn insert(
    bindings: &mut BTreeMap<String, Binding>,
    name: String,
    value: Binding,
) -> Result<(), String> {
    if bindings.contains_key(&name) {
        return Err("shadowed binding".into());
    }
    bindings.insert(name, value);
    Ok(())
}

fn local(
    stmt: &syn::Local,
    bindings: &mut BTreeMap<String, Binding>,
    nodes: &mut Vec<Op>,
) -> Result<(), String> {
    if !stmt.attrs.is_empty() {
        return Err("local attributes unsupported".into());
    }
    let init = stmt.init.as_ref().ok_or("initializer required")?;
    if init.diverge.is_some() {
        return Err("let else unsupported".into());
    }
    if let Pat::Tuple(tuple) = &stmt.pat {
        let Expr::Tuple(values) = &*init.expr else {
            return Err("tuple initializer required".into());
        };
        if !tuple.attrs.is_empty()
            || !values.attrs.is_empty()
            || tuple.elems.len() != values.elems.len()
        {
            return Err("tuple mismatch".into());
        }
        let mut entries = Vec::new();
        for (pat, expr) in tuple.elems.iter().zip(&values.elems) {
            let (name, mutable) = binding_name(pat)?;
            entries.push((
                name,
                Binding::Word {
                    node: lower(expr, bindings, nodes)?,
                    mutable,
                },
            ));
        }
        for (name, value) in entries {
            insert(bindings, name, value)?;
        }
        return Ok(());
    }
    let (name, mutable) = binding_name(&stmt.pat)?;
    let value = match &*init.expr {
        Expr::Array(array) if array.attrs.is_empty() && !mutable && array.elems.len() <= 16 => {
            let mut items = Vec::new();
            for expr in &array.elems {
                items.push(lower(expr, bindings, nodes)?);
            }
            Binding::Array(items)
        }
        expr => Binding::Word {
            node: lower(expr, bindings, nodes)?,
            mutable,
        },
    };
    insert(bindings, name, value)
}

fn statement(
    stmt: &Stmt,
    bindings: &mut BTreeMap<String, Binding>,
    nodes: &mut Vec<Op>,
) -> Result<(), String> {
    match stmt {
        Stmt::Local(local_stmt) => local(local_stmt, bindings, nodes),
        Stmt::Expr(Expr::Binary(expr), Some(_)) if expr.attrs.is_empty() => {
            let name = bare_path(&expr.left).ok_or("assignment target unsupported")?;
            let Some(Binding::Word {
                node: old,
                mutable: true,
            }) = bindings.get(&name)
            else {
                return Err("assignment to nonmutable word".into());
            };
            let old = *old;
            let right = lower(&expr.right, bindings, nodes)?;
            let operation = match expr.op {
                BinOp::BitXorAssign(_) => Op::Xor(old, right),
                BinOp::BitAndAssign(_) => Op::And(old, right),
                BinOp::BitOrAssign(_) => Op::Or(old, right),
                _ => return Err("unsupported assignment".into()),
            };
            nodes.push(operation);
            bindings.insert(
                name,
                Binding::Word {
                    node: nodes.len() - 1,
                    mutable: true,
                },
            );
            Ok(())
        }
        _ => Err("unsupported statement".into()),
    }
}

fn output(
    expr: &Expr,
    bindings: &BTreeMap<String, Binding>,
    nodes: &mut Vec<Op>,
) -> Result<[usize; 5], String> {
    let Expr::Struct(s) = expr else {
        return Err("H1Signature result required".into());
    };
    if !s.attrs.is_empty()
        || !s.path.is_ident("H1Signature")
        || s.rest.is_some()
        || s.fields.len() != 3
    {
        return Err("unsupported result struct".into());
    }
    let mut fields = BTreeMap::new();
    for field in &s.fields {
        if !field.attrs.is_empty() {
            return Err("field attributes unsupported".into());
        }
        let syn::Member::Named(name) = &field.member else {
            return Err("named field required".into());
        };
        if fields.insert(name.to_string(), &field.expr).is_some() {
            return Err("duplicate field".into());
        }
    }
    let outer = lower(fields.get("outer").ok_or("outer missing")?, bindings, nodes)?;
    let Expr::Array(counts) = *fields.get("counts").ok_or("counts missing")? else {
        return Err("counts array required".into());
    };
    if !counts.attrs.is_empty() || counts.elems.len() != 3 {
        return Err("three counts required".into());
    }
    let mut result = [outer, 0, 0, 0, 0];
    for (i, expr) in counts.elems.iter().enumerate() {
        result[i + 1] = lower(expr, bindings, nodes)?;
    }
    result[4] = lower(
        fields.get("interior").ok_or("interior missing")?,
        bindings,
        nodes,
    )?;
    Ok(result)
}

fn primitive(ty: &Type, name: &str) -> bool {
    matches!(ty, Type::Path(p) if p.qself.is_none() && p.path.is_ident(name))
}

fn check_uses(tree: &syn::UseTree) -> Result<(), String> {
    let mut pending = vec![tree];
    while let Some(item) = pending.pop() {
        match item {
            syn::UseTree::Path(p) => pending.push(&p.tree),
            syn::UseTree::Group(g) => pending.extend(g.items.iter()),
            syn::UseTree::Name(n)
                if !matches!(
                    n.ident.to_string().as_str(),
                    "self"
                        | "u64"
                        | "H1Signature"
                        | "BORDER"
                        | "INTERIOR"
                        | "scalar_h1"
                        | "Clone"
                        | "Copy"
                        | "Debug"
                        | "Default"
                        | "PartialEq"
                        | "Eq"
                ) => {}
            _ => return Err("ambiguous import".into()),
        }
    }
    Ok(())
}

fn check_layout(item: &syn::ItemStruct) -> Result<(), String> {
    for attr in &item.attrs {
        if attr.path().is_ident("doc") {
            if !matches!(&attr.meta, syn::Meta::NameValue(m) if matches!(&m.value, Expr::Lit(e) if matches!(e.lit, Lit::Str(_))))
            {
                return Err("unsupported H1 documentation attribute".into());
            }
        } else if attr.path().is_ident("derive") {
            let derives = attr
                .parse_args_with(
                    syn::punctuated::Punctuated::<syn::Path, syn::Token![,]>::parse_terminated,
                )
                .map_err(|e| e.to_string())?;
            if derives.is_empty()
                || derives.iter().any(|path| {
                    !["Clone", "Copy", "Debug", "Default", "PartialEq", "Eq"]
                        .iter()
                        .any(|name| path.is_ident(name))
                })
            {
                return Err("unsupported H1 derive".into());
            }
        } else {
            return Err("H1 layout attributes unsupported".into());
        }
    }
    let syn::Fields::Named(fields) = &item.fields else {
        return Err("named H1 fields required".into());
    };
    if !item.generics.params.is_empty()
        || item.generics.where_clause.is_some()
        || fields.named.len() != 3
    {
        return Err("H1 layout mismatch".into());
    }
    let mut names = BTreeMap::new();
    for field in &fields.named {
        if !field.attrs.is_empty() {
            return Err("H1 field attributes unsupported".into());
        }
        let name = field.ident.as_ref().ok_or("unnamed H1 field")?.to_string();
        let good = match name.as_str() {
            "outer" | "interior" => primitive(&field.ty, "u64"),
            "counts" => {
                matches!(&field.ty, Type::Array(a) if primitive(&a.elem, "u64") && literal(&a.len).ok() == Some(3))
            }
            _ => false,
        };
        if !good || names.insert(name, ()).is_some() {
            return Err("H1 field type mismatch".into());
        }
    }
    Ok(())
}

pub fn parse(source: &str) -> Result<Program, String> {
    if source.len() > 1_000_000 {
        return Err("source too large".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    for attr in &file.attrs {
        if !attr.path().is_ident("doc")
            || !matches!(&attr.meta, syn::Meta::NameValue(m) if matches!(&m.value, Expr::Lit(e) if matches!(e.lit, Lit::Str(_))))
        {
            return Err("unsupported file attribute".into());
        }
    }
    let mut func = None;
    let mut layout = None;
    let mut constants = BTreeMap::new();
    for item in &file.items {
        match item {
            Item::Use(u)
                if u.leading_colon.is_none()
                    && u.attrs.iter().all(|attr| {
                        attr.path().is_ident("cfg")
                            && matches!(&attr.meta, syn::Meta::List(_))
                            && attr.parse_args::<syn::Meta>().is_ok()
                    }) =>
            {
                check_uses(&u.tree)?;
            }
            Item::Use(_)
            | Item::ExternCrate(_)
            | Item::Macro(_)
            | Item::ForeignMod(_)
            | Item::Verbatim(_) => return Err("unsupported module namespace".into()),
            Item::Struct(s) if s.ident == "H1Signature" => {
                if layout.replace(s).is_some() {
                    return Err("duplicate H1 layout".into());
                }
            }
            Item::Fn(f) if f.sig.ident == "scalar_h1" => {
                if func.replace(f).is_some() {
                    return Err("duplicate scalar H1".into());
                }
            }
            Item::Const(c) if c.ident == "BORDER" || c.ident == "INTERIOR" => {
                if !c.attrs.is_empty()
                    || !primitive(&c.ty, "u64")
                    || constants
                        .insert(c.ident.to_string(), literal(&c.expr)?)
                        .is_some()
                {
                    return Err("unsupported constant".into());
                }
            }
            Item::Type(x) if x.ident == "u64" || x.ident == "H1Signature" => {
                return Err("shadowed type".into());
            }
            Item::Struct(x) if x.ident == "u64" => return Err("shadowed type".into()),
            Item::Enum(x) if x.ident == "u64" || x.ident == "H1Signature" => {
                return Err("shadowed type".into());
            }
            Item::Union(x) if x.ident == "u64" || x.ident == "H1Signature" => {
                return Err("shadowed type".into());
            }
            Item::Trait(x) if x.ident == "u64" || x.ident == "H1Signature" => {
                return Err("shadowed type".into());
            }
            Item::TraitAlias(x) if x.ident == "u64" || x.ident == "H1Signature" => {
                return Err("shadowed type".into());
            }
            Item::Mod(x) if x.ident == "u64" || x.ident == "H1Signature" => {
                return Err("shadowed type".into());
            }
            _ => (),
        }
    }
    check_layout(layout.ok_or("missing H1 layout")?)?;
    let function = func.ok_or("missing scalar H1")?;
    let sig = &function.sig;
    if !function.attrs.is_empty()
        || sig.constness.is_some()
        || sig.asyncness.is_some()
        || !matches!(sig.safety, syn::Safety::Default)
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || sig.inputs.len() != 1
    {
        return Err("unsupported H1 signature".into());
    }
    let Some(FnArg::Typed(arg)) = sig.inputs.first() else {
        return Err("H1 argument required".into());
    };
    if !arg.attrs.is_empty()
        || !primitive(&arg.ty, "u64")
        || !matches!(&sig.output, ReturnType::Type(_, t) if primitive(t, "H1Signature"))
    {
        return Err("H1 types mismatch".into());
    }
    let (input, mutable) = binding_name(&arg.pat)?;
    if mutable {
        return Err("mutable input unsupported".into());
    }
    let mut bindings = BTreeMap::new();
    let mut nodes = vec![Op::Input];
    insert(
        &mut bindings,
        input,
        Binding::Word {
            node: 0,
            mutable: false,
        },
    )?;
    for name in ["BORDER", "INTERIOR"] {
        let value = *constants.get(name).ok_or("missing mask")?;
        nodes.push(Op::Const(value));
        insert(
            &mut bindings,
            name.into(),
            Binding::Word {
                node: nodes.len() - 1,
                mutable: false,
            },
        )?;
    }
    let (last, initial) = function.block.stmts.split_last().ok_or("empty H1")?;
    for stmt in initial {
        if let Stmt::Expr(Expr::ForLoop(loop_expr), _) = stmt {
            if !loop_expr.attrs.is_empty() || loop_expr.label.is_some() {
                return Err("unsupported loop attributes".into());
            }
            let name = bare_path(&loop_expr.expr).ok_or("loop requires fixed array")?;
            let Some(Binding::Array(items)) = bindings.get(&name) else {
                return Err("unknown loop array".into());
            };
            let items = items.clone();
            let (loop_name, mutable) = binding_name(&loop_expr.pat)?;
            if mutable || bindings.contains_key(&loop_name) {
                return Err("unsupported loop binding".into());
            }
            for node in items {
                let before: Vec<String> = bindings.keys().cloned().collect();
                insert(
                    &mut bindings,
                    loop_name.clone(),
                    Binding::Word {
                        node,
                        mutable: false,
                    },
                )?;
                for inner in &loop_expr.body.stmts {
                    statement(inner, &mut bindings, &mut nodes)?;
                }
                bindings.retain(|name, _| before.contains(name));
            }
        } else {
            statement(stmt, &mut bindings, &mut nodes)?;
        }
    }
    let Stmt::Expr(result, None) = last else {
        return Err("H1 tail expression required".into());
    };
    let output = output(result, &bindings, &mut nodes)?;
    Ok(Program { nodes, output })
}

impl Program {
    pub fn theory(&self) -> String {
        fn word_ref(id: usize) -> String {
            if id == 0 {
                "bits".into()
            } else {
                format!("(rust_h1_node_{id} bits)")
            }
        }

        // Keep the shared circuit explicit so the proof can fold its nodes
        // from leaves to outputs rather than expand each use into a tree.
        let mut theory = String::new();
        let mut definitions = Vec::new();
        let mut ids = vec![0];
        let mut indexed = BTreeMap::new();
        for (i, &raw) in self.nodes.iter().enumerate().skip(1) {
            let op = raw.remap(&ids);
            if let Some(&id) = indexed.get(&op) {
                ids.push(id);
                continue;
            }
            let body = match op {
                Op::Input => "bits".into(),
                Op::Const(n) => format!("({n} :: 64 word)"),
                Op::And(a, b) => format!("{} AND {}", word_ref(a), word_ref(b)),
                Op::Or(a, b) => format!("{} OR {}", word_ref(a), word_ref(b)),
                Op::Xor(a, b) => format!("{} XOR {}", word_ref(a), word_ref(b)),
                Op::Not(a) => format!("NOT {}", word_ref(a)),
                Op::Shl(a, n) => format!("push_bit {n} {}", word_ref(a)),
                Op::Shr(a, n) => format!("drop_bit {n} {}", word_ref(a)),
            };
            let name = format!("rust_h1_node_{i}");
            let _ = writeln!(
                theory,
                "definition {name} :: \"64 word \\<Rightarrow> 64 word\" where\n  \"{name} bits = {body}\"\n"
            );
            indexed.insert(op, i);
            ids.push(i);
            definitions.push(format!("{name}_def"));
        }
        let [a, b, c, d, e] = self.output.map(|i| word_ref(ids[i]));
        let _ = writeln!(
            theory,
            "lemmas rust_h1_nodes = {}\n\ndefinition rust_scalar_h1 :: \"64 word \\<Rightarrow> 64 word \\<times> (64 word \\<times> 64 word \\<times> 64 word) \\<times> 64 word\" where\n  \"rust_scalar_h1 bits = ({a}, ({b}, {c}, {d}), {e})\"",
            definitions.join(" ")
        );
        theory
    }

    pub fn evaluate(&self, bits: u64) -> Result<[u64; 5], String> {
        let mut values = Vec::<u64>::new();
        for op in &self.nodes {
            let get = |i: usize| values.get(i).copied().ok_or("bad H1 node");
            let value = match *op {
                Op::Input => bits,
                Op::Const(n) => n,
                Op::And(a, b) => get(a)? & get(b)?,
                Op::Or(a, b) => get(a)? | get(b)?,
                Op::Xor(a, b) => get(a)? ^ get(b)?,
                Op::Not(a) => !get(a)?,
                Op::Shl(a, n) => get(a)?.checked_shl(n).ok_or("bad shift")?,
                Op::Shr(a, n) => get(a)?.checked_shr(n).ok_or("bad shift")?,
            };
            values.push(value);
        }
        let mut result = [0; 5];
        for (dst, index) in result.iter_mut().zip(self.output) {
            *dst = *values.get(index).ok_or("bad output")?;
        }
        Ok(result)
    }
}
