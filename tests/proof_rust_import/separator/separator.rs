//! Typed import of the scalar separator's final boundary expression.
//!
//! This slice does not import the preceding count loops or the join.

use std::collections::BTreeMap;
use syn::{BinOp, Expr, FnArg, Item, Lit, Pat, ReturnType, Stmt, Type, UnOp};

pub(super) fn check_scope(block: &syn::Block) -> Result<(), String> {
    super::scan_block(
        block,
        |_| Ok(()),
        |pat| {
            if matches!(pat, Pat::Ident(p) if p.ident == "BORDER" || p.ident == "Some" || p.ident == "None")
            {
                return Err("unsupported separator local namespace".into());
            }
            Ok(())
        },
    )
}

fn known_import(tree: &syn::UseTree) -> bool {
    let mut cursor = tree;
    for expected in ["crate", "hashlife", "kernels"] {
        match cursor {
            syn::UseTree::Path(path) if path.ident == expected => cursor = &path.tree,
            _ => return false,
        }
    }
    matches!(cursor, syn::UseTree::Name(name) if name.ident == "scalar_h1")
}

fn word_children(expr: &Expr) -> Result<Vec<&Expr>, String> {
    match expr {
        Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
        Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, UnOp::Not(_)) => Ok(vec![&u.expr]),
        Expr::Binary(b)
            if b.attrs.is_empty()
                && matches!(b.op, BinOp::BitAnd(_) | BinOp::BitOr(_) | BinOp::BitXor(_)) =>
        {
            Ok(vec![&b.left, &b.right])
        }
        Expr::Path(p)
            if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() =>
        {
            Ok(vec![])
        }
        Expr::Field(f) if f.attrs.is_empty() => Ok(vec![]),
        _ => Err("unsupported separator word expression".into()),
    }
}

fn count_expression(expr: &Expr, bindings: &BTreeMap<String, String>) -> Result<String, String> {
    super::lower_expression(expr, word_children, |node, args| match node {
        Expr::Paren(_) => args
            .into_iter()
            .next()
            .ok_or("missing counter operand".into()),
        Expr::Path(p) => {
            let name = p
                .path
                .get_ident()
                .ok_or("unsupported counter path")?
                .to_string();
            bindings
                .get(&name)
                .cloned()
                .ok_or("unknown counter binding".into())
        }
        Expr::Unary(_) => Ok(format!("(NOT {})", args[0])),
        Expr::Binary(b) => {
            let op = match b.op {
                BinOp::BitAnd(_) => "AND",
                BinOp::BitOr(_) => "OR",
                BinOp::BitXor(_) => "XOR",
                _ => return Err("unsupported counter operator".into()),
            };
            Ok(format!("({} {op} {})", args[0], args[1]))
        }
        _ => Err("unsupported counter expression".into()),
    })
}

fn count_body(function: &syn::ItemFn) -> Result<[String; 3], String> {
    let mut loops = Vec::new();
    super::scan_block(
        &function.block,
        |expr| {
            if let Expr::ForLoop(node) = expr
                && matches!(&*node.pat, Pat::Ident(p) if p.ident == "n")
            {
                loops.push(node);
            }
            Ok(())
        },
        |_| Ok(()),
    )?;
    if loops.len() != 1 {
        return Err("expected one counter loop".into());
    }
    let counter_loop = loops[0];
    if !counter_loop.attrs.is_empty()
        || counter_loop.label.is_some()
        || !matches!(&*counter_loop.pat, Pat::Ident(p) if p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none())
        || !matches!(&*counter_loop.expr, Expr::Range(r) if r.attrs.is_empty() && matches!(r.limits, syn::RangeLimits::HalfOpen(_))
            && matches!(r.start.as_deref(), Some(Expr::Lit(e)) if e.attrs.is_empty() && matches!(&e.lit, Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(0)))
            && matches!(r.end.as_deref(), Some(Expr::Lit(e)) if e.attrs.is_empty() && matches!(&e.lit, Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(8))))
    {
        return Err("unsupported counter loop bounds".into());
    }
    let [Stmt::Expr(Expr::If(condition), _)] = counter_loop.body.stmts.as_slice() else {
        return Err("counter loop must contain one conditional".into());
    };
    if !condition.attrs.is_empty()
        || condition.else_branch.is_some()
        || !matches!(&*condition.cond, Expr::Binary(b) if b.attrs.is_empty()
            && matches!(b.op, BinOp::Lt(_))
            && matches!(&*b.left, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("n"))
            && matches!(&*b.right, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("count")))
    {
        return Err("unsupported counter loop condition".into());
    }
    let mut bindings: BTreeMap<String, String> = ["a", "b", "c", "mask"]
        .into_iter()
        .map(|name| {
            (
                name.to_string(),
                if name == "mask" { "lane" } else { name }.to_string(),
            )
        })
        .collect();
    for stmt in &condition.then_branch.stmts {
        match stmt {
            Stmt::Local(local) if local.attrs.is_empty() => {
                let Pat::Ident(pat) = &local.pat else {
                    return Err("unsupported counter local".into());
                };
                if !pat.attrs.is_empty()
                    || pat.by_ref.is_some()
                    || pat.mutability.is_some()
                    || pat.subpat.is_some()
                {
                    return Err("unsupported counter local".into());
                }
                let name = pat.ident.to_string();
                if bindings.contains_key(&name) {
                    return Err("shadowed counter binding".into());
                }
                let init = local.init.as_ref().ok_or("counter initializer required")?;
                if init.diverge.is_some() {
                    return Err("unsupported counter initializer".into());
                }
                let value = count_expression(&init.expr, &bindings)?;
                bindings.insert(name, value);
            }
            Stmt::Expr(Expr::Binary(binary), Some(_)) if binary.attrs.is_empty() => {
                let Expr::Path(path) = &*binary.left else {
                    return Err("counter target required".into());
                };
                let name = path
                    .path
                    .get_ident()
                    .ok_or("unsupported counter target")?
                    .to_string();
                if !path.attrs.is_empty()
                    || path.qself.is_some()
                    || !matches!(name.as_str(), "a" | "b" | "c")
                {
                    return Err("unsupported counter target".into());
                }
                let op = match binary.op {
                    BinOp::BitAndAssign(_) => "AND",
                    BinOp::BitOrAssign(_) => "OR",
                    BinOp::BitXorAssign(_) => "XOR",
                    _ => return Err("unsupported counter assignment".into()),
                };
                let old = bindings
                    .get(&name)
                    .cloned()
                    .ok_or("missing counter binding")?;
                let right = count_expression(&binary.right, &bindings)?;
                bindings.insert(name, format!("({old} {op} {right})"));
            }
            _ => return Err("unsupported counter statement".into()),
        }
    }
    Ok([
        bindings.get("a").cloned().ok_or("missing counter a")?,
        bindings.get("b").cloned().ok_or("missing counter b")?,
        bindings.get("c").cloned().ok_or("missing counter c")?,
    ])
}

fn primitive(ty: &Type, name: &str) -> bool {
    matches!(ty, Type::Path(p) if p.qself.is_none() && p.path.is_ident(name))
}

fn expression(expr: &Expr) -> Result<String, String> {
    super::lower_expression(expr, word_children, |node, args| match node {
        Expr::Paren(_) => args
            .into_iter()
            .next()
            .ok_or("missing boundary operand".into()),
        Expr::Path(p) => {
            let name = p
                .path
                .get_ident()
                .ok_or("unsupported boundary path")?
                .to_string();
            match name.as_str() {
                "a" | "b" | "c" => Ok(name),
                "BORDER" => Ok("rust_separator_border".into()),
                _ => Err("unknown boundary binding".into()),
            }
        }
        Expr::Field(field) if matches!(&*field.base, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("h1")) => {
            match &field.member {
                syn::Member::Named(name) if name == "outer" => Ok("outer".into()),
                syn::Member::Named(name) if name == "interior" => Ok("interior".into()),
                _ => Err("unsupported H1 field".into()),
            }
        }
        Expr::Unary(_) => Ok(format!("(NOT {})", args[0])),
        Expr::Binary(binary) => {
            let op = match binary.op {
                BinOp::BitAnd(_) => "AND",
                BinOp::BitOr(_) => "OR",
                BinOp::BitXor(_) => "XOR",
                _ => return Err("unsupported boundary operator".into()),
            };
            Ok(format!("({} {op} {})", args[0], args[1]))
        }
        _ => Err("unsupported boundary expression".into()),
    })
}

fn output(function: &syn::ItemFn) -> Result<String, String> {
    let sig = &function.sig;
    if function.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || sig.constness.is_some()
        || sig.asyncness.is_some()
        || !matches!(sig.safety, syn::Safety::Default)
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || sig.inputs.len() != 3
    {
        return Err("unsupported separator signature".into());
    }
    let mut args = sig.inputs.iter();
    let Some(FnArg::Typed(tile)) = args.next() else {
        return Err("missing tile argument".into());
    };
    let Some(FnArg::Typed(width)) = args.next() else {
        return Err("missing width argument".into());
    };
    let Some(FnArg::Typed(counts)) = args.next() else {
        return Err("missing counts argument".into());
    };
    if !tile.attrs.is_empty()
        || !width.attrs.is_empty()
        || !counts.attrs.is_empty()
        || !matches!(&*tile.pat, Pat::Ident(p) if p.ident == "tile" && p.mutability.is_none() && p.by_ref.is_none() && p.subpat.is_none() && p.attrs.is_empty())
        || !matches!(&*width.pat, Pat::Ident(p) if p.ident == "width" && p.mutability.is_none() && p.by_ref.is_none() && p.subpat.is_none() && p.attrs.is_empty())
        || !matches!(&*counts.pat, Pat::Ident(p) if p.ident == "counts" && p.mutability.is_none() && p.by_ref.is_none() && p.subpat.is_none() && p.attrs.is_empty())
        || !primitive(&tile.ty, "u64")
        || !primitive(&width.ty, "u8")
        || !matches!(&*counts.ty, Type::Array(a) if primitive(&a.elem, "u8") && matches!(&a.len, Expr::Lit(e) if matches!(&e.lit, Lit::Int(n) if n.base10_parse::<u8>().ok() == Some(64))))
        || !matches!(&sig.output, ReturnType::Type(_, ty) if matches!(&**ty, Type::Path(p) if p.qself.is_none() && p.path.segments.len() == 1 && p.path.segments[0].ident == "Option" && matches!(&p.path.segments[0].arguments, syn::PathArguments::AngleBracketed(a) if a.args.len() == 1 && matches!(a.args.first(), Some(syn::GenericArgument::Type(t)) if primitive(t, "u64")))))
    {
        return Err("separator input or result type mismatch".into());
    }
    let Stmt::Expr(Expr::Call(call), None) =
        function.block.stmts.last().ok_or("separator body empty")?
    else {
        return Err("separator must return Some result".into());
    };
    if !call.attrs.is_empty()
        || !matches!(&*call.func, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("Some"))
        || call.args.len() != 1
    {
        return Err("unsupported separator return".into());
    }
    check_scope(&function.block)?;
    expression(call.args.first().ok_or("missing boundary expression")?)
}

pub fn translate(source: &str) -> Result<String, String> {
    if source.len() > 1_000_000 {
        return Err("separator source too large".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("unsupported file attribute".into());
    }
    let mut border = None;
    let mut function = None;
    for item in &file.items {
        match item {
            Item::Use(u)
                if u.attrs.is_empty() && u.leading_colon.is_none() && known_import(&u.tree) => {}
            Item::Use(_) => return Err("unsupported separator import".into()),
            Item::Const(c) if c.ident == "BORDER" => {
                if !c.attrs.is_empty() || !primitive(&c.ty, "u64") || border.is_some() {
                    return Err("unsupported border declaration".into());
                }
                let Expr::Lit(lit) = &*c.expr else {
                    return Err("border literal required".into());
                };
                let Lit::Int(value) = &lit.lit else {
                    return Err("border integer required".into());
                };
                if !lit.attrs.is_empty() || !matches!(value.suffix(), "" | "u64") {
                    return Err("unsupported border literal".into());
                }
                border = Some(value.base10_parse::<u64>().map_err(|e| e.to_string())?);
            }
            Item::Fn(f) if f.sig.ident == "separator_step_counts_8" => {
                if function.replace(f).is_some() {
                    return Err("duplicate separator donor".into());
                }
            }
            Item::Fn(f) if f.sig.ident == "Some" || f.sig.ident == "None" => {
                return Err("shadowed option constructor".into());
            }
            Item::Const(c) if c.ident == "Some" || c.ident == "None" => {
                return Err("shadowed option constructor".into());
            }
            Item::ExternCrate(_) | Item::Macro(_) | Item::ForeignMod(_) | Item::Verbatim(_) => {
                return Err("unsupported separator namespace".into());
            }
            Item::Type(t) if t.ident == "u64" || t.ident == "u8" || t.ident == "Option" => {
                return Err("shadowed separator type".into());
            }
            Item::Struct(t)
                if t.ident == "u64"
                    || t.ident == "u8"
                    || t.ident == "Option"
                    || t.ident == "Some"
                    || t.ident == "None" =>
            {
                return Err("shadowed separator type".into());
            }
            Item::Enum(t) if t.ident == "u64" || t.ident == "u8" || t.ident == "Option" => {
                return Err("shadowed separator type".into());
            }
            Item::Union(t) if t.ident == "u64" || t.ident == "u8" || t.ident == "Option" => {
                return Err("shadowed separator type".into());
            }
            Item::Trait(t) if t.ident == "u64" || t.ident == "u8" || t.ident == "Option" => {
                return Err("shadowed separator type".into());
            }
            Item::TraitAlias(t) if t.ident == "u64" || t.ident == "u8" || t.ident == "Option" => {
                return Err("shadowed separator type".into());
            }
            Item::Mod(t) if t.ident == "u64" || t.ident == "u8" || t.ident == "Option" => {
                return Err("shadowed separator type".into());
            }
            _ => (),
        }
    }
    let border = border.ok_or("missing separator border")?;
    let function = function.ok_or("missing separator donor")?;
    let result = output(function)?;
    let [a, b, c] = count_body(function)?;
    Ok(format!(
        "definition rust_separator_border :: \"64 word\" where\n  \"rust_separator_border = {border}\"\n\ndefinition rust_separator_boundary_result :: \"64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word\" where\n  \"rust_separator_boundary_result interior a b c outer = {result}\"\n\ndefinition rust_separator_add_planes :: \"64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<times> 64 word \\<times> 64 word\" where\n  \"rust_separator_add_planes a b c lane = ({a}, {b}, {c})\"\n\ndefinition rust_separator_add_count :: \"64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 8 word \\<Rightarrow> 64 word \\<times> 64 word \\<times> 64 word\" where\n  \"rust_separator_add_count a b c lane requested = foldl (\\<lambda>s n. if n < unat requested then (case s of (x,y,z) \\<Rightarrow> rust_separator_add_planes x y z lane) else s) (a,b,c) [0..<8]\"\n"
    ))
}
