//! Typed import of the complete scalar separator count-step control flow.

use syn::{BinOp, Expr, Item, Lit, Pat, Stmt, UnOp};

fn check_variables(expr: &Expr, allowed: &[&str]) -> Result<(), String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Unary(u) if u.attrs.is_empty() => Ok(vec![&u.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Path(_) | Expr::Lit(_) => Ok(vec![]),
            _ => Err("unsupported variable expression".into()),
        },
        |node, _args: Vec<()>| {
            if let Expr::Path(path) = node
                && (path.qself.is_some()
                    || path
                        .path
                        .get_ident()
                        .is_none_or(|name| !allowed.iter().any(|allowed| name == *allowed)))
            {
                return Err("unexpected variable in guard".into());
            }
            Ok(())
        },
    )
}

fn plain_path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}

fn literal(expr: &Expr) -> Result<u64, String> {
    match expr {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            Lit::Int(n) if n.suffix().is_empty() => {
                n.base10_parse().map_err(|e: syn::Error| e.to_string())
            }
            _ => Err("unsuffixed integer required".into()),
        },
        _ => Err("integer required".into()),
    }
}

fn nat(expr: &Expr) -> Result<String, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Path(_) | Expr::Lit(_) => Ok(vec![]),
            _ => Err("unsupported index expression".into()),
        },
        |expr, args| match expr {
            Expr::Paren(_) => args
                .into_iter()
                .next()
                .ok_or("missing index operand".into()),
            Expr::Path(_) if plain_path(expr, "x") => Ok("x".into()),
            Expr::Path(_) if plain_path(expr, "y") => Ok("y".into()),
            Expr::Lit(_) => {
                let n = literal(expr)?;
                if n > 64 {
                    return Err("index constant too large".into());
                }
                Ok(n.to_string())
            }
            Expr::Binary(b) if b.attrs.is_empty() => {
                let op = match b.op {
                    BinOp::Add(_) => "+",
                    BinOp::Mul(_) => "*",
                    _ => return Err("unsupported index operation".into()),
                };
                Ok(format!("({} {op} {})", args[0], args[1]))
            }
            _ => Err("unsupported index expression".into()),
        },
    )
}

fn eval_nat(expr: &Expr, x: u64, y: u64) -> Result<u64, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Path(_) | Expr::Lit(_) => Ok(vec![]),
            _ => Err("unsupported index expression".into()),
        },
        |expr, args| match expr {
            Expr::Paren(_) => args
                .into_iter()
                .next()
                .ok_or("missing index operand".into()),
            Expr::Path(_) if plain_path(expr, "x") => Ok(x),
            Expr::Path(_) if plain_path(expr, "y") => Ok(y),
            Expr::Lit(_) => literal(expr),
            Expr::Binary(b) if b.attrs.is_empty() => {
                let left = args[0];
                let right = args[1];
                match b.op {
                    BinOp::Add(_) => left.checked_add(right),
                    BinOp::Mul(_) => left.checked_mul(right),
                    _ => return Err("unsupported index operation".into()),
                }
                .ok_or("index arithmetic overflow".into())
            }
            _ => Err("unsupported index expression".into()),
        },
    )
}

fn boolean(expr: &Expr) -> Result<String, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, UnOp::Not(_)) => {
                Ok(vec![&u.expr])
            }
            Expr::Binary(b)
                if b.attrs.is_empty() && matches!(b.op, BinOp::And(_) | BinOp::Or(_)) =>
            {
                Ok(vec![&b.left, &b.right])
            }
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![]),
            _ => Err("unsupported boolean expression".into()),
        },
        |expr, args| match expr {
            Expr::Paren(_) => args
                .into_iter()
                .next()
                .ok_or("missing boolean operand".into()),
            Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, UnOp::Not(_)) => {
                Ok(format!("(\\<not> {})", args[0]))
            }
            Expr::Binary(b) if b.attrs.is_empty() => match b.op {
                BinOp::And(_) | BinOp::Or(_) => {
                    let op = if matches!(b.op, BinOp::And(_)) {
                        "\\<and>"
                    } else {
                        "\\<or>"
                    };
                    Ok(format!("({} {op} {})", args[0], args[1]))
                }
                BinOp::Eq(_)
                | BinOp::Ne(_)
                | BinOp::Gt(_)
                | BinOp::Lt(_)
                | BinOp::Ge(_)
                | BinOp::Le(_) => {
                    let op = match b.op {
                        BinOp::Eq(_) => "=",
                        BinOp::Ne(_) => "\\<noteq>",
                        BinOp::Gt(_) => ">",
                        BinOp::Lt(_) => "<",
                        BinOp::Ge(_) => "\\<ge>",
                        _ => "\\<le>",
                    };
                    let n = literal(&b.right)?;
                    if plain_path(&b.left, "width") || plain_path(&b.left, "count") {
                        if n > 255 {
                            return Err("u8 comparison out of range".into());
                        }
                        let name = if plain_path(&b.left, "width") {
                            "width"
                        } else {
                            "count"
                        };
                        Ok(format!("({name} {op} ({n} :: 8 word))"))
                    } else {
                        Ok(format!("({} {op} {n})", nat(&b.left)?))
                    }
                }
                _ => Err("unsupported boolean operation".into()),
            },
            _ => Err("unsupported boolean expression".into()),
        },
    )
}

fn tail_if(stmt: &Stmt) -> Result<&syn::ExprIf, String> {
    match stmt {
        Stmt::Expr(Expr::If(i), _) if i.attrs.is_empty() && i.else_branch.is_none() => Ok(i),
        _ => Err("guard if required".into()),
    }
}

fn none_return(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::Expr(Expr::Return(r), _) if r.attrs.is_empty()
        && matches!(r.expr.as_deref(), Some(e) if plain_path(e, "None")))
}

fn reject_if(stmt: &Stmt, allowed: &[&str]) -> Result<String, String> {
    let i = tail_if(stmt)?;
    if i.then_branch.stmts.len() != 1 || !none_return(&i.then_branch.stmts[0]) {
        return Err("guard must return None".into());
    }
    check_variables(&i.cond, allowed)?;
    boolean(&i.cond)
}

fn loop_body<'a>(stmt: &'a Stmt, variable: &str, limit: u64) -> Result<&'a syn::Block, String> {
    let Stmt::Expr(Expr::ForLoop(f), _) = stmt else {
        return Err("fixed loop required".into());
    };
    if !f.attrs.is_empty()
        || f.label.is_some()
        || !matches!(&*f.pat, Pat::Ident(p) if p.ident == variable && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none())
        || !matches!(&*f.expr, Expr::Range(r) if r.attrs.is_empty() && matches!(r.limits, syn::RangeLimits::HalfOpen(_))
            && r.start.as_deref().and_then(|e| literal(e).ok()) == Some(0)
            && r.end.as_deref().and_then(|e| literal(e).ok()) == Some(limit))
    {
        return Err("unsupported fixed loop".into());
    }
    Ok(&f.body)
}

fn local<'a>(stmt: &'a Stmt, name: &str) -> Result<&'a Expr, String> {
    let Stmt::Local(l) = stmt else {
        return Err("local binding required".into());
    };
    if !l.attrs.is_empty()
        || !matches!(&l.pat, Pat::Ident(p) if p.ident == name && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none())
    {
        return Err("unexpected local binding".into());
    }
    let init = l.init.as_ref().ok_or("initializer required")?;
    if init.diverge.is_some() {
        return Err("unsupported local initializer".into());
    }
    Ok(&init.expr)
}

pub fn translate(source: &str) -> Result<String, String> {
    if usize::BITS != 64 {
        return Err("count-step import requires 64-bit usize".into());
    }
    // The slice importer checks module namespace, function signature, and inner loop.
    super::separator::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "separator_step_counts_8" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("count step missing")?;
    if functions.next().is_some() {
        return Err("duplicate count step".into());
    }
    let [width_guard, h1, planes, y_loop, _tail] = f.block.stmts.as_slice() else {
        return Err("unsupported count-step body".into());
    };
    let width = reject_if(width_guard, &["width"])?;
    let Expr::Call(call) = local(h1, "h1")? else {
        return Err("H1 call required".into());
    };
    if !call.attrs.is_empty()
        || !plain_path(&call.func, "scalar_h1")
        || call.args.len() != 1
        || !call.args.first().is_some_and(|a| plain_path(a, "tile"))
    {
        return Err("unsupported H1 call".into());
    }
    let Stmt::Local(plane_local) = planes else {
        return Err("counter planes required".into());
    };
    if !plane_local.attrs.is_empty()
        || !matches!(&plane_local.pat, Pat::Slice(p) if p.attrs.is_empty() && p.elems.len() == 3
        && p.elems.iter().zip(["a", "b", "c"]).all(|(e,n)| matches!(e, Pat::Ident(i) if i.ident == n && i.attrs.is_empty() && i.mutability.is_some() && i.by_ref.is_none() && i.subpat.is_none())))
        || !matches!(&plane_local.init, Some(init) if init.diverge.is_none() && matches!(&*init.expr, Expr::Field(f) if f.attrs.is_empty() && plain_path(&f.base, "h1") && matches!(&f.member, syn::Member::Named(n) if n == "counts")))
    {
        return Err("unsupported counter-plane binding".into());
    }
    let y = loop_body(y_loop, "y", 8)?;
    let [x_loop] = y.stmts.as_slice() else {
        return Err("unsupported y loop body".into());
    };
    let x = loop_body(x_loop, "x", 8)?;
    let [count, count_guard, interior, mask, inner_loop] = x.stmts.as_slice() else {
        return Err("unsupported x loop body".into());
    };
    let Expr::Index(index) = local(count, "count")? else {
        return Err("count indexing required".into());
    };
    if !index.attrs.is_empty() || !plain_path(&index.expr, "counts") {
        return Err("unsupported count array".into());
    }
    for y in 0..8 {
        for x in 0..8 {
            if eval_nat(&index.index, x, y)? >= 64 {
                return Err("count index out of bounds".into());
            }
        }
    }
    let index = nat(&index.index)?;
    let invalid = reject_if(count_guard, &["count"])?;
    let interior = tail_if(interior)?;
    let [interior_guard, Stmt::Expr(Expr::Continue(c), _)] = interior.then_branch.stmts.as_slice()
    else {
        return Err("unsupported interior branch".into());
    };
    if !c.attrs.is_empty() || c.label.is_some() {
        return Err("unsupported continue".into());
    }
    check_variables(&interior.cond, &["x", "y"])?;
    let interior_condition = boolean(&interior.cond)?;
    let interior_invalid = reject_if(interior_guard, &["count"])?;
    let Expr::Binary(shift) = local(mask, "mask")? else {
        return Err("mask shift required".into());
    };
    if !shift.attrs.is_empty()
        || !matches!(shift.op, BinOp::Shl(_))
        || !matches!(&*shift.left, Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit, Lit::Int(n) if n.suffix() == "u64" && n.base10_parse::<u8>().ok() == Some(1)))
    {
        return Err("unsupported mask shift".into());
    }
    for y in 0..8 {
        for x in 0..8 {
            if eval_nat(&shift.right, x, y)? >= 64 {
                return Err("mask shift out of bounds".into());
            }
        }
    }
    let shift = nat(&shift.right)?;
    loop_body(inner_loop, "n", 8)?;
    Ok(format!(
        "definition rust_separator_count_cell :: \"8 word list \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> (64 word \\<times> 64 word \\<times> 64 word) \\<Rightarrow> (64 word \\<times> 64 word \\<times> 64 word) option\" where\n  \"rust_separator_count_cell counts x y planes = (let count = counts ! {index} in if {invalid} then None else if {interior_condition} then (if {interior_invalid} then None else Some planes) else (case planes of (a,b,c) \\<Rightarrow> Some (rust_separator_add_count a b c (push_bit {shift} (1 :: 64 word)) count)))\"\n\ndefinition rust_separator_step_counts :: \"64 word \\<Rightarrow> 8 word \\<Rightarrow> 8 word list \\<Rightarrow> 64 word option\" where\n  \"rust_separator_step_counts tile width counts = (if {width} \\<or> length counts \\<noteq> 64 then None else let (outer, planes, interior) = rust_scalar_h1 tile; result = foldl (\\<lambda>state (x,y). case state of None \\<Rightarrow> None | Some p \\<Rightarrow> rust_separator_count_cell counts x y p) (Some planes) (concat (map (\\<lambda>y. map (\\<lambda>x. (x,y)) [0..<8]) [0..<8])) in case result of None \\<Rightarrow> None | Some (a,b,c) \\<Rightarrow> Some (rust_separator_boundary_result interior a b c outer))\"\n"
    ))
}
