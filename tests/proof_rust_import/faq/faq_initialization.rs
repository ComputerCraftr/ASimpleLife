//! Source-directed extraction of the marked FAQ initial port lookup.
use super::faq_cone::{Value, natural};
use quote::ToTokens;
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Pat, Stmt};

pub type InitialCell = (usize, u64, u64, Option<usize>);
fn path(expr: &Expr, name: &str) -> bool {
    matches!(expr,Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
fn index(expr: &Expr, name: &str, value: &str) -> bool {
    matches!(expr, Expr::Index(i) if i.attrs.is_empty() && path(&i.expr,name) && path(&i.index,value))
}
fn conversion<'a>(stmt: &'a Stmt, binding: &str) -> Result<&'a Expr, String> {
    let Stmt::Local(local) = stmt else {
        return Err("FAQ init coordinate local".into());
    };
    let Pat::Ident(id) = &local.pat else {
        return Err("FAQ init coordinate binding".into());
    };
    let init = local
        .init
        .as_ref()
        .ok_or("FAQ init coordinate initializer")?;
    let Expr::Try(try_) = init.expr.as_ref() else {
        return Err("FAQ init coordinate propagation".into());
    };
    let Expr::MethodCall(ok) = try_.expr.as_ref() else {
        return Err("FAQ init coordinate option".into());
    };
    let Expr::Call(convert) = ok.receiver.as_ref() else {
        return Err("FAQ init coordinate conversion".into());
    };
    if !local.attrs.is_empty()
        || !id.attrs.is_empty()
        || id.ident != binding
        || id.mutability.is_some()
        || id.by_ref.is_some()
        || id.subpat.is_some()
        || init.diverge.is_some()
        || !try_.attrs.is_empty()
        || !ok.attrs.is_empty()
        || ok.method != "ok"
        || ok.turbofish.is_some()
        || !ok.args.is_empty()
        || !convert.attrs.is_empty()
        || convert.args.len() != 1
        || !matches!(convert.func.as_ref(),Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.to_token_stream().to_string()=="u8 :: try_from")
    {
        return Err("FAQ init coordinate conversion shape".into());
    }
    Ok(&convert.args[0])
}
fn enumeration(expr: &Expr) -> bool {
    let Expr::MethodCall(enumerate) = expr else {
        return false;
    };
    let Expr::MethodCall(iter) = enumerate.receiver.as_ref() else {
        return false;
    };
    let Expr::Index(row) = iter.receiver.as_ref() else {
        return false;
    };
    enumerate.attrs.is_empty()
        && enumerate.method == "enumerate"
        && enumerate.turbofish.is_none()
        && enumerate.args.is_empty()
        && iter.attrs.is_empty()
        && iter.method == "iter"
        && iter.turbofish.is_none()
        && iter.args.is_empty()
        && row.attrs.is_empty()
        && path(&row.expr, "required")
        && matches!(row.index.as_ref(),Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u64>().ok()==Some(0)))
}
fn position(expr: &Expr) -> bool {
    let Expr::MethodCall(position) = expr else {
        return false;
    };
    let Expr::MethodCall(iter) = position.receiver.as_ref() else {
        return false;
    };
    if !position.attrs.is_empty()
        || position.method != "position"
        || position.turbofish.is_some()
        || position.args.len() != 1
        || !iter.attrs.is_empty()
        || iter.method != "iter"
        || iter.turbofish.is_some()
        || !iter.args.is_empty()
        || !path(&iter.receiver, "PORTS")
    {
        return false;
    }
    let Expr::Closure(closure) = &position.args[0] else {
        return false;
    };
    if !closure.attrs.is_empty()
        || closure.lifetimes.is_some()
        || closure.constness.is_some()
        || closure.asyncness.is_some()
        || closure.capture.is_some()
        || closure.inputs.len() != 1
        || !matches!(closure.output, syn::ReturnType::Default)
        || !matches!(&closure.inputs[0],Pat::Ident(i) if i.ident=="p" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
    {
        return false;
    }
    let Expr::Binary(equal) = closure.body.as_ref() else {
        return false;
    };
    let Expr::Unary(deref) = equal.left.as_ref() else {
        return false;
    };
    let Expr::Tuple(pair) = equal.right.as_ref() else {
        return false;
    };
    equal.attrs.is_empty()
        && matches!(equal.op, BinOp::Eq(_))
        && deref.attrs.is_empty()
        && matches!(deref.op, syn::UnOp::Deref(_))
        && path(&deref.expr, "p")
        && pair.attrs.is_empty()
        && pair.elems.len() == 2
        && path(&pair.elems[0], "x")
        && path(&pair.elems[1], "y")
}

fn same_xy(expr: &Expr, name: &str) -> bool {
    let Expr::Binary(equal) = expr else {
        return false;
    };
    let Expr::Unary(deref) = equal.left.as_ref() else {
        return false;
    };
    let Expr::Tuple(pair) = equal.right.as_ref() else {
        return false;
    };
    equal.attrs.is_empty()
        && matches!(equal.op, BinOp::Eq(_))
        && deref.attrs.is_empty()
        && matches!(deref.op, syn::UnOp::Deref(_))
        && path(&deref.expr, name)
        && pair.attrs.is_empty()
        && pair.elems.len() == 2
        && path(&pair.elems[0], "x")
        && path(&pair.elems[1], "y")
}
fn latent_filter(expr: &Expr) -> bool {
    let Expr::MethodCall(filter) = expr else {
        return false;
    };
    if !filter.attrs.is_empty()
        || filter.method != "filter"
        || filter.turbofish.is_some()
        || filter.args.len() != 1
        || !path(&filter.receiver, "latent")
    {
        return false;
    }
    let Expr::Closure(closure) = &filter.args[0] else {
        return false;
    };
    if !closure.attrs.is_empty()
        || closure.lifetimes.is_some()
        || closure.constness.is_some()
        || closure.asyncness.is_some()
        || closure.capture.is_some()
        || closure.inputs.len() != 1
        || !matches!(closure.output, syn::ReturnType::Default)
    {
        return false;
    }
    let Pat::Tuple(pattern) = &closure.inputs[0] else {
        return false;
    };
    pattern.attrs.is_empty()
        && pattern.elems.len() == 2
        && matches!(&pattern.elems[0],Pat::Ident(i) if i.ident=="position" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
        && matches!(&pattern.elems[1],Pat::Wild(w) if w.attrs.is_empty())
        && same_xy(&closure.body, "position")
}
fn point_read_branch(expr: &Expr) -> bool {
    let Expr::Block(block) = expr else {
        return false;
    };
    if !block.attrs.is_empty() || block.label.is_some() {
        return false;
    }
    let [
        Stmt::Local(local),
        Stmt::Expr(Expr::Assign(assign), Some(_)),
    ] = block.block.stmts.as_slice()
    else {
        return false;
    };
    let Pat::Tuple(bindings) = &local.pat else {
        return false;
    };
    let Some(init) = &local.init else {
        return false;
    };
    let Expr::Try(try_) = init.expr.as_ref() else {
        return false;
    };
    let Expr::Call(point) = try_.expr.as_ref() else {
        return false;
    };
    if !local.attrs.is_empty()
        || !bindings.attrs.is_empty()
        || bindings.elems.len() != 2
        || !matches!(&bindings.elems[0],Pat::Ident(i) if i.ident=="px" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
        || !matches!(&bindings.elems[1],Pat::Ident(i) if i.ident=="py" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
        || init.diverge.is_some()
        || !try_.attrs.is_empty()
        || !point.attrs.is_empty()
        || !path(&point.func, "point")
        || point.args.len() != 2
        || !matches!(&point.args[0],Expr::Field(f) if f.attrs.is_empty() && path(&f.base,"demand") && matches!(&f.member,syn::Member::Named(n) if n=="frame"))
        || !matches!(&point.args[1],Expr::Tuple(t) if t.attrs.is_empty() && t.elems.len()==2 && path(&t.elems[0],"x") && path(&t.elems[1],"y"))
        || !assign.attrs.is_empty()
        || !index(&assign.left, "current", "i")
    {
        return false;
    }
    let Expr::If(read) = assign.right.as_ref() else {
        return false;
    };
    let Expr::Call(call) = read.cond.as_ref() else {
        return false;
    };
    let Some((_, otherwise)) = &read.else_branch else {
        return false;
    };
    let Expr::Block(other) = otherwise.as_ref() else {
        return false;
    };
    read.attrs.is_empty()
        && call.attrs.is_empty()
        && path(&call.func, "read")
        && call.args.len() == 2
        && path(&call.args[0], "px")
        && path(&call.args[1], "py")
        && matches!(read.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Path(p),None)] if p.attrs.is_empty() && p.qself.is_none() && p.path.to_token_stream().to_string()=="u64 :: MAX")
        && other.attrs.is_empty()
        && other.label.is_none()
        && matches!(other.block.stmts.as_slice(),[Stmt::Expr(Expr::Lit(l),None)] if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u64>().ok()==Some(0)))
}
fn latent_and_reader(expr: &Expr) -> bool {
    let Expr::If(branch) = expr else { return false };
    let Expr::Let(let_) = branch.cond.as_ref() else {
        return false;
    };
    let Some((_, otherwise)) = &branch.else_branch else {
        return false;
    };
    branch.attrs.is_empty()
        && let_.attrs.is_empty()
        && matches!(let_.pat.as_ref(),Pat::TupleStruct(p) if p.attrs.is_empty() && p.path.is_ident("Some") && p.elems.len()==1 && matches!(&p.elems[0],Pat::Tuple(t) if t.attrs.is_empty() && t.elems.len()==2 && matches!(&t.elems[0],Pat::Wild(w) if w.attrs.is_empty()) && matches!(&t.elems[1],Pat::Ident(i) if i.ident=="mask" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())))
        && latent_filter(&let_.expr)
        && matches!(branch.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Assign(a),Some(_))] if a.attrs.is_empty() && index(&a.left,"current","i") && path(&a.right,"mask"))
        && point_read_branch(otherwise)
}

pub fn import_layout(source: &str) -> Result<Vec<InitialCell>, String> {
    let support = super::faq_cone::import_support(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let f = file
        .items
        .iter()
        .find_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "observe" => Some(f),
            _ => None,
        })
        .ok_or("FAQ observe")?;
    let [_, Stmt::Item(Item::Const(ports)), ..] = f.block.stmts.as_slice() else {
        return Err("FAQ ports declaration".into());
    };
    let expected: syn::Type = syn::parse_quote!([(u8, u8); 6]);
    if ports.ident != "PORTS"
        || !ports.attrs.is_empty()
        || ports.ty.to_token_stream().to_string() != expected.to_token_stream().to_string()
    {
        return Err("FAQ ports type".into());
    }
    let Expr::Array(array) = ports.expr.as_ref() else {
        return Err("FAQ ports array".into());
    };
    if !array.attrs.is_empty() || array.elems.len() != 6 {
        return Err("FAQ ports arity".into());
    }
    let mut port_values = Vec::new();
    for entry in &array.elems {
        let Expr::Tuple(pair) = entry else {
            return Err("FAQ port pair".into());
        };
        if !pair.attrs.is_empty() || pair.elems.len() != 2 {
            return Err("FAQ port shape".into());
        }
        let x = natural(&pair.elems[0], &BTreeMap::new())?;
        let y = natural(&pair.elems[1], &BTreeMap::new())?;
        if x > 255 || y > 255 {
            return Err("FAQ port u8 bounds".into());
        }
        port_values.push((x, y));
    }
    let starts: Vec<_> = f
        .block
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match s {
            Stmt::Local(l) if matches!(&l.pat,Pat::Ident(p) if p.ident=="current") => Some(i),
            _ => None,
        })
        .collect();
    let [start] = starts.as_slice() else {
        return Err("FAQ init current scope".into());
    };
    super::faq_forward::initialized_array(&f.block.stmts[*start], "current", 256)?;
    let Stmt::Expr(Expr::ForLoop(loop_), None) =
        f.block.stmts.get(start + 1).ok_or("FAQ init loop")?
    else {
        return Err("FAQ init for loop".into());
    };
    let Pat::Tuple(bindings) = loop_.pat.as_ref() else {
        return Err("FAQ init for pattern".into());
    };
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !bindings.attrs.is_empty()
        || bindings.elems.len() != 2
        || !matches!(&bindings.elems[0],Pat::Ident(i) if i.ident=="i" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
        || !matches!(&bindings.elems[1],Pat::Reference(r) if r.attrs.is_empty() && r.mutability.is_none() && matches!(r.pat.as_ref(),Pat::Ident(p) if p.ident=="needed" && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none()))
        || !enumeration(&loop_.expr)
    {
        return Err("FAQ init loop source".into());
    }
    let [
        Stmt::Expr(Expr::If(skip), None),
        x_stmt,
        y_stmt,
        Stmt::Expr(Expr::If(branch), None),
    ] = loop_.body.stmts.as_slice()
    else {
        return Err("FAQ init loop body".into());
    };
    if !skip.attrs.is_empty()
        || skip.else_branch.is_some()
        || !matches!(skip.cond.as_ref(),Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op,syn::UnOp::Not(_)) && path(&u.expr,"needed"))
        || !matches!(skip.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Continue(c),Some(_))] if c.attrs.is_empty() && c.label.is_none())
    {
        return Err("FAQ init skip".into());
    }
    let x_expr = conversion(x_stmt, "x")?;
    let y_expr = conversion(y_stmt, "y")?;
    let Expr::Let(let_) = branch.cond.as_ref() else {
        return Err("FAQ init port condition".into());
    };
    if !branch.attrs.is_empty()
        || branch
            .else_branch
            .as_ref()
            .is_none_or(|(_, other)| !latent_and_reader(other))
        || !let_.attrs.is_empty()
        || !matches!(let_.pat.as_ref(),Pat::TupleStruct(p) if p.attrs.is_empty() && p.path.is_ident("Some") && p.elems.len()==1 && matches!(&p.elems[0],Pat::Ident(i) if i.ident=="port" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none()))
        || !position(&let_.expr)
    {
        return Err("FAQ init port lookup".into());
    }
    if !matches!(branch.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Assign(a),Some(_))] if a.attrs.is_empty() && index(&a.left,"current","i") && index(&a.right,"port_masks","port"))
    {
        return Err("FAQ init port write".into());
    }
    let mut layout = Vec::new();
    let mut vars = BTreeMap::new();
    for (i, &needed) in support[0].iter().enumerate() {
        if !needed {
            continue;
        }
        vars.insert(
            "i".to_owned(),
            Value::Nat(u64::try_from(i).map_err(|_| "FAQ init index")?),
        );
        let x = natural(x_expr, &vars)?;
        let y = natural(y_expr, &vars)?;
        if x > 255 || y > 255 {
            return Err("FAQ init coordinate overflow".into());
        }
        layout.push((i, x, y, port_values.iter().position(|&p| p == (x, y))));
    }
    Ok(layout)
}
pub fn translate(source: &str) -> Result<String, String> {
    let layout = import_layout(source)?;
    let rows = layout
        .iter()
        .map(|(i, x, y, p)| {
            format!(
                "({i}, {x}, {y}, {})",
                p.map_or_else(|| "None".to_owned(), |v| format!("Some {v}"))
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!(
        r#"definition rust_faq_init_sources :: "(nat \<times> nat \<times> nat \<times> nat option) list" where
  "rust_faq_init_sources = [{rows}]"

definition rust_faq_init_value :: "nat \<Rightarrow> nat \<Rightarrow> 64 word list \<Rightarrow> ((nat \<times> nat) \<times> 64 word) option \<Rightarrow> ((nat \<times> nat) \<Rightarrow> bool) \<Rightarrow> 64 word option" where
  "rust_faq_init_value frame lane masks latent reader =
    (if lane \<ge> 256 \<or> length masks \<noteq> 6 then None else
      case List.find (\<lambda>entry. fst entry = lane) rust_faq_init_sources of
        None \<Rightarrow> Some 0
      | Some (i,x,y,port) \<Rightarrow> (case port of Some p \<Rightarrow> Some (masks ! p)
          | None \<Rightarrow> (case latent of
              Some (pos,value) \<Rightarrow> if pos = (x,y) then Some value else
                (case rust_chart_point frame (x,y) of None \<Rightarrow> None | Some physical \<Rightarrow> Some (if reader physical then NOT 0 else 0))
            | None \<Rightarrow> (case rust_chart_point frame (x,y) of None \<Rightarrow> None | Some physical \<Rightarrow> Some (if reader physical then NOT 0 else 0)))))"
"#
    ))
}
