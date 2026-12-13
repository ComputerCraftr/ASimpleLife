//! Source-directed root discovery fast-exit/fall-through boundary.
use syn::{Expr, ImplItem, Item, Pat, Stmt};
fn path(e: &Expr, n: &str) -> bool {
    matches!(e,Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(n))
}
fn method<'a>(e: &'a Expr, n: &str, count: usize) -> Option<&'a syn::ExprMethodCall> {
    match e {
        Expr::MethodCall(m)
            if m.attrs.is_empty()
                && path(&m.receiver, "self")
                && m.method == n
                && m.turbofish.is_none()
                && m.args.len() == count =>
        {
            Some(m)
        }
        _ => None,
    }
}
fn result_pattern(p: &Pat) -> bool {
    matches!(p,Pat::TupleStruct(t) if t.attrs.is_empty() && t.path.is_ident("Some") && t.elems.len()==1 && matches!(&t.elems[0],Pat::Ident(i) if i.attrs.is_empty() && i.ident=="result" && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none()))
}

fn field<'a>(e: &'a Expr, name: &str) -> Option<&'a Expr> {
    match e {
        Expr::Field(f)
            if f.attrs.is_empty() && matches!(&f.member,syn::Member::Named(n) if n==name) =>
        {
            Some(&f.base)
        }
        _ => None,
    }
}
fn test_only_poison(s: &Stmt) -> bool {
    matches!(s,Stmt::Expr(Expr::MethodCall(m),Some(_)) if m.attrs.len()==1 && m.attrs[0].path().is_ident("cfg") && m.attrs[0].parse_args::<syn::Path>().is_ok_and(|p|p.is_ident("test")) && m.method=="with" && m.turbofish.is_none() && m.args.len()==1 && path(&m.receiver,"POISON_DEPENDENCY_EXPANSION"))
}

fn engine_method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Impl(owner) if owner.trait_.is_none() && matches!(owner.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine")) => Some(&owner.items),
        _ => None,
    }).flatten().filter_map(|item| match item {
        ImplItem::Fn(f) if f.sig.ident == name => Some(f), _ => None,
    });
    let f = found.next().ok_or_else(|| format!("missing {name}"))?;
    if found.next().is_some() || f.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err(format!("ambiguous or configured {name}"));
    }
    Ok(f)
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let f = engine_method(&file, "advance_power_of_two_recursive_in_scope")?;
    let guards:Vec<_>=f.block.stmts.iter().enumerate().filter_map(|(i,s)|match s {Stmt::Expr(Expr::If(g),None) if matches!(g.cond.as_ref(),Expr::Let(l) if method(&l.expr,"dispatch_packed_parent_h1",2).is_some())=>Some((i,g)),_=>None}).collect();
    let [(i, guard)] = guards.as_slice() else {
        return Err("SAT scheduler dispatch ambiguity".into());
    };
    let keys: Vec<_> = f.block.stmts[..*i]
        .iter()
        .filter_map(|s| match s {
            Stmt::Local(l) if matches!(&l.pat,Pat::Ident(p) if p.ident=="root_key") => Some(l),
            _ => None,
        })
        .collect();
    if !matches!(keys.as_slice(),[k] if k.attrs.is_empty() && matches!(&k.pat,Pat::Ident(p) if p.attrs.is_empty() && p.mutability.is_none() && p.by_ref.is_none() && p.subpat.is_none()) && matches!(&k.init,Some(init) if init.diverge.is_none() && matches!(init.expr.as_ref(),Expr::Tuple(t) if t.attrs.is_empty() && t.elems.len()==2 && path(&t.elems[0],"root_node") && path(&t.elems[1],"root_step_exp"))))
    {
        return Err("SAT scheduler root key".into());
    }
    let Expr::Let(test) = guard.cond.as_ref() else {
        return Err("SAT scheduler condition".into());
    };
    let dispatch =
        method(&test.expr, "dispatch_packed_parent_h1", 2).ok_or("SAT scheduler call")?;
    if !guard.attrs.is_empty()
        || guard.else_branch.is_some()
        || !test.attrs.is_empty()
        || !result_pattern(&test.pat)
        || !path(&dispatch.args[0], "root_node")
        || !path(&dispatch.args[1], "root_step_exp")
    {
        return Err("SAT scheduler dispatch guard".into());
    }
    let [
        Stmt::Expr(insert, Some(_)),
        Stmt::Expr(Expr::If(stats), None),
        Stmt::Expr(Expr::Return(ret), Some(_)),
    ] = guard.then_branch.stmts.as_slice()
    else {
        return Err("SAT scheduler fast-exit body".into());
    };
    if !method(insert, "insert_jump_result", 2)
        .is_some_and(|m| path(&m.args[0], "root_key") && path(&m.args[1], "result"))
        || !stats.attrs.is_empty()
        || stats.else_branch.is_some()
        || !matches!(stats.cond.as_ref(),Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op,syn::UnOp::Not(_)) && method(&u.expr,"allocation_failed",0).is_some())
        || !ret.attrs.is_empty()
        || !ret.expr.as_deref().is_some_and(|e| path(e, "result"))
    {
        return Err("SAT scheduler publication or return".into());
    }
    if !matches!(stats.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Binary(b),Some(_))] if b.attrs.is_empty() && matches!(b.op,syn::BinOp::AddAssign(_)) && matches!(b.right.as_ref(),Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u64>().ok()==Some(1))) && field(&b.left,"packed_parent_cold_joins").and_then(|e|field(e,"scheduler")).and_then(|e|field(e,"stats")).is_some_and(|e|path(e,"self")))
    {
        return Err("SAT scheduler statistics".into());
    }
    let tail = &f.block.stmts[*i + 1..];
    let mut tail = tail.iter();
    let first = tail.next().ok_or("SAT scheduler continuation")?;
    let next = if test_only_poison(first) {
        tail.next().ok_or("SAT scheduler continuation")?
    } else {
        first
    };
    let Stmt::Local(level) = next else {
        return Err("SAT scheduler fallback level".into());
    };
    if !level.attrs.is_empty()
        || !matches!(&level.pat,Pat::Ident(p) if p.attrs.is_empty() && p.ident=="level" && p.mutability.is_none() && p.by_ref.is_none() && p.subpat.is_none())
    {
        return Err("SAT scheduler fallback binding".into());
    }
    let init = level
        .init
        .as_ref()
        .filter(|init| init.diverge.is_none())
        .ok_or("SAT scheduler fallback initializer")?;
    let Expr::Cast(c) = init.expr.as_ref() else {
        return Err("SAT scheduler fallback cast".into());
    };
    let Expr::MethodCall(m) = c.expr.as_ref() else {
        return Err("SAT scheduler fallback level call".into());
    };
    let Expr::Field(field) = m.receiver.as_ref() else {
        return Err("SAT scheduler fallback columns".into());
    };
    if !c.attrs.is_empty()
        || !matches!(c.ty.as_ref(),syn::Type::Path(t) if t.qself.is_none() && t.path.is_ident("usize"))
        || !m.attrs.is_empty()
        || m.method != "level"
        || m.turbofish.is_some()
        || m.args.len() != 1
        || !path(&m.args[0], "root_node")
        || !field.attrs.is_empty()
        || !matches!(&field.member,syn::Member::Named(n) if n=="node_columns")
        || !path(&field.base, "self")
    {
        return Err("SAT scheduler fallback continuation".into());
    }
    Ok(r#"definition rust_sat_scheduler_root :: "'a option \<Rightarrow> 'a \<Rightarrow> 'a" where
  "rust_sat_scheduler_root dispatch continuation = (case dispatch of Some result \<Rightarrow> result | None \<Rightarrow> continuation)"
"#.into())
}

/// Check the root fast path's failure barrier before projecting publication.
/// The separately imported pressure model checks record_and_publish_jump_entry.
pub fn translate_publication(results: &str, memory: &str) -> Result<String, String> {
    use syn::parse_quote;
    let results = syn::parse_file(results).map_err(|e| e.to_string())?;
    let memory = syn::parse_file(memory).map_err(|e| e.to_string())?;
    let insertion = engine_method(&results, "insert_jump_result")?;
    let expected: syn::ImplItemFn = parse_quote! {
        pub(in crate::hashlife) fn insert_jump_result(&mut self, key: (NodeId, u32), result: NodeId) {
            if self.allocation_failed() { return; }
            let jump_probe = self.canonical_jump_probe(key);
            if self.allocation_failed() { return; }
            self.record_fingerprint_probe(jump_probe.used_cached_fingerprint, 1);
            let canonical_result = self.canonicalize_result_under_input_symmetry(
                result, jump_probe.node.symmetry, jump_probe.key.symmetry_admitted,
            );
            self.record_and_publish_jump_entry(jump_probe.key, jump_probe.fingerprint, PackedSymmetryKey {
                packed: canonical_result.node.packed,
                symmetry: canonical_result.node.symmetry,
            },);
        }
    };
    if insertion.sig != expected.sig
        || insertion.vis != expected.vis
        || insertion.block != expected.block
    {
        return Err("SAT root insertion guard or publication changed".into());
    }
    let poll = engine_method(&memory, "poll_advance_cancellation")?;
    let expected_poll: syn::ImplItemFn = parse_quote! {
        pub(super) fn poll_advance_cancellation(&mut self) -> bool {
            if self.advance_cancellation.as_ref().is_some_and(|tokens| {
                tokens.iter().any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
            }) {
                self.allocation_failure = Some(EngineAllocationFailure::Cancelled);
            }
            self.allocation_failed()
        }
    };
    if poll.sig != expected_poll.sig
        || poll.vis != expected_poll.vis
        || poll.block != expected_poll.block
    {
        return Err("SAT cancellation failure flag changed".into());
    }
    Ok(r#"definition rust_sat_poll_failed :: "bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_sat_poll_failed cancelled failed = (cancelled \<or> failed)"
definition rust_sat_fast_publication_gate :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_sat_fast_publication_gate failed_at_result failed_at_probe failed_at_canonical =
    (\<not> failed_at_result \<and> \<not> failed_at_probe \<and> \<not> failed_at_canonical)"
"#.into())
}
