//! Source-directed SAT caller guard and cancellation/refusal model.
use syn::{BinOp, Expr, ImplItem, Item, Pat, Stmt};

fn path(e: &Expr, s: &str) -> bool {
    matches!(e,Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(s))
}
fn number(e: &Expr) -> Option<u64> {
    match e {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            syn::Lit::Int(i) if i.suffix().is_empty() => i.base10_parse().ok(),
            _ => None,
        },
        _ => None,
    }
}
fn method<'a>(
    e: &'a Expr,
    receiver: &str,
    name: &str,
    count: usize,
) -> Option<&'a syn::ExprMethodCall> {
    match e {
        Expr::MethodCall(m)
            if m.attrs.is_empty()
                && path(&m.receiver, receiver)
                && m.method == name
                && m.turbofish.is_none()
                && m.args.len() == count =>
        {
            Some(m)
        }
        _ => None,
    }
}
fn member<'a>(e: &'a Expr, id: &str) -> Option<&'a Expr> {
    match e {
        Expr::Field(f)
            if f.attrs.is_empty() && matches!(&f.member,syn::Member::Named(n) if n==id) =>
        {
            Some(&f.base)
        }
        _ => None,
    }
}
fn dead(e: &Expr) -> bool {
    member(e, "dead_leaf").is_some_and(|v| path(v, "self"))
}
fn some_dead(block: &syn::Block) -> bool {
    matches!(block.stmts.as_slice(),[Stmt::Expr(Expr::Return(r),Some(_))] if r.attrs.is_empty() && matches!(r.expr.as_deref(),Some(Expr::Call(c)) if c.attrs.is_empty() && path(&c.func,"Some") && c.args.len()==1 && dead(&c.args[0])))
}
fn cancel(s: &Stmt) -> bool {
    matches!(s,Stmt::Expr(Expr::If(i),None) if i.attrs.is_empty() && i.else_branch.is_none() && method(&i.cond,"self","poll_advance_cancellation",0).is_some() && some_dead(&i.then_branch))
}
pub(crate) fn local<'a>(s: &'a Stmt, name: &str) -> Option<&'a Expr> {
    match s {
        Stmt::Local(l)
            if l.attrs.is_empty()
                && matches!(&l.pat,Pat::Ident(p) if p.attrs.is_empty() && p.ident==name && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none()) =>
        {
            l.init
                .as_ref()
                .filter(|i| i.diverge.is_none())
                .map(|i| i.expr.as_ref())
        }
        _ => None,
    }
}
fn columns<'a>(e: &'a Expr, name: &str) -> Option<&'a syn::ExprMethodCall> {
    let Expr::MethodCall(m) = e else { return None };
    if !m.attrs.is_empty()
        || m.method != name
        || m.turbofish.is_some()
        || m.args.len() != 1
        || !path(&m.args[0], "node")
        || !member(&m.receiver, "node_columns").is_some_and(|x| path(x, "self"))
    {
        return None;
    };
    Some(m)
}
fn eq_num(e: &Expr, variable: &str) -> Option<u64> {
    let Expr::Binary(b) = e else { return None };
    if !b.attrs.is_empty() || !matches!(b.op, BinOp::Eq(_)) {
        return None;
    };
    let ok = if variable == "step_exp" {
        path(&b.left, variable)
    } else {
        columns(&b.left, "level").is_some()
    };
    if ok { number(&b.right) } else { None }
}
fn population(e: &Expr) -> Option<(u64, u64)> {
    let Expr::MethodCall(m) = e else { return None };
    let Expr::Paren(p) = m.receiver.as_ref() else {
        return None;
    };
    let Expr::Range(r) = p.expr.as_ref() else {
        return None;
    };
    if !m.attrs.is_empty()
        || m.method != "contains"
        || m.turbofish.is_some()
        || m.args.len() != 1
        || !matches!(&m.args[0],Expr::Reference(x) if x.attrs.is_empty() && x.mutability.is_none() && columns(&x.expr,"population").is_some())
        || !p.attrs.is_empty()
        || !r.attrs.is_empty()
        || !matches!(r.limits, syn::RangeLimits::Closed(_))
    {
        return None;
    };
    Some((number(r.start.as_deref()?)?, number(r.end.as_deref()?)?))
}
fn stat_increment(s: &Stmt, field: &str) -> bool {
    matches!(s,Stmt::Expr(Expr::Binary(b),Some(_)) if b.attrs.is_empty() && matches!(b.op,BinOp::AddAssign(_)) && number(&b.right)==Some(1) && member(&b.left,field).and_then(|e|member(e,"scheduler")).and_then(|e|member(e,"stats")).is_some_and(|e|path(e,"self")))
}
fn closed_condition(root: &Expr) -> bool {
    let mut work = vec![root];
    while let Some(e) = work.pop() {
        match e {
            Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::And(_)) => {
                work.push(&b.left);
                work.push(&b.right);
            }
            Expr::Let(l) if method(&l.expr, "self", "try_closed_parent_action", 1).is_some() => {
                return true;
            }
            _ => {}
        }
    }
    false
}

pub(crate) fn method_item<'a>(f: &'a syn::File, n: &str) -> Result<&'a syn::ImplItemFn, String> {
    method_item_with_attrs(f, n, &[])
}

fn method_item_with_attrs<'a>(
    f: &'a syn::File,
    n: &str,
    attrs: &[syn::Attribute],
) -> Result<&'a syn::ImplItemFn, String> {
    let mut items = f
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Impl(v) if v.trait_.is_none() && matches!(v.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine")) => Some(&v.items),
            _ => None,
        })
        .flatten()
        .filter_map(|i| match i {
            ImplItem::Fn(m) if m.sig.ident == n => Some(m),
            _ => None,
        });
    let item = items.next().ok_or("SAT caller missing")?;
    if items.next().is_some()
        || item
            .attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .ne(attrs.iter())
    {
        return Err("SAT caller ambiguity".into());
    };
    Ok(item)
}

// Connect the root scheduler's public wrapper to the checked parent branch.
// The two preceding experimental guards are source-checked as disjoint from
// the SAT exponent/level. The imported continuation begins at that branch.
fn normalize_tuple_statement(stmt: &Stmt) -> Stmt {
    let mut result = stmt.clone();
    if let Stmt::Local(local) = &mut result
        && let Some(init) = &mut local.init
        && let Expr::Tuple(tuple) = init.expr.as_mut()
        && tuple.elems.trailing_punct()
    {
        tuple.elems.pop_punct();
    }
    result
}
fn check_entry_path(file: &syn::File) -> Result<(), String> {
    let wrapper = method_item(file, "dispatch_packed_parent_h1")?;
    let signature: syn::Signature = syn::parse_quote!(fn dispatch_packed_parent_h1(&mut self, node: NodeId, step_exp: u32) -> Option<NodeId>);
    let mut actual = wrapper.sig.clone();
    if actual.inputs.trailing_punct() {
        actual.inputs.pop_punct();
    }
    if actual != signature {
        return Err("SAT dispatch wrapper signature".into());
    }
    let [instrumentation, Stmt::Expr(tail, None)] = wrapper.block.stmts.as_slice() else {
        return Err("SAT dispatch wrapper body".into());
    };
    let expected_instrumentation: Stmt = syn::parse_quote! {
        #[cfg(test)]
        super::discovery::packed::PACKED_PARENT_ATTEMPTS.with(|count| count.set(count.get() + 1));
    };
    if *instrumentation != expected_instrumentation
        || !method(tail, "self", "try_packed_parent_h1", 2)
            .is_some_and(|m| path(&m.args[0], "node") && path(&m.args[1], "step_exp"))
    {
        return Err("SAT dispatch wrapper delegation".into());
    }
    let owner = method_item(file, "try_packed_parent_h1")?;
    let [
        ordered_default,
        ordered_experimental,
        Stmt::Expr(Expr::If(first), None),
        Stmt::Expr(Expr::If(second), None),
        Stmt::Expr(Expr::If(target), None),
        extinction,
        ordered_fallback,
        packed_fallback,
        ..,
    ] = owner.block.stmts.as_slice()
    else {
        return Err("SAT preceding branch shape".into());
    };
    let expected_default: Stmt = syn::parse_quote! {
        #[cfg(not(any(test, feature = "experimental-future")))]
        let (ordered, packed) = super::DEFAULT_EXACT_JOINS;
    };
    let expected_experimental: Stmt = syn::parse_quote! {
        #[cfg(any(test, feature = "experimental-future"))]
        let (ordered, packed) = (self.future_state.experimental.exact_separator_join, self.future_state.experimental.exact_parent_join_h1);
    };
    // The additional one-tick search must be disjoint from the four-tick
    // action even on refusal. Check the whole branch including its feature gate.
    let expected_extinction: Stmt = syn::parse_quote! {
        #[cfg(all(
            feature = "experimental-future",
            feature = "packed-leaf",
            feature = "authoritative-d4",
            not(feature = "pressure-short-prefix")
        ))]
        if ordered && step_exp == 0 && self.node_columns.level(node) == 4
            && self.future_state.experimental.constraint_separator.miter_parent
        {
            if let Some(result) = self.try_parent_extinction(node) {
                return Some(result);
            }
            if self.allocation_failed() {
                return Some(self.dead_leaf);
            }
        }
    };
    // When the level-4/exponent-2 action refuses, these two source
    // branches skip the ordered shortcut and return None to the scheduler.
    let expected_ordered_fallback: Stmt = syn::parse_quote! {
        if ordered && step_exp <= 1 && self.node_columns.level(node) == 4 {
            return self.try_exact_separator_parent(node, if step_exp == 0 { 1 } else { 2 });
        }
    };
    let expected_packed_fallback: Stmt = syn::parse_quote! {
        if !packed || self.node_columns.level(node) != 3 || step_exp != 0 { return None; }
    };
    let expected_first: syn::ExprIf = syn::parse_quote! {
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.constraint_separator.enabled && step_exp == 1 && self.node_columns.level(node) == 4 && let Some(result) = self.try_constraint_separator_parent(node) { return Some(result); }
    };
    let expected_second: syn::ExprIf = syn::parse_quote! {
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.constraint_separator.enabled && step_exp == 2 && self.node_columns.level(node) == 5 && let Some(result) = self.try_deep_constraint_parent(node) { return Some(result); }
    };
    if *ordered_default != expected_default
        || *extinction != expected_extinction
        || *ordered_fallback != expected_ordered_fallback
        || *packed_fallback != expected_packed_fallback
        || normalize_tuple_statement(ordered_experimental)
            != normalize_tuple_statement(&expected_experimental)
        || first.attrs != expected_first.attrs
        || *first.cond != *expected_first.cond
        || first.else_branch.is_some()
        || second.attrs != expected_second.attrs
        || *second.cond != *expected_second.cond
        || second.else_branch.is_some()
        || !matches!(first.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Return(r),Some(_))] if r.attrs.is_empty() && matches!(r.expr.as_deref(),Some(Expr::Call(c)) if c.attrs.is_empty() && path(&c.func,"Some") && c.args.len()==1 && path(&c.args[0],"result")))
        || !matches!(second.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Return(r),Some(_))] if r.attrs.is_empty() && matches!(r.expr.as_deref(),Some(Expr::Call(c)) if c.attrs.is_empty() && path(&c.func,"Some") && c.args.len()==1 && path(&c.args[0],"result")))
        || !closed_condition(&target.cond)
    {
        return Err("SAT preceding branch may intercept guarded action".into());
    }
    Ok(())
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    check_entry_path(&file)?;
    check_symmetric_publication(&file)?;
    let f = method_item(&file, "try_closed_parent_action")?;
    let expected: syn::Signature =
        syn::parse_quote!(fn try_closed_parent_action(&mut self,node: NodeId)->Option<NodeId>);
    if f.sig != expected {
        return Err("SAT caller signature".into());
    }
    let [
        first,
        guards,
        scalar,
        crop,
        hits,
        result,
        second,
        Stmt::Expr(tail, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("SAT caller body".into());
    };
    if !stat_increment(guards, "closed_action_guards")
        || !stat_increment(hits, "closed_action_hits")
    {
        return Err("SAT caller statistics".into());
    }
    if !cancel(first) || !cancel(second) {
        return Err("SAT caller cancellation".into());
    }
    let scalar = local(scalar, "scalar").ok_or("SAT kernel selector")?;
    if !matches!(scalar,Expr::MethodCall(m) if m.attrs.is_empty() && m.method=="is_scalar" && m.turbofish.is_none() && m.args.is_empty() && matches!(m.receiver.as_ref(),Expr::Call(c) if c.attrs.is_empty() && c.args.is_empty() && super::syntax_path::expression_path(&c.func, &["crate", "hashlife", "kernels", "KernelSet", "selected"])))
    {
        return Err("SAT kernel selection".into());
    }
    let Expr::Try(t) = local(crop, "crop").ok_or("SAT caller crop")? else {
        return Err("SAT crop propagation".into());
    };
    let Expr::Call(c) = t.expr.as_ref() else {
        return Err("SAT crop call".into());
    };
    if !t.attrs.is_empty()
        || !c.attrs.is_empty()
        || !super::syntax_path::expression_path(&c.func, &["closed_action", "centered_crop"])
        || c.args.len() != 3
        || !method(&c.args[0], "self", "packed_parent_words", 1)
            .is_some_and(|m| path(&m.args[0], "node"))
        || !path(&c.args[2], "scalar")
    {
        return Err("SAT caller crop arguments".into());
    }
    let ticks = number(&c.args[1]).ok_or("SAT caller ticks")?;
    let Expr::Call(tile) = local(result, "result").ok_or("SAT caller materialization")? else {
        return Err("SAT caller materialize call".into());
    };
    if !tile.attrs.is_empty()
        || !path(&tile.func, "tile_node")
        || tile.args.len() != 3
        || !path(&tile.args[0], "self")
        || !path(&tile.args[1], "crop")
        || number(&tile.args[2]) != Some(8)
        || !matches!(tail,Expr::Call(c) if c.attrs.is_empty() && path(&c.func,"Some") && c.args.len()==1 && path(&c.args[0],"result"))
    {
        return Err("SAT caller materialization flow".into());
    }
    let owner = method_item(&file, "try_packed_parent_h1")?;
    let guards: Vec<_> = owner
        .block
        .stmts
        .iter()
        .filter_map(|s| match s {
            Stmt::Expr(Expr::If(i), None) if closed_condition(&i.cond) => Some(i),
            _ => None,
        })
        .collect();
    let [guard] = guards.as_slice() else {
        return Err("SAT dispatch guard ambiguity".into());
    };
    if !guard.attrs.is_empty()
        || guard.else_branch.is_some()
        || !matches!(guard.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Return(r),Some(_))] if matches!(r.expr.as_deref(),Some(Expr::Call(c)) if c.attrs.is_empty() && path(&c.func,"Some") && c.args.len()==1 && path(&c.args[0],"result")))
    {
        return Err("SAT dispatch guard return".into());
    }
    let mut work = vec![guard.cond.as_ref()];
    let mut terms = Vec::new();
    while let Some(e) = work.pop() {
        match e {
            Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::And(_)) => {
                work.push(&b.right);
                work.push(&b.left)
            }
            _ => terms.push(e),
        }
    }
    if terms.len() != 4 {
        return Err("SAT dispatch conjunction".into());
    }
    let exponent = eq_num(terms[0], "step_exp").ok_or("SAT dispatch exponent")?;
    let level = eq_num(terms[1], "level").ok_or("SAT dispatch level")?;
    let (lo, hi) = population(terms[2]).ok_or("SAT dispatch population")?;
    if lo > hi {
        return Err("SAT dispatch population range".into());
    }
    if !matches!(terms[3],Expr::Let(l) if l.attrs.is_empty() && matches!(l.pat.as_ref(),Pat::TupleStruct(p) if p.attrs.is_empty() && p.path.is_ident("Some") && p.elems.len()==1 && matches!(&p.elems[0],Pat::Ident(i) if i.attrs.is_empty() && i.ident=="result" && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())) && method(&l.expr,"self","try_closed_parent_action",1).is_some_and(|m|path(&m.args[0],"node")))
    {
        return Err("SAT dispatch call".into());
    }
    Ok(format!(
        r#"definition rust_sat_caller :: "64 word list \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> 'a \<Rightarrow> (64 word \<Rightarrow> 'a) \<Rightarrow> 'a option" where
  "rust_sat_caller words scalar cancel_before cancel_after dead materialize =
    (if cancel_before then Some dead else case rust_sat_dispatch_center words {ticks} scalar of None \<Rightarrow> None | Some crop \<Rightarrow> Some (if cancel_after then dead else materialize crop))"

definition rust_sat_dispatch_guard :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_sat_dispatch_guard exponent level population \<longleftrightarrow> exponent = {exponent} \<and> level = {level} \<and> {lo} \<le> population \<and> population \<le> {hi}"

definition rust_sat_caller_or_continue :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 'a option \<Rightarrow> 'a \<Rightarrow> 'a" where
  "rust_sat_caller_or_continue exponent level population action continuation =
    (if rust_sat_dispatch_guard exponent level population then (case action of Some r \<Rightarrow> r | None \<Rightarrow> continuation) else continuation)"

definition rust_symmetric_publication :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> 'a \<Rightarrow> 'a \<Rightarrow> ('a \<Rightarrow> 'b) \<Rightarrow> ('b \<times> 'a) option \<times> 'a" where
  "rust_symmetric_publication enabled symmetric failed cancelled after result dead pack =
    (if failed \<or> cancelled then (None, dead)
     else (if enabled \<and> symmetric then Some (pack result, result) else None, if enabled \<and> symmetric \<and> after then dead else result))"
"#
    ))
}

// This checks the local publication suffix, not the solver or weak-cache GC.
fn check_symmetric_publication(file: &syn::File) -> Result<(), String> {
    let expected_item: syn::ImplItemFn = syn::parse_quote! {
        #[cfg(any(test, feature = "experimental-future"))]
        pub(in crate::hashlife) fn try_constraint_separator_parent(&mut self, node: NodeId,) -> Option<NodeId> { }
    };
    let f = method_item_with_attrs(
        file,
        "try_constraint_separator_parent",
        &expected_item.attrs,
    )?;
    if f.vis != expected_item.vis || f.sig != expected_item.sig {
        return Err("pointed caller configuration or signature".into());
    }
    let expected: syn::Block = syn::parse_quote!({
        if self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        let result = tile_node(self, crop, 8);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return Some(self.dead_leaf);
        }
        #[cfg(all(feature = "authoritative-d4", feature = "compact-node-index"))]
        if self.shape_stabilizer(self.node_columns.identity_ref(result)) != 1 {
            use crate::probe_table::ProbeKey;
            let packed = self.node_columns.packed_key(result);
            let _published = self.publish_optional_cache(
                |engine| &engine.result_caches.materialized_packed,
                |engine| &mut engine.result_caches.materialized_packed,
                packed,
                packed.fingerprint(),
                result,
            );
            #[cfg(feature = "future-memory-audit")]
            if _published {
                self.stats.result_cache.symmetric_publications += 1;
            }
            if self.poll_advance_cancellation() {
                return Some(self.dead_leaf);
            }
        }
        self.stats.scheduler.constraint_separator.hits += 1;
        Some(result)
    });
    if !f.block.stmts.ends_with(&expected.stmts) {
        return Err("pointed symmetric publication flow".into());
    }
    Ok(())
}
