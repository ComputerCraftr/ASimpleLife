//! Source-directed public FAQ session guard, debit and publication boundary.
use syn::{Expr, ImplItem, Item, Member, Pat, Stmt};

fn path(e: &Expr, n: &str) -> bool {
    matches!(e, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(n))
}
fn local<'a>(s: &'a Stmt, n: &str, mutable: bool) -> Option<&'a Expr> {
    let Stmt::Local(l) = s else { return None };
    if !l.attrs.is_empty()
        || !matches!(&l.pat,Pat::Ident(i) if i.attrs.is_empty() && i.ident==n && i.by_ref.is_none() && i.mutability.is_some()==mutable && i.subpat.is_none())
    {
        return None;
    }
    l.init
        .as_ref()
        .filter(|i| i.diverge.is_none())
        .map(|i| i.expr.as_ref())
}
fn method<'a>(e: &'a Expr, name: &str, args: usize) -> Option<&'a syn::ExprMethodCall> {
    match e {
        Expr::MethodCall(m)
            if m.attrs.is_empty()
                && m.method == name
                && m.turbofish.is_none()
                && m.args.len() == args =>
        {
            Some(m)
        }
        _ => None,
    }
}
fn field<'a>(e: &'a Expr, n: &str) -> Option<&'a Expr> {
    match e {
        Expr::Field(f) if f.attrs.is_empty() && matches!(&f.member,Member::Named(id) if id==n) => {
            Some(&f.base)
        }
        _ => None,
    }
}
fn guard(stmt: &Stmt, expected: &Expr) -> bool {
    matches!(stmt,Stmt::Expr(Expr::If(i),None) if i.attrs.is_empty() && i.else_branch.is_none() && *i.cond==*expected && matches!(i.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Return(r),Some(_))] if r.attrs.is_empty() && r.expr.as_deref().is_some_and(|e|path(e,"None"))))
}
fn same(stmt: &Stmt, expected: Stmt) -> bool {
    *stmt == expected
}
fn memo_branch(stmt: &Stmt) -> bool {
    let Stmt::Expr(Expr::If(branch), None) = stmt else {
        return false;
    };
    let expected: syn::ExprIf = syn::parse_quote! {
        if let Some(memo) = memo && memo.owner == root && memo.owner_generation == owner_generation && memo.epoch == epoch && memo.generation == self.current_generation && memo.source_origin == source_origin && memo.chart_origin == origin && memo.demand == demand { }
    };
    if !branch.attrs.is_empty() || branch.else_branch.is_some() || *branch.cond != *expected.cond {
        return false;
    }
    let [
        cancel,
        binding,
        reads,
        factors,
        work,
        hit,
        Stmt::Expr(Expr::Return(ret), Some(_)),
    ] = branch.then_branch.stmts.as_slice()
    else {
        return false;
    };
    let cancel_expr: Expr = syn::parse_quote!(self.engine.poll_advance_cancellation());
    let valid_binding = matches!(local(binding,"result",true),Some(Expr::Field(f)) if f.attrs.is_empty() && matches!(&f.member,Member::Named(n) if n=="response") && path(&f.base,"memo"));
    guard(cancel, &cancel_expr)
        && valid_binding
        && same(reads, syn::parse_quote!(result.source_reads = 0;))
        && same(factors, syn::parse_quote!(result.factors = 0;))
        && same(work, syn::parse_quote!(result.work_bound = 1;))
        && same(hit, syn::parse_quote!(result.cache_hit = true;))
        && ret.attrs.is_empty()
        && matches!(ret.expr.as_deref(),Some(Expr::Call(c)) if c.attrs.is_empty() && path(&c.func,"Some") && c.args.len()==1 && path(&c.args[0],"result"))
}
fn source_call(stmt: &Stmt) -> bool {
    let Some(Expr::Try(t)) = local(stmt, "result", true) else {
        return false;
    };
    let Expr::Call(c) = t.expr.as_ref() else {
        return false;
    };
    if !t.attrs.is_empty()
        || !c.attrs.is_empty()
        || !super::syntax_path::expression_path(&c.func, &["faq_four_tick", "solve"])
        || c.args.len() != 3
        || !path(&c.args[0], "demand")
        || !path(&c.args[1], "factor_budget")
    {
        return false;
    }
    let Expr::Closure(closure) = &c.args[2] else {
        return false;
    };
    if !closure.attrs.is_empty()
        || closure.lifetimes.is_some()
        || closure.constness.is_some()
        || closure.asyncness.is_some()
        || closure.capture.is_some()
        || !matches!(closure.output, syn::ReturnType::Default)
        || closure.inputs.len() != 2
        || !matches!(&closure.inputs[0],Pat::Ident(i) if i.attrs.is_empty() && i.ident=="x" && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
        || !matches!(&closure.inputs[1],Pat::Ident(i) if i.attrs.is_empty() && i.ident=="y" && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
    {
        return false;
    }
    let Expr::Block(block) = closure.body.as_ref() else {
        return false;
    };
    if !block.attrs.is_empty() || block.label.is_some() {
        return false;
    }
    let [poison, Stmt::Expr(read, None)] = block.block.stmts.as_slice() else {
        return false;
    };
    // The test-only hook is checked, but its effects are not modeled.
    let expected_poison: Stmt = syn::parse_quote! {
        #[cfg(test)]
        POISON_FAQ_SOURCE.with(|poison| assert!(!poison.get(), "FAQ source acquisition was poisoned"));
    };
    if *poison != expected_poison {
        return false;
    }
    let Some(call) = method(read, "node_cell_alive", 5) else {
        return false;
    };
    let receiver_ok = field(&call.receiver, "engine").is_some_and(|base| path(base, "self"));
    let x: Expr = syn::parse_quote!(origin.0 + Coord::from(x));
    let y: Expr = syn::parse_quote!(origin.1 + Coord::from(y));
    receiver_ok
        && path(&call.args[0], "root")
        && matches!(&call.args[1],Expr::Field(f) if f.attrs.is_empty() && matches!(&f.member,Member::Named(n) if n=="current_origin_x") && path(&f.base,"self"))
        && matches!(&call.args[2],Expr::Field(f) if f.attrs.is_empty() && matches!(&f.member,Member::Named(n) if n=="current_origin_y") && path(&f.base,"self"))
        && call.args[3] == x
        && call.args[4] == y
}

/// Lower the cold and memoized caller control boundary. The emitted model
/// projects each result to its marked payload; cache provenance and the
/// immutable physical reader remain explicit proof obligations.
pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut fs=file.items.iter().filter_map(|i|match i {Item::Impl(x) if x.trait_.is_none() && matches!(x.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeSession"))=>Some(&x.items),_=>None}).flatten().filter_map(|i|match i {ImplItem::Fn(m) if m.sig.ident=="try_faq_four_tick_core"=>Some(m),_=>None});
    let mut wrappers = file.items.iter().filter_map(|item| match item {
        Item::Impl(x) if x.trait_.is_none() && matches!(x.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeSession")) => Some(&x.items), _ => None,
    }).flatten().filter_map(|item| match item { ImplItem::Fn(m) if m.sig.ident == "try_faq_four_tick" => Some(m), _ => None });
    let wrapper = wrappers.next().ok_or("FAQ diagnostic adapter")?;
    let expected_wrapper: syn::ImplItemFn = syn::parse_quote! {
        #[cfg(any(test, feature = "experimental-future"))]
        pub(in crate::hashlife) fn try_faq_four_tick(&mut self, origin: (Coord, Coord), demand: Demand, budget: usize,) -> Option<Response> {
            let options = &mut self.engine.future_state.experimental.constraint_separator;
            let enabled = options.faq_marked;
            let read_limit = options.read_limit;
            let mut memo = options.faq_memo.take();
            let result = self.try_faq_four_tick_core(origin, demand, budget, &mut memo, enabled, read_limit);
            self.engine.future_state.experimental.constraint_separator.faq_memo = memo;
            result
        }
    };
    if wrappers.next().is_some() || *wrapper != expected_wrapper {
        return Err("FAQ diagnostic adapter changed".into());
    }
    let contexts: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Struct(s) if s.ident == "MarkedFourTick" => Some(s),
            _ => None,
        })
        .collect();
    let expected_context: syn::ItemStruct = syn::parse_quote! {
        pub struct MarkedFourTick<'a> { session: &'a mut HashLifeSession, memo: Option<Memo>, alias: Option<((Coord, Coord), Demand)>, }
    };
    let [context] = contexts.as_slice() else {
        return Err("FAQ query context namespace".into());
    };
    if context.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || context.vis != expected_context.vis
        || context.generics != expected_context.generics
        || context.fields != expected_context.fields
    {
        return Err("FAQ query context changed".into());
    }
    let mut constructors = file.items.iter().filter_map(|item| match item {
        Item::Impl(x) if x.trait_.is_none() && matches!(x.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeSession")) => Some(&x.items), _ => None,
    }).flatten().filter_map(|item| match item { ImplItem::Fn(m) if m.sig.ident == "marked_four_tick" => Some(m), _ => None });
    let constructor = constructors.next().ok_or("FAQ query constructor")?;
    let expected_constructor: syn::ImplItemFn = syn::parse_quote! {
        pub fn marked_four_tick(&mut self) -> MarkedFourTick<'_> {
            MarkedFourTick { session: self, memo: None, alias: None, }
        }
    };
    if constructors.next().is_some()
        || constructor.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || constructor.vis != expected_constructor.vis
        || constructor.sig != expected_constructor.sig
        || constructor.block != expected_constructor.block
    {
        return Err("FAQ query constructor changed".into());
    }
    // The public context borrows the session and uses the same checked core.
    // Verify all branches so invalid geometry, cancellation and epoch change
    // cannot be mistaken for a successful scalar fallback.
    let methods = |name: &'static str| {
        file.items.iter().filter_map(|item| match item {
        Item::Impl(x) if x.trait_.is_none() && matches!(x.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.segments.last().is_some_and(|s| s.ident == "MarkedFourTick")) => Some(&x.items), _ => None,
    }).flatten().filter_map(move |item| match item { ImplItem::Fn(m) if m.sig.ident == name => Some(m), _ => None })
    };
    let mut queries = methods("query");
    let query = queries.next().ok_or("FAQ public query")?;
    let mut bindings = methods("bind_equivalent");
    let binding = bindings.next().ok_or("missing FAQ placement certificate")?;
    let expected_binding: syn::ImplItemFn = syn::parse_quote! {
        pub fn bind_equivalent(
            &mut self,
            origin: (Coord, Coord),
            demand: Demand,
            budget: usize,
        ) -> Option<usize> {
            let primary = self.memo.as_ref()?;
            if primary.demand.weights != demand.weights || !faq_four_tick::valid_chart(demand) {
                return None;
            }
            let comparison = 4 * primary.response.coefficients.len();
            let candidate = self.session.try_faq_four_tick_core(
                origin,
                demand,
                budget.checked_sub(comparison)?,
                &mut None,
                true,
                usize::MAX,
            )?;
            if primary.response.coefficients != candidate.coefficients
                || primary.response.forward != candidate.forward
                || primary.response.reverse != candidate.reverse
                || self.session.engine.poll_advance_cancellation()
            {
                return None;
            }
            self.alias = Some((origin, demand));
            Some(candidate.work_bound + comparison)
        }

    };
    if bindings.next().is_some()
        || binding.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || binding.vis != expected_binding.vis
        || binding.sig != expected_binding.sig
        || binding.block != expected_binding.block
    {
        return Err("FAQ placement certification changed".into());
    }
    let expected_query: syn::ImplItemFn = syn::parse_quote! {
        pub fn query(&mut self, origin: (Coord, Coord), demand: Demand, budget: usize,) -> Option<Response> {
            origin.0.checked_add(15)?;
            origin.1.checked_add(15)?;
            if !faq_four_tick::valid_chart(demand) { return None; }
            let epoch = self.session.engine.arena_epoch;
            if self.alias == Some((origin, demand))
                && let Some(memo) = &mut self.memo
            {
                self.alias = Some((memo.chart_origin, memo.demand));
                memo.chart_origin = origin;
                memo.demand = demand;
            }
            if let Some(result) = self.session.try_faq_four_tick_core(origin, demand, budget, &mut self.memo, true, usize::MAX,) { if !result.cache_hit { self.alias = None; } return Some(result); }
            if self.session.engine.arena_epoch != epoch || self.session.engine.poll_advance_cancellation() { return None; }
            let words = sample_chart(self.session, origin).ok()?;
            let result = literal(words, demand)?;
            if self.session.engine.arena_epoch != epoch || self.session.engine.poll_advance_cancellation() { return None; }
            Some(result)
        }
    };
    if queries.next().is_some()
        || query.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || query.vis != expected_query.vis
        || query.sig != expected_query.sig
        || query.block != expected_query.block
    {
        return Err("FAQ public query boundary changed".into());
    }
    let f = fs.next().ok_or("FAQ session caller")?;
    let expected: syn::Signature = syn::parse_quote!(fn try_faq_four_tick_core(&mut self,origin:(Coord,Coord),demand:Demand,budget:usize,slot:&mut Option<Memo>,enabled:bool,read_limit:usize)->Option<Response>);
    let mut sig = f.sig.clone();
    if sig.inputs.trailing_punct() {
        sig.inputs.pop_punct();
    }
    if fs.next().is_some() || !f.attrs.is_empty() || sig != expected {
        return Err("FAQ session caller signature".into());
    }
    let [
        first,
        x_bound,
        y_bound,
        root,
        epoch,
        zero,
        source_origin,
        slot,
        fixed_slot,
        memo,
        memo_if,
        debit,
        remaining,
        solve,
        charge,
        last,
        publish,
        Stmt::Expr(result, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("FAQ session caller sequence".into());
    };
    let first_cond: Expr = syn::parse_quote!(
        !enabled || budget > read_limit || self.engine.poll_advance_cancellation()
    );
    let final_cond: Expr = syn::parse_quote!(
        self.engine.arena_epoch != epoch || self.engine.poll_advance_cancellation()
    );
    let zero_cond: Expr = syn::parse_quote!(budget == 0);
    if !guard(first, &first_cond)
        || !guard(zero, &zero_cond)
        || !guard(last, &final_cond)
        || !same(x_bound, syn::parse_quote!(origin.0.checked_add(15)?;))
        || !same(y_bound, syn::parse_quote!(origin.1.checked_add(15)?;))
        || !same(root, syn::parse_quote!(let root = self.current_root?;))
        || !same(
            epoch,
            syn::parse_quote!(let epoch = self.engine.arena_epoch;),
        )
        || !same(
            source_origin,
            syn::parse_quote!(let source_origin = (self.current_origin_x,self.current_origin_y);),
        )
        || !same(
            slot,
            syn::parse_quote!(#[cfg(feature = "resumable-gc")] let owner_generation = self.engine.node_columns.slot_generation(root);),
        )
        || !same(
            fixed_slot,
            syn::parse_quote!(#[cfg(not(feature = "resumable-gc"))] let owner_generation = 0_u32;),
        )
        || !same(memo, syn::parse_quote!(let memo = *slot;))
        || !memo_branch(memo_if)
        || !same(
            debit,
            syn::parse_quote!(let node_visit_bound = faq_four_tick::FIXED_SOURCE_READS.checked_mul(usize::try_from(self.engine.node_columns.level(root)).ok()?)?;),
        )
        || !same(
            remaining,
            syn::parse_quote!(let factor_budget = budget.checked_sub(node_visit_bound)?;),
        )
        || !source_call(solve)
        || !same(
            charge,
            syn::parse_quote!(result.work_bound = result.work_bound.checked_add(node_visit_bound)?;),
        )
        || !same(
            publish,
            syn::parse_quote!(*slot = Some(faq_four_tick::Memo {owner:root,owner_generation,epoch,generation:self.current_generation,source_origin,chart_origin:origin,demand,response:result,});),
        )
        || !matches!(result,Expr::Call(c) if c.attrs.is_empty() && path(&c.func,"Some") && c.args.len()==1 && path(&c.args[0],"result"))
    {
        return Err("FAQ session guard, budget, reader or publication changed".into());
    }
    // The response arrays are projected together in lane order, as in
    // rust_faq_response_arrays. The checked core supplies the second payload
    // only after debiting its complete source and factor work.
    Ok(r#"definition rust_faq_bind :: "bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> ('a \<times> nat) option \<Rightarrow> bool \<Rightarrow> 'a \<Rightarrow> nat option" where
  "rust_faq_bind same_weights valid budget candidate cancelled payload =
    (if \<not> same_weights \<or> \<not> valid \<or> budget < 4 * 64 then None else
      case candidate of None \<Rightarrow> None | Some (other,used) \<Rightarrow>
        if payload \<noteq> other \<or> cancelled then None else Some (used + 4 * 64))"

definition rust_faq_rekey :: "'k \<Rightarrow> 'k option \<Rightarrow> 'k \<Rightarrow> 'k \<times> 'k option" where
  "rust_faq_rekey primary alias requested =
    (if alias = Some requested then (requested,Some primary) else (primary,alias))"

definition rust_faq_keep_alias :: "bool \<Rightarrow> 'k option \<Rightarrow> 'k option" where
  "rust_faq_keep_alias hit alias = (if hit then alias else None)"

definition rust_faq_public_query :: "bool \<Rightarrow> bool \<Rightarrow> 'a option \<Rightarrow> bool \<Rightarrow> 'a option \<Rightarrow> bool \<Rightarrow> 'a option" where
  "rust_faq_public_query origin_ok valid fast before_ok literal after_ok =
    (if \<not> origin_ok \<or> \<not> valid then None else case fast of
      Some r \<Rightarrow> Some r | None \<Rightarrow>
        if \<not> before_ok \<or> \<not> after_ok then None else literal)"

definition rust_faq_session_caller :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> 'a \<Rightarrow> 'a \<Rightarrow> 'a option" where
  "rust_faq_session_caller enabled budget limit cancelled origin_ok root_ok memo_match memo_cancel level usize_max valid post_cancel epoch_ok memo_value fresh_value =
    (if \<not> enabled \<or> budget > limit \<or> budget > usize_max \<or> cancelled \<or> \<not> origin_ok \<or> \<not> root_ok \<or> budget = 0 then None
     else if memo_match then (if memo_cancel then None else Some memo_value)
     else if level > usize_max \<or> rust_faq_fixed_reads * level > usize_max \<or> rust_faq_fixed_reads * level > budget then None
     else case rust_faq_guarded_schedule valid (budget - rust_faq_fixed_reads * level) fresh_value of
       None \<Rightarrow> None | Some r \<Rightarrow> if post_cancel \<or> \<not> epoch_ok then None else Some r)"
"#.into())
}

/// Check the public sampler against the same arena reader used by the FAQ
/// closure.  Its immutable receiver excludes mutation by the sampler itself.
pub fn translate_sample_cell(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let methods: Vec<_> = file.items.iter().filter_map(|item| match item {
        Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeSession")) => Some(&i.items),
        _ => None,
    }).flatten().filter_map(|item| match item {
        ImplItem::Fn(m) if m.sig.ident == "sample_cell" => Some(m),
        _ => None,
    }).collect();
    let expected: syn::ImplItemFn = syn::parse_quote! {
        pub fn sample_cell(&self, x: Coord, y: Coord) -> Option<bool> {
            let root = self.current_root?;
            Some(self.engine.node_cell_alive(root, self.current_origin_x, self.current_origin_y, x, y),)
        }
    };
    let [method] = methods.as_slice() else {
        return Err("FAQ public sample method namespace".into());
    };
    if method.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || method.sig != expected.sig
        || method.vis != expected.vis
        || method.block != expected.block
    {
        return Err("FAQ public sample method changed".into());
    }
    Ok(r#"definition rust_faq_public_sample :: "'r option \<Rightarrow> ('r \<Rightarrow> int \<Rightarrow> int \<Rightarrow> bool) \<Rightarrow> int \<Rightarrow> int \<Rightarrow> bool option" where
  "rust_faq_public_sample root node x y = map_option (\<lambda>r. node r x y) root"
"#.into())
}
