//! Source projection of committed-jump admission and post-jump decisions.
//! The synchronous jump and reclamation implementation are opaque.
use syn::{Expr, Item, Stmt, parse_quote};

pub fn translate(
    session: &str,
    owner: &str,
    errors: &str,
    runtime: &str,
    cancellation: &str,
) -> Result<String, String> {
    let parse = |s| syn::parse_file(s).map_err(|e| e.to_string());
    let session = parse(session)?;
    let owner = parse(owner)?;
    let errors = parse(errors)?;
    let runtime = parse(runtime)?;
    let cancellation = parse(cancellation)?;
    for name in [
        "into_jump_polled_advance",
        "into_jump_polled_advance_interruptible",
    ] {
        let f = session.items.iter().filter_map(|item| match item { Item::Impl(i) if matches!(i.self_ty.as_ref(), syn::Type::Path(p) if p.path.is_ident("HashLifeSession")) => Some(i), _ => None }).flat_map(|i| &i.items).filter_map(|item| match item { syn::ImplItem::Fn(f) if f.sig.ident == name => Some(f), _ => None }).collect::<Vec<_>>();
        let constructor: Stmt = if name == "into_jump_polled_advance" {
            parse_quote!(let mut advance = tail_advance::begin(self, generations, None);)
        } else {
            parse_quote!(let mut advance = tail_advance::begin(self, generations, Some([pause, stop]));)
        };
        let expected: [Stmt; 4] = [
            parse_quote!(let valid = self.current_root.is_some() && self.current_generation.checked_add(generations).is_some();),
            constructor,
            parse_quote!(advance.enable_jump_boundaries(valid);),
            Stmt::Expr(parse_quote!(advance), None),
        ];
        if f.len() != 1 || f[0].block.stmts != expected {
            return Err(format!("changed {name} admission"));
        }
    }
    let setters: Vec<_> = owner.items.iter().filter_map(|item| match item {
        Item::Impl(i) if matches!(i.self_ty.as_ref(), syn::Type::Path(p) if p.path.is_ident("HashLifeOwnedAdvance")) => Some(i), _ => None,
    }).flat_map(|i| &i.items).filter_map(|item| match item {
        syn::ImplItem::Fn(f) if f.sig.ident == "enable_jump_boundaries" => Some(f), _ => None,
    }).collect();
    let setter: syn::Block = parse_quote!({
        self.split_jumps = enabled;
        #[cfg(feature = "reserved-gc-step")]
        let prepared = self.reserved.stream().is_some();
        #[cfg(feature = "reserved-gc-step")]
        let preparing = matches!(&self.reserved, ReservedState::Preparation(_));
        #[cfg(not(feature = "reserved-gc-step"))]
        let prepared = false;
        #[cfg(not(feature = "reserved-gc-step"))]
        let preparing = false;
        if enabled
            && !prepared
            && !preparing
            && let Owner::Session(session) = &self.owner
            && session.allocated_bytes() < session.limits.soft_memory_bytes
        {
            self.phase = Phase::Advance;
        }
    });
    if setters.len() != 1
        || setters[0].attrs != [parse_quote!(#[cfg(feature = "gc-between-jumps")])]
        || setters[0].block != setter
    {
        return Err("changed jump admission setter".into());
    }
    let poll = super::gc_reserved::method(&owner, "HashLifeOwnedAdvance", "poll")?;
    let Some(Stmt::Expr(Expr::Match(m), None)) = poll.last() else {
        return Err("missing phase dispatch".into());
    };
    let Some(arm) = m
        .arms
        .iter()
        .find(|arm| arm.pat == parse_quote!(Phase::Advance))
    else {
        return Err("missing advance phase".into());
    };
    let Expr::Block(body) = arm.body.as_ref() else {
        return Err("missing advance body".into());
    };
    let expected: [Stmt; 3] = [
        parse_quote!(let already = session.current_generation.saturating_sub(self.starting_generation);),
        parse_quote!(let remaining = self.generations.saturating_sub(already);),
        parse_quote!(#[cfg(feature = "gc-between-jumps")] let remaining = if self.split_jumps && remaining != 0 { 1_u64 << remaining.trailing_zeros() } else { remaining };),
    ];
    if !body.block.stmts.windows(3).any(|w| w == expected) {
        return Err("changed jump length".into());
    }
    let dispatch: [Stmt; 3] = [
        parse_quote!(#[cfg(feature = "gc-between-jumps")] let deferred = self.split_jumps;),
        parse_quote!(#[cfg(not(feature = "gc-between-jumps"))] let deferred = false;),
        parse_quote!(let result = match &self.cancellation {
            Some([pause, stop]) => session.advance_root_interruptible_impl(remaining, pause, stop, deferred, deferred,),
            None => session.advance_root_impl(remaining, deferred, deferred),
        };),
    ];
    if !body.block.stmts.windows(3).any(|w| w == dispatch) {
        return Err("changed inner dispatch".into());
    }
    let inner = super::gc_reserved::method(&runtime, "HashLifeSession", "advance_root_impl")?;
    let guard: Stmt = parse_quote!(if !defer_collection
        || wide_allocated_bytes(self.engine.allocated_bytes()) >= self.limits.hard_memory_bytes
    {
        self.collect_before_allocation();
    });
    let post: Stmt = parse_quote!(if !defer_collection {
        self.current_root = self.engine.maybe_collect_active_run(
            self.current_root,
            self.limits.soft_memory_bytes,
            self.limits.hard_memory_bytes,
        );
    });
    if !inner.contains(&guard) || !inner.contains(&post) {
        return Err("changed outer collection guard".into());
    }
    let Some(Stmt::Expr(Expr::While(loop_body), None)) = inner
        .iter()
        .find(|s| matches!(s, Stmt::Expr(Expr::While(_), None)))
    else {
        return Err("missing jump loop".into());
    };
    let Some(Stmt::Expr(Expr::If(after),None)) = loop_body.body.stmts.iter().find(|s| matches!(s, Stmt::Expr(Expr::If(i),None) if *i.cond == parse_quote!(!defer_collection && allocated_bytes > self.limits.soft_memory_bytes))) else { return Err("changed post-jump collection guard".into()) };
    let one_segment: Stmt = parse_quote!(if stop_after_segment && remaining != 0 {
        break;
    });
    if !loop_body.body.stmts.contains(&one_segment) {
        return Err("changed committed segment boundary".into());
    }
    if !loop_body.body.stmts.contains(&guard) || !after.then_branch.stmts.iter().any(|s| matches!(s, Stmt::Expr(Expr::Assign(a),Some(_)) if *a.left == parse_quote!(self.current_root))) { return Err("changed loop collection".into()) }
    let interrupt = super::gc_reserved::method(
        &cancellation,
        "HashLifeSession",
        "advance_root_interruptible_impl",
    )?;
    if !interrupt
        .contains(&parse_quote!(let result = self.advance_root_impl(delta, defer_collection, stop_after_segment);))
    {
        return Err("changed interruptible dispatch".into());
    }
    let expected: Stmt = parse_quote!(
        #[cfg(feature = "gc-between-jumps")]
        if self.split_jumps {
            let completed = session
                .current_generation
                .saturating_sub(self.starting_generation);
            match result {
                Ok(_) if completed < self.generations => {
                    if session.engine.at_gc_safepoint()
                        && session.engine.retained_roots.len() <= 1
                        && let Some(root) = session.current_root
                    {
                        session.engine.record_retained_root(root);
                    }
                    let at_boundary = session.engine.at_gc_safepoint()
                        && session.engine.retained_roots.len() <= 1
                        && session.engine.retained_roots.first().copied() == session.current_root;
                    self.phase = if at_boundary
                        && session.allocated_bytes() >= session.limits.soft_memory_bytes
                    {
                        Phase::Mark
                    } else {
                        Phase::Advance
                    };
                    return HashLifeAdvancePoll::Pending;
                }
                Ok(_) => {
                    let complete = Ok(SessionAdvanceStats {
                        requested_generations: self.generations,
                        completed_generations: completed,
                        starting_generation: self.starting_generation,
                        reached_generation: session.current_generation,
                    });
                    self.result = Some(complete);
                    self.phase = Phase::Done;
                    return HashLifeAdvancePoll::Complete(complete);
                }
                Err(error) => {
                    let failed = Err(super::advance_error::rebase_error(
                        error,
                        self.starting_generation,
                        self.generations,
                        session.current_generation,
                    ));
                    self.result = Some(failed);
                    self.phase = Phase::Done;
                    return HashLifeAdvancePoll::Complete(failed);
                }
            }
        }
    );
    if !body.block.stmts.contains(&expected) {
        return Err("changed committed boundary".into());
    }
    // Fail closed on every error variant, including retained error payloads.
    let Some(Item::Fn(rebase)) = errors
        .items
        .iter()
        .find(|item| matches!(item, Item::Fn(f) if f.sig.ident == "rebase_error"))
    else {
        return Err("missing error projection".into());
    };
    let expected: syn::Block = parse_quote!({
        let completed = reached.saturating_sub(start);
        match error {
            HashLifeAdvanceError::Cancelled { .. } => HashLifeAdvanceError::Cancelled {
                starting_generation: start,
                requested_delta: requested,
                completed_generations: completed,
                reached_generation: reached,
            },
            HashLifeAdvanceError::NotLoaded { .. } => HashLifeAdvanceError::NotLoaded {
                starting_generation: start,
                requested_delta: requested,
                completed_generations: completed,
                reached_generation: reached,
            },
            HashLifeAdvanceError::MemoryBudgetExceeded {
                allocated_bytes,
                limit_bytes,
                ..
            } => HashLifeAdvanceError::MemoryBudgetExceeded {
                starting_generation: start,
                requested_delta: requested,
                completed_generations: completed,
                requested_generation: start.saturating_add(requested),
                reached_generation: reached,
                allocated_bytes,
                limit_bytes,
            },
            HashLifeAdvanceError::GenerationOverflow { .. } => {
                HashLifeAdvanceError::GenerationOverflow {
                    starting_generation: start,
                    requested_delta: requested,
                    completed_generations: completed,
                    reached_generation: reached,
                }
            }
            HashLifeAdvanceError::CoordinateRangeExceeded { required_level, .. } => {
                HashLifeAdvanceError::CoordinateRangeExceeded {
                    starting_generation: start,
                    requested_delta: requested,
                    completed_generations: completed,
                    reached_generation: reached,
                    required_level,
                }
            }
            HashLifeAdvanceError::AllocationFailed {
                requested_bytes, ..
            } => HashLifeAdvanceError::AllocationFailed {
                starting_generation: start,
                requested_delta: requested,
                completed_generations: completed,
                reached_generation: reached,
                requested_bytes,
            },
            HashLifeAdvanceError::NodeIdExhausted { .. } => HashLifeAdvanceError::NodeIdExhausted {
                starting_generation: start,
                requested_delta: requested,
                completed_generations: completed,
                reached_generation: reached,
            },
            HashLifeAdvanceError::CanonicalReferenceExhausted { .. } => {
                HashLifeAdvanceError::CanonicalReferenceExhausted {
                    starting_generation: start,
                    requested_delta: requested,
                    completed_generations: completed,
                    reached_generation: reached,
                }
            }
        }
    });
    if *rebase.block != expected {
        return Err("changed error rebasing".into());
    }
    Ok(r#"definition rust_jump_admit :: "bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_jump_admit root no_overflow = (root \<and> no_overflow)"
definition rust_jump_mark :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_jump_mark safe root_count root_equal pressure = (safe \<and> root_count \<and> root_equal \<and> pressure)"
definition rust_jump_rebase :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat \<times> nat \<times> nat)" where
  "rust_jump_rebase start requested reached = (start,requested,reached-start,reached)"
definition rust_jump_phase_after :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> 'a \<Rightarrow> 'a \<Rightarrow> 'a" where
  "rust_jump_phase_after enabled prepared preparing owned below phase advance =
    (if enabled \<and> \<not> prepared \<and> \<not> preparing \<and> owned \<and> below then advance else phase)"
"#.to_owned())
}
