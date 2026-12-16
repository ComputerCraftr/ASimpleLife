//! Scope: control of the reserved stream's root identity and GC exclusion.
//! The allocation transaction and tile producer are opaque. Their data
//! correctness and panic freedom are separate obligations.
pub use super::gc_reserved_join::translate_vacancy;
use syn::{Expr, Item, Stmt, parse_quote};

pub(super) fn method<'a>(file: &'a syn::File, ty: &str, name: &str) -> Result<&'a [Stmt], String> {
    method_with_cfg(file, ty, name, false)
}
pub(super) fn method_with_cfg<'a>(
    file: &'a syn::File,
    ty: &str,
    name: &str,
    resumable: bool,
) -> Result<&'a [Stmt], String> {
    let expected: Vec<syn::Attribute> = if resumable {
        vec![parse_quote!(#[cfg(feature = "resumable-gc")])]
    } else {
        vec![]
    };
    method_with_attrs(file, ty, name, &expected)
}
pub(super) fn method_with_attrs<'a>(
    file: &'a syn::File,
    ty: &str,
    name: &str,
    expected: &[syn::Attribute],
) -> Result<&'a [Stmt], String> {
    Ok(method_item_with_attrs(file, ty, name, expected)?
        .block
        .stmts
        .as_slice())
}
pub(super) fn method_item_with_attrs<'a>(
    file: &'a syn::File,
    ty: &str,
    name: &str,
    expected: &[syn::Attribute],
) -> Result<&'a syn::ImplItemFn, String> {
    let mut found = None;
    for item in &file.items {
        if let Item::Impl(i) = item
            && matches!(&*i.self_ty,syn::Type::Path(t) if t.path.is_ident(ty))
            && i.trait_.is_none()
        {
            for item in &i.items {
                if let syn::ImplItem::Fn(f) = item
                    && f.sig.ident == name
                    && (!i.attrs.is_empty()
                        || f.attrs
                            .iter()
                            .filter(|a| !a.path().is_ident("doc"))
                            .ne(expected.iter())
                        || found.replace(f).is_some())
                {
                    return Err(format!("ambiguous {ty}::{name}"));
                }
            }
        }
    }
    found.ok_or_else(|| format!("missing {name}"))
}
fn assertion(s: &Stmt, expected: &[Expr]) -> Result<(), String> {
    use syn::parse::Parser;
    let Stmt::Macro(m) = s else {
        return Err("missing assertion".into());
    };
    let name = if expected.len() == 1 {
        "assert"
    } else {
        "assert_eq"
    };
    if !m.attrs.is_empty() || !m.mac.path.is_ident(name) {
        return Err("missing release-mode assertion".into());
    }
    let args = syn::punctuated::Punctuated::<Expr, syn::Token![,]>::parse_terminated
        .parse2(m.mac.tokens.clone())
        .map_err(|e| e.to_string())?;
    if args.len() != expected.len() + 1
        || !args.iter().take(expected.len()).eq(expected)
        || !matches!(args.last(),Some(Expr::Lit(l)) if matches!(l.lit,syn::Lit::Str(_)))
    {
        return Err(format!("unsupported {name}"));
    }
    Ok(())
}
fn flag(s: &Stmt) -> Result<&'static str, String> {
    if *s == parse_quote!(s.engine.scheduler_active = true;) {
        Ok("True")
    } else if *s == parse_quote!(s.engine.scheduler_active = false;) {
        Ok("False")
    } else {
        Err("missing scheduler exclusion flag".into())
    }
}

pub fn translate(stream: &str, memory: &str, owner: &str, errors: &str) -> Result<String, String> {
    translate_for(stream, memory, owner, errors, None, false)
}

pub fn translate_block(
    stream: &str,
    memory: &str,
    owner: &str,
    errors: &str,
    arena_pool: (&str, &str),
) -> Result<String, String> {
    super::gc_reserved_join::verify(arena_pool.0, arena_pool.1)?;
    super::gc_reserved_join::verify_lease(stream, arena_pool.0, arena_pool.1)?;
    translate_for(stream, memory, owner, errors, Some(arena_pool), false)
}

pub fn translate_block_stack(
    stream: &str,
    memory: &str,
    owner: &str,
    errors: &str,
    arena_pool: (&str, &str),
) -> Result<String, String> {
    super::gc_reserved_join::verify(arena_pool.0, arena_pool.1)?;
    super::gc_reserved_join::verify_lease(stream, arena_pool.0, arena_pool.1)?;
    translate_for(stream, memory, owner, errors, Some(arena_pool), true)
}
fn translate_for(
    stream: &str,
    memory: &str,
    owner: &str,
    errors: &str,
    arena_pool: Option<(&str, &str)>,
    stack: bool,
) -> Result<String, String> {
    let parse = |s| syn::parse_file(s).map_err(|e| e.to_string());
    let stream = parse(stream)?;
    let memory = parse(memory)?;
    let owner = parse(owner)?;
    let errors = parse(errors)?;
    if [&stream, &memory, &owner, &errors]
        .into_iter()
        .any(|f| f.attrs.iter().any(|a| !a.path().is_ident("doc")))
    {
        return Err("configured GC source".into());
    }
    let [Stmt::Expr(safe, None)] = method(&memory, "HashLifeEngine", "at_gc_safepoint")? else {
        return Err("safepoint body".into());
    };
    if *safe != parse_quote!(!self.scheduler_active && !self.allocation_transaction_active) {
        return Err("changed safepoint".into());
    }
    let [
        abort_plan,
        deferred,
        root,
        Stmt::Expr(Expr::If(start), None),
        generation,
        saved,
        growth,
        Stmt::Expr(Expr::If(growth_branch), None),
        cap,
        begin,
        build,
        check,
        restore,
        Stmt::Expr(Expr::If(failed), None),
        pending,
        Stmt::Expr(Expr::If(late_cancel), None),
        clear_deferred,
        release,
        finish,
        publish,
        retain,
        x,
        y,
        advance,
        centered,
        epoch,
        clear_samples,
        Stmt::Expr(success, None),
    ] = method(&stream, "Stream", "poll")?
    else {
        return Err("reserved poll flow".into());
    };
    if *abort_plan
        != parse_quote!(
            #[cfg(feature = "future-memory-audit")]
            self.abort_relocation_plan(&mut s.engine);
        )
    {
        return Err("relocation preflight discard".into());
    }
    let expected_deferred: Stmt = parse_quote!(if let Some(Err(error)) = self.deferred {
        self.deferred = None;
        cleanup_failed_stream(s);
        self.started = false;
        return Some(Err(error));
    });
    if *deferred != expected_deferred {
        return Err("deferred failure cleanup".into());
    }
    if *root != parse_quote!(let root=s.current_root.or_invariant("exclusive step retains a root");)
        || *generation != parse_quote!(let start=s.current_generation;)
        || *start.cond != parse_quote!(!self.started)
        || !start.attrs.is_empty()
    {
        return Err("stream entry".into());
    }
    let [
        safe,
        retained,
        save_root,
        save_epoch,
        save_slot,
        mark,
        acquire,
    ] = start.then_branch.stmts.as_slice()
    else {
        return Err("start shape".into());
    };
    assertion(safe, &[parse_quote!(s.engine.at_gc_safepoint())])?;
    assertion(
        retained,
        &[
            parse_quote!(s.engine.retained_roots.as_slice()),
            parse_quote!([root]),
        ],
    )?;
    if *save_root != parse_quote!(self.source_root=root;)
        || *save_epoch != parse_quote!(self.source_epoch=s.engine.arena_epoch;)
        || *save_slot
            != parse_quote!(self.source_generation=s.engine.node_columns.slot_generation(root);)
        || *mark != parse_quote!(self.started=true;)
    {
        return Err("source identity capture".into());
    }
    let Some((_, other)) = &start.else_branch else {
        return Err("missing resume".into());
    };
    let Expr::Block(other) = &**other else {
        return Err("resume".into());
    };
    let [active, r, e, g] = other.block.stmts.as_slice() else {
        return Err("resume checks".into());
    };
    assertion(active, &[parse_quote!(s.engine.scheduler_active)])?;
    assertion(r, &[parse_quote!(root), parse_quote!(self.source_root)])?;
    assertion(
        e,
        &[
            parse_quote!(s.engine.arena_epoch),
            parse_quote!(self.source_epoch),
        ],
    )?;
    assertion(
        g,
        &[
            parse_quote!(s.engine.node_columns.slot_generation(root)),
            parse_quote!(self.source_generation),
        ],
    )?;
    let [store_failure, ret] = failed.then_branch.stmts.as_slice() else {
        return Err("error exit".into());
    };
    let expected_growth: syn::Block = parse_quote!({
        if !self.has_active_growth(&s.engine) {
            let cap = s
                .limits
                .hard_memory_bytes
                .saturating_sub(size_of::<HashLifeOwnedAdvance>() as u128);
            s.engine.begin_allocation_transaction(cap);
        }
        match self.poll_growth(&mut s.engine) {
            Ok(false) => return None,
            Ok(true) => {}
            Err(()) => {
                self.abort_staged_growth(&mut s.engine);
                self.growth_provisioned = false;
                self.growth_ready = false;
                s.engine.reject_allocation(1);
            }
        }
        let failure = s.take_reserved_segment_allocation_error(saved, start, 1);
        s.engine.allocation_hard_limit = s.limits.hard_memory_bytes;
        if let Some(err) = failure {
            self.deferred = Some(Err(err));
        }
        return None;
    });
    if growth_branch.then_branch != expected_growth {
        return Err("reserved growth flow".into());
    }
    if *growth
        != parse_quote!(let growth = self.has_active_growth(&s.engine) || self.needs_growth(&s.engine);)
    {
        return Err("growth selector".into());
    }
    if *growth_branch.cond != parse_quote!(growth) {
        return Err("growth condition".into());
    }
    if *late_cancel.cond
        != parse_quote!(cancellation.is_some_and(|tokens| {
            tokens
                .iter()
                .any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
        }))
    {
        return Err("late cancel condition".into());
    }
    if late_cancel.then_branch.stmts
        != [
            parse_quote!(self.deferred = Some(Ok(result));),
            parse_quote!(return None;),
        ]
    {
        return Err("late cancel body".into());
    }
    if *build
        != parse_quote!(let ready=match self.deferred { Some(Ok(result)) => Some(result), _ => self.build(&mut s.engine, root), };)
    {
        return Err("deferred result selection".into());
    }
    if *saved
        != parse_quote!(let saved=(s.current_root,s.current_origin_x,s.current_origin_y,start,s.root_is_centered,);)
        || *cap != parse_quote!(let cap=s.allocated_bytes().min(s.limits.hard_memory_bytes);)
        || *begin != parse_quote!(s.engine.begin_allocation_transaction(cap);)
        || *build
            != parse_quote!(let ready=match self.deferred {
            Some(Ok(result)) => Some(result),
            _ => self.build(&mut s.engine, root),
        };)
        || *check
            != parse_quote!(let failure=s.take_reserved_segment_allocation_error(saved,start,1);)
        || *restore != parse_quote!(s.engine.allocation_hard_limit=s.limits.hard_memory_bytes;)
        || !matches!(&*failed.cond,Expr::Let(l) if l.attrs.is_empty() && *l.pat==parse_quote!(Some(err)) && *l.expr==parse_quote!(failure))
        || failed.else_branch.is_some()
        || !failed.attrs.is_empty()
        || *store_failure != parse_quote!(self.deferred = Some(Err(err));)
        || *finish != parse_quote!(self.started=false;)
        || *ret != parse_quote!(return None;)
        || *pending != parse_quote!(let result=ready?;)
        || *clear_deferred != parse_quote!(self.deferred = None;)
        || *growth
            != parse_quote!(let growth = self.has_active_growth(&s.engine) || self.needs_growth(&s.engine);)
        || *growth_branch.cond != parse_quote!(growth)
        || growth_branch.else_branch.is_some()
        || *late_cancel.cond
            != parse_quote!(cancellation.is_some_and(|tokens| {
                tokens
                    .iter()
                    .any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
            }))
        || late_cancel.else_branch.is_some()
        || late_cancel.then_branch.stmts
            != [
                parse_quote!(self.deferred = Some(Ok(result));),
                parse_quote!(return None;),
            ]
        || *publish != parse_quote!(s.current_root=Some(result);)
        || *retain != parse_quote!(s.engine.record_retained_root(result);)
        || *x != parse_quote!(s.current_origin_x = self.origin.0;)
        || *y != parse_quote!(s.current_origin_y = self.origin.1;)
        || *centered != parse_quote!(s.root_is_centered = false;)
        || *clear_samples != parse_quote!(s.clear_cached_samples();)
        || *success
            != parse_quote!(Some(Ok(SessionAdvanceStats {
                requested_generations: 1,
                completed_generations: 1,
                starting_generation: start,
                reached_generation: start + 1,
            })))
        || *advance != parse_quote!(s.current_generation=start+1;)
        || *epoch != parse_quote!(s.checkpoint_epoch=s.checkpoint_epoch.wrapping_add(1);)
    {
        return Err("reserved publication".into());
    }
    let [Stmt::Expr(Expr::If(cancel), None), ..] = method(&owner, "HashLifeOwnedAdvance", "poll")?
    else {
        return Err("cancel branch".into());
    };
    if !cancel.attrs.is_empty()
        || cancel.else_branch.is_some()
        || *cancel.cond
            != parse_quote!(
                self.phase != Phase::Done
                    && !self.has_reserved_failure()
                    && self.cancellation.as_ref().is_some_and(|tokens| tokens
                        .iter()
                        .any(|token| token.load(Ordering::Relaxed)))
            )
        || method(&stream, "Stream", "is_started")?
            != [Stmt::Expr(parse_quote!(self.started), None)]
    {
        return Err("stream cancellation guard".into());
    }
    let cancel_stmts = if stack {
        super::gc_reserved_stack::cancel_body(&owner, cancel)?
    } else {
        cancel.then_branch.stmts.as_slice()
    };
    let [
        preparation_abort,
        reclaim,
        shape,
        Stmt::Expr(Expr::If(clear), None),
        reached,
        result,
        store,
        done,
        stop,
    ] = cancel_stmts
    else {
        return Err("cancel release".into());
    };
    // The owned scheduler must return directly on an unfinished stream;
    // reclamation is re-entered only after a completed tick has published.
    let owner_poll = method(&owner, "HashLifeOwnedAdvance", "poll")?;
    let [_, Stmt::Expr(Expr::Match(phases), None)] = owner_poll else {
        return Err("owned advance phase dispatch".into());
    };
    if *phases.expr != parse_quote!(self.phase) {
        return Err("owned advance phase selector".into());
    }
    let advance: Vec<_> = phases
        .arms
        .iter()
        .filter(|arm| arm.pat == parse_quote!(Phase::Advance))
        .collect();
    let [arm] = advance.as_slice() else {
        return Err("owned advance phase".into());
    };
    let Expr::Block(advance) = arm.body.as_ref() else {
        return Err("owned advance body".into());
    };
    let expected_owner: Stmt = parse_quote!(let Owner::Session(session) = &mut self.owner else {
        crate::invariant_failure!("owned session exists");
    };);
    let failure_slot: Expr = if arena_pool.is_some() {
        parse_quote!(session.engine.node_columns.join_first_mut())
    } else {
        parse_quote!(session.engine.node_columns.join_workspace.first_mut())
    };
    let expected_stream: Stmt = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        if let Some(cursor) = self.reserved.stream_mut() {
            let Some(result) = cursor.poll(session, self.cancellation.as_ref()) else {
                return HashLifeAdvancePoll::Pending;
            };
            match result {
                Ok(_) => {
                    let completed = session
                        .current_generation
                        .saturating_sub(self.starting_generation);
                    if completed < self.generations {
                        if let Some(next) = super::reserved_step::Stream::new(session) {
                            *cursor = next;
                            self.phase = Phase::Mark;
                            return HashLifeAdvancePoll::Pending;
                        }
                        // Preserve exact behavior if a later root no longer
                        // admits this optional stream. The ordinary path owns
                        // the remaining ticks; allocation is not promised.
                        #[cfg(feature = "future-memory-audit")]
                        { self.fallback_pending = true; }
                        self.reserved = ReservedState::Empty;
                        self.phase = Phase::Advance;
                        return HashLifeAdvancePoll::Pending;
                    }
                    let completed = Ok(SessionAdvanceStats {
                        requested_generations: self.generations,
                        completed_generations: completed,
                        starting_generation: self.starting_generation,
                        reached_generation: session.current_generation,
                    });
                    self.result = Some(completed);
                    self.phase = Phase::Done;
                    return HashLifeAdvancePoll::Complete(completed);
                }
                Err(error) => {
                    if self.auto_stream
                        && matches!(
                            error,
                            HashLifeAdvanceError::AllocationFailed { .. }
                                | HashLifeAdvanceError::MemoryBudgetExceeded { .. }
                        )
                    {
                        #[cfg(feature = "future-memory-audit")]
                        {
                            let failure = (
                                error,
                                session.engine.allocation_lifetime.last_denial,
                                session.engine.allocation_lifetime.strict_d4_failure,
                            );
                            if let Some(slot) = #failure_slot
                            {
                                slot.first_stream_failure = Some(failure);
                            }
                        }
                        // The failed stream has already restored the committed root and
                        // cleaned its unpublished owners. Retry through the exact path.
                        #[cfg(feature = "future-memory-audit")]
                        { self.fallback_pending = true; }
                        self.reserved = ReservedState::Empty;
                        self.auto_stream = false;
                        self.prepared_at_entry = false;
                        session.reserved_step = None;
                        self.phase = Phase::Advance;
                        return HashLifeAdvancePoll::Pending;
                    }
                    // A failed tick preserves the latest committed root.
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
    if advance.block.stmts.first() != Some(&expected_owner)
        || advance.block.stmts.get(1) != Some(&expected_stream)
    {
        return Err("reserved pending must not enter reclamation".into());
    }
    let clear_stmts: Vec<Stmt> = vec![
        parse_quote!(cursor.abort_growth(&mut session.engine);),
        parse_quote!(session.engine.allocation_hard_limit = session.limits.hard_memory_bytes;),
        parse_quote!(if cursor.is_started() {
            session.engine.scheduler_active = false;
        }),
    ];
    if *preparation_abort
        != parse_quote!(
            #[cfg(feature = "reserved-gc-step")]
            if let (Some(mut preparation), Owner::Session(session)) =
                (self.reserved.take_preparation(), &mut self.owner)
            {
                preparation.abort(session);
            }
        )
        || *reclaim
            != parse_quote!(if matches!(self.owner, Owner::Reclaim(_)) {
                let Owner::Reclaim(reclaim) = std::mem::replace(&mut self.owner, Owner::Vacant)
                else {
                    crate::invariant_failure!("owned reclamation exists");
                };
                self.released_bytes = self.released_bytes.saturating_add(reclaim.released_bytes());
                self.owner = Owner::Session(reclaim.into_session());
            })
        || *shape
            != parse_quote!(
                if matches!(self.phase, Phase::ShapeMark | Phase::ShapeReclaim)
                    && let Owner::Session(session) = &mut self.owner
                {
                    super::shape_reclaim::clear_mark(session);
                    session.pending_shape_reclaim = None;
                }
            )
        || clear.attrs != [parse_quote!(#[cfg(feature = "reserved-gc-step")])]
        || *reached
            != parse_quote!(let reached_generation = match &self.owner {
            Owner::Session(session) => session.current_generation,
            Owner::Reclaim(_) | Owner::Vacant => {
                crate::invariant_failure!("cancelled session exists")
            }
        };)
        || *result
            != parse_quote!(let result = Err(HashLifeAdvanceError::Cancelled {
            starting_generation: self.starting_generation,
            requested_delta: self.generations,
            completed_generations: reached_generation.saturating_sub(self.starting_generation),
            reached_generation,
        });)
        || *store != parse_quote!(self.result = Some(result);)
        || *done != parse_quote!(self.phase = Phase::Done;)
        || *stop
            != if stack {
                Stmt::Expr(parse_quote!(HashLifeAdvancePoll::Complete(result)), None)
            } else {
                parse_quote!(return HashLifeAdvancePoll::Complete(result);)
            }
        || clear.then_branch.stmts != clear_stmts
        || *clear.cond
            != parse_quote!(let (Some(cursor), Owner::Session(session)) = (self.reserved.stream_mut(), &mut self.owner))
        || clear.else_branch.is_some()
    {
        return Err("cancellation left GC excluded".into());
    }
    let cleanup: Vec<_> = stream
        .items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == "cleanup_failed_stream" => {
                Some(function)
            }
            _ => None,
        })
        .collect();
    let expected_cleanup: syn::Block = parse_quote!({
        session.engine.scheduler_active = false;
        let started = std::time::Instant::now();
        session.engine.begin_bounded_optional_release();
        session
            .engine
            .record_gc_engine_slice(crate::hashlife::gc::GC_SLICE_UNITS, 0);
        session.engine.stats.gc.record_slice_elapsed(started);
        session.engine.sample_allocation_lifetime();
        session
            .memory_budget
            .sync_retained(session.allocated_bytes());
    });
    if cleanup.len() != 1
        || !cleanup[0].attrs.iter().all(|a| a.path().is_ident("doc"))
        || *cleanup[0].block != expected_cleanup
    {
        return Err("bounded failure cleanup".into());
    }
    let inner = method(
        &errors,
        "HashLifeSession",
        "take_segment_allocation_error_inner",
    )?;
    if inner.len() != 9
        || inner[0] != parse_quote!(self.engine.poll_advance_cancellation();)
        || inner[1] != parse_quote!(let retained = self.allocated_bytes();)
        || inner[2] != parse_quote!(self.memory_budget.sync_retained(retained);)
        || inner[3] != parse_quote!(let failure = self.engine.take_allocation_failure()?;)
        || inner[4] != parse_quote!(let (root, origin_x, origin_y, generation, centered) = saved;)
        || inner[5]
            != parse_quote!(self.restore_segment_state(root, origin_x, origin_y, generation, centered);)
        || inner[6]
            != parse_quote!(if clear_transient {
                self.engine.clear_transient_state(false);
            })
        || inner[7] != parse_quote!(let completed_generations = generation - starting_generation;)
        || !matches!(&inner[8], Stmt::Expr(Expr::Call(_), None))
    {
        return Err("deferred error cleanup gate".into());
    }
    let guard = method(&owner, "HashLifeOwnedAdvance", "has_reserved_failure")?;
    let expected_guard: syn::Block = parse_quote!({
        #[cfg(feature = "reserved-gc-step")]
        {
            self.reserved
                .stream()
                .is_some_and(|cursor| cursor.has_pending_failure())
        }
        #[cfg(not(feature = "reserved-gc-step"))]
        {
            false
        }
    });
    if guard != expected_guard.stmts {
        return Err("pending failure guard".into());
    }
    let returned = method(&owner, "HashLifeOwnedAdvance", "into_session")?;
    let [.., failure, Stmt::Local(binding), renewal, last] = returned else {
        return Err("owned return statements".into());
    };
    let expected_failure: Stmt = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        let failed_stream = owner.has_reserved_failure();
    );
    let expected_renewal: Stmt = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        if owner.prepared_at_entry {
            let mut session = session;
            let reusable = owner.reserved.stream().is_some()
                && !failed_stream
                && matches!(
                    owner.result,
                    None | Some(Ok(_) | Err(HashLifeAdvanceError::Cancelled { .. }))
                );
            session.renew_step_rows(reusable);
            return session;
        }
    );
    if failure != &expected_failure
        || renewal != &expected_renewal
        || !binding.attrs.is_empty()
        || binding.pat != parse_quote!(session)
        || last != &Stmt::Expr(parse_quote!(session), None)
    {
        return Err("prepared return policy".into());
    }
    let Some(Expr::Match(return_match)) = binding.init.as_ref().map(|init| init.expr.as_ref())
    else {
        return Err("owned return".into());
    };
    let Some(arm) = return_match.arms.first() else {
        return Err("owned session arm".into());
    };
    let Expr::Block(block) = arm.body.as_ref() else {
        return Err("owned session body".into());
    };
    let expected_return_cleanup: Stmt = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        if failed_stream {
            super::reserved_step::cleanup_failed_stream(&mut session);
        } else if stream_started {
            session.engine.scheduler_active = false;
        }
    );
    let expected_return_abort: Stmt = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        if let Some(cursor) = owner.reserved.stream_mut() {
            cursor.abort_growth(&mut session.engine);
            session.engine.allocation_hard_limit = session.limits.hard_memory_bytes;
        }
    );
    let shape_phase: Stmt = parse_quote!(let shape_mark = matches!(owner.phase, Phase::ShapeMark | Phase::ShapeReclaim););
    let shape_release: Stmt = parse_quote!(if shape_mark {
        super::shape_reclaim::clear_mark(&mut session);
        session.pending_shape_reclaim = None;
    });
    if !returned.contains(&shape_phase)
        || block.block.stmts.first() != Some(&expected_return_abort)
        || block.block.stmts.get(1) != Some(&expected_return_cleanup)
        || block.block.stmts.get(2) != Some(&shape_release)
    {
        return Err("owned return failure cleanup".into());
    }
    let reserved_wrappers: Vec<_> = errors.items.iter().filter_map(|item| match item {
        syn::Item::Impl(owner) if matches!(owner.self_ty.as_ref(), syn::Type::Path(path) if path.path.is_ident("HashLifeSession")) => Some(owner),
        _ => None,
    }).flat_map(|owner| &owner.items).filter_map(|item| match item {
        syn::ImplItem::Fn(function) if function.sig.ident == "take_reserved_segment_allocation_error" => Some(function), _ => None,
    }).collect();
    let reserved_body: syn::Block = parse_quote!({
        self.take_segment_allocation_error_inner(saved, starting_generation, requested_delta, false)
    });
    if reserved_wrappers.len() != 1
        || reserved_wrappers[0].attrs != [parse_quote!(#[cfg(feature = "reserved-gc-step")])]
        || reserved_wrappers[0].block != reserved_body
    {
        return Err("reserved error deferral".into());
    }
    let need: syn::Block = if arena_pool.is_some() {
        parse_quote!({
            engine
                .node_columns
                .join_first()
                .and_then(|scratch| scratch.join.as_ref())
                .is_some_and(crate::hashlife::node::join_preflight::ReservedJoin::needs_capacity)
        })
    } else {
        parse_quote!({
            engine
                .node_columns
                .join_workspace
                .first()
                .and_then(|scratch| scratch.join.as_ref())
                .is_some_and(crate::hashlife::node::join_preflight::ReservedJoin::needs_capacity)
        })
    };
    let active: syn::Block = if arena_pool.is_some() {
        parse_quote!({
            engine
                .node_columns
                .join_first()
                .is_some_and(|scratch| scratch.growth.is_some())
        })
    } else {
        parse_quote!({
            engine
                .node_columns
                .join_workspace
                .first()
                .is_some_and(|scratch| scratch.growth.is_some())
        })
    };
    if method(&stream, "Stream", "needs_growth")? != need.stmts
        || method(&stream, "Stream", "has_active_growth")? != active.stmts
    {
        return Err("reserved growth selection".into());
    }
    let poll_growth: syn::Block = if arena_pool.is_some() {
        parse_quote!({
            with_join(engine, |scratch, engine, _| {
                self.poll_growth_in_workspace(engine, scratch)
            })
            .unwrap_or(Err(()))
        })
    } else {
        parse_quote!({
            let mut scratch = engine
                .node_columns
                .join_workspace
                .pop()
                .or_invariant("exclusive join workspace");
            let result = self.poll_growth_in_workspace(engine, &mut scratch);
            engine.node_columns.join_workspace.push(scratch);
            result
        })
    };
    if method(&stream, "Stream", "poll_growth")? != poll_growth.stmts {
        return Err("reserved growth workspace ownership".into());
    }
    let abort_growth: syn::Block = if arena_pool.is_some() {
        parse_quote!({
            with_join(engine, |scratch, engine, _| {
                let batch = scratch.growth.take();
                let active = batch.is_some();
                if let Some(batch) = batch {
                    engine.abort_atomic_node_batch(batch);
                }
                active
            })
            .unwrap_or(false)
        })
    } else {
        parse_quote!({
            let Some(mut scratch) = engine.node_columns.join_workspace.pop() else {
                return false;
            };
            let batch = scratch.growth.take();
            let active = batch.is_some();
            if let Some(batch) = batch {
                engine.abort_atomic_node_batch(batch);
            }
            engine.node_columns.join_workspace.push(scratch);
            active
        })
    };
    if method(&stream, "Stream", "abort_staged_growth")? != abort_growth.stmts {
        return Err("reserved growth abort ownership".into());
    }
    let budget: Stmt = if arena_pool.is_some() {
        parse_quote!(let mut budget = join_work_budget().ok_or(())?;)
    } else {
        parse_quote!(let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;)
    };
    let resume_dispatch = super::gc_reserved_join::resume_dispatch();
    let growth: syn::Block = parse_quote!({
        const QUOTA: usize = 256;
        #budget
        if scratch.growth.is_none() {
            let shapes = QUOTA.saturating_sub(engine.canonical_caches.free_shape_count);
            let arena = usize::from(engine.node_count() >= engine.node_columns.capacity());
            if engine
                .node_count()
                .checked_add(arena)
                .is_none_or(|n| n > engine.id_capacity.node_count)
                || engine
                    .canonical_caches
                    .shapes
                    .len()
                    .checked_add(shapes)
                    .is_none_or(|n| n > engine.id_capacity.canonical_count)
            {
                return Err(());
            }
            scratch.growth = engine
                .begin_atomic_node_batch(QUOTA, arena, shapes)
                .map_err(|_| ())?;
            if scratch.growth.is_none() {
                return Err(());
            }
            return Ok(false);
        }
        let batch = scratch.growth.as_mut().or_invariant("growth exists");
        if !self.growth_provisioned {
            self.growth_provisioned = engine
                .poll_batch_provision(batch, &mut budget)
                .map_err(|_| ())?;
            return Ok(false);
        }
        if !self.growth_ready {
            self.growth_ready = engine
                .poll_atomic_node_batch(batch, &mut budget)
                .map_err(|_| ())?;
            return Ok(false);
        }
        if !engine.publish_atomic_node_batch(&mut scratch.growth, &mut budget) {
            return Err(());
        }
        self.growth_provisioned = false;
        self.growth_ready = false;
        let join = scratch.join.as_mut().or_invariant("pending join");
        #resume_dispatch
        Ok(true)
    });
    if method(&stream, "Stream", "poll_growth_in_workspace")? != growth.stmts {
        return Err("reserved growth transaction".into());
    }
    super::gc_reserved_ticket::prepared_identity(&stream)?;
    let eligibility = super::gc_reserved_ticket::renewal_condition(&owner, &stream)?;
    let (stages, cache) = super::gc_reserved_ticket::stage_limit(&stream, arena_pool.is_some())?;
    let mut helpers = stream.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "crop_nibbles" => Some(f),
        _ => None,
    });
    let crop: syn::ItemFn = parse_quote! {
        fn crop_nibbles(bits: u16) -> [usize; 4] {
            let packed = (bits & 0xc3c3) | ((bits & 0x0c0c) << 2) | ((bits & 0x3030) >> 2);
            [0, 4, 8, 12].map(|shift| usize::from((packed >> shift) & 15))
        }
    };
    if helpers.next() != Some(&crop) || helpers.next().is_some() {
        return Err("changed packed crop permutation".into());
    }
    let acquire = flag(acquire)?;
    let release = flag(release)?;
    let abort = "True";
    Ok(format!(
        r#"definition rust_prepared_identity :: "nat list \<Rightarrow> nat list \<Rightarrow> bool" where
  "rust_prepared_identity saved current = (saved = current)"
definition rust_prepared_admit :: "nat list \<Rightarrow> nat list \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_prepared_admit saved current extra = (rust_prepared_identity saved current \<and> extra)"
definition rust_prepared_return ::
  "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat list \<Rightarrow> (nat list \<times> nat) option" where
  "rust_prepared_return admitted active failed outcome safe rooted nodes rows capacity current =
    (let reusable = active \<and> \<not> failed \<and> outcome
     in if admitted \<and> ({eligibility}) then Some (current, rows) else None)"
definition rust_reserved_nibble :: "16 word \<Rightarrow> nat \<Rightarrow> 16 word" where
  "rust_reserved_nibble bits q = (let packed = (bits AND 0xc3c3) OR
      push_bit 2 (bits AND 0x0c0c) OR drop_bit 2 (bits AND 0x3030)
    in drop_bit ([0,4,8,12] ! q) packed AND 15)"
{cache}definition rust_reserved_growth_poll :: "nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> (nat \<times> nat)" where
  "rust_reserved_growth_poll phase ready root =
    (if phase = 0 then (1, root) else if phase = 1 then (if ready then 2 else 1, root)
     else if phase = 2 then (if ready then 3 else 2, root) else (0, root))"
definition rust_reserved_stages :: nat where "rust_reserved_stages = {stages}"
definition rust_reserved_workspace :: "bool \<Rightarrow> 'a \<Rightarrow> 'a \<Rightarrow> 'a" where
  "rust_reserved_workspace started saved fresh = (if started then saved else fresh)"
definition rust_reserved_sibling_write :: "'a list \<Rightarrow> nat \<Rightarrow> 'a \<Rightarrow> 'a list" where
  "rust_reserved_sibling_write row i node = row[i := node]"
definition rust_reserved_sibling_join :: "'a list \<Rightarrow> 'a \<Rightarrow> 'a list" where
  "rust_reserved_sibling_join row node = [row ! 0, row ! 1, row ! 2, node]"
definition rust_reserved_cost :: "bool \<Rightarrow> nat" where
  "rust_reserved_cost tile = (if tile then 1024 else 32)"
definition rust_reserved_safe :: "bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_reserved_safe active tx = (\<not> active \<and> \<not> tx)"
definition rust_reserved_resume :: "bool \<Rightarrow> (nat \<times> 64 word \<times> 32 word) \<Rightarrow> (nat \<times> 64 word \<times> 32 word) \<Rightarrow> bool" where
  "rust_reserved_resume active saved current = (active \<and> saved = current)"
definition rust_reserved_failure_cleanup :: "nat \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> (bool \<times> nat \<times> nat \<times> 64 word)" where
  "rust_reserved_failure_cleanup root gen epoch = (False,root,gen,epoch)"
definition rust_reserved_poll :: "bool \<Rightarrow> bool \<Rightarrow> nat option \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> (bool \<times> nat \<times> nat \<times> 64 word)" where
  "rust_reserved_poll cancelled failed ready root gen epoch =
    (if cancelled then (False,root,gen,epoch) else if failed then ({abort},root,gen,epoch)
     else case ready of None \<Rightarrow> ({acquire},root,gen,epoch)
       | Some result \<Rightarrow> ({release},result,Suc gen,epoch + 1))"
definition rust_reserved_ready :: "nat option \<Rightarrow> nat option \<Rightarrow> nat option" where
  "rust_reserved_ready cached built = (case cached of Some result \<Rightarrow> Some result | None \<Rightarrow> built)"
definition rust_reserved_result_cache :: "bool \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_reserved_result_cache late_cancel result = (if late_cancel then Some result else None)"
definition rust_reserved_after_build :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> (bool \<times> nat \<times> nat \<times> 64 word)" where
  "rust_reserved_after_build late_cancel result root gen epoch =
    (if late_cancel then ({acquire},root,gen,epoch)
     else rust_reserved_poll False False (Some result) root gen epoch)"
"#
    ))
}

/// Source-bound projection of the rollback callee used by the reserved error
/// path. It covers session fields and sample invalidation, not arena liveness.
pub fn translate_restore(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    if file.attrs.iter().any(|attr| !attr.path().is_ident("doc")) {
        return Err("configured rollback source".into());
    }
    let signatures: Vec<_> = file.items.iter().filter_map(|item| match item {
        Item::Impl(implementation)
            if implementation.trait_.is_none()
                && matches!(implementation.self_ty.as_ref(), syn::Type::Path(path) if path.qself.is_none() && path.path.is_ident("HashLifeSession")) => Some(&implementation.items),
        _ => None,
    }).flatten().filter_map(|item| match item {
        syn::ImplItem::Fn(function) if function.sig.ident == "restore_segment_state" => Some(&function.sig),
        _ => None,
    }).collect();
    let signature: syn::Signature = parse_quote!(fn restore_segment_state(
        &mut self, root: Option<NodeId>, origin_x: Coord, origin_y: Coord,
        generation: u64, centered: bool,
    ));
    if signatures.as_slice() != [&signature] {
        return Err("changed rollback signature".into());
    }
    let expected: syn::Block = parse_quote!({
        self.current_root = root;
        self.current_origin_x = origin_x;
        self.current_origin_y = origin_y;
        self.current_generation = generation;
        self.root_is_centered = centered;
        self.clear_cached_samples();
    });
    let samples: syn::Block = parse_quote!({
        self.sampled_bounds = None;
        self.sampled_checkpoint = None;
    });
    if method(&file, "HashLifeSession", "restore_segment_state")? != expected.stmts
        || method(&file, "HashLifeSession", "clear_cached_samples")? != samples.stmts
    {
        return Err("changed reserved rollback or sample invalidation".into());
    }
    Ok(r#"definition rust_gc_restore_segment :: "nat option \<Rightarrow> int \<Rightarrow> int \<Rightarrow> 64 word \<Rightarrow> bool \<Rightarrow> (nat option \<times> int \<times> int \<times> 64 word \<times> bool \<times> nat option \<times> nat option)" where
  "rust_gc_restore_segment root x y generation centered = (root,x,y,generation,centered,None,None)"
"#.into())
}
