//! Scope: control of the reserved stream's root identity and GC exclusion.
//! The allocation transaction and tile producer are opaque. Their data
//! correctness and panic freedom are separate obligations.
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
                        || found.replace(f.block.stmts.as_slice()).is_some())
                {
                    return Err(format!("ambiguous {name}"));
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
        deferred,
        root,
        Stmt::Expr(Expr::If(start), None),
        generation,
        saved,
        cap,
        begin,
        build,
        check,
        restore,
        Stmt::Expr(Expr::If(failed), None),
        pending,
        late_cancel,
        clear_completed,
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
    let expected_deferred: Stmt = parse_quote!(if let Some(error) = self.pending_failure.take() {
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
    if *saved
        != parse_quote!(let saved=(s.current_root,s.current_origin_x,s.current_origin_y,start,s.root_is_centered,);)
        || *cap != parse_quote!(let cap=s.allocated_bytes().min(s.limits.hard_memory_bytes);)
        || *begin != parse_quote!(s.engine.begin_allocation_transaction(cap);)
        || *build
            != parse_quote!(let ready = match self.completed_result {
            Some(result) => Some(result),
            None => self.build(&mut s.engine, root),
        };)
        || *check
            != parse_quote!(let failure=s.take_reserved_segment_allocation_error(saved,start,1);)
        || *restore != parse_quote!(s.engine.allocation_hard_limit=s.limits.hard_memory_bytes;)
        || !matches!(&*failed.cond,Expr::Let(l) if l.attrs.is_empty() && *l.pat==parse_quote!(Some(err)) && *l.expr==parse_quote!(failure))
        || failed.else_branch.is_some()
        || !failed.attrs.is_empty()
        || *store_failure != parse_quote!(self.pending_failure = Some(err);)
        || *finish != parse_quote!(self.started=false;)
        || *ret != parse_quote!(return None;)
        || *pending != parse_quote!(let result=ready?;)
        || *late_cancel
            != parse_quote!(if cancellation.is_some_and(|tokens| {
                tokens
                    .iter()
                    .any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
            }) {
                self.completed_result = Some(result);
                return None;
            })
        || *clear_completed != parse_quote!(self.completed_result = None;)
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
    let [
        reclaim,
        shape,
        Stmt::Expr(Expr::If(clear), None),
        reached,
        result,
        store,
        done,
        stop,
    ] = cancel.then_branch.stmts.as_slice()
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
    let expected_stream: Stmt = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        if let Some(cursor) = &mut self.stream {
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
                        self.stream = None;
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
    let clear_stmt: Stmt = parse_quote!(session.engine.scheduler_active=false;);
    if *reclaim
        != parse_quote!(if matches!(self.owner, Owner::Reclaim(_)) {
            let Owner::Reclaim(reclaim) = std::mem::replace(&mut self.owner, Owner::Vacant) else {
                crate::invariant_failure!("owned reclamation exists");
            };
            self.released_bytes = reclaim.released_bytes();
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
        || *stop != parse_quote!(return HashLifeAdvancePoll::Complete(result);)
        || clear.then_branch.stmts.as_slice() != [clear_stmt]
        || *clear.cond
            != parse_quote!(self.stream.as_ref().is_some_and(|cursor|cursor.is_started()) && let Owner::Session(session)=&mut self.owner)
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
            self.stream
                .as_ref()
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
        let failed_stream = self.has_reserved_failure();
    );
    let expected_renewal: Stmt = parse_quote!(
        #[cfg(feature = "reserved-gc-step")]
        if self.prepared_at_entry {
            let mut session = session;
            let reusable = self.stream.is_some()
                && !failed_stream
                && matches!(
                    self.result,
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
    let Some(Expr::Match(returned)) = binding.init.as_ref().map(|init| init.expr.as_ref()) else {
        return Err("owned return".into());
    };
    let Some(arm) = returned.arms.first() else {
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
    if block.block.stmts.first() != Some(&expected_return_cleanup) {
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
    prepared_identity(&stream)?;
    let eligibility = renewal_condition(&owner, &stream)?;
    let (stages, cache) = stage_limit(&stream)?;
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
{cache}definition rust_reserved_stages :: nat where "rust_reserved_stages = {stages}"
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

// Project a new ticket only. An unprepared owner leaves any old ticket
// untouched and cannot issue a fresh one by explicitly selecting the stream.
fn renewal_condition(owner: &syn::File, stream: &syn::File) -> Result<String, String> {
    let mut constructors = owner.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "begin" => Some(f),
        _ => None,
    });
    let Some(begin) = constructors.next() else {
        return Err("missing owner constructor".into());
    };
    let [
        ..,
        stream_init,
        admitted,
        Stmt::Expr(Expr::Struct(value), None),
    ] = begin.block.stmts.as_slice()
    else {
        return Err("owner construction".into());
    };
    let fields: Vec<syn::FieldValue> = vec![
        parse_quote!(
            #[cfg(feature = "reserved-gc-step")]
            stream
        ),
        parse_quote!(#[cfg(feature = "reserved-gc-step")] prepared_at_entry: stream_admitted),
    ];
    if constructors.next().is_some()
        || !begin.attrs.is_empty()
        || !value.path.is_ident("HashLifeOwnedAdvance")
        || !value.fields.iter().take(2).eq(&fields)
        || stream_init
            != &parse_quote!(
                #[cfg(feature = "reserved-gc-step")]
                let stream = super::reserved_step::Stream::from_prepared(&session, generations);
            )
        || admitted
            != &parse_quote!(
                #[cfg(feature = "reserved-gc-step")]
                let stream_admitted = stream.is_some();
            )
    {
        return Err("prepared admission provenance".into());
    }
    let [take, Stmt::Expr(Expr::If(guard), None)] =
        method(stream, "HashLifeSession", "renew_step_rows")?
    else {
        return Err("renewal control".into());
    };
    if take != &parse_quote!(let Some(previous) = self.reserved_step.take() else { return; };)
        || !guard.attrs.is_empty()
        || guard.else_branch.is_some()
        || guard.then_branch.stmts != [parse_quote!(self.capture_step_rows(previous.row_limit);)]
    {
        return Err("renewal capture".into());
    }
    let mut condition = guard.cond.as_ref();
    let mut terms = Vec::new();
    let predicates: [(Expr, &str); 4] = [
        (
            parse_quote!(previous.row_limit <= self.engine.node_columns.capacity()),
            "rows \\<le> capacity",
        ),
        (
            parse_quote!(self.engine.node_count() <= previous.row_limit),
            "nodes \\<le> rows",
        ),
        (parse_quote!(self.current_root.is_some()), "rooted"),
        (parse_quote!(self.engine.at_gc_safepoint()), "safe"),
    ];
    for (expected, term) in predicates {
        let Expr::Binary(test) = condition else {
            return Err("renewal conjunction".into());
        };
        if !test.attrs.is_empty()
            || !matches!(test.op, syn::BinOp::And(_))
            || *test.right != expected
        {
            return Err("renewal predicate".into());
        }
        terms.push(term);
        condition = &test.left;
    }
    if condition != &parse_quote!(reusable) {
        return Err("renewal eligibility".into());
    }
    terms.push("reusable");
    terms.reverse();
    Ok(terms.join(" \\<and> "))
}

// Check the snapshot's fields and the admission predicate as a single source
// boundary. Geometry, workspace coverage and the engine's revision discipline
// remain separate assumptions; this does not establish revision monotonicity.
fn prepared_identity(stream: &syn::File) -> Result<(), String> {
    let reserve = method(stream, "HashLifeSession", "reserve_step_rows")?;
    if reserve.first() != Some(&parse_quote!(self.reserved_step = None;)) {
        return Err("prepared revocation".into());
    }
    let Some(Stmt::Expr(Expr::If(capture), None)) = reserve.get(reserve.len().saturating_sub(2))
    else {
        return Err("prepared capture".into());
    };
    let expected: Stmt = parse_quote!(self.reserved_step = Some(PreparedStep {
        root: self.current_root.or_invariant("reserved root exists"),
        generation: self.current_generation,
        arena_epoch: self.engine.arena_epoch,
        slot_revision: self.engine.node_columns.slot_revision(),
        shape_epoch: self.engine.canonical_caches.shape_epoch,
        shape_revision: self.engine.canonical_caches.shape_reuse_revision,
        node_count: self.engine.node_count(),
        shape_count: self.engine.canonical_caches.shapes.len(),
        node_index_len: self.engine.intern.len(),
        shape_index_len: self.engine.canonical_caches.shape_intern.len(),
        row_limit: rows,
    }););
    if *capture.cond != parse_quote!(ok)
        || !capture.attrs.is_empty()
        || capture.else_branch.is_some()
        || capture.then_branch.stmts.as_slice()
            != [
                parse_quote!(if let Some(slot) = staged_join {
                    self.engine.node_columns.join_workspace = slot;
                    self.memory_budget.sync_retained(self.allocated_bytes());
                }),
                parse_quote!(self.capture_step_rows(rows);),
            ]
        || method(stream, "HashLifeSession", "capture_step_rows")? != [expected]
        || reserve.last() != Some(&Stmt::Expr(parse_quote!(ok), None))
    {
        return Err("prepared identity capture".into());
    }
    let prepared = method(stream, "Stream", "from_prepared")?;
    if prepared.len() != 9
        || prepared[0] != parse_quote!(let prepared = s.reserved_step?;)
        || prepared[1] != parse_quote!(let root = s.current_root?;)
    {
        return Err("prepared admission entry".into());
    }
    let Stmt::Expr(Expr::If(refusal), None) = &prepared[2] else {
        return Err("prepared admission guard".into());
    };
    let expected_condition: Expr = parse_quote!(
        generations == 0
            || s.current_generation.checked_add(generations).is_none()
            || prepared.root != root
            || prepared.generation != s.current_generation
            || prepared.arena_epoch != s.engine.arena_epoch
            || prepared.slot_revision != s.engine.node_columns.slot_revision()
            || prepared.shape_epoch != s.engine.canonical_caches.shape_epoch
            || prepared.shape_revision != s.engine.canonical_caches.shape_reuse_revision
            || prepared.node_count != s.engine.node_count()
            || prepared.shape_count != s.engine.canonical_caches.shapes.len()
            || prepared.node_index_len != s.engine.intern.len()
            || prepared.shape_index_len != s.engine.canonical_caches.shape_intern.len()
            || prepared.row_limit < s.engine.node_count()
            || !s
                .engine
                .reserved_shape_mark_covers(prepared.row_limit.max(prepared.shape_count))
    );
    if *refusal.cond != expected_condition
        || !refusal.attrs.is_empty()
        || refusal.else_branch.is_some()
        || refusal.then_branch.stmts.as_slice() != [parse_quote!(return None;)]
    {
        return Err("prepared identity admission guard".into());
    }
    Ok(())
}

// Project the outer producer loop, retaining arbitrary charges for nested
// joins. Their individual operations are not inferred from the stage debit.
fn stage_limit(stream: &syn::File) -> Result<(u32, String), String> {
    let mut limits = stream.items.iter().filter_map(|item| match item {
        Item::Const(c) if c.ident == "BUILD_STEPS_PER_POLL" => Some(c),
        _ => None,
    });
    let c = limits.next().ok_or("missing stage limit")?;
    let Expr::Lit(value) = &*c.expr else {
        return Err("nonliteral stage limit".into());
    };
    let syn::Lit::Int(value) = &value.lit else {
        return Err("noninteger stage limit".into());
    };
    if limits.next().is_some() || !c.attrs.is_empty() || *c.ty != parse_quote!(u32) {
        return Err("ambiguous stage limit".into());
    }
    let workspace: syn::Block = parse_quote!({
        let slot = &mut engine.node_columns.join_workspace;
        let mut scratch = if self.workspace_started {
            slot.pop().or_invariant("exclusive join state")
        } else {
            slot.clear();
            self.workspace_started = true;
            let mut fresh = JoinWorkspace::default();
            fresh.empty_levels[0] = Some(engine.dead_leaf);
            fresh
        };
        let ready = self.build_slice(engine, root, &mut scratch);
        let slot = &mut engine.node_columns.join_workspace;
        assert!(
            slot.is_empty() && slot.capacity() == 1,
            "reserved join workspace"
        );
        slot.push(scratch);
        ready
    });
    if method(stream, "Stream", "build")? != workspace.stmts {
        return Err("reserved workspace ownership".into());
    }
    let [_, _, call, _, _, _, ready] = method(stream, "Stream", "build")? else {
        return Err("build wrapper".into());
    };
    if *call != parse_quote!(let ready = self.build_slice(engine, root, &mut scratch);)
        || *ready != Stmt::Expr(parse_quote!(ready), None)
    {
        return Err("build dispatch".into());
    }
    let [init, Stmt::Expr(Expr::ForLoop(stages), None), stop] =
        method(stream, "Stream", "build_slice")?
    else {
        return Err("stage loop".into());
    };
    let [
        charge,
        guard,
        debit,
        Stmt::Expr(Expr::Match(dispatch), None),
    ] = stages.body.stmts.as_slice()
    else {
        return Err("stage dispatch".into());
    };
    if *init != parse_quote!(let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;)
        || !stages.attrs.is_empty()
        || *stages.expr != parse_quote!(0..BUILD_STEPS_PER_POLL)
        || *charge
            != parse_quote!(let stage_units = if matches!(self.phase, BuildPhase::Tile { .. }) {1024} else {32};)
        || *guard
            != parse_quote!(if budget < stage_units {
                return None;
            })
        || *debit != parse_quote!(budget -= stage_units;)
        || *dispatch.expr != parse_quote!(&mut self.phase)
        || *stop != Stmt::Expr(parse_quote!(None), None)
    {
        return Err("changed stage debit".into());
    }
    let patterns: [syn::Pat; 4] = [
        parse_quote!(BuildPhase::Tile { checked }),
        parse_quote!(BuildPhase::Empty {
            index,
            skip,
            remaining,
            node,
        }),
        parse_quote!(BuildPhase::Crop {
            index,
            bits,
            next,
            children,
        }),
        parse_quote!(BuildPhase::Carry { node, depth, path }),
    ];
    if dispatch.arms.len() != patterns.len()
        || dispatch
            .arms
            .iter()
            .zip(&patterns)
            .any(|(arm, pat)| arm.pat != *pat || !arm.attrs.is_empty())
    {
        return Err("reserved phase partition".into());
    }
    let cache = super::gc_crop::lower(&dispatch.arms[2])?;
    let carry: syn::Arm = parse_quote!(
        BuildPhase::Carry { node, depth, path } => {
            let i = (*path & 3) as usize;
            let row = &mut self.siblings[*depth as usize];
            if i != 3 {
                row[i] = *node;
                self.phase = BuildPhase::Tile { checked: false };
                continue;
            }
            if *depth == self.level - 2
                && [row[1], row[2], *node]
                    .into_iter()
                    .all(|n| engine.node_columns.population(n) == 0)
            {
                return Some(row[0]);
            }
            let children = [row[0], row[1], row[2], *node];
            let join = scratch.join.get_or_insert_with(|| {
                crate::hashlife::node::join_preflight::ReservedJoin::new(engine, children)
            });
            let value = join.poll(engine, &mut budget)?;
            scratch.join = None;
            *node = value;
            if engine.allocation_failed() {
                return None;
            }
            if *depth == self.level - 2 {
                return Some(*node);
            }
            *depth += 1;
            *path >>= 2;
        },
    );
    if dispatch.arms.len() != 4
        || dispatch
            .arms
            .iter()
            .filter(|arm| {
                arm.attrs == carry.attrs && arm.pat == carry.pat && arm.body == carry.body
            })
            .count()
            != 1
    {
        return Err("reserved carry sibling ownership".into());
    }
    // Refuse resets, aliasing or additional uses of the remaining budget.
    #[derive(Default)]
    struct Uses {
        all: usize,
        joins: usize,
        siblings: usize,
        nibbles: usize,
    }
    impl<'ast> syn::visit::Visit<'ast> for Uses {
        fn visit_ident(&mut self, id: &'ast syn::Ident) {
            self.all += usize::from(id == "budget");
            self.siblings += usize::from(id == "siblings");
            self.nibbles += usize::from(id == "nibbles");
        }
        fn visit_expr_method_call(&mut self, e: &'ast syn::ExprMethodCall) {
            if *e == parse_quote!(join.poll(engine, &mut budget)) {
                self.joins += 1;
            }
            syn::visit::visit_expr_method_call(self, e)
        }
    }
    let mut uses = Uses::default();
    syn::visit::Visit::visit_expr_match(&mut uses, dispatch);
    if uses.all != 4 || uses.joins != 4 {
        return Err("changed join budget transfer".into());
    }
    if uses.siblings != 1 || uses.nibbles != 2 {
        return Err("unexpected in-flight sibling or crop cache access".into());
    }
    Ok((
        value.base10_parse::<u32>().map_err(|e| e.to_string())?,
        cache,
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
