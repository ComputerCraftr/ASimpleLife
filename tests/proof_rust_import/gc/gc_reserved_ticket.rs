//! Source-bound ticket, horizon and producer-stage projections.
use super::gc_reserved::method;
use syn::{Expr, Item, Stmt, parse_quote};

pub(super) fn arena_internal(visibility: &syn::Visibility) -> bool {
    matches!(visibility, syn::Visibility::Inherited)
        || *visibility == parse_quote!(pub(in crate::hashlife))
}

pub(super) fn same_signature(actual: &syn::Signature, expected: &syn::Signature) -> bool {
    let mut actual = actual.clone();
    let mut expected = expected.clone();
    actual.inputs.pop_punct();
    expected.inputs.pop_punct();
    actual == expected
}

// Project a new ticket only. An unprepared owner leaves any old ticket
// untouched and cannot issue a fresh one by explicitly selecting the stream.
pub(super) fn renewal_condition(owner: &syn::File, stream: &syn::File) -> Result<String, String> {
    let mut constructors = owner.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "begin" => Some(f),
        _ => None,
    });
    let Some(begin) = constructors.next() else {
        return Err("missing owner constructor".into());
    };
    let stmts = begin.block.stmts.as_slice();
    let [
        ..,
        preparation,
        preparing,
        Stmt::Expr(Expr::Struct(value), None),
    ] = stmts
    else {
        return Err("owner construction".into());
    };
    let horizon_preparation: Stmt = parse_quote!(#[cfg(feature = "reserved-gc-step")] let preparation = if stream_admitted { None } else { super::reserved_prepare::Preparation::begin(&session, if pooled_pressure_horizon { 1 } else { generations },) };);
    let horizon = *preparation == horizon_preparation;
    let (stream_init, admitted) = if horizon {
        let [.., stream_init, admitted, pressure, no_pool, _, _, _] = stmts else {
            return Err("horizon owner construction".into());
        };
        if *pressure
            != parse_quote!(#[cfg(all(feature = "reserved-gc-step", feature = "pooled-loader-scratch"))]
            let pooled_pressure_horizon = generations > 1
                && allocated > limits.hard_memory_bytes / 2
                && (session.engine.node_columns.pool_join_available() || session.engine.node_columns.pool_join_is_published())
                && super::reserved_step::Stream::supports_requested_horizon(&session, generations);)
            || *no_pool
                != parse_quote!(#[cfg(all(feature = "reserved-gc-step", not(feature = "pooled-loader-scratch")))] let pooled_pressure_horizon = false;)
        {
            return Err("pooled horizon admission changed".into());
        }
        (stream_init, admitted)
    } else {
        let [.., stream_init, admitted, _, _, _] = stmts else {
            return Err("owner construction".into());
        };
        (stream_init, admitted)
    };
    let fields: Vec<syn::FieldValue> = vec![
        parse_quote!(
            #[cfg(feature = "reserved-gc-step")]
            reserved: if let Some(stream) = stream {
                ReservedState::Stream(stream)
            } else if let Some(preparation) = preparation {
                ReservedState::Preparation(preparation)
            } else { ReservedState::Empty }
        ),
        parse_quote!(#[cfg(feature = "reserved-gc-step")] prepared_at_entry: stream_admitted),
    ];
    if constructors.next().is_some()
        || !begin.attrs.is_empty()
        || !value.path.is_ident("HashLifeOwnedAdvance")
        || !fields
            .iter()
            .all(|expected| value.fields.iter().any(|field| field == expected))
        || (!horizon
            && *preparation
                != parse_quote!(#[cfg(feature = "reserved-gc-step")] let preparation = if stream_admitted { None } else { super::reserved_prepare::Preparation::begin(&session, generations) };))
        || *preparing
            != parse_quote!(#[cfg(feature = "reserved-gc-step")] let preparing = preparation.is_some();)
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
pub(super) fn prepared_identity(stream: &syn::File) -> Result<(), String> {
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
    if ![5, 9].contains(&prepared.len())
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
    if prepared.len() == 5 {
        if prepared[3]
            != parse_quote!(if !Self::supports_requested_horizon(s, generations) {
                return None;
            })
            || prepared[4] != Stmt::Expr(parse_quote!(Self::new(s)), None)
        {
            return Err("prepared horizon refusal changed".into());
        }
        let horizon: syn::Block = parse_quote!({
            let Some(root) = s.current_root else {
                return false;
            };
            if s.current_generation.checked_add(generations).is_none() {
                return false;
            }
            let Some(extra) = generations
                .checked_sub(1)
                .and_then(|n| u32::try_from(n).ok())
            else {
                return false;
            };
            let initial_level = s.engine.node_columns.level(root);
            if !(2..=MAX_LEVEL).contains(&initial_level)
                || initial_level
                    .checked_add(extra)
                    .is_none_or(|level| level > MAX_LEVEL)
            {
                return false;
            }
            let mut origin = (s.current_origin_x, s.current_origin_y);
            for offset in 0..=extra {
                let Some(x) = origin.0.checked_sub(2) else {
                    return false;
                };
                let Some(y) = origin.1.checked_sub(2) else {
                    return false;
                };
                origin = (x, y);
                let Some(level) = initial_level
                    .checked_add(offset)
                    .and_then(|n| n.checked_add(1))
                else {
                    return false;
                };
                if RootGeometry::new(level, x, y).is_err() {
                    return false;
                }
            }
            true
        });
        if method(stream, "Stream", "supports_horizon")? != horizon.stmts
            || stream
                .items
                .iter()
                .filter(|item| {
                    matches!(item, Item::Const(c)
                if *c == parse_quote!(const MAX_LEVEL: u32 = 12;))
                })
                .count()
                != 1
        {
            return Err("bounded horizon changed".into());
        }
    }
    Ok(())
}

// Project the outer producer loop, retaining arbitrary charges for nested
// joins. Their individual operations are not inferred from the stage debit.
pub(super) fn stage_limit(stream: &syn::File, pooled: bool) -> Result<(u32, String), String> {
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
    let workspace: syn::Block = if pooled {
        parse_quote!({
            with_join(engine, |scratch, engine, fresh| {
                if !self.workspace_started {
                    if scratch.growth.is_some() {
                        engine.reject_allocation(u128::MAX);
                        return None;
                    }
                    if !fresh {
                        *scratch = JoinWorkspace::default();
                    }
                    scratch.siblings = [[root; 3]; 11];
                    scratch.empty_levels[0] = Some(engine.dead_leaf);
                    self.workspace_started = true;
                    let units = std::mem::size_of::<JoinWorkspace>()
                        .div_ceil(std::mem::size_of::<u64>())
                        .saturating_mul(2)
                        .saturating_add(64);
                    engine.record_gc_engine_slice(
                        crate::hashlife::gc::GC_SLICE_UNITS,
                        crate::hashlife::gc::GC_SLICE_UNITS - units,
                    );
                    return None;
                }
                self.build_slice(engine, root, scratch)
            })
            .flatten()
        })
    } else {
        parse_quote!({
            let slot = &mut engine.node_columns.join_workspace;
            let mut scratch = if self.workspace_started {
                slot.pop().or_invariant("exclusive join state")
            } else {
                slot.clear();
                self.workspace_started = true;
                let mut fresh = JoinWorkspace {
                    siblings: [[root; 3]; 11],
                    ..JoinWorkspace::default()
                };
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
        })
    };
    if method(stream, "Stream", "build")? != workspace.stmts {
        return Err("reserved workspace ownership".into());
    }
    if !pooled {
        let [_, _, call, _, _, _, ready] = method(stream, "Stream", "build")? else {
            return Err("build wrapper".into());
        };
        if *call != parse_quote!(let ready = self.build_slice(engine, root, &mut scratch);)
            || *ready != Stmt::Expr(parse_quote!(ready), None)
        {
            return Err("build dispatch".into());
        }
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
    let expected_init: Stmt = if pooled {
        parse_quote!(let mut budget = join_work_budget()?;)
    } else {
        parse_quote!(let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;)
    };
    if *init != expected_init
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
            let row = &mut scratch.siblings[*depth as usize];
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
                let mut join = crate::hashlife::node::join_preflight::ReservedJoin::new(engine, children,);
                join.enable_bounded_growth();
                join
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
