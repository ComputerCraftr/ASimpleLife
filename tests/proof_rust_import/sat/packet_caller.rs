//! Bounded AST checks for the actual packet scheduler and publication boundary.
use syn::{Expr, ImplItem, Item, Stmt, parse_quote};

fn signature_with_trailing_comma(signature: &syn::Signature) -> syn::Signature {
    let mut signature = signature.clone();
    if !signature.inputs.is_empty() && !signature.inputs.trailing_punct() {
        signature.inputs.push_punct(Default::default());
    }
    signature
}

fn associated_method<'a>(
    file: &'a syn::File,
    owner: &str,
    name: &str,
) -> Result<&'a syn::ImplItemFn, String> {
    let mut methods = file.items.iter().filter_map(|item| match item {
        Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident(owner)) => Some(i),
        _ => None,
    }).flat_map(|i| i.items.iter()).filter_map(|item| match item {
        ImplItem::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = methods.next().ok_or_else(|| format!("missing {name}"))?;
    if methods.next().is_some()
        || (name != "publish_miter_action" && f.attrs.iter().any(|a| !a.path().is_ident("doc")))
    {
        return Err(format!("ambiguous or configured {name}"));
    }
    Ok(f)
}

fn engine_method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    associated_method(file, "HashLifeEngine", name)
}

fn scheduler_lanes<'a>(file: &'a syn::File, name: &str) -> Result<&'a [Stmt], String> {
    let method = engine_method(file, name)?;
    let mut loops = method.block.stmts.iter().filter_map(|stmt| match stmt {
        Stmt::Expr(Expr::Loop(e), None) => Some(e),
        _ => None,
    });
    let outer = loops.next().ok_or("missing scheduler loop")?;
    if loops.next().is_some() || !outer.attrs.is_empty() || outer.label.is_some() {
        return Err("ambiguous scheduler loop".into());
    }
    let mut whiles = outer.body.stmts.iter().filter_map(|stmt| match stmt {
        Stmt::Expr(Expr::While(e), None) if *e.cond == parse_quote!(!discover.is_empty()) => {
            Some(e)
        }
        _ => None,
    });
    let discover = whiles.next().ok_or("missing discovery loop")?;
    if whiles.next().is_some() || !discover.attrs.is_empty() || discover.label.is_some() {
        return Err("ambiguous discovery loop".into());
    }
    let mut candidates = discover.body.stmts.iter().filter_map(|stmt| match stmt {
        Stmt::Expr(Expr::ForLoop(e), None) if e.pat == parse_quote!((lane, discovered_task)) => {
            Some(e)
        }
        _ => None,
    });
    let lanes = candidates
        .next()
        .ok_or("missing discovery lane traversal")?;
    if candidates.next().is_some()
        || !lanes.attrs.is_empty()
        || lanes.label.is_some()
        || *lanes.expr != parse_quote!(batch[..batch_len].iter().enumerate())
    {
        return Err("changed discovery lane traversal".into());
    }
    Ok(&lanes.body.stmts)
}

fn check_dispatch(file: &syn::File, recursive: bool) -> Result<(), String> {
    let name = if recursive {
        "advance_power_of_two_recursive_in_scope"
    } else {
        "advance_one_generation_centered_in_scope"
    };
    let lanes = scheduler_lanes(file, name)?;
    let expected: Stmt = if recursive {
        parse_quote! {
            #[cfg(all(feature = "experimental-future", feature = "packed-leaf", feature = "authoritative-d4"))]
            if (discovered_level, discovered_step_exp) == (3, 0)
                && self.future_state.experimental.constraint_separator.miter_parent
                && let Some(peer) = parent_peer
                && let Some((physical, correlated)) = self.try_parent_miter(discovered, peer)
            {
                if !self.publish_miter_action(discovered, physical, true) { return self.dead_leaf; }
                self.stats.miter.parent.correlated_hits += usize::from(correlated);
                notify_dependents(self, &canonical_task, &mut tasks, &mut dependents, &mut dependent_edges, &mut ready,);
                if self.allocation_failed() || self.poll_advance_cancellation() { return self.dead_leaf; }
                continue;
            }
        }
    } else {
        parse_quote! {
            #[cfg(all(feature = "experimental-future", feature = "packed-leaf", feature = "authoritative-d4"))]
            if discovered_level == 3
                && self.future_state.experimental.constraint_separator.miter_parent
                && let Some(peer) = parent_peer
                && let Some((physical, correlated)) = self.try_parent_miter(*discovered_task, peer)
            {
                if !self.publish_miter_action(*discovered_task, physical, true) { return self.dead_leaf; }
                self.stats.miter.parent.correlated_hits += usize::from(correlated);
                notify_step0_dependents(self, canonical_task, &mut tasks, &mut dependents, &mut dependent_edges, &mut ready,);
                if self.allocation_failed() || self.poll_advance_cancellation() { return self.dead_leaf; }
                continue;
            }
        }
    };
    let locations: Vec<_> = lanes
        .iter()
        .enumerate()
        .filter_map(|(i, stmt)| (*stmt == expected).then_some(i))
        .collect();
    if locations.len() != 1 {
        return Err(format!("changed {name} packet dispatch"));
    }
    let after = lanes
        .get(locations[0] + 2)
        .ok_or("missing ordinary fallback")?;
    let Stmt::Expr(Expr::If(fallback), None) = after else {
        return Err("changed ordinary fallback".into());
    };
    let Expr::Let(let_) = fallback.cond.as_ref() else {
        return Err("changed ordinary dispatch guard".into());
    };
    let dispatch = if recursive {
        parse_quote!(
            self.dispatch_packed_parent_h1(discovered_node, discovered_step_exp)
                .or_else(|| {
                    self.spatial_four_tick(discovered_node, discovered_step_exp, level)
                })
        )
    } else {
        parse_quote!(self.dispatch_packed_parent_h1(discovered_node, canonical_task.step_exp))
    };
    if let_.pat != parse_quote!(Some(result)) || *let_.expr != dispatch {
        return Err("changed ordinary packed fallback".into());
    }
    let capture: Stmt = if recursive {
        parse_quote! {
            #[cfg(all(feature = "experimental-future", feature = "packed-leaf", feature = "authoritative-d4"))]
            if !self.allocation_failed() && (discovered_level, discovered_step_exp) == (3, 0)
                && self.future_state.experimental.constraint_separator.miter_parent {
                parent_peer = parent_miter::ParentPeer::capture_if_next(
                    self, discovered, result, batch[..batch_len].get(lane + 1),
                    discovered_present.get(lane + 1).copied().unwrap_or(true),
                );
            }
        }
    } else {
        parse_quote! {
            #[cfg(all(feature = "experimental-future", feature = "packed-leaf", feature = "authoritative-d4"))]
            if discovered_level == 3 && self.future_state.experimental.constraint_separator.miter_parent {
                parent_peer = super::parent_miter::ParentPeer::capture_if_next(
                    self, *discovered_task, result, batch[..batch_len].get(lane + 1),
                    discovered_present.get(lane + 1).copied().unwrap_or(true),
                );
            }
        }
    };
    if fallback.else_branch.is_some()
        || fallback
            .then_branch
            .stmts
            .iter()
            .filter(|stmt| **stmt == capture)
            .count()
            != 1
        || fallback.then_branch.stmts.last()
            != Some(&Stmt::Expr(
                parse_quote!(continue),
                Some(Default::default()),
            ))
    {
        return Err("changed source-result peer capture in packed fallback".into());
    }
    Ok(())
}

fn check_capture(file: &syn::File) -> Result<(), String> {
    let expected_uses: [syn::ItemUse; 3] = [
        parse_quote!(
            use super::{DiscoveredJumpTask, HashLifeEngine};
        ),
        parse_quote!(
            use crate::hashlife::scheduler::packed_parent::deep_constraint::{
                compact_miter::hermite_wire, wide_miter_source,
            };
        ),
        parse_quote!(
            use crate::hashlife::{NodeId, PackedNodeKey};
        ),
    ];
    let uses: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Use(u) => Some(u),
            _ => None,
        })
        .collect();
    if !uses.into_iter().eq(expected_uses.iter()) {
        return Err("changed packet caller imports".into());
    }
    for item in &file.items {
        let name = match item {
            Item::Fn(f) => Some(&f.sig.ident),
            Item::Const(c) if c.ident != "SOURCE_WORK" => Some(&c.ident),
            Item::Type(t) => Some(&t.ident),
            Item::Enum(e) => Some(&e.ident),
            Item::Union(u) => Some(&u.ident),
            Item::Trait(t) => Some(&t.ident),
            Item::Static(s) => Some(&s.ident),
            Item::Mod(m) => Some(&m.ident),
            Item::Struct(s) if s.ident != "ParentPeer" => Some(&s.ident),
            _ => None,
        };
        if name.is_some_and(|name| {
            [
                "HashLifeEngine",
                "DiscoveredJumpTask",
                "NodeId",
                "PackedNodeKey",
                "ParentPeer",
                "hermite_wire",
                "wide_miter_source",
                "Option",
                "Some",
                "None",
                "usize",
                "u8",
                "u64",
            ]
            .iter()
            .any(|n| name == *n)
        }) {
            return Err("shadowed packet caller binding".into());
        }
        if matches!(
            item,
            Item::Macro(_) | Item::ForeignMod(_) | Item::ExternCrate(_) | Item::Verbatim(_)
        ) {
            return Err("unsupported packet caller namespace".into());
        }
    }
    let mut peers = file.items.iter().filter_map(|item| match item {
        Item::Struct(s) if s.ident == "ParentPeer" => Some(s),
        _ => None,
    });
    let peer = peers.next().ok_or("missing packet peer")?;
    let expected_peer: syn::ItemStruct = parse_quote! {
        #[derive(Clone, Copy)]
        pub(super) struct ParentPeer {
            task: DiscoveredJumpTask,
            result: NodeId,
            packed: PackedNodeKey,
            word: u64,
            epoch: u64,
            #[cfg(feature = "resumable-gc")]
            generations: [u32; 2],
        }
    };
    if peers.next().is_some() || *peer != expected_peer {
        return Err("changed packet peer fields".into());
    }
    let capture = associated_method(file, "ParentPeer", "capture_word")?;
    let signature: syn::Signature = parse_quote!(fn capture_word(engine: &mut HashLifeEngine, task: DiscoveredJumpTask, result: NodeId, word: u64,) -> Self);
    let body: syn::Block = parse_quote!({
        engine.stats.miter.parent.peer_captures += 1;
        Self {
            task,
            result,
            packed: engine.node_columns.packed_key(result),
            word,
            epoch: engine.arena_epoch,
            #[cfg(feature = "resumable-gc")]
            generations: [
                engine.node_columns.slot_generation(task.source_node),
                engine.node_columns.slot_generation(result),
            ],
        }
    });
    if signature_with_trailing_comma(&capture.sig) != signature
        || !matches!(capture.vis, syn::Visibility::Inherited)
        || capture.block != body
    {
        return Err("changed packet peer capture".into());
    }
    let next = associated_method(file, "ParentPeer", "capture_if_next")?;
    let signature: syn::Signature = parse_quote!(fn capture_if_next(engine: &mut HashLifeEngine, task: DiscoveredJumpTask, result: NodeId, next: Option<&DiscoveredJumpTask>, next_present: bool,) -> Option<Self>);
    let body: syn::Block = parse_quote!({
        const INDEPENDENT_MASK: u64 = 0x0042_0000_0000_4200;
        const CORRELATED_MASK: u64 = 0x0042_0000_0000_0600;
        if engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit
            < SOURCE_WORK
        {
            engine.stats.miter.parent.prefilter_rejections += 1;
            return None;
        }
        let next = next?;
        if next_present
            || next.key == task.key
            || next.key.step_exp != 0
            || !next.key.symmetry_admitted
            || engine.node_columns.level(next.source_node) != 3
            || engine.node_columns.population(next.source_node) == 0
        {
            engine.stats.miter.parent.prefilter_rejections += 1;
            return None;
        }
        engine.stats.miter.parent.source_reads += 2;
        let word = engine.packed_level_three_word(task.source_node);
        let next_word = engine.packed_level_three_word(next.source_node);
        if (word ^ next_word) & INDEPENDENT_MASK != 0 && (word ^ next_word) & CORRELATED_MASK != 0 {
            engine.stats.miter.parent.prefilter_rejections += 1;
            return None;
        }
        Some(Self::capture_word(engine, task, result, word))
    });
    if signature_with_trailing_comma(&next.sig) != signature
        || next.vis != parse_quote!(pub(super))
        || next.block != body
    {
        return Err("changed packet next-peer selection".into());
    }
    Ok(())
}

fn check_publisher(file: &syn::File) -> Result<(), String> {
    let f = engine_method(file, "publish_miter_action")?;
    let signature: syn::Signature = parse_quote!(fn publish_miter_action(&mut self, task: DiscoveredJumpTask, physical: crate::hashlife::PackedNodeKey, parent: bool,) -> bool);
    let expected: syn::Block = parse_quote!({
        use crate::probe_table::ProbeKey;
        #[cfg(feature = "future-memory-audit")]
        let child_reads = self.node_columns.quadrant_reads();
        let frame = self.step0_physical_to_owner(task);
        self.record_and_publish_jump_entry(
            task.key,
            task.key.fingerprint(),
            crate::hashlife::PackedSymmetryKey {
                packed: physical,
                symmetry: frame.inverse(),
            },
        );
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return false;
        }
        if parent {
            self.stats.miter.parent.hits += 1;
            #[cfg(feature = "future-memory-audit")]
            {
                self.stats.miter.parent.hit_child_reads += self
                    .node_columns
                    .quadrant_reads()
                    .saturating_sub(child_reads);
            }
        } else {
            self.stats.miter.miter_hits += 1;
        }
        true
    });
    // The method has a feature attribute, checked separately from the body.
    let attr: syn::Attribute =
        parse_quote!(#[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]);
    if signature_with_trailing_comma(&f.sig) != signature
        || f.vis != parse_quote!(pub(super))
        || f.attrs != [attr]
        || f.block != expected
    {
        return Err("changed packet publication or physical frame".into());
    }
    Ok(())
}

fn check_arm(block: &syn::Block, correlated: bool) -> Result<(), String> {
    let statements = if correlated {
        let [first, rest @ ..] = block.stmts.as_slice() else {
            return Err("empty correlated arm".into());
        };
        if *first != parse_quote!(self.stats.miter.parent.correlated_attempts += 1;) {
            return Err("changed correlated accounting".into());
        }
        rest
    } else {
        block.stmts.as_slice()
    };
    let ctor: syn::Expr = if correlated {
        parse_quote!(wide_miter_source::SourcePair::correlated)
    } else {
        parse_quote!(wide_miter_source::SourcePair::new)
    };
    let readout: syn::Ident = if correlated {
        parse_quote!(correlated_ports)
    } else {
        parse_quote!(ports)
    };
    let ports: syn::Expr = if correlated {
        parse_quote!(hermite_wire::correlated::CorrelatedPorts {
            left: source_ports.left,
            right: source_ports.right,
            unary_left: source_ports.unary_left,
            unary_right: source_ports.unary_right,
            fixed_disagreement: source_ports.fixed_disagreement,
        })
    } else {
        parse_quote!(hermite_wire::Ports {
            left: source_ports.left,
            right: source_ports.right,
            fixed_disagreement: source_ports.fixed_disagreement,
        })
    };
    let analyze: syn::Expr = if correlated {
        parse_quote!(hermite_wire::correlated::analyze)
    } else {
        parse_quote!(hermite_wire::analyze)
    };
    let verify: syn::Expr = if correlated {
        parse_quote!(hermite_wire::correlated::verify)
    } else {
        parse_quote!(hermite_wire::verify)
    };
    let expected: syn::Block = parse_quote!({
        let source = #ctor(left, peer.word)?;
        let source_ports = source.#readout()?;
        let ports = #ports;
        let mut charged = 0;
        let cert = #analyze(&ports, 39, limit - SOURCE_WORK, || {
            let cancelled = self.poll_advance_cancellation();
            charged += usize::from(!cancelled);
            cancelled
        });
        self.stats.miter.parent.analyze_work += charged;
        let cert = cert?;
        debug_assert_eq!(cert.work, charged);
        let remaining = limit.checked_sub(SOURCE_WORK)?.checked_sub(cert.work)?;
        let mut charged = 0;
        let verified = #verify(&ports, &cert, remaining, || {
            let cancelled = self.poll_advance_cancellation();
            charged += usize::from(!cancelled);
            cancelled
        });
        self.stats.miter.parent.verify_work += charged;
        let verified = verified?;
        debug_assert_eq!(verified.work, charged);
        if !verified.valid { return None; }
        (cert.count, source_ports.witness())
    });
    if statements != expected.stmts {
        return Err("changed source/analyze/verify packet arm".into());
    }
    Ok(())
}

fn check_outcome(stmt: &Stmt) -> Result<(), String> {
    let Stmt::Local(local) = stmt else {
        return Err("missing packet outcome binding".into());
    };
    if local.pat != parse_quote!(outcome) || !local.attrs.is_empty() {
        return Err("changed packet outcome binding".into());
    }
    let init = local.init.as_ref().ok_or("missing packet outcome")?;
    let Expr::Call(call) = init.expr.as_ref() else {
        return Err("packet outcome call".into());
    };
    let Expr::Paren(paren) = call.func.as_ref() else {
        return Err("packet outcome closure wrapper".into());
    };
    let Expr::Closure(closure) = paren.expr.as_ref() else {
        return Err("packet outcome closure".into());
    };
    let output: syn::ReturnType = parse_quote!(-> Option<(u8, Option<u8>)>);
    if init.diverge.is_some()
        || !call.attrs.is_empty()
        || !call.args.is_empty()
        || !paren.attrs.is_empty()
        || !closure.attrs.is_empty()
        || !closure.inputs.is_empty()
        || closure.output != output
        || closure.capture.is_some()
        || closure.asyncness.is_some()
        || closure.constness.is_some()
    {
        return Err("changed packet outcome closure".into());
    }
    let Expr::Block(body) = closure.body.as_ref() else {
        return Err("packet outcome body".into());
    };
    let [Stmt::Expr(Expr::Call(some), None)] = body.block.stmts.as_slice() else {
        return Err("packet outcome option".into());
    };
    if *some.func != parse_quote!(Some) || some.args.len() != 1 {
        return Err("packet outcome wrapper".into());
    }
    let Expr::If(branch) = &some.args[0] else {
        return Err("packet sector branch".into());
    };
    let Some((_, otherwise)) = &branch.else_branch else {
        return Err("missing independent sector".into());
    };
    let Expr::Block(otherwise) = otherwise.as_ref() else {
        return Err("independent sector block".into());
    };
    if !branch.attrs.is_empty() || *branch.cond != parse_quote!(correlated) {
        return Err("changed packet sector selection".into());
    }
    check_arm(&branch.then_branch, true)?;
    check_arm(&otherwise.block, false)
}

fn check_try(file: &syn::File) -> Result<(), String> {
    let constants: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Const(c) if c.ident == "SOURCE_WORK" => Some(c),
            _ => None,
        })
        .collect();
    if constants.len() != 1
        || *constants[0].ty != parse_quote!(usize)
        || *constants[0].expr != parse_quote!(8192)
        || !constants[0].attrs.is_empty()
    {
        return Err("changed packet source budget".into());
    }
    let f = engine_method(file, "try_parent_miter")?;
    let sig: syn::Signature = parse_quote!(fn try_parent_miter(&mut self, task: DiscoveredJumpTask, peer: ParentPeer,) -> Option<(PackedNodeKey, bool)>);
    if signature_with_trailing_comma(&f.sig) != sig || f.vis != parse_quote!(pub(super)) {
        return Err("changed packet caller signature".into());
    }
    let [
        audit,
        crop,
        limit,
        pre,
        peer_generation,
        left_owner,
        right_owner,
        owner_guard,
        epoch,
        generation,
        left,
        reads,
        attempts,
        correlated,
        sector_guard,
        fixed_guard,
        outcome,
        extract,
        post,
        post_generation,
        different,
        witness,
        final_audit,
        returned,
    ] = f.block.stmts.as_slice()
    else {
        return Err(format!(
            "changed packet caller statement layout: {}",
            f.block.stmts.len()
        ));
    };
    if *audit
        != parse_quote!(#[cfg(feature = "future-memory-audit")] let child_reads = self.node_columns.quadrant_reads();)
    {
        return Err("packet caller component 0".into());
    }
    if *crop
        != parse_quote!(
            const CROP: u64 = 0x0000_3c3c_3c3c_0000;
        )
    {
        return Err("packet caller component 1".into());
    }
    if *limit
        != parse_quote!(let limit = self.future_state.experimental.constraint_separator.read_limit.min(200_000);)
    {
        return Err("packet caller component 2".into());
    }
    if *pre
        != parse_quote!(if limit < SOURCE_WORK
            || self.poll_advance_cancellation()
            || self.arena_epoch != peer.epoch
            || task.key == peer.task.key
        {
            self.stats.miter.parent.refused += 1;
            return None;
        })
    {
        return Err("packet caller component 3".into());
    }
    if *peer_generation
        != parse_quote!(
            #[cfg(feature = "resumable-gc")]
            if peer.generations
                != [
                    self.node_columns.slot_generation(peer.task.source_node),
                    self.node_columns.slot_generation(peer.result),
                ]
            {
                self.stats.miter.parent.refused += 1;
                return None;
            }
        )
    {
        return Err("packet caller component 4".into());
    }
    if *left_owner
        != parse_quote!(let left_owner = self.node_columns.identity_ref(task.source_node);)
    {
        return Err("packet caller component 5".into());
    }
    if *right_owner
        != parse_quote!(let right_owner = self.node_columns.identity_ref(peer.task.source_node);)
    {
        return Err("packet caller component 6".into());
    }
    if *owner_guard
        != parse_quote!(if !task.key.symmetry_admitted
            || !peer.task.key.symmetry_admitted
            || task.key.step_exp != 0
            || peer.task.key.step_exp != 0
            || self.node_columns.level(task.source_node) != 3
            || self.node_columns.level(peer.task.source_node) != 3
            || self.node_columns.level(peer.result) != 2
            || self.canonical_caches.shapes[left_owner.index()].key != task.key.structural
            || self.canonical_caches.shapes[right_owner.index()].key != peer.task.key.structural
        {
            self.stats.miter.parent.refused += 1;
            return None;
        })
    {
        return Err("packet caller component 7".into());
    }
    if *epoch != parse_quote!(let epoch = self.arena_epoch;) {
        return Err("packet caller component 8".into());
    }
    if *generation
        != parse_quote!(#[cfg(feature = "resumable-gc")] let generation = self.node_columns.slot_generation(task.source_node);)
    {
        return Err("packet caller component 9".into());
    }
    if *left != parse_quote!(let left = self.packed_level_three_word(task.source_node);) {
        return Err("packet caller component 10".into());
    }
    if *reads != parse_quote!(self.stats.miter.parent.source_reads += 1;) {
        return Err("packet caller component 11".into());
    }
    if *attempts != parse_quote!(self.stats.miter.parent.attempts += 1;) {
        return Err("packet caller component 12".into());
    }
    if *correlated
        != parse_quote!(let correlated = (left ^ peer.word) & 0x0042_0000_0000_4200 != 0;)
    {
        return Err("packet caller component 13".into());
    }
    if *sector_guard
        != parse_quote!(
            if correlated && (left ^ peer.word) & 0x0042_0000_0000_0600 != 0 {
                self.stats.miter.parent.refused += 1;
                return None;
            }
        )
    {
        return Err("packet caller component 14".into());
    }
    if *fixed_guard
        != parse_quote!(
            if wide_miter_source::fixed_difference(left, peer.word, correlated) {
                let apply = if correlated {
                    wide_miter_source::with_correlated_assignment
                } else {
                    wide_miter_source::with_assignment
                };
                let a = apply(left, 0);
                let b = apply(peer.word, 0);
                if crate::hashlife::kernels::scalar_h1(a).interior & CROP
                    != crate::hashlife::kernels::scalar_h1(b).interior & CROP
                {
                    self.stats.miter.parent.different += 1;
                    self.stats.miter.parent.fixed_witnesses += 1;
                    self.stats.miter.parent.witnesses += 1;
                    self.stats.miter.parent.last_witness = 0;
                } else {
                    self.stats.miter.parent.refused += 1;
                }
                return None;
            }
        )
    {
        return Err("packet caller component 15".into());
    }
    if *extract
        != parse_quote!(let Some((count, witness)) = outcome else { self.stats.miter.parent.refused += 1; return None; };)
    {
        return Err("packet caller component 16".into());
    }
    if *post
        != parse_quote!(if self.poll_advance_cancellation()
            || self.arena_epoch != epoch
            || self.arena_epoch != peer.epoch
        {
            self.stats.miter.parent.refused += 1;
            return None;
        })
    {
        return Err("packet caller component 17".into());
    }
    if *post_generation
        != parse_quote!(
            #[cfg(feature = "resumable-gc")]
            if generation != self.node_columns.slot_generation(task.source_node)
                || peer.generations
                    != [
                        self.node_columns.slot_generation(peer.task.source_node),
                        self.node_columns.slot_generation(peer.result),
                    ]
            {
                self.stats.miter.parent.refused += 1;
                return None;
            }
        )
    {
        return Err("packet caller component 18".into());
    }
    if *different
        != parse_quote!(if count != 0 {
            if let Some(witness) = witness {
                let apply = if correlated {
                    wide_miter_source::with_correlated_assignment
                } else {
                    wide_miter_source::with_assignment
                };
                let a = apply(left, witness);
                let b = apply(peer.word, witness);
                if crate::hashlife::kernels::scalar_h1(a).interior & CROP
                    != crate::hashlife::kernels::scalar_h1(b).interior & CROP
                {
                    self.stats.miter.parent.different += 1;
                    self.stats.miter.parent.witnesses += 1;
                    self.stats.miter.parent.last_witness = witness;
                    return None;
                }
            }
            self.stats.miter.parent.refused += 1;
            return None;
        })
    {
        return Err("packet caller component 19".into());
    }
    if *witness
        != parse_quote!(if witness.is_some() {
            self.stats.miter.parent.refused += 1;
            return None;
        })
    {
        return Err("packet caller component 20".into());
    }
    if *final_audit
        != parse_quote!(
            #[cfg(feature = "future-memory-audit")]
            {
                self.stats.miter.parent.hit_child_reads += self
                    .node_columns
                    .quadrant_reads()
                    .saturating_sub(child_reads);
            }
        )
    {
        return Err("packet caller component 21".into());
    }
    if *returned != Stmt::Expr(parse_quote!(Some((peer.packed, correlated))), None) {
        return Err("packet caller component 22".into());
    }
    check_outcome(outcome)
}

/// The output is a bounded control-flow abstraction. Its Boolean inputs
/// denote the checked source/owner/epoch and verified-result events; this
/// does not by itself establish heap liveness or the verifier theorem.
pub fn translate(
    caller: &str,
    publisher: &str,
    step0: &str,
    recursive: &str,
) -> Result<String, String> {
    let parse = |source: &str| -> Result<syn::File, String> {
        if source.len() > 1_000_000 {
            return Err("packet donor too large".into());
        }
        let file = syn::parse_file(source).map_err(|e| e.to_string())?;
        if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
            return Err("configured packet donor".into());
        }
        Ok(file)
    };
    let caller = parse(caller)?;
    let publisher = parse(publisher)?;
    let step0 = parse(step0)?;
    let recursive = parse(recursive)?;
    check_capture(&caller)?;
    check_try(&caller)?;
    check_publisher(&publisher)?;
    check_dispatch(&step0, false)?;
    check_dispatch(&recursive, true)?;
    Ok(r#"datatype rust_packet_decision = Packet_Refused | Packet_Different | Packet_Eligible

fun rust_packet_decide :: "nat option \<Rightarrow> bool option \<Rightarrow> nat option \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> rust_packet_decision" where
  "rust_packet_decide None pkt_verified pkt_witness pkt_stable pkt_replay = Packet_Refused"
| "rust_packet_decide (Some pkt_count) None pkt_witness pkt_stable pkt_replay = Packet_Refused"
| "rust_packet_decide (Some pkt_count) (Some pkt_valid) pkt_witness pkt_stable pkt_replay =
    (if \<not> pkt_valid \<or> \<not> pkt_stable then Packet_Refused
     else if pkt_count \<noteq> 0 then
       (case pkt_witness of None \<Rightarrow> Packet_Refused
        | Some w \<Rightarrow> if pkt_replay then Packet_Different else Packet_Refused)
     else if pkt_witness \<noteq> None then Packet_Refused else Packet_Eligible)"
"#.into())
}
