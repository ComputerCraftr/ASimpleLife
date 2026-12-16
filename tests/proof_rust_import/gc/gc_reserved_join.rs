//! Exact checked lookup of the optional diagnostic join owner. This does not
//! establish the lifetime of a borrowed workspace or its contents.
use super::gc_reserved::method_item_with_attrs;
use syn::parse_quote;

pub(super) fn verify(arena: &str, pool: &str) -> Result<(), String> {
    let arena = syn::parse_file(arena).map_err(|e| e.to_string())?;
    let pool = syn::parse_file(pool).map_err(|e| e.to_string())?;
    let attrs = [parse_quote!(#[cfg(feature = "reserved-gc-step")])];
    let first = method_item_with_attrs(&arena, "NodeColumns", "join_first", &attrs)?;
    let expected: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pooled_join_published {
            return self.loader_pool.join_first();
        }
        self.join_workspace.first()
    });
    if first.sig
        != parse_quote!(fn join_first(&self,) -> Option<&super::node::join_preflight::JoinWorkspace>)
        && first.sig
            != parse_quote!(fn join_first(&self,) -> Option<&crate::hashlife::node::join_preflight::JoinWorkspace>)
        || first.vis != parse_quote!(pub(in crate::hashlife))
        || first.block != expected
    {
        return Err("changed join read owner".into());
    }
    let first = method_item_with_attrs(&pool, "BlockPool", "join_first", &[])?;
    let expected: syn::Block = parse_quote!({
        match self.blocks.first()? {
            Block::Join(slot) => slot.as_ref(),
            Block::Tiles(_) => None,
            #[cfg(feature = "future-memory-audit")]
            Block::Relocation(_) => None,
        }
    });
    if first.sig != parse_quote!(fn join_first(&self) -> Option<&JoinWorkspace>)
        || first.vis != parse_quote!(pub(in crate::hashlife))
        || first.block != expected
    {
        return Err("changed pooled join read".into());
    }
    let a = method_item_with_attrs(
        &arena,
        "NodeColumns",
        "join_first_mut",
        &[parse_quote!(#[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))])],
    )?;
    let expected: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pooled_join_published {
            return self.loader_pool.join_first_mut();
        }
        self.join_workspace.first_mut()
    });
    if a.sig
        != parse_quote!(fn join_first_mut(&mut self,) -> Option<&mut super::node::join_preflight::JoinWorkspace>)
        && a.sig
            != parse_quote!(fn join_first_mut(&mut self,) -> Option<&mut crate::hashlife::node::join_preflight::JoinWorkspace>)
        || a.vis != parse_quote!(pub(in crate::hashlife))
        || a.block != expected
    {
        return Err("changed join owner lookup".into());
    }
    let p = method_item_with_attrs(
        &pool,
        "BlockPool",
        "join_first_mut",
        &[parse_quote!(#[cfg(feature = "future-memory-audit")])],
    )?;
    let expected: syn::Block = parse_quote!({
        match self.blocks.first_mut()? {
            Block::Join(slot) => slot.as_mut(),
            Block::Tiles(_) => None,
            #[cfg(feature = "future-memory-audit")]
            Block::Relocation(_) => None,
        }
    });
    if p.sig != parse_quote!(fn join_first_mut(&mut self) -> Option<&mut JoinWorkspace>)
        || p.vis != parse_quote!(pub(in crate::hashlife))
        || p.block != expected
    {
        return Err("changed pooled join lookup".into());
    }
    Ok(())
}

/// Exact source gate for workspace take/return and interrupted-growth cleanup.
/// The emitted model must still assume the engine does not alias a live owner.
pub(super) fn verify_lease(stream: &str, arena: &str, pool: &str) -> Result<(), String> {
    let stream = syn::parse_file(stream).map_err(|e| e.to_string())?;
    let arena = syn::parse_file(arena).map_err(|e| e.to_string())?;
    let pool = syn::parse_file(pool).map_err(|e| e.to_string())?;
    let ready = method_item_with_attrs(
        &arena,
        "NodeColumns",
        "join_ready",
        &[parse_quote!(#[cfg(feature = "reserved-gc-step")])],
    )?;
    let expected: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pooled_join_published {
            return self.loader_pool.join_first().is_some();
        }
        !self.join_legacy_borrowed && self.join_workspace.capacity() != 0
    });
    if ready.sig != parse_quote!(fn join_ready(&self) -> bool)
        || ready.vis != parse_quote!(pub(in crate::hashlife))
        || ready.block != expected
    {
        return Err("changed join ready guard".into());
    }
    let reserve = method_item_with_attrs(&pool, "BlockPool", "can_reserve_join", &[])?;
    let expected: syn::Block = parse_quote!({
        #[cfg(feature = "future-memory-audit")]
        if self.relocation_outstanding.is_some() {
            return false;
        }
        !self.legacy_mode
            && self.outstanding.is_none()
            && self.claim_serial.checked_add(1).is_some()
            && matches!(self.blocks.first(), Some(Block::Join(Some(_))))
    });
    if reserve.sig != parse_quote!(fn can_reserve_join(&self) -> bool)
        || reserve.vis != parse_quote!(pub(in crate::hashlife))
        || reserve.block != expected
    {
        return Err("changed join reservation guard".into());
    }
    let free = |name: &str| -> Result<&syn::ItemFn, String> {
        let mut found = stream.items.iter().filter_map(|item| match item {
            syn::Item::Fn(f) if f.sig.ident == name => Some(f),
            _ => None,
        });
        let one = found.next().ok_or_else(|| format!("missing {name}"))?;
        if found.next().is_some() {
            return Err(format!("ambiguous {name}"));
        }
        Ok(one)
    };
    let expected_budget: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        {
            let overhead = std::mem::size_of::<JoinWorkspace>()
                .div_ceil(std::mem::size_of::<u64>())
                .checked_mul(2)?
                .checked_add(64)?;
            crate::hashlife::gc::GC_SLICE_UNITS.checked_sub(overhead)
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            Some(crate::hashlife::gc::GC_SLICE_UNITS)
        }
    });
    let budget = free("join_work_budget")?;
    if budget.sig != parse_quote!(fn join_work_budget() -> Option<usize>)
        || !matches!(budget.vis, syn::Visibility::Inherited)
        || budget.block.as_ref() != &expected_budget
    {
        return Err("changed join budget".into());
    }
    let expected_with: syn::Block = parse_quote!({
        if join_work_budget().is_none_or(|budget| budget < 1024) {
            engine.reject_allocation(u128::MAX);
            return None;
        }
        let Some((origin, mut workspace)) = engine.node_columns.take_join() else {
            if engine.node_columns.join_ready() {
                engine.reject_allocation(u128::MAX);
            }
            return None;
        };
        let fresh = matches!(
            &origin,
            crate::hashlife::arena::JoinOrigin::Legacy { fresh: true }
        );
        let result = operation(&mut workspace, engine, fresh);
        let mut workspace = Some(workspace);
        if !engine.node_columns.return_join(origin, &mut workspace) {
            if let Some(batch) = workspace.as_mut().and_then(|value| value.growth.take()) {
                engine.abort_atomic_node_batch(batch);
            }
            engine.reject_allocation(u128::MAX);
            return None;
        }
        Some(result)
    });
    let with = free("with_join")?;
    if with.sig
        != parse_quote!(fn with_join<R>(engine: &mut HashLifeEngine, operation: impl FnOnce(&mut JoinWorkspace, &mut HashLifeEngine, bool) -> R,) -> Option<R>)
        || !matches!(with.vis, syn::Visibility::Inherited)
        || with.block.as_ref() != &expected_with
    {
        return Err("changed join loan wrapper".into());
    }
    let attrs = [parse_quote!(#[cfg(feature = "reserved-gc-step")])];
    let take = method_item_with_attrs(&arena, "NodeColumns", "take_join", &attrs)?;
    let expected_take: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pooled_join_published {
            let claim = self.loader_pool.reserve_join(self.pool_epoch)?;
            let workspace = self.loader_pool.take_join(self.pool_epoch, claim)?;
            return Some((JoinOrigin::Pool(claim), workspace));
        }
        if self.join_legacy_borrowed || self.join_workspace.capacity() != 1 {
            return None;
        }
        self.join_legacy_borrowed = true;
        let workspace = self.join_workspace.pop();
        let fresh = workspace.is_none();
        Some((JoinOrigin::Legacy { fresh }, workspace.unwrap_or_default()))
    });
    if take.sig
        != parse_quote!(fn take_join(&mut self,) -> Option<(JoinOrigin, super::node::join_preflight::JoinWorkspace)>)
        && take.sig
            != parse_quote!(fn take_join(&mut self,) -> Option<(JoinOrigin, crate::hashlife::node::join_preflight::JoinWorkspace,)>)
        || take.vis != parse_quote!(pub(in crate::hashlife))
        || take.block != expected_take
    {
        return Err("changed join take owner".into());
    }
    let give = method_item_with_attrs(&arena, "NodeColumns", "return_join", &attrs)?;
    let expected_give: syn::Block = parse_quote!({
        match origin {
            #[cfg(feature = "pooled-loader-scratch")]
            JoinOrigin::Pool(claim) => {
                self.loader_pool.put_join(self.pool_epoch, claim, workspace)
                    && self.loader_pool.release_join(self.pool_epoch, claim)
            }
            JoinOrigin::Legacy { .. } => {
                if !self.join_legacy_borrowed
                    || self.join_workspace.capacity() != 1
                    || !self.join_workspace.is_empty()
                {
                    return false;
                }
                let Some(value) = workspace.take() else {
                    return false;
                };
                self.join_workspace.push(value);
                self.join_legacy_borrowed = false;
                true
            }
        }
    });
    if give.sig
        != parse_quote!(fn return_join(&mut self, origin: JoinOrigin, workspace: &mut Option<super::node::join_preflight::JoinWorkspace>,) -> bool)
        && give.sig
            != parse_quote!(fn return_join(&mut self, origin: JoinOrigin, workspace: &mut Option<crate::hashlife::node::join_preflight::JoinWorkspace>,) -> bool)
        || give.vis != parse_quote!(pub(in crate::hashlife))
        || give.block != expected_give
    {
        return Err("changed join return owner".into());
    }
    for (name, expected) in [
        (
            "reserve_join",
            parse_quote!({
                if !self.can_reserve_join() {
                    return None;
                }
                let serial = self.claim_serial.checked_add(1)?;
                let claim = JoinClaim { epoch, serial };
                self.claim_serial = serial;
                self.outstanding = Some(claim);
                Some(claim)
            }),
        ),
        (
            "take_join",
            parse_quote!({
                if claim.epoch != epoch || self.outstanding != Some(claim) {
                    return None;
                }
                let Block::Join(slot) = self.blocks.first_mut()? else {
                    return None;
                };
                slot.take()
            }),
        ),
        (
            "put_join",
            parse_quote!({
                if claim.epoch != epoch || self.outstanding != Some(claim) {
                    return false;
                }
                let Some(Block::Join(slot)) = self.blocks.first_mut() else {
                    return false;
                };
                if slot.is_some() || workspace.is_none() {
                    return false;
                }
                *slot = workspace.take();
                true
            }),
        ),
        (
            "release_join",
            parse_quote!({
                if claim.epoch != epoch
                    || self.outstanding != Some(claim)
                    || !matches!(self.blocks.first(), Some(Block::Join(Some(_))))
                {
                    return false;
                }
                self.outstanding = None;
                true
            }),
        ),
    ] {
        let actual = method_item_with_attrs(&pool, "BlockPool", name, &[])?;
        let signature: syn::Signature = match name {
            "reserve_join" => {
                parse_quote!(fn reserve_join(&mut self, epoch: u64) -> Option<JoinClaim>)
            }
            "take_join" => {
                parse_quote!(fn take_join(&mut self, epoch: u64, claim: JoinClaim,) -> Option<JoinWorkspace>)
            }
            "put_join" => {
                parse_quote!(fn put_join(&mut self, epoch: u64, claim: JoinClaim, workspace: &mut Option<JoinWorkspace>,) -> bool)
            }
            "release_join" => {
                parse_quote!(fn release_join(&mut self, epoch: u64, claim: JoinClaim) -> bool)
            }
            _ => return Err("unexpected join operation".into()),
        };
        if actual.sig != signature
            || actual.vis != parse_quote!(pub(in crate::hashlife))
            || actual.block != expected
        {
            return Err(format!("changed pooled {name}"));
        }
    }
    Ok(())
}

/// Project the two checked feature branches to the same vacancy guard.
/// The snapshot equality premise concerns revisions, not index contents.
pub fn translate_vacancy(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let matches = method_item_with_attrs(&file, "Snapshot", "matches", &[])?;
    let resume = method_item_with_attrs(&file, "ReservedJoin", "resume_after_growth", &[])?;
    let restart = method_item_with_attrs(&file, "ReservedJoin", "restart_after_growth", &[])?;
    if matches.sig != parse_quote!(fn matches(self, engine: &HashLifeEngine) -> bool)
        || matches.block
            != parse_quote!({
                engine.scheduler_active
                    && self.arena_epoch == engine.arena_epoch
                    && self.slot_revision == engine.node_columns.slot_revision()
                    && self.shape_epoch == engine.canonical_caches.shape_epoch
                    && self.shape_revision == engine.canonical_caches.shape_reuse_revision
                    && self.node_count == engine.node_count()
                    && self.shape_count == engine.canonical_caches.shapes.len()
                    && engine.intern.revision() == Some(self.physical_index_revision)
                    && engine.canonical_caches.shape_intern.revision()
                        == Some(self.shape_index_revision)
            })
        || resume.sig
            != parse_quote!(fn resume_after_growth(&mut self, engine: &HashLifeEngine) -> bool)
        || resume.block
            != parse_quote!({
                #[cfg(feature = "authoritative-d4")]
                let shape_not_started = self.d4.is_none() && self.d4_identity.is_none();
                #[cfg(not(feature = "authoritative-d4"))]
                let shape_not_started = self.shape.is_none() && self.shape_result.is_none();
                if !self.needs_capacity
                    || !shape_not_started
                    || !matches!(
                        self.cursor.phase,
                        Phase::Done(JoinPreflightPoll::Vacant { .. })
                    )
                    || !self
                        .cursor
                        .snapshot
                        .is_some_and(|snapshot| snapshot.matches(engine))
                {
                    return false;
                }
                self.needs_capacity = false;
                self.growth_attempted = true;
                true
            })
        || restart.sig != parse_quote!(fn restart_after_growth(&mut self))
        || restart.block
            != parse_quote!({
                self.cursor = JoinPreflight::new(self.key);
                self.needs_capacity = false;
                self.growth_attempted = true;
                #[cfg(feature = "future-memory-audit")]
                {
                    self.eligibility_recorded = false;
                }
                #[cfg(feature = "authoritative-d4")]
                {
                    self.d4 = None;
                    self.d4_identity = None;
                }
                #[cfg(not(feature = "authoritative-d4"))]
                {
                    self.shape = None;
                    self.shape_result = None;
                }
            })
    {
        return Err("changed post-growth vacancy transition".into());
    }
    Ok(r#"definition rust_reserved_vacancy :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat list option \<Rightarrow> nat list option \<Rightarrow> nat option \<Rightarrow> nat option" where
  "rust_reserved_vacancy need idle vacant active saved current cursor =
    (if need \<and> idle \<and> vacant \<and> active \<and> saved \<noteq> None \<and> saved = current then cursor else None)"
"#.into())
}

pub(super) fn resume_dispatch() -> syn::Stmt {
    parse_quote!(if !join.resume_after_growth(engine) {
        #[cfg(feature = "future-memory-audit")]
        {
            engine.stats.gc.continuation_events[5] =
                engine.stats.gc.continuation_events[5].saturating_add(1);
        }
        join.restart_after_growth();
    })
}
