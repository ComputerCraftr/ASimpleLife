//! Source-bound helper extraction for the owner-moving poll arms. It binds
//! dispatch and exact helper syntax, but does not prove scheduler liveness.
use super::gc_reserved::method_item_with_attrs;
use syn::{Expr, Stmt, parse_quote};

pub(super) fn cancel_body<'a>(
    owner: &'a syn::File,
    branch: &syn::ExprIf,
) -> Result<&'a [Stmt], String> {
    if branch.then_branch.stmts != [parse_quote!(return self.poll_cancelled();)] {
        return Err("changed cancelled helper dispatch".into());
    }
    let helper = method_item_with_attrs(
        owner,
        "HashLifeOwnedAdvance",
        "poll_cancelled",
        &[parse_quote!(#[inline(never)])],
    )?;
    if helper.sig != parse_quote!(fn poll_cancelled(&mut self) -> HashLifeAdvancePoll)
        || !matches!(helper.vis, syn::Visibility::Inherited)
    {
        return Err("changed cancelled helper signature".into());
    }
    let poll = method_item_with_attrs(owner, "HashLifeOwnedAdvance", "poll", &[])?;
    let Some(Stmt::Expr(Expr::Match(phases), None)) = poll.block.stmts.last() else {
        return Err("missing poll dispatch".into());
    };
    for (name, expected) in [
        (parse_quote!(Phase::Mark), parse_quote!(self.poll_mark())),
        (
            parse_quote!(Phase::Reclaim),
            parse_quote!(self.poll_reclaim()),
        ),
    ] {
        let matching: Vec<_> = phases.arms.iter().filter(|arm| arm.pat == name).collect();
        let [arm] = matching.as_slice() else {
            return Err("ambiguous moved poll arm".into());
        };
        if !arm.attrs.is_empty() || *arm.body != expected {
            return Err("changed moved poll dispatch".into());
        }
    }
    let method = method_item_with_attrs(
        owner,
        "HashLifeOwnedAdvance",
        "poll_mark",
        &[parse_quote!(#[inline(never)])],
    )?;
    let expected: syn::Block = parse_quote!({
        let Owner::Session(session) = &mut self.owner else {
            crate::invariant_failure!("owned session exists");
        };
        let Some(dead) = session.poll_gc_dead_tail_segments() else {
            return HashLifeAdvancePoll::Pending;
        };
        let near_hard = session.allocated_bytes()
            >= session
                .limits
                .hard_memory_bytes
                .saturating_sub(session.limits.hard_memory_bytes / 5);
        // At soft pressure, a nearly full compact index can require a
        // whole-table replacement during the next operation. Forecast
        // a bounded 1/16-index batch without reserving or allocating.
        #[cfg(feature = "compact-shape-index")]
        let shape_forecast = {
            let index = &session.engine.canonical_caches.shape_intern;
            let batch = index.len().div_ceil(16).max(1);
            session.allocated_bytes() >= session.limits.soft_memory_bytes
                && index.reservation_bytes(batch) != Ok(0)
        };
        #[cfg(not(feature = "compact-shape-index"))]
        let shape_forecast = false;
        #[cfg(feature = "compact-node-index")]
        let node_forecast = {
            let index = &session.engine.intern;
            let batch = index.len().div_ceil(16).max(1);
            session.engine.node_count() > session.engine.last_collection.nodes
                && index.reservation_bytes(batch).is_ok_and(|bytes| bytes != 0)
        };
        #[cfg(not(feature = "compact-node-index"))]
        let node_forecast = false;
        #[cfg(feature = "reserved-gc-step")]
        let reserved = self.reserved.stream().is_some();
        #[cfg(not(feature = "reserved-gc-step"))]
        let reserved = false;
        // Release a wholly dead tail before falling back to scattered
        // holes; the stream has not acquired unpublished IDs yet.
        let scattered = dead == 0
            && session.engine.completed_scattered_dead_slots().is_some()
            && (near_hard || node_forecast || reserved);
        if session.engine.node_columns.has_free_slots() || (dead == 0 && !scattered) {
            self.phase = if near_hard
                || reserved
                || shape_forecast
                || node_forecast
                || session.shape_reclaim_after_node
            {
                Phase::ShapeMark
            } else {
                Phase::Advance
            };
        } else {
            session.shape_reclaim_after_node = scattered || shape_forecast || node_forecast;
            let Owner::Session(session) = std::mem::replace(&mut self.owner, Owner::Vacant) else {
                crate::invariant_failure!("owned session exists");
            };
            self.owner = Owner::Reclaim(if scattered {
                super::tail::begin_scattered_owned(session)
            } else {
                session.into_gc_dead_tail_reclamation()
            });
            self.phase = Phase::Reclaim;
        }
        HashLifeAdvancePoll::Pending
    });
    if method.sig != parse_quote!(fn poll_mark(&mut self) -> HashLifeAdvancePoll)
        || !matches!(method.vis, syn::Visibility::Inherited)
        || method.block != expected
    {
        return Err("changed poll_mark helper".into());
    }
    let method = method_item_with_attrs(
        owner,
        "HashLifeOwnedAdvance",
        "poll_reclaim",
        &[parse_quote!(#[inline(never)])],
    )?;
    let expected: syn::Block = parse_quote!({
        let Owner::Reclaim(reclaim) = &mut self.owner else {
            crate::invariant_failure!("owned reclamation exists");
        };
        match reclaim.poll() {
            HashLifeTailPoll::Pending => HashLifeAdvancePoll::Pending,
            HashLifeTailPoll::Complete | HashLifeTailPoll::Unavailable => {
                let Owner::Reclaim(reclaim) = std::mem::replace(&mut self.owner, Owner::Vacant)
                else {
                    crate::invariant_failure!("owned reclamation exists");
                };
                self.released_bytes = self.released_bytes.saturating_add(reclaim.released_bytes());
                let session = reclaim.into_session();
                self.phase = if session.shape_reclaim_after_node {
                    Phase::ShapeMark
                } else {
                    Phase::Advance
                };
                self.owner = Owner::Session(session);
                HashLifeAdvancePoll::Pending
            }
        }
    });
    if method.sig != parse_quote!(fn poll_reclaim(&mut self) -> HashLifeAdvancePoll)
        || !matches!(method.vis, syn::Visibility::Inherited)
        || method.block != expected
    {
        return Err("changed poll_reclaim helper".into());
    }
    Ok(&helper.block.stmts)
}
