use super::{BuildPhase, HashLifeEngine, NodeId, Stream};
#[cfg(not(feature = "pooled-loader-scratch"))]
use super::{JoinWorkspace, with_join};

#[cfg(feature = "pooled-loader-scratch")]
fn relocation_work_budget() -> Option<usize> {
    let overhead = std::mem::size_of::<crate::hashlife::gc::relocation_plan::RelocationPlan>()
        .div_ceil(std::mem::size_of::<u64>())
        .checked_mul(2)?
        .checked_add(64)?;
    crate::hashlife::gc::GC_SLICE_UNITS.checked_sub(overhead)
}

#[cfg(feature = "pooled-loader-scratch")]
fn with_relocation<R>(
    engine: &mut HashLifeEngine,
    operation: impl FnOnce(
        &mut crate::hashlife::gc::relocation_plan::RelocationPlan,
        &mut HashLifeEngine,
        usize,
    ) -> R,
) -> Option<R> {
    let budget = relocation_work_budget()?;
    if budget < 32 {
        return None;
    }
    let (origin, mut plan) = engine.node_columns.take_relocation()?;
    let result = operation(&mut plan, engine, budget);
    let mut plan = Some(plan);
    if !engine.node_columns.return_relocation(origin, &mut plan) {
        engine.reject_allocation(u128::MAX);
        return None;
    }
    // Conservative accounting includes the typed plan moves in this poll.
    engine.record_gc_engine_slice(crate::hashlife::gc::GC_SLICE_UNITS, 0);
    Some(result)
}

fn poll_relocation_with_budget(
    plan: &mut crate::hashlife::gc::relocation_plan::RelocationPlan,
    engine: &mut HashLifeEngine,
    mut budget: usize,
) -> Option<(bool, usize, usize)> {
    if let Some(live) = plan.live() {
        if let Some(node) = plan.first_pending() {
            plan.mapped(engine, node, &mut budget)?;
        }
        engine.record_gc_engine_slice(crate::hashlife::gc::GC_SLICE_UNITS, budget);
        return Some((
            true,
            live,
            engine.node_columns.capacity().saturating_sub(live),
        ));
    }
    plan.poll(engine, budget)?;
    Some((false, 0, 0))
}

impl Stream {
    /// Start an exclusive relocation preflight from the actual in-flight
    /// physical identifiers. A later normal poll discards the preflight.
    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife::session::collection) fn begin_relocation_plan(
        &self,
        engine: &mut HashLifeEngine,
    ) -> bool {
        use crate::hashlife::gc::relocation_plan::{PENDING_LIMIT, RelocationPlan};
        if !self.started || !self.workspace_started || self.has_active_growth(engine) {
            return false;
        }
        let Some(workspace) = engine.node_columns.join_first() else {
            return false;
        };
        #[cfg(not(feature = "pooled-loader-scratch"))]
        if workspace.relocation.is_some() {
            return false;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        if engine.node_columns.relocation_first().is_some() {
            return false;
        }
        let mut pending = [NodeId::ZERO; PENDING_LIMIT];
        let mut count = 0;
        let mut push = |node| {
            if count == PENDING_LIMIT {
                return false;
            }
            pending[count] = node;
            count += 1;
            true
        };
        for node in workspace
            .nibbles
            .iter()
            .chain(workspace.empty_levels.iter())
            .flatten()
        {
            if !push(*node) {
                return false;
            }
        }
        for node in workspace.siblings.iter().flatten() {
            if !push(*node) {
                return false;
            }
        }
        if let Some(join) = &workspace.join {
            for node in join.pending_children() {
                if !push(node) {
                    return false;
                }
            }
        }
        match self.phase {
            BuildPhase::Tile { .. } => {}
            BuildPhase::Empty { node, .. } | BuildPhase::Carry { node, .. } => {
                if !push(node) {
                    return false;
                }
            }
            BuildPhase::Crop { children, .. } => {
                for node in children {
                    if !push(node) {
                        return false;
                    }
                }
            }
        }
        if let Some(Ok(node)) = self.deferred
            && !push(node)
        {
            return false;
        }
        let Some(plan) = RelocationPlan::begin(engine, &pending[..count]) else {
            return false;
        };
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let Some(workspace) = engine.node_columns.join_first_mut() else {
                return false;
            };
            workspace.relocation = Some(plan);
            true
        }
        #[cfg(feature = "pooled-loader-scratch")]
        {
            if !engine.node_columns.relocation_pool_available()
                && engine.node_columns.relocation_legacy_capacity() == 0
            {
                let bytes = std::mem::size_of::<RelocationPlan>() as u128;
                let retained = engine.allocated_bytes() as u128;
                if retained
                    .checked_add(engine.allocation_transient_reserved)
                    .and_then(|used| used.checked_add(bytes))
                    .is_none_or(|used| used > engine.allocation_hard_limit)
                {
                    return false;
                }
                engine.record_reservation_bound(bytes);
                engine.record_known_allocator_attempt(bytes);
                let Some(capacity) = engine.node_columns.reserve_relocation_legacy() else {
                    return false;
                };
                engine.sample_allocation_lifetime();
                if capacity != 1 {
                    engine.node_columns.discard_relocation_legacy();
                    engine.sample_allocation_lifetime();
                    return false;
                }
                if (engine.allocated_bytes() as u128)
                    .checked_add(engine.allocation_transient_reserved)
                    .is_none_or(|used| used > engine.allocation_hard_limit)
                {
                    engine.node_columns.discard_relocation_legacy();
                    return false;
                }
                engine.sample_allocation_lifetime();
            }
            let mut plan = Some(plan);
            engine.node_columns.install_relocation(&mut plan)
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife::session::collection) fn poll_relocation_plan(
        &self,
        engine: &mut HashLifeEngine,
    ) -> Option<(bool, usize, usize)> {
        #[cfg(feature = "pooled-loader-scratch")]
        {
            with_relocation(engine, poll_relocation_with_budget).flatten()
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            with_join(engine, |workspace, engine, _| {
                let budget = crate::hashlife::gc::GC_SLICE_UNITS.checked_sub(
                    std::mem::size_of::<JoinWorkspace>()
                        .div_ceil(std::mem::size_of::<u64>())
                        .saturating_mul(2)
                        .saturating_add(64),
                )?;
                poll_relocation_with_budget(workspace.relocation.as_mut()?, engine, budget)
            })
            .flatten()
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife::session::collection) fn begin_relocation_stage(
        &self,
        engine: &mut HashLifeEngine,
    ) -> bool {
        #[cfg(feature = "pooled-loader-scratch")]
        {
            with_relocation(engine, |plan, engine, _| plan.begin_stage(engine)).unwrap_or(false)
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            with_join(engine, |workspace, engine, _| {
                workspace
                    .relocation
                    .as_mut()
                    .is_some_and(|plan| plan.begin_stage(engine))
            })
            .unwrap_or(false)
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife::session::collection) fn poll_relocation_stage(
        &self,
        engine: &mut HashLifeEngine,
    ) -> Option<(bool, usize, usize, usize, usize, usize, usize)> {
        #[cfg(feature = "pooled-loader-scratch")]
        {
            with_relocation(engine, |plan, engine, budget| {
                plan.poll_stage(engine, budget)
            })
            .flatten()
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            with_join(engine, |workspace, engine, _| {
                let budget = crate::hashlife::gc::GC_SLICE_UNITS.checked_sub(
                    std::mem::size_of::<JoinWorkspace>()
                        .div_ceil(std::mem::size_of::<u64>())
                        .saturating_mul(2)
                        .saturating_add(64),
                )?;
                workspace.relocation.as_mut()?.poll_stage(engine, budget)
            })
            .flatten()
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife::session::collection) fn relocation_stage_order_obstructions(
        &self,
        engine: &HashLifeEngine,
    ) -> Option<(usize, usize)> {
        #[cfg(feature = "pooled-loader-scratch")]
        {
            engine
                .node_columns
                .relocation_first()?
                .stage_order_obstructions()
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            engine
                .node_columns
                .join_first()?
                .relocation
                .as_ref()?
                .stage_order_obstructions()
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife::session::collection) fn abort_relocation_plan(
        &self,
        engine: &mut HashLifeEngine,
    ) {
        #[cfg(feature = "pooled-loader-scratch")]
        {
            engine.node_columns.clear_relocation();
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        if let Some(workspace) = engine.node_columns.join_first_mut() {
            workspace.relocation = None;
        }
    }
}
