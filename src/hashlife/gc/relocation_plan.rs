//! Exclusive, allocation-free preflight for a future arena relocation.
//!
//! This cursor writes only GC mark scratch. The compact mapping is represented
//! by the marked bitmap and per-segment prefix counts; no arena row, index,
//! remap scratch or published root is changed.
use super::{GC_SLICE_UNITS, HashLifeEngine, MarkCursor, MarkSnapshot, NodeId};
use crate::RequiredExt;

pub(in crate::hashlife) const PENDING_LIMIT: usize = 128;
// Relocation publication cannot exceed the existing staged-directory bound.
const SEGMENT_LIMIT: usize = crate::hashlife::arena::COMMIT_SEGMENT_LIMIT;

enum Phase {
    Mark,
    Count {
        next: usize,
        live: usize,
        fixed: usize,
    },
    Ready {
        live: usize,
        fixed: usize,
    },
    Failed,
}

enum Stage {
    Count {
        next: usize,
        available: usize,
        live: usize,
        fixed: usize,
    },
    Choose {
        next: usize,
        available: usize,
        live: usize,
        fixed: usize,
    },
    Copy {
        source: usize,
        target: usize,
        limit: usize,
        pending: Option<usize>,
        copied: usize,
        goal: usize,
        available: usize,
        fixed: usize,
        needed: usize,
        tail_segments: usize,
        blocked: usize,
        blocked_last: usize,
    },
    Done {
        fixed: usize,
        needed: usize,
        available: usize,
        copied: usize,
        tail_segments: usize,
        blocked: usize,
        blocked_last: usize,
    },
    Failed,
}

pub(in crate::hashlife) struct RelocationPlan {
    pending: [NodeId; PENDING_LIMIT],
    pending_len: usize,
    prefix: [u32; SEGMENT_LIMIT],
    free_prefix: [u32; SEGMENT_LIMIT],
    snapshot: MarkSnapshot,
    cursor: MarkCursor,
    phase: Phase,
    stage: Option<Stage>,
}

impl RelocationPlan {
    pub(in crate::hashlife) fn begin(
        engine: &mut HashLifeEngine,
        pending: &[NodeId],
    ) -> Option<Self> {
        if !engine.scheduler_active
            || engine.allocation_transaction_active
            || engine.retained_roots.len() > 1
            || engine.last_collection.pending_mark.is_some()
            || engine.last_collection.pending_shape_mark.is_some()
            || pending.len() > PENDING_LIMIT
            || engine
                .node_count()
                .div_ceil(crate::hashlife::arena::NODE_SEGMENT_LEN)
                > SEGMENT_LIMIT
        {
            return None;
        }
        let mut roots = [NodeId::ZERO; PENDING_LIMIT];
        roots[..pending.len()].copy_from_slice(pending);
        // Covers initialization of the prefix/stack arrays and root copy.
        engine.record_gc_engine_slice(GC_SLICE_UNITS, 0);
        Some(Self {
            pending: roots,
            pending_len: pending.len(),
            prefix: [0; SEGMENT_LIMIT],
            free_prefix: [0; SEGMENT_LIMIT],
            snapshot: engine.mark_snapshot(),
            cursor: engine.new_mark_cursor(),
            phase: Phase::Mark,
            stage: None,
        })
    }

    /// Each call performs at most one charged GC slice. `None` is a refusal;
    /// `Some(false)` is pending, and `Some(true)` means the mapping is ready.
    pub(in crate::hashlife) fn poll(
        &mut self,
        engine: &mut HashLifeEngine,
        work_budget: usize,
    ) -> Option<bool> {
        if !engine.scheduler_active
            || engine.allocation_transaction_active
            || engine.mark_snapshot() != self.snapshot
        {
            self.phase = Phase::Failed;
            return None;
        }
        match &mut self.phase {
            Phase::Mark => match engine.root_walk_slice_with_pending(
                &mut self.cursor,
                &self.pending[..self.pending_len],
                work_budget,
            ) {
                Ok(false) => Some(false),
                Ok(true) => {
                    self.phase = Phase::Count {
                        next: 0,
                        live: 0,
                        fixed: 0,
                    };
                    Some(false)
                }
                Err(()) => {
                    self.phase = Phase::Failed;
                    None
                }
            },
            Phase::Count { next, live, fixed } => {
                let mut budget = work_budget;
                while *next < self.snapshot.nodes && budget >= 32 {
                    budget -= 32;
                    let old = *next;
                    *next += 1;
                    if old.is_multiple_of(crate::hashlife::arena::NODE_SEGMENT_LEN) {
                        self.prefix[old / crate::hashlife::arena::NODE_SEGMENT_LEN] =
                            u32::try_from(*live).or_invariant("live count fits node identifier");
                    }
                    if !engine.node_columns.is_marked(old) {
                        continue;
                    }
                    let node = NodeId::try_from(old).or_invariant("existing node identifier");
                    if engine.node_columns.is_free_slot(node)
                        || (engine.node_columns.level(node) != 0
                            && engine
                                .node_columns
                                .quadrants(node)
                                .into_iter()
                                .any(|child| {
                                    !child.precedes(node)
                                        || !engine.node_columns.is_marked(child.index())
                                }))
                    {
                        self.phase = Phase::Failed;
                        engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
                        return None;
                    }
                    if old == *live {
                        *fixed += 1;
                    }
                    *live += 1;
                }
                engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
                if *next == self.snapshot.nodes {
                    self.phase = Phase::Ready {
                        live: *live,
                        fixed: *fixed,
                    };
                    Some(true)
                } else {
                    Some(false)
                }
            }
            Phase::Ready { .. } => Some(true),
            Phase::Failed => None,
        }
    }

    /// Begin staging raw live rows into already-free physical rows. The old
    /// rows and index remain authoritative, and no staged row is published.
    pub(in crate::hashlife) fn begin_stage(&mut self, engine: &HashLifeEngine) -> bool {
        if self.stage.is_some()
            || !engine.scheduler_active
            || engine.allocation_transaction_active
            || engine.mark_snapshot() != self.snapshot
        {
            return false;
        }
        let Phase::Ready { live, fixed } = self.phase else {
            return false;
        };
        self.stage = Some(Stage::Count {
            next: 0,
            available: 0,
            live,
            fixed,
        });
        true
    }

    /// Returns (complete, fixed, required, available, copied, tail segments,
    /// live rows in the last segment).
    /// Copied data is private; no suffix has been published or reclaimed.
    pub(in crate::hashlife) fn poll_stage(
        &mut self,
        engine: &mut HashLifeEngine,
        work_budget: usize,
    ) -> Option<(bool, usize, usize, usize, usize, usize, usize)> {
        use crate::hashlife::arena::NODE_SEGMENT_LEN;
        if !engine.scheduler_active
            || engine.allocation_transaction_active
            || engine.mark_snapshot() != self.snapshot
        {
            self.stage = Some(Stage::Failed);
            return None;
        }
        let used = self.snapshot.nodes.div_ceil(NODE_SEGMENT_LEN);
        let last_live = if used == 0 {
            0
        } else {
            self.cursor
                .live
                .saturating_sub(self.prefix[used - 1] as usize)
        };
        let stage = self.stage.as_mut()?;
        let mut budget = work_budget;
        let result = match stage {
            Stage::Count {
                next,
                available,
                live,
                fixed,
            } => {
                while *next < self.snapshot.nodes && budget != 0 {
                    budget -= 1;
                    let index = *next;
                    *next += 1;
                    if index.is_multiple_of(NODE_SEGMENT_LEN) {
                        self.free_prefix[index / NODE_SEGMENT_LEN] = u32::try_from(*available)
                            .or_invariant("free count fits node identifier");
                    }
                    if engine.node_columns.staging_slot_available(index) {
                        *available += 1;
                    }
                }
                if *next == self.snapshot.nodes {
                    *available = available
                        .saturating_add(engine.node_columns.capacity() - self.snapshot.nodes);
                    self.stage = Some(Stage::Choose {
                        next: 1,
                        available: *available,
                        live: *live,
                        fixed: *fixed,
                    });
                }
                Some((false, 0, 0, 0, 0, 0, 0))
            }
            Stage::Choose {
                next,
                available,
                live,
                fixed,
            } => {
                let used = self.snapshot.nodes.div_ceil(NODE_SEGMENT_LEN);
                let mut choice = None;
                while *next < used && budget != 0 {
                    budget -= 1;
                    let segment = *next;
                    *next += 1;
                    let prior_live = self.prefix[segment] as usize;
                    let tail_live = live.saturating_sub(prior_live);
                    if (self.free_prefix[segment] as usize) >= tail_live {
                        choice = Some((segment, tail_live));
                        break;
                    }
                }
                if let Some((segment, goal)) = choice {
                    let boundary = segment * NODE_SEGMENT_LEN;
                    self.stage = Some(Stage::Copy {
                        source: boundary,
                        target: 0,
                        limit: boundary,
                        pending: None,
                        copied: 0,
                        goal,
                        available: *available,
                        fixed: *fixed,
                        needed: live.saturating_sub(*fixed),
                        tail_segments: used - segment,
                        blocked: 0,
                        blocked_last: 0,
                    });
                } else if *next >= used {
                    self.stage = Some(Stage::Done {
                        fixed: *fixed,
                        needed: live.saturating_sub(*fixed),
                        available: *available,
                        copied: 0,
                        tail_segments: 0,
                        blocked: 0,
                        blocked_last: 0,
                    });
                }
                Some((false, 0, 0, 0, 0, 0, 0))
            }
            Stage::Copy {
                source,
                target,
                limit,
                pending,
                copied,
                goal,
                available,
                fixed,
                needed,
                tail_segments,
                blocked,
                blocked_last,
            } => {
                while *copied < *goal && budget >= 64 {
                    if pending.is_none() {
                        while *source < self.snapshot.nodes && budget > 64 {
                            budget -= 1;
                            let old = *source;
                            *source += 1;
                            if engine.node_columns.is_marked(old) {
                                *pending = Some(old);
                                break;
                            }
                        }
                    }
                    let Some(old) = *pending else {
                        if *source == self.snapshot.nodes {
                            engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
                            return None;
                        }
                        break;
                    };
                    while *target < *limit && budget > 64 {
                        budget -= 1;
                        if engine.node_columns.staging_slot_available(*target) {
                            break;
                        }
                        *target += 1;
                    }
                    if *target == *limit {
                        engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
                        return None;
                    }
                    if budget <= 64 {
                        break;
                    }
                    budget -= 64;
                    let old_node = NodeId::try_from(old).ok()?;
                    let target_node = NodeId::try_from(*target).ok()?;
                    if engine.node_columns.level(old_node) != 0
                        && engine
                            .node_columns
                            .quadrants(old_node)
                            .into_iter()
                            .any(|child| child.index() < *limit && !child.precedes(target_node))
                    {
                        *blocked += 1;
                        if old >= (self.snapshot.nodes - 1) / NODE_SEGMENT_LEN * NODE_SEGMENT_LEN {
                            *blocked_last += 1;
                        }
                    }
                    if !engine.node_columns.stage_node_copy(old, *target) {
                        engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
                        return None;
                    }
                    *target += 1;
                    *pending = None;
                    *copied += 1;
                }
                if *copied == *goal {
                    let (fixed, needed, available, copied, tail_segments, blocked, blocked_last) = (
                        *fixed,
                        *needed,
                        *available,
                        *copied,
                        *tail_segments,
                        *blocked,
                        *blocked_last,
                    );
                    self.stage = Some(Stage::Done {
                        fixed,
                        needed,
                        available,
                        copied,
                        tail_segments,
                        blocked,
                        blocked_last,
                    });
                    Some((
                        true,
                        fixed,
                        needed,
                        available,
                        copied,
                        tail_segments,
                        last_live,
                    ))
                } else {
                    Some((
                        false,
                        *fixed,
                        *needed,
                        *available,
                        *copied,
                        *tail_segments,
                        last_live,
                    ))
                }
            }
            Stage::Done {
                fixed,
                needed,
                available,
                copied,
                tail_segments,
                ..
            } => Some((
                true,
                *fixed,
                *needed,
                *available,
                *copied,
                *tail_segments,
                last_live,
            )),
            Stage::Failed => None,
        };
        engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
        result
    }

    /// Counts rows whose unchanged children do not precede the staged row,
    /// for the completed low-first assignment and its last source segment.
    pub(in crate::hashlife) fn stage_order_obstructions(&self) -> Option<(usize, usize)> {
        if let Some(Stage::Done {
            blocked,
            blocked_last,
            ..
        }) = self.stage
        {
            Some((blocked, blocked_last))
        } else {
            None
        }
    }

    pub(in crate::hashlife) fn first_pending(&self) -> Option<NodeId> {
        self.pending
            .first()
            .copied()
            .filter(|_| self.pending_len != 0)
    }

    pub(in crate::hashlife) fn live(&self) -> Option<usize> {
        if let Phase::Ready { live, .. } = self.phase {
            Some(live)
        } else {
            None
        }
    }

    /// Resolve one marked node with at most one bitmap word per unit. A failed
    /// or undersized budget leaves both the plan and the caller's budget intact.
    pub(in crate::hashlife) fn mapped(
        &self,
        engine: &HashLifeEngine,
        node: NodeId,
        budget: &mut usize,
    ) -> Option<NodeId> {
        self.live()?;
        if !engine.scheduler_active
            || engine.allocation_transaction_active
            || engine.mark_snapshot() != self.snapshot
            || node.index() >= self.snapshot.nodes
            || !engine.node_columns.is_marked(node.index())
        {
            return None;
        }
        let rank = engine.node_columns.marked_segment_rank(node, budget)?;
        let base = self.prefix[node.index() / crate::hashlife::arena::NODE_SEGMENT_LEN] as usize;
        NodeId::try_from(base.checked_add(rank)?).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::{GC_SLICE_UNITS, HashLifeEngine, RelocationPlan};
    use crate::RequiredExt;

    #[test]
    fn relocation_plan_preserves_ranks_across_arena_segments() {
        let mut engine = HashLifeEngine::default();
        let leaves = [engine.dead_leaf, engine.live_leaf];
        let mut layer = Vec::new();
        for bits in 0..16 {
            layer.push(engine.join(
                leaves[bits & 1],
                leaves[(bits >> 1) & 1],
                leaves[(bits >> 2) & 1],
                leaves[(bits >> 3) & 1],
            ));
        }
        let first = layer.clone();
        layer.clear();
        for i in 0..256 {
            layer.push(engine.join(first[i & 15], first[i >> 4], first[0], first[0]));
        }
        let second = layer.clone();
        layer.clear();
        for i in 0..4096 {
            layer.push(engine.join(second[i & 255], second[i >> 8], second[0], second[0]));
        }
        while layer.len() > 1 {
            let (groups, remainder) = layer.as_chunks::<4>();
            assert!(remainder.is_empty());
            layer = groups
                .iter()
                .map(|q| engine.join(q[0], q[1], q[2], q[3]))
                .collect();
        }
        let root = layer[0];
        engine.record_retained_root(root);
        engine.scheduler_active = true;
        let mut plan = RelocationPlan::begin(&mut engine, &[root]).or_invariant("plan admitted");
        for _ in 0..100_000 {
            if plan
                .poll(&mut engine, GC_SLICE_UNITS)
                .or_invariant("valid plan")
            {
                break;
            }
        }
        let live = plan.live().or_invariant("plan completed");
        assert!(live > crate::hashlife::arena::NODE_SEGMENT_LEN);
        let mut rank = 0;
        for index in 0..engine.node_count() {
            if !engine.node_columns.is_marked(index) {
                continue;
            }
            let node = super::NodeId::try_from(index).or_invariant("node");
            let mapped = plan.mapped(&engine, node, &mut 64).or_invariant("mapped");
            assert_eq!(mapped.index(), rank);
            if engine.node_columns.level(node) != 0 {
                for child in engine.node_columns.quadrants(node) {
                    let mapped_child = plan
                        .mapped(&engine, child, &mut 64)
                        .or_invariant("mapped child");
                    assert!(mapped_child.precedes(mapped));
                }
            }
            rank += 1;
        }
        assert_eq!(rank, live);
        assert!(engine.stats.gc.gc_engine_slice_max_units <= 4096);
    }

    #[test]
    fn relocation_stage_copies_a_disjoint_tail_without_changing_old_interning() {
        let mut engine = HashLifeEngine::default();
        let leaves = [engine.dead_leaf, engine.live_leaf];
        let mut first = Vec::new();
        for bits in 0..16 {
            first.push(engine.join(
                leaves[bits & 1],
                leaves[(bits >> 1) & 1],
                leaves[(bits >> 2) & 1],
                leaves[(bits >> 3) & 1],
            ));
        }
        let mut second = Vec::new();
        for i in 0..256 {
            second.push(engine.join(first[i & 15], first[i >> 4], first[0], first[0]));
        }
        let mut third = Vec::new();
        for i in 0..4096 {
            third.push(engine.join(second[i & 255], second[i >> 8], second[0], second[0]));
        }
        let mut frontier = third[3840..].to_vec();
        while frontier.len() > 4 {
            let (groups, remainder) = frontier.as_chunks::<4>();
            assert!(remainder.is_empty());
            frontier = groups
                .iter()
                .map(|q| engine.join(q[0], q[1], q[2], q[3]))
                .collect();
        }
        let children = [frontier[0], frontier[1], frontier[2], frontier[3]];
        let root = engine.join(children[0], children[1], children[2], children[3]);
        engine.record_retained_root(root);
        engine.mark_live_nodes();
        engine.publish_reusable_slots();
        engine.scheduler_active = true;
        let mut plan = RelocationPlan::begin(&mut engine, &[root]).or_invariant("plan");
        for _ in 0..100_000 {
            if plan
                .poll(&mut engine, GC_SLICE_UNITS)
                .or_invariant("plan poll")
            {
                break;
            }
        }
        assert!(plan.live().is_some());
        assert!(plan.begin_stage(&engine));
        let mut result = None;
        for _ in 0..100_000 {
            if let Some((true, fixed, needed, available, copied, tail, _)) =
                plan.poll_stage(&mut engine, GC_SLICE_UNITS)
            {
                result = Some((fixed, needed, available, copied, tail));
                break;
            }
        }
        let (_, needed, available, copied, tail) = result.or_invariant("completed stage");
        assert!(tail > 0 && copied > 0 && copied <= needed && copied <= available);
        let used = engine
            .node_count()
            .div_ceil(crate::hashlife::arena::NODE_SEGMENT_LEN);
        let expected_tail = (1..used)
            .find_map(|segment| {
                let cut = segment * crate::hashlife::arena::NODE_SEGMENT_LEN;
                let free = (0..cut)
                    .filter(|&i| engine.node_columns.staging_slot_available(i))
                    .count();
                let live_tail = (cut..engine.node_count())
                    .filter(|&i| engine.node_columns.is_marked(i))
                    .count();
                (free >= live_tail).then_some(used - segment)
            })
            .unwrap_or(0);
        assert_eq!(tail, expected_tail);
        let boundary = (engine
            .node_count()
            .div_ceil(crate::hashlife::arena::NODE_SEGMENT_LEN)
            - tail)
            * crate::hashlife::arena::NODE_SEGMENT_LEN;
        let mut target = 0;
        let mut compared = 0;
        let mut blocked = 0;
        let mut blocked_last = 0;
        let last_boundary = (engine.node_count() - 1) / crate::hashlife::arena::NODE_SEGMENT_LEN
            * crate::hashlife::arena::NODE_SEGMENT_LEN;
        for source in boundary..engine.node_count() {
            if !engine.node_columns.is_marked(source) {
                continue;
            }
            while !engine.node_columns.staging_slot_available(target) {
                target += 1;
            }
            assert!(target < boundary);
            let old = super::NodeId::try_from(source).or_invariant("old node");
            let copy = super::NodeId::try_from(target).or_invariant("staged node");
            if engine.node_columns.level(old) != 0
                && engine
                    .node_columns
                    .quadrants(old)
                    .into_iter()
                    .any(|child| child.index() < boundary && !child.precedes(copy))
            {
                blocked += 1;
                if source >= last_boundary {
                    blocked_last += 1;
                }
            }
            assert_eq!(
                engine.node_columns.level(old),
                engine.node_columns.level(copy)
            );
            assert_eq!(
                engine.node_columns.population_stat(old),
                engine.node_columns.population_stat(copy)
            );
            assert_eq!(
                engine.node_columns.quadrants(old),
                engine.node_columns.quadrants(copy)
            );
            assert_eq!(
                engine.node_columns.identity_ref(old),
                engine.node_columns.identity_ref(copy)
            );
            assert_eq!(
                engine.node_columns.fingerprint(old),
                engine.node_columns.fingerprint(copy)
            );
            target += 1;
            compared += 1;
        }
        assert_eq!(compared, copied);
        assert_eq!(
            plan.stage_order_obstructions(),
            Some((blocked, blocked_last))
        );
        engine.scheduler_active = false;
        assert_eq!(
            engine.join(children[0], children[1], children[2], children[3]),
            root
        );
        engine.scheduler_active = true;
        let mut cancelled = RelocationPlan::begin(&mut engine, &[root]).or_invariant("second plan");
        for _ in 0..100_000 {
            if cancelled
                .poll(&mut engine, GC_SLICE_UNITS)
                .or_invariant("plan poll")
            {
                break;
            }
        }
        assert!(cancelled.begin_stage(&engine));
        let mut partial = false;
        for _ in 0..100_000 {
            match cancelled.poll_stage(&mut engine, GC_SLICE_UNITS) {
                Some((false, _, _, _, copied, _, _)) if copied > 0 => {
                    partial = true;
                    break;
                }
                Some((false, _, _, _, _, _, _)) => {}
                _ => break,
            }
        }
        assert!(partial);
        engine.scheduler_active = false;
        assert_eq!(
            engine.join(children[0], children[1], children[2], children[3]),
            root
        );
        assert!(engine.stats.gc.gc_engine_slice_max_units <= 4096);
    }

    #[test]
    fn relocation_plan_refuses_stale_identity_and_short_rank_budget() {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
        );
        engine.record_retained_root(root);
        engine.scheduler_active = true;
        let mut plan = RelocationPlan::begin(&mut engine, &[root]).or_invariant("plan admitted");
        for _ in 0..10000 {
            if plan
                .poll(&mut engine, GC_SLICE_UNITS)
                .or_invariant("valid plan")
            {
                break;
            }
        }
        assert!(plan.live().is_some());
        let mut budget = 0;
        assert!(plan.mapped(&engine, root, &mut budget).is_none());
        assert_eq!(budget, 0);
        assert!(engine.node_columns.remap(root).is_none());
        engine.arena_epoch += 1;
        assert!(plan.poll(&mut engine, GC_SLICE_UNITS).is_none());
        assert!(plan.mapped(&engine, root, &mut 64).is_none());
        assert!(engine.node_columns.remap(root).is_none());
    }
}
