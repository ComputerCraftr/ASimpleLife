#[cfg(not(feature = "pressure-sharded-active"))]
use super::clear_reclamation_table;
use super::{GC_SLICE_UNITS, HashLifeEngine, MarkCursor, NodeId, PendingMark};

#[derive(Clone, Copy, Debug)]
struct Frame {
    node: NodeId,
    next_child: u8,
}

#[derive(Debug)]
pub(super) struct RootWalk {
    stack: [Frame; 256],
    depth: usize,
    pub(super) fallback: bool,
}

impl Default for RootWalk {
    fn default() -> Self {
        Self {
            stack: [Frame {
                node: NodeId::ZERO,
                next_child: 0,
            }; 256],
            depth: 0,
            fallback: false,
        }
    }
}

impl HashLifeEngine {
    pub(in crate::hashlife) fn invalidate_incremental_mark_authority(&mut self) {
        self.retire_shape_mark();
        if let Some(pending) = self.last_collection.pending_mark.take() {
            #[cfg(feature = "future-memory-audit")]
            if !pending.complete {
                self.stats.gc.continuation_events[6] =
                    self.stats.gc.continuation_events[6].saturating_add(1);
            }
            self.record_reclamation_work(pending.cursor.work);
        }
    }

    /// Advance marking only at a quiescent boundary. Node records are immutable
    /// between compactions; arena size, epoch and published roots therefore
    /// identify the graph being marked. A changed graph restarts the pass.
    #[cfg(feature = "resumable-gc")]
    pub(in crate::hashlife) fn poll_incremental_mark(&mut self) -> Option<usize> {
        if !self.at_gc_safepoint() || self.retained_roots.len() > 1 {
            if let Some(pending) = self.last_collection.pending_mark.take() {
                #[cfg(feature = "future-memory-audit")]
                if !pending.complete {
                    self.stats.gc.continuation_events[6] =
                        self.stats.gc.continuation_events[6].saturating_add(1);
                }
                self.record_reclamation_work(pending.cursor.work);
            }
            return None;
        }
        let snapshot = self.mark_snapshot();
        let mut pending = match self.last_collection.pending_mark.take() {
            Some(pending) if pending.snapshot == snapshot => pending,
            stale => {
                if let Some(stale) = stale {
                    #[cfg(feature = "future-memory-audit")]
                    if !stale.complete {
                        self.stats.gc.continuation_events[6] =
                            self.stats.gc.continuation_events[6].saturating_add(1);
                    }
                    self.record_reclamation_work(stale.cursor.work);
                }
                PendingMark {
                    snapshot,
                    cursor: self.new_mark_cursor(),
                    complete: false,
                }
            }
        };
        if !pending.complete {
            let started = std::time::Instant::now();
            pending.complete = self.mark_live_nodes_slice(&mut pending.cursor, GC_SLICE_UNITS);
            self.stats.gc.record_slice_elapsed(started);
            self.record_reclamation_work(std::mem::take(&mut pending.cursor.work));
        }
        let result = pending.complete.then_some(pending.cursor.live);
        self.last_collection.pending_mark = Some(pending);
        result
    }

    /// Count complete trailing segments with no marked nodes. This is only a
    /// candidate until all weak indexes have been filtered under ownership.
    #[cfg(feature = "resumable-gc")]
    pub(in crate::hashlife) fn poll_incremental_dead_tail(&mut self) -> Option<usize> {
        self.poll_incremental_mark()?;
        let pending = self.last_collection.pending_mark.as_ref()?;
        let keep = pending.cursor.highest_live / crate::hashlife::arena::NODE_SEGMENT_LEN + 1;
        let used = self
            .node_count()
            .div_ceil(crate::hashlife::arena::NODE_SEGMENT_LEN);
        Some(used.saturating_sub(keep))
    }

    /// A completed mark may authorize a nonmoving publication only while the
    /// same root, arena epoch and slot generations are still current.
    #[cfg(feature = "resumable-gc")]
    pub(in crate::hashlife) fn completed_scattered_dead_slots(&self) -> Option<usize> {
        if !self.at_gc_safepoint()
            || self.retained_roots.len() > 1
            || self.node_columns.has_free_slots()
        {
            return None;
        }
        let pending = self.last_collection.pending_mark.as_ref()?;
        if !pending.complete || pending.snapshot != self.mark_snapshot() {
            return None;
        }
        let dead = self.node_count().saturating_sub(pending.cursor.live);
        (dead != 0).then_some(dead)
    }

    #[cfg(feature = "resumable-gc")]
    pub(in crate::hashlife) fn completed_dead_tail_cutoff(&self) -> Option<usize> {
        if !self.at_gc_safepoint()
            || self.retained_roots.len() > 1
            || self.node_columns.has_free_slots()
        {
            return None;
        }
        let pending = self.last_collection.pending_mark.as_ref()?;
        if !pending.complete || pending.snapshot != self.mark_snapshot() {
            return None;
        }
        let cutoff = (pending.cursor.highest_live / crate::hashlife::arena::NODE_SEGMENT_LEN + 1)
            .checked_mul(crate::hashlife::arena::NODE_SEGMENT_LEN)?;
        (cutoff < self.node_count()).then_some(cutoff)
    }

    pub(super) fn publish_reusable_slots(&mut self) {
        #[cfg(not(feature = "pressure-sharded-active"))]
        let slices = clear_reclamation_table(&mut self.active_jump_results);
        #[cfg(feature = "pressure-sharded-active")]
        let slices = self.active_jump_results.clear_sliced();
        self.stats.gc.record_cache_slices(slices);
        self.clear_future_tickets();
        let mut cursor = 0;
        loop {
            let started = std::time::Instant::now();
            let mut budget = GC_SLICE_UNITS;
            let done = self
                .node_columns
                .publish_free_slots_slice(&mut cursor, &mut budget);
            self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
        }
    }

    fn root_walk_add(&mut self, cursor: &mut MarkCursor, node: NodeId) {
        cursor.work.logical_compare += 3;
        cursor.work.word_load_64 += 1;
        if node == NodeId::MAX
            || node.index() >= self.node_count()
            || self.node_columns.is_marked(node.index())
        {
            return;
        }
        self.node_columns.mark(node);
        cursor.live += 1;
        cursor.highest_live = cursor.highest_live.max(node.index());
        cursor.work.logical_compare += 1;
        cursor.work.logical_compare += 1;
        cursor.work.logical_boolean += 1;
        cursor.work.word_load_64 += 1;
        cursor.work.word_store_64 += 1;
        self.stats.gc.gc_mark_batches += 1;
        if self.node_columns.level(node) == 0 {
            return;
        }
        if cursor.walk.depth == cursor.walk.stack.len() {
            cursor.walk.fallback = true;
            cursor.live = 0;
            return;
        }
        cursor.walk.stack[cursor.walk.depth] = Frame {
            node,
            next_child: 0,
        };
        cursor.walk.depth += 1;
    }

    pub(super) fn root_walk_slice(&mut self, cursor: &mut MarkCursor, budget: usize) -> bool {
        // An empty extra-root slice cannot be invalid.
        self.root_walk_slice_with_pending(cursor, &[], budget)
            .unwrap_or(false)
    }

    /// The caller holds the engine exclusively and keeps `pending` unchanged
    /// across polls. Invalid or reclaimed identifiers are rejected before use.
    pub(super) fn root_walk_slice_with_pending(
        &mut self,
        cursor: &mut MarkCursor,
        pending: &[NodeId],
        mut budget: usize,
    ) -> Result<bool, ()> {
        let limit = budget;
        if !self
            .node_columns
            .clear_marks_slice(&mut cursor.clear_word, &mut budget)
        {
            self.record_gc_engine_slice(limit, budget);
            return Ok(false);
        }
        let empty_count = self.empty_by_level.len();
        let retained_end = empty_count + self.retained_roots.len();
        let ordinary_roots = retained_end + 2;
        let Some(root_count) = ordinary_roots.checked_add(pending.len()) else {
            self.record_gc_engine_slice(limit, budget);
            return Err(());
        };
        let step_units = if pending.is_empty() { 6 } else { 12 };
        while budget >= step_units && !cursor.walk.fallback {
            budget -= step_units;
            cursor.work.logical_compare += 2;
            if cursor.walk.depth != 0 {
                let index = cursor.walk.depth - 1;
                let frame = cursor.walk.stack[index];
                if frame.next_child == 4 {
                    cursor.walk.depth -= 1;
                    continue;
                }
                cursor.walk.stack[index].next_child += 1;
                let child = self.node_columns.quadrants(frame.node)[usize::from(frame.next_child)];
                cursor.work.word_load_64 += 4;
                if !pending.is_empty()
                    && (child == NodeId::MAX
                        || child.index() >= self.node_count()
                        || self.node_columns.is_free_slot(child)
                        || !child.precedes(frame.node))
                {
                    self.record_gc_engine_slice(limit, budget);
                    return Err(());
                }
                debug_assert!(child.precedes(frame.node));
                self.root_walk_add(cursor, child);
            } else if cursor.root < root_count {
                let root = if cursor.root < empty_count {
                    self.empty_by_level[cursor.root]
                } else if cursor.root < retained_end {
                    self.retained_roots[cursor.root - empty_count]
                } else if cursor.root == retained_end {
                    self.dead_leaf
                } else if cursor.root == retained_end + 1 {
                    self.live_leaf
                } else {
                    let root = pending[cursor.root - ordinary_roots];
                    if root == NodeId::MAX
                        || root.index() >= self.node_count()
                        || self.node_columns.is_free_slot(root)
                    {
                        self.record_gc_engine_slice(limit, budget);
                        return Err(());
                    }
                    root
                };
                cursor.root += 1;
                self.root_walk_add(cursor, root);
            } else {
                break;
            }
        }
        self.record_gc_engine_slice(limit, budget);
        if cursor.walk.fallback && !pending.is_empty() {
            return Err(());
        }
        Ok(!cursor.walk.fallback && cursor.root == root_count && cursor.walk.depth == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::HashLifeEngine;
    use crate::RequiredExt;

    #[test]
    fn pending_root_is_marked_without_becoming_published() {
        let mut engine = HashLifeEngine::default();
        let pending = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
        );
        let published = engine.dead_leaf;
        engine.record_retained_root(published);
        let mut cursor = engine.new_mark_cursor();
        let mut polls = 0;
        loop {
            polls += 1;
            if engine
                .root_walk_slice_with_pending(&mut cursor, &[pending], 64)
                .or_invariant("valid pending root")
            {
                break;
            }
            assert!(polls < 1000);
        }
        assert!(engine.node_columns.is_marked(pending.index()));
        assert_eq!(engine.retained_roots.as_slice(), [published]);
        assert!(engine.stats.gc.gc_engine_slice_max_units <= 64);
        let mut invalid = engine.new_mark_cursor();
        assert!(
            engine
                .root_walk_slice_with_pending(&mut invalid, &[super::NodeId::MAX], 4096)
                .is_err()
        );
    }

    #[test]
    fn full_stack_falls_back_to_dense_marking() {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.live_leaf,
        );
        engine.record_retained_root(root);
        let mut cursor = engine.new_mark_cursor();
        let mut budget = usize::MAX;
        assert!(
            engine
                .node_columns
                .clear_marks_slice(&mut cursor.clear_word, &mut budget)
        );
        cursor.root = engine.empty_by_level.len() + engine.retained_roots.len() + 2;
        cursor.walk.depth = cursor.walk.stack.len();
        engine.root_walk_add(&mut cursor, root);
        assert!(cursor.walk.fallback);
        while !engine.mark_live_nodes_slice(&mut cursor, 6) {}
        assert!(engine.node_columns.is_marked(root.index()));
        let expected = engine.mark_live_nodes();
        assert_eq!(cursor.live, expected);
    }
}
