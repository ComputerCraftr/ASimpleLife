//! Bounded, observational marking of canonical rows reachable from live nodes.
use super::{GC_SLICE_UNITS, HashLifeEngine, MarkSnapshot, NodeColumns, NodeId};
use crate::hashlife::work::WorkPhase;
use std::mem::size_of;

const SHAPE_STACK_LIMIT: usize = 256;
const SHAPE_STEP_UNITS: usize = 8;

#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) fn shape_workspace_reservation_bytes(rows: usize) -> Option<u128> {
    let words = rows.checked_add(63)? / 64;
    (words as u128)
        .checked_mul(size_of::<u64>() as u128)?
        .checked_add((SHAPE_STACK_LIMIT as u128).checked_mul(size_of::<ShapeFrame>() as u128)?)
}

/// Progress of the observational shape reachability pass. No free IDs or index
/// changes are published by this operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashLifeShapeMarkPoll {
    Pending,
    Complete { live: usize, total: usize },
    Unavailable,
}

#[derive(Clone, Copy, Debug)]
struct ShapeFrame {
    shape: usize,
    next_child: u8,
}

#[derive(Debug)]
pub(in crate::hashlife) struct ShapeMarkCursor {
    snapshot: MarkSnapshot,
    words: Vec<u64>,
    #[cfg(feature = "pooled-loader-scratch")]
    pooled_words: Option<(crate::hashlife::arena::ShapePoolClaim, usize, usize, usize)>,
    stack: Vec<ShapeFrame>,
    words_needed: usize,
    node_cursor: usize,
    seed: usize,
    live: usize,
    complete: bool,
    reserved: bool,
}

impl ShapeMarkCursor {
    pub(in crate::hashlife) fn allocated_bytes(&self) -> usize {
        self.words.capacity() * size_of::<u64>() + self.stack.capacity() * size_of::<ShapeFrame>()
    }

    #[cfg(feature = "pooled-loader-scratch")]
    pub(in crate::hashlife) fn uses_pooled_words(&self) -> bool {
        self.pooled_words.is_some()
    }

    fn words_capacity(&self) -> usize {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((_, capacity, _, _)) = self.pooled_words {
            return capacity;
        }
        self.words.capacity()
    }

    fn words_len(&self) -> usize {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((_, _, len, _)) = self.pooled_words {
            return len;
        }
        self.words.len()
    }

    fn clear_words(&mut self) {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((_, _, len, _)) = &mut self.pooled_words {
            *len = 0;
            return;
        }
        self.words.clear();
    }

    fn push_zero(&mut self, columns: &mut NodeColumns) -> Option<()> {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((claim, capacity, len, _)) = &mut self.pooled_words {
            if *len >= *capacity {
                return None;
            }
            columns.set_shape_pool_word(*claim, *len, 0)?;
            *len += 1;
            return Some(());
        }
        let _ = columns;
        self.words.push(0);
        Some(())
    }

    fn word(&self, columns: &NodeColumns, word: usize) -> Option<u64> {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((claim, _, len, _)) = self.pooled_words {
            return (word < len)
                .then(|| columns.shape_pool_word(claim, word))
                .flatten();
        }
        let _ = columns;
        self.words.get(word).copied()
    }

    fn set_word(&mut self, columns: &mut NodeColumns, word: usize, value: u64) -> Option<()> {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((claim, _, len, _)) = self.pooled_words {
            if word >= len {
                return None;
            }
            return columns.set_shape_pool_word(claim, word, value);
        }
        let _ = columns;
        *self.words.get_mut(word)? = value;
        Some(())
    }

    fn stack_capacity(&self) -> usize {
        #[cfg(feature = "pooled-loader-scratch")]
        if self.pooled_words.is_some() {
            return SHAPE_STACK_LIMIT;
        }
        self.stack.capacity()
    }

    fn clear_stack(&mut self) {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((_, _, _, len)) = &mut self.pooled_words {
            *len = 0;
            return;
        }
        self.stack.clear();
    }

    fn stack_top(&self, columns: &NodeColumns) -> Option<Option<ShapeFrame>> {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((claim, capacity, _, len)) = self.pooled_words {
            if len == 0 {
                return Some(None);
            }
            let offset = capacity.checked_add((len - 1).checked_mul(2)?)?;
            let shape = usize::try_from(columns.shape_pool_word(claim, offset)?).ok()?;
            let next_child =
                u8::try_from(columns.shape_pool_word(claim, offset.checked_add(1)?)?).ok()?;
            return Some(Some(ShapeFrame { shape, next_child }));
        }
        let _ = columns;
        Some(self.stack.last().copied())
    }

    fn stack_len(&self) -> usize {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((_, _, _, len)) = self.pooled_words {
            return len;
        }
        self.stack.len()
    }

    fn stack_pop(&mut self) -> Option<()> {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((_, _, _, len)) = &mut self.pooled_words {
            *len = len.checked_sub(1)?;
            return Some(());
        }
        self.stack.pop().map(|_| ())
    }

    fn stack_push(&mut self, columns: &mut NodeColumns, frame: ShapeFrame) -> Option<()> {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((claim, capacity, _, len)) = &mut self.pooled_words {
            if *len >= SHAPE_STACK_LIMIT {
                return None;
            }
            let shape = u64::try_from(frame.shape).ok()?;
            let offset = capacity.checked_add(len.checked_mul(2)?)?;
            columns.set_shape_pool_word(*claim, offset, shape)?;
            columns.set_shape_pool_word(
                *claim,
                offset.checked_add(1)?,
                u64::from(frame.next_child),
            )?;
            *len += 1;
            return Some(());
        }
        let _ = columns;
        if self.stack.len() == SHAPE_STACK_LIMIT {
            return None;
        }
        self.stack.push(frame);
        Some(())
    }

    pub(in crate::hashlife) fn pool_is_current(&self, columns: &NodeColumns) -> bool {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((claim, _, _, _)) = self.pooled_words {
            return columns.shape_pool_is_current(claim);
        }
        let _ = columns;
        true
    }

    pub(in crate::hashlife) fn contains(&self, columns: &NodeColumns, index: usize) -> bool {
        // Missing or stale storage conservatively retains the row. Callers
        // check pool_is_current before they begin a reclamation slice.
        if index / 64 >= self.words_len() {
            return false;
        }
        self.word(columns, index / 64)
            .is_none_or(|word| word & (1_u64 << (index % 64)) != 0)
    }
}

impl HashLifeEngine {
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub(in crate::hashlife) fn audit_shape_workspace(&self) -> (usize, usize, usize) {
        let cursor = self
            .last_collection
            .pending_shape_mark
            .as_ref()
            .or(self.last_collection.spare_shape_mark.as_ref());
        (
            self.canonical_caches.shapes.len(),
            cursor.map_or(0, |cursor| cursor.words_capacity()),
            cursor.map_or(0, |cursor| cursor.stack_capacity()),
        )
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(in crate::hashlife) fn reserved_shape_mark_covers(&self, rows: usize) -> bool {
        let Some(words) = rows.checked_add(63).map(|value| value / 64) else {
            return false;
        };
        self.last_collection
            .pending_shape_mark
            .as_ref()
            .or(self.last_collection.spare_shape_mark.as_ref())
            .is_some_and(|cursor| {
                cursor.reserved
                    && cursor.pool_is_current(&self.node_columns)
                    && cursor.words_capacity() >= words
                    && cursor.stack_capacity() >= SHAPE_STACK_LIMIT
            })
    }

    /// Allocate a replacement cursor without modifying the current mark.
    /// The caller owns the returned storage until it is published or dropped.
    pub(in crate::hashlife) fn stage_shape_mark_workspace(
        &mut self,
        rows: usize,
        hard_limit: u128,
    ) -> Result<Option<ShapeMarkCursor>, ()> {
        if !self.at_gc_safepoint() || rows < self.canonical_caches.shapes.len() {
            return Err(());
        }
        let needed = rows.checked_add(63).ok_or(())? / 64;
        let enough = self
            .last_collection
            .pending_shape_mark
            .as_ref()
            .or(self.last_collection.spare_shape_mark.as_ref())
            .is_some_and(|cursor| {
                cursor.reserved
                    && cursor.pool_is_current(&self.node_columns)
                    && cursor.words_capacity() >= needed
                    && cursor.stack_capacity() >= SHAPE_STACK_LIMIT
            });
        if enough {
            return Ok(None);
        }
        let snapshot = self.mark_snapshot();
        // Prefer geometric headroom only when the entire workspace fits the
        // current charged limit. Otherwise preserve exact-size admission.
        #[cfg(feature = "pooled-loader-scratch")]
        let reserve_rows = rows
            .checked_mul(2)
            .and_then(|preferred| {
                let bytes = shape_workspace_reservation_bytes(preferred)?;
                let retained = super::super::memory::wide_allocated_bytes(self.allocated_bytes());
                let total = retained
                    .checked_add(self.allocation_transient_reserved)?
                    .checked_add(bytes)?;
                (total <= hard_limit).then_some(preferred)
            })
            .unwrap_or(rows);
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let reserve_rows = rows;
        self.new_shape_mark_cursor(snapshot, hard_limit, reserve_rows, true)
            .map(Some)
            .ok_or(())
    }

    /// Verify the live identities and roots before the cursor can be installed.
    pub(in crate::hashlife) fn staged_shape_mark_is_current(
        &self,
        cursor: &ShapeMarkCursor,
    ) -> bool {
        !self.scheduler_active
            && cursor.snapshot == self.mark_snapshot()
            && cursor.pool_is_current(&self.node_columns)
    }

    /// Install a cursor only after its owner validates the complete batch.
    pub(in crate::hashlife) fn publish_staged_shape_mark(&mut self, cursor: ShapeMarkCursor) {
        self.retire_shape_mark();
        if let Some(previous) = self.last_collection.spare_shape_mark.take() {
            self.discard_shape_mark_cursor(previous);
        }
        self.last_collection.spare_shape_mark = Some(cursor);
        self.sample_allocation_lifetime();
    }

    pub(in crate::hashlife) fn discard_shape_mark_cursor(&mut self, cursor: ShapeMarkCursor) {
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some((claim, _, _, _)) = cursor.pooled_words {
            let _ = self.node_columns.release_shape_pool(claim);
        }
        drop(cursor);
    }

    /// Reserve reusable mark storage before an allocation-free polling window.
    pub(in crate::hashlife) fn reserve_shape_mark_workspace(
        &mut self,
        rows: usize,
        hard_limit: u128,
    ) -> bool {
        match self.stage_shape_mark_workspace(rows, hard_limit) {
            Ok(None) => true,
            Ok(Some(cursor)) if self.staged_shape_mark_is_current(&cursor) => {
                self.publish_staged_shape_mark(cursor);
                true
            }
            Ok(Some(cursor)) => {
                self.discard_shape_mark_cursor(cursor);
                false
            }
            Err(()) => false,
        }
    }

    pub(in crate::hashlife) fn retire_shape_mark(&mut self) {
        if let Some(mut cursor) = self.last_collection.pending_shape_mark.take() {
            if cursor.reserved {
                cursor.clear_words();
                cursor.clear_stack();
                cursor.complete = false;
                if let Some(previous) = self.last_collection.spare_shape_mark.take() {
                    self.discard_shape_mark_cursor(previous);
                }
                self.last_collection.spare_shape_mark = Some(cursor);
            }
            self.sample_allocation_lifetime();
        }
    }

    pub(in crate::hashlife) fn completed_shape_mark(&self) -> bool {
        self.last_collection
            .pending_shape_mark
            .as_ref()
            .is_some_and(|cursor| {
                cursor.complete
                    && cursor.snapshot == self.mark_snapshot()
                    && cursor.pool_is_current(&self.node_columns)
            })
    }

    /// Resume only while the node-mark authority, shape registry and retained
    /// roots have the same epoch/revisions. An allocation failure is a clean
    /// refusal and does not poison the active Life allocation state.
    pub(in crate::hashlife) fn poll_incremental_shape_mark(
        &mut self,
        hard_limit: u128,
    ) -> HashLifeShapeMarkPoll {
        if !self.at_gc_safepoint() || self.retained_roots.len() > 1 {
            self.retire_shape_mark();
            return HashLifeShapeMarkPoll::Unavailable;
        }
        if self.poll_incremental_mark().is_none() {
            self.retire_shape_mark();
            return HashLifeShapeMarkPoll::Pending;
        }
        let snapshot = self.mark_snapshot();
        if self
            .last_collection
            .pending_shape_mark
            .as_ref()
            .is_some_and(|cursor| cursor.snapshot != snapshot)
        {
            self.retire_shape_mark();
        }
        let mut cursor = if let Some(cursor) = self.last_collection.pending_shape_mark.take() {
            cursor
        } else if let Some(mut cursor) = self.last_collection.spare_shape_mark.take() {
            let needed = match snapshot.shape_count.checked_add(63) {
                Some(value) => value / 64,
                None => {
                    self.last_collection.spare_shape_mark = Some(cursor);
                    return HashLifeShapeMarkPoll::Unavailable;
                }
            };
            if cursor.words_capacity() < needed {
                self.last_collection.spare_shape_mark = Some(cursor);
                return HashLifeShapeMarkPoll::Unavailable;
            }
            cursor.snapshot = snapshot;
            cursor.clear_words();
            cursor.clear_stack();
            cursor.words_needed = needed;
            cursor.node_cursor = 0;
            cursor.seed = 0;
            cursor.live = 0;
            cursor.complete = false;
            cursor
        } else {
            let Some(cursor) =
                self.new_shape_mark_cursor(snapshot, hard_limit, snapshot.shape_count, false)
            else {
                self.sample_allocation_lifetime();
                return HashLifeShapeMarkPoll::Unavailable;
            };
            cursor
        };
        let started = std::time::Instant::now();
        let mut budget = GC_SLICE_UNITS;
        let status = self.shape_mark_slice(&mut cursor, &mut budget);
        cursor.complete = matches!(status, HashLifeShapeMarkPoll::Complete { .. });
        self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
        self.stats.gc.record_slice_elapsed(started);
        if status != HashLifeShapeMarkPoll::Unavailable {
            self.last_collection.pending_shape_mark = Some(cursor);
        } else if cursor.reserved {
            self.last_collection.spare_shape_mark = Some(cursor);
        }
        self.sample_allocation_lifetime();
        status
    }

    fn new_shape_mark_cursor(
        &mut self,
        snapshot: MarkSnapshot,
        hard_limit: u128,
        reserve_rows: usize,
        reserved: bool,
    ) -> Option<ShapeMarkCursor> {
        let words_needed = snapshot.shape_count.checked_add(63)? / 64;
        let reserve_words = reserve_rows.checked_add(63)? / 64;
        let word_bytes = (reserve_words as u128).checked_mul(size_of::<u64>() as u128)?;
        let stack_bytes =
            (SHAPE_STACK_LIMIT as u128).checked_mul(size_of::<ShapeFrame>() as u128)?;
        let requested = word_bytes.checked_add(stack_bytes)?;
        let before = super::super::memory::wide_allocated_bytes(self.allocated_bytes());
        let retained = before.checked_add(self.allocation_transient_reserved)?;
        if retained > hard_limit {
            return None;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        if reserved
            && let Some(total_words) = reserve_words.checked_add(2 * SHAPE_STACK_LIMIT)
            && let Some(claim) = self.node_columns.claim_shape_pool(total_words)
        {
            return Some(ShapeMarkCursor {
                snapshot,
                words: Vec::new(),
                pooled_words: Some((claim, reserve_words, 0, 0)),
                stack: Vec::new(),
                words_needed,
                node_cursor: 0,
                seed: 0,
                live: 0,
                complete: false,
                reserved,
            });
        }
        let projected = retained.checked_add(requested)?;
        if projected > hard_limit {
            return None;
        }
        if cfg!(any(test, feature = "experimental-future")) {
            self.allocation_lifetime.reservation_bound_peak_bytes = self
                .allocation_lifetime
                .reservation_bound_peak_bytes
                .max(projected);
        }
        let mut words = Vec::new();
        self.future_state
            .admission
            .record_phase_allocation(WorkPhase::Reclamation, 1, word_bytes);
        words.try_reserve_exact(reserve_words).ok()?;
        let mut stack = Vec::new();
        self.future_state
            .admission
            .record_phase_allocation(WorkPhase::Reclamation, 1, stack_bytes);
        stack.try_reserve_exact(SHAPE_STACK_LIMIT).ok()?;
        let actual = (words.capacity() as u128)
            .checked_mul(size_of::<u64>() as u128)?
            .checked_add(
                (stack.capacity() as u128).checked_mul(size_of::<ShapeFrame>() as u128)?,
            )?;
        let actual_peak = before
            .checked_add(self.allocation_transient_reserved)?
            .checked_add(actual)?;
        if cfg!(any(test, feature = "experimental-future")) {
            self.allocation_lifetime.replacement_bound_peak_bytes = self
                .allocation_lifetime
                .replacement_bound_peak_bytes
                .max(actual_peak);
        }
        if actual_peak > hard_limit {
            return None;
        }
        Some(ShapeMarkCursor {
            snapshot,
            words,
            #[cfg(feature = "pooled-loader-scratch")]
            pooled_words: None,
            stack,
            words_needed,
            node_cursor: 0,
            seed: 0,
            live: 0,
            complete: false,
            reserved,
        })
    }

    fn shape_mark_slice(
        &mut self,
        cursor: &mut ShapeMarkCursor,
        budget: &mut usize,
    ) -> HashLifeShapeMarkPoll {
        if !cursor.pool_is_current(&self.node_columns) {
            return HashLifeShapeMarkPoll::Unavailable;
        }
        while cursor.words_len() < cursor.words_needed && *budget != 0 {
            if cursor.push_zero(&mut self.node_columns).is_none() {
                return HashLifeShapeMarkPoll::Unavailable;
            }
            *budget -= 1;
        }
        if cursor.words_len() != cursor.words_needed {
            return HashLifeShapeMarkPoll::Pending;
        }
        // The active frame stays local while we visit siblings.
        // Only suspended parents and the poll boundary need pool writes.
        let mut active: Option<ShapeFrame> = None;
        while *budget >= SHAPE_STEP_UNITS {
            *budget -= SHAPE_STEP_UNITS;
            if active.is_none() {
                let Some(top) = cursor.stack_top(&self.node_columns) else {
                    return HashLifeShapeMarkPoll::Unavailable;
                };
                if top.is_some() && cursor.stack_pop().is_none() {
                    return HashLifeShapeMarkPoll::Unavailable;
                }
                active = top;
            }
            let shape = if let Some(frame) = &mut active {
                if frame.next_child == 4 {
                    active = None;
                    continue;
                }
                let Some(child) = self
                    .canonical_caches
                    .shapes
                    .get(frame.shape)
                    .and_then(|shape| shape.key.children.get(usize::from(frame.next_child)))
                else {
                    return HashLifeShapeMarkPoll::Unavailable;
                };
                frame.next_child += 1;
                child.index()
            } else if cursor.seed < 2 {
                let seed = cursor.seed;
                cursor.seed += 1;
                seed
            } else if cursor.node_cursor < self.node_count() {
                let index = cursor.node_cursor;
                cursor.node_cursor += 1;
                if !self.node_columns.is_marked(index) {
                    continue;
                }
                let Ok(node) = NodeId::try_from(index) else {
                    return HashLifeShapeMarkPoll::Unavailable;
                };
                self.node_columns.identity_ref(node).index()
            } else {
                return HashLifeShapeMarkPoll::Complete {
                    live: cursor.live,
                    total: cursor.snapshot.shape_count,
                };
            };
            let Some(descend) = self.visit_shape_row(cursor, shape) else {
                return HashLifeShapeMarkPoll::Unavailable;
            };
            if descend {
                if let Some(parent) = active
                    && cursor.stack_push(&mut self.node_columns, parent).is_none()
                {
                    return HashLifeShapeMarkPoll::Unavailable;
                }
                // The local frame also counts towards the depth limit.
                if cursor.stack_len() >= SHAPE_STACK_LIMIT {
                    return HashLifeShapeMarkPoll::Unavailable;
                }
                active = Some(ShapeFrame {
                    shape,
                    next_child: 0,
                });
            }
        }
        if let Some(frame) = active
            && cursor.stack_push(&mut self.node_columns, frame).is_none()
        {
            return HashLifeShapeMarkPoll::Unavailable;
        }
        HashLifeShapeMarkPoll::Pending
    }

    // Only a newly marked internal row needs a stack frame.
    fn visit_shape_row(&mut self, cursor: &mut ShapeMarkCursor, shape: usize) -> Option<bool> {
        let bit = 1_u64 << (shape % 64);
        let word = cursor.word(&self.node_columns, shape / 64)?;
        let meta = self.canonical_caches.shapes.get(shape)?;
        if word & bit != 0 {
            return Some(false);
        }
        cursor.set_word(&mut self.node_columns, shape / 64, word | bit)?;
        cursor.live += 1;
        Some(meta.key.level != 0)
    }
}

#[cfg(test)]
mod frame_tests {
    use super::{HashLifeEngine, HashLifeShapeMarkPoll, SHAPE_STEP_UNITS};
    use crate::RequiredExt;
    use std::collections::HashSet;

    #[test]
    fn paused_shape_mark_charges_each_edge_and_pop_once() {
        let mut engine = HashLifeEngine::default();
        let mut a = engine.live_leaf;
        let mut b = engine.dead_leaf;
        for _ in 0..8 {
            (a, b) = (engine.join(a, b, a, a), engine.join(b, b, a, b));
        }
        engine.node_columns.mark(a);
        let snapshot = engine.mark_snapshot();
        let mut pending = vec![0, 1];
        for index in 0..engine.node_count() {
            if engine.node_columns.is_marked(index) {
                pending.push(
                    engine
                        .node_columns
                        .identity_ref(super::NodeId::try_from(index).or_invariant("test node"))
                        .index(),
                );
            }
        }
        let mut expected = HashSet::new();
        let mut steps = 2 + engine.node_count() + 1; // seeds, physical rows, completion
        while let Some(id) = pending.pop() {
            let key = engine.canonical_caches.shapes[id].key;
            if expected.insert(id) && key.level != 0 {
                steps += 5;
                pending.extend(key.children.map(|child| child.index()));
            }
        }
        assert!(steps > engine.node_count() + 40);
        for stride in [1, 2, 3, 5, 11, 64] {
            let mut cursor = engine
                .new_shape_mark_cursor(snapshot, u128::MAX, snapshot.shape_count, false)
                .or_invariant("test cursor");
            let mut remaining = cursor.words_needed + steps * SHAPE_STEP_UNITS;
            while remaining > 0 {
                let mut budget = stride * SHAPE_STEP_UNITS + 1;
                let granted = budget;
                let status = engine.shape_mark_slice(&mut cursor, &mut budget);
                assert!(
                    budget < SHAPE_STEP_UNITS
                        || matches!(status, HashLifeShapeMarkPoll::Complete { .. })
                );
                remaining -= granted - budget;
                if remaining == 0 {
                    assert_eq!(
                        status,
                        HashLifeShapeMarkPoll::Complete {
                            live: expected.len(),
                            total: snapshot.shape_count
                        }
                    );
                } else {
                    assert_eq!(status, HashLifeShapeMarkPoll::Pending);
                }
            }
            for id in 0..snapshot.shape_count {
                assert_eq!(
                    cursor.contains(&engine.node_columns, id),
                    expected.contains(&id)
                );
            }
        }
    }
}
