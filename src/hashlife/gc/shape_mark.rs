//! Bounded, observational marking of canonical rows reachable from live nodes.
use super::{GC_SLICE_UNITS, HashLifeEngine, MarkSnapshot, NodeId};
use crate::hashlife::work::WorkPhase;
use std::mem::size_of;

const SHAPE_STACK_LIMIT: usize = 256;
const SHAPE_STEP_UNITS: usize = 8;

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

    pub(in crate::hashlife) fn contains(&self, index: usize) -> bool {
        self.words
            .get(index / 64)
            .is_some_and(|word| word & (1_u64 << (index % 64)) != 0)
    }
}

impl HashLifeEngine {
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
                    && cursor.words.capacity() >= words
                    && cursor.stack.capacity() >= SHAPE_STACK_LIMIT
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
                    && cursor.words.capacity() >= needed
                    && cursor.stack.capacity() >= SHAPE_STACK_LIMIT
            });
        if enough {
            return Ok(None);
        }
        let snapshot = self.mark_snapshot();
        self.new_shape_mark_cursor(snapshot, hard_limit, rows, true)
            .map(Some)
            .ok_or(())
    }

    /// Verify the live identities and roots before the cursor can be installed.
    pub(in crate::hashlife) fn staged_shape_mark_is_current(
        &self,
        cursor: &ShapeMarkCursor,
    ) -> bool {
        !self.scheduler_active && cursor.snapshot == self.mark_snapshot()
    }

    /// Install a cursor only after its owner validates the complete batch.
    pub(in crate::hashlife) fn publish_staged_shape_mark(&mut self, cursor: ShapeMarkCursor) {
        self.retire_shape_mark();
        self.last_collection.spare_shape_mark = Some(cursor);
        self.sample_allocation_lifetime();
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
            Ok(Some(_)) | Err(()) => false,
        }
    }

    pub(in crate::hashlife) fn retire_shape_mark(&mut self) {
        if let Some(mut cursor) = self.last_collection.pending_shape_mark.take() {
            if cursor.reserved {
                cursor.words.clear();
                cursor.stack.clear();
                cursor.complete = false;
                self.last_collection.spare_shape_mark = Some(cursor);
            }
            self.sample_allocation_lifetime();
        }
    }

    pub(in crate::hashlife) fn completed_shape_mark(&self) -> bool {
        self.last_collection
            .pending_shape_mark
            .as_ref()
            .is_some_and(|cursor| cursor.complete && cursor.snapshot == self.mark_snapshot())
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
            if cursor.words.capacity() < needed {
                self.last_collection.spare_shape_mark = Some(cursor);
                return HashLifeShapeMarkPoll::Unavailable;
            }
            cursor.snapshot = snapshot;
            cursor.words.clear();
            cursor.stack.clear();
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
        let projected = before
            .checked_add(self.allocation_transient_reserved)?
            .checked_add(requested)?;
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
        &self,
        cursor: &mut ShapeMarkCursor,
        budget: &mut usize,
    ) -> HashLifeShapeMarkPoll {
        while cursor.words.len() < cursor.words_needed && *budget != 0 {
            cursor.words.push(0);
            *budget -= 1;
        }
        if cursor.words.len() != cursor.words_needed {
            return HashLifeShapeMarkPoll::Pending;
        }
        while *budget >= SHAPE_STEP_UNITS {
            *budget -= SHAPE_STEP_UNITS;
            if let Some(frame) = cursor.stack.last_mut() {
                if frame.next_child == 4 {
                    cursor.stack.pop();
                    continue;
                }
                let index = usize::from(frame.next_child);
                frame.next_child += 1;
                let child = self.canonical_caches.shapes[frame.shape].key.children[index].index();
                if !self.mark_shape_row(cursor, child) {
                    return HashLifeShapeMarkPoll::Unavailable;
                }
            } else if cursor.seed < 2 {
                let seed = cursor.seed;
                cursor.seed += 1;
                if !self.mark_shape_row(cursor, seed) {
                    return HashLifeShapeMarkPoll::Unavailable;
                }
            } else if cursor.node_cursor < self.node_count() {
                let index = cursor.node_cursor;
                cursor.node_cursor += 1;
                if self.node_columns.is_marked(index) {
                    let Ok(node) = NodeId::try_from(index) else {
                        return HashLifeShapeMarkPoll::Unavailable;
                    };
                    if !self.mark_shape_row(cursor, self.node_columns.identity_ref(node).index()) {
                        return HashLifeShapeMarkPoll::Unavailable;
                    }
                }
            } else {
                return HashLifeShapeMarkPoll::Complete {
                    live: cursor.live,
                    total: cursor.snapshot.shape_count,
                };
            }
        }
        HashLifeShapeMarkPoll::Pending
    }

    fn mark_shape_row(&self, cursor: &mut ShapeMarkCursor, shape: usize) -> bool {
        let Some(meta) = self.canonical_caches.shapes.get(shape) else {
            return false;
        };
        let bit = 1_u64 << (shape % 64);
        let word = &mut cursor.words[shape / 64];
        if *word & bit != 0 {
            return true;
        }
        *word |= bit;
        cursor.live += 1;
        if meta.key.level != 0 {
            if cursor.stack.len() == SHAPE_STACK_LIMIT {
                return false;
            }
            cursor.stack.push(ShapeFrame {
                shape,
                next_child: 0,
            });
        }
        true
    }
}
