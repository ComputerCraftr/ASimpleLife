//! Prepared, opt-in packed ticks for a committed, unshared root. The owned
//! advance may select this traversal when both reservations remain current.
#[cfg(test)]
use super::{BitGrid, HashLifeLimits};
use super::{
    HashLifeAdvanceError, HashLifeEngine, HashLifeOwnedAdvance, HashLifeSession, NodeId,
    RequiredExt, RootGeometry, SessionAdvanceStats,
};

use crate::hashlife::node::join_preflight::JoinWorkspace;
use std::sync::{Arc, atomic::AtomicBool};

const MAX_LEVEL: u32 = 12;
const BUILD_STEPS_PER_POLL: u32 = 64;

// Swap the middle two bit pairs in each byte to put each 2×2 child
// in its own nibble, in NW, NE, SW, SE order.
fn crop_nibbles(bits: u16) -> [usize; 4] {
    let packed = (bits & 0xc3c3) | ((bits & 0x0c0c) << 2) | ((bits & 0x3030) >> 2);
    [0, 4, 8, 12].map(|shift| usize::from((packed >> shift) & 15))
}

enum BuildPhase {
    Tile {
        checked: bool,
    },
    Empty {
        index: u32,
        skip: u32,
        remaining: u32,
        node: NodeId,
    },
    Crop {
        index: u32,
        bits: u16,
        next: usize,
        children: [NodeId; 4],
    },
    Carry {
        node: NodeId,
        depth: u32,
        path: u32,
    },
}
/// Admission is bound to the committed root and both identity epochs.
#[derive(Clone, Copy, Debug)]
pub(in crate::hashlife::session) struct PreparedStep {
    root: NodeId,
    generation: u64,
    arena_epoch: u64,
    slot_revision: u64,
    shape_epoch: u64,
    shape_revision: u64,
    node_count: usize,
    shape_count: usize,
    node_index_len: usize,
    shape_index_len: usize,
    row_limit: usize,
}

pub(super) struct Stream {
    pub(super) next: u32,
    level: u32,
    origin: (i64, i64),
    source_root: NodeId,
    source_epoch: u64,
    source_generation: u32,
    started: bool,
    pending_failure: Option<HashLifeAdvanceError>,
    // Completed Morton siblings at each unfinished level. The fourth
    // child triggers an immediate join and a carry to the next level.
    siblings: [[NodeId; 3]; 11],
    phase: BuildPhase,
    workspace_started: bool,
}

impl HashLifeSession {
    /// Reserve both authoritative indexes and both row stores before entering
    /// pressure. Capacity is retained even if the second reservation fails.
    pub fn reserve_step_rows(&mut self, rows: usize) -> bool {
        self.reserved_step = None;
        if !self.engine.at_gc_safepoint() || self.current_root.is_none() {
            return false;
        }
        let Some(limit) = self
            .limits
            .hard_memory_bytes
            .checked_sub(size_of::<HashLifeOwnedAdvance>() as u128)
        else {
            return false;
        };
        if self.allocated_bytes() > limit {
            return false;
        }
        if self.engine.node_columns.join_workspace.capacity() == 0 {
            if self
                .allocated_bytes()
                .saturating_add(size_of::<JoinWorkspace>() as u128)
                > limit
            {
                return false;
            }
            let mut slot = Vec::<JoinWorkspace>::new();
            if slot.try_reserve_exact(1).is_err() || slot.capacity() != 1 {
                return false;
            }
            self.engine.node_columns.join_workspace = slot;
        }
        let extra = rows.saturating_sub(self.engine.node_count());
        self.engine.begin_allocation_transaction(limit);
        let ready = self.engine.prepare_mandatory_node_batch_growth(extra);
        let failed = self.engine.take_allocation_failure().is_some();
        self.engine.allocation_hard_limit = self.limits.hard_memory_bytes;
        self.memory_budget.sync_retained(self.allocated_bytes());
        let ok = ready && !failed && self.allocated_bytes() <= limit;
        if ok {
            self.capture_step_rows(rows);
        }
        ok
    }

    fn capture_step_rows(&mut self, rows: usize) {
        self.reserved_step = Some(PreparedStep {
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
        });
    }

    // Only a previously admitted owner may renew. The next request must
    // still validate identity, geometry, mark workspace and the current cap.
    pub(super) fn renew_step_rows(&mut self, reusable: bool) {
        let Some(previous) = self.reserved_step.take() else {
            return;
        };
        if reusable
            && self.engine.at_gc_safepoint()
            && self.current_root.is_some()
            && self.engine.node_count() <= previous.row_limit
            && previous.row_limit <= self.engine.node_columns.capacity()
        {
            self.capture_step_rows(previous.row_limit);
        }
    }

    /// Limit activation to an explicit one-step request. Invalid geometry or
    /// an unowned root returns the ordinary exact continuation.
    pub fn into_reserved_step(
        self,
        pause: Arc<AtomicBool>,
        stop: Arc<AtomicBool>,
    ) -> HashLifeOwnedAdvance {
        let stream = Stream::new(&self);
        let mut op = self.into_polled_advance_interruptible(1, pause, stop);
        if let Some(cursor) = stream {
            op.use_reserved_step(cursor);
        }
        op
    }
}

impl Stream {
    /// Auto-admit only a still-current, fully prepared committed session.
    pub(super) fn from_prepared(s: &HashLifeSession, generations: u64) -> Option<Self> {
        let prepared = s.reserved_step?;
        let root = s.current_root?;
        if generations == 0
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
        {
            return None;
        }
        // At most one root level is added per tick. Requiring the complete
        // worst-case geometry keeps subsequent ticks on this owned path.
        let initial_level = s.engine.node_columns.level(root);
        let extra = u32::try_from(generations.checked_sub(1)?).ok()?;
        if initial_level.checked_add(extra)? > MAX_LEVEL {
            return None;
        }
        let mut origin = (s.current_origin_x, s.current_origin_y);
        for offset in 0..generations {
            origin = (origin.0.checked_sub(2)?, origin.1.checked_sub(2)?);
            let level = initial_level.checked_add(u32::try_from(offset).ok()?)?;
            RootGeometry::new(level.checked_add(1)?, origin.0, origin.1).ok()?;
        }
        Self::new(s)
    }

    pub(super) fn new(s: &HashLifeSession) -> Option<Self> {
        let root = s.current_root?;
        let level = s.engine.node_columns.level(root);
        if s.engine.node_columns.join_workspace.capacity() == 0
            || !(2..=MAX_LEVEL).contains(&level)
            || !s.engine.at_gc_safepoint()
            || s.engine.retained_roots.as_slice() != [root]
            || s.current_generation == u64::MAX
            || s.allocated_bytes()
                .checked_add(size_of::<HashLifeOwnedAdvance>() as u128)?
                > s.limits.hard_memory_bytes
        {
            return None;
        }
        // Each pair of adjacent aligned input tiles produces their central
        // four columns. A leading empty tile gives a two-cell left/top halo.
        let origin = (
            s.current_origin_x.checked_sub(2)?,
            s.current_origin_y.checked_sub(2)?,
        );
        RootGeometry::new(level + 1, origin.0, origin.1).ok()?;
        Some(Self {
            next: 0,
            level,
            origin,
            source_root: root,
            source_epoch: 0,
            source_generation: 0,
            started: false,
            pending_failure: None,
            siblings: [[root; 3]; 11],
            phase: BuildPhase::Tile { checked: false },
            workspace_started: false,
        })
    }

    pub(super) fn is_started(&self) -> bool {
        self.started
    }

    pub(super) fn has_pending_failure(&self) -> bool {
        self.pending_failure.is_some()
    }

    fn tile(level: u32, engine: &HashLifeEngine, mut node: NodeId, x: u32, y: u32) -> u16 {
        let width = 1 << (level - 2);
        if x >= width || y >= width {
            return 0;
        }
        for bit in (0..level - 2).rev() {
            let slot = ((x >> bit) & 1) | (((y >> bit) & 1) << 1);
            node = engine.node_columns.quadrants(node)[slot as usize];
        }
        engine.level2_to_4x4_mask(node)
    }

    // An aligned output square needs only the corresponding source square
    // and its left, top and top-left neighbours. Checking whole neighbouring
    // squares is conservative and includes the one-tile halo.
    fn zero_block(
        engine: &HashLifeEngine,
        root: NodeId,
        level: u32,
        x: u32,
        y: u32,
        skip: u32,
    ) -> bool {
        let width = 1 << (level - 2);
        let side = 1 << skip;
        let xs = [Some(x), x.checked_sub(side)];
        let ys = [Some(y), y.checked_sub(side)];
        for sy in ys.into_iter().flatten() {
            for sx in xs.into_iter().flatten() {
                if sx >= width || sy >= width {
                    continue;
                }
                let mut node = root;
                for bit in (skip..level - 2).rev() {
                    let slot = ((sx >> bit) & 1) | (((sy >> bit) & 1) << 1);
                    node = engine.node_columns.quadrants(node)[slot as usize];
                }
                if engine.node_columns.population(node) != 0 {
                    return false;
                }
            }
        }
        true
    }

    fn build(&mut self, engine: &mut HashLifeEngine, root: NodeId) -> Option<NodeId> {
        let slot = &mut engine.node_columns.join_workspace;
        let mut scratch = if self.workspace_started {
            slot.pop().or_invariant("exclusive join state")
        } else {
            // Discard any identifiers left by an earlier cancelled or completed tick.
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
    }

    fn build_slice(
        &mut self,
        engine: &mut HashLifeEngine,
        root: NodeId,
        scratch: &mut JoinWorkspace,
    ) -> Option<NodeId> {
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        for _ in 0..BUILD_STEPS_PER_POLL {
            let stage_units = if matches!(self.phase, BuildPhase::Tile { .. }) {
                1024
            } else {
                32
            };
            if budget < stage_units {
                return None;
            }
            budget -= stage_units;
            match &mut self.phase {
                BuildPhase::Tile { checked } => {
                    let index = self.next;
                    let (mut x, mut y) = (0, 0);
                    for bit in 0..self.level - 1 {
                        x |= ((index >> (2 * bit)) & 1) << bit;
                        y |= ((index >> (2 * bit + 1)) & 1) << bit;
                    }
                    let width = 1 << (self.level - 2);
                    if x > width || y > width {
                        let skip = (index.trailing_zeros() / 2).min(self.level - 2);
                        self.phase = BuildPhase::Empty {
                            index,
                            skip,
                            remaining: skip + 2,
                            node: engine.dead_leaf,
                        };
                    } else if !*checked && self.level >= 5 && index & 63 == 0 {
                        // This tile stage visits at most four level-five
                        // ancestors (at most seven edges each). On a miss
                        // the actual tile still has its own full debit.
                        if !Self::zero_block(engine, root, self.level, x, y, 3) {
                            self.phase = BuildPhase::Tile { checked: true };
                        } else if let Some(node) = scratch.empty_levels[5] {
                            self.next += 64;
                            self.phase = BuildPhase::Carry {
                                node,
                                depth: 3,
                                path: index >> 6,
                            };
                        } else {
                            self.phase = BuildPhase::Empty {
                                index,
                                skip: 3,
                                remaining: 5,
                                node: engine.dead_leaf,
                            };
                        }
                    } else {
                        let left = x.wrapping_sub(1);
                        let top = y.wrapping_sub(1);
                        let input = [(left, top), (x, top), (left, y), (x, y)]
                            .map(|(u, v)| Self::tile(self.level, engine, root, u, v));
                        let bits = crate::hashlife::scheduler::pressure_crop(input);
                        if bits == 0
                            && let Some(node) = scratch.empty_levels[2]
                        {
                            self.next += 1;
                            self.phase = BuildPhase::Carry {
                                node,
                                depth: 0,
                                path: index,
                            };
                            continue;
                        }
                        self.phase = BuildPhase::Crop {
                            index,
                            bits,
                            next: 0,
                            children: [engine.dead_leaf; 4],
                        };
                    }
                }
                BuildPhase::Empty {
                    index,
                    skip,
                    remaining,
                    node,
                } => {
                    let target = (*skip + 3 - *remaining) as usize;
                    if let Some(cached) = scratch.empty_levels[target] {
                        *node = cached;
                        *remaining -= 1;
                        if *remaining == 0 {
                            self.next += 1 << (2 * *skip);
                            self.phase = BuildPhase::Carry {
                                node: *node,
                                depth: *skip,
                                path: *index >> (2 * *skip),
                            };
                        }
                        continue;
                    }
                    let children = [*node; 4];
                    let join = scratch.join.get_or_insert_with(|| {
                        crate::hashlife::node::join_preflight::ReservedJoin::new(engine, children)
                    });
                    let value = join.poll(engine, &mut budget)?;
                    scratch.join = None;
                    *node = value;
                    if engine.allocation_failed() {
                        return None;
                    }
                    scratch.empty_levels[target] = Some(value);
                    *remaining -= 1;
                    if *remaining == 0 {
                        self.next += 1 << (2 * *skip);
                        self.phase = BuildPhase::Carry {
                            node: *node,
                            depth: *skip,
                            path: *index >> (2 * *skip),
                        };
                    }
                }
                BuildPhase::Crop {
                    index,
                    bits,
                    next,
                    children,
                } => {
                    if *next < 4 {
                        // One packed permutation, four nibble lookups. On a miss
                        // preserve the cursor and poll only the outstanding join.
                        let masks = crop_nibbles(*bits);
                        while *next < 4 {
                            let Some(node) = scratch.nibbles[masks[*next]] else {
                                break;
                            };
                            children[*next] = node;
                            *next += 1;
                        }
                        if *next == 4 {
                            continue;
                        }
                        let nibble = masks[*next];
                        let choices = [engine.dead_leaf, engine.live_leaf];
                        let leaves = [0, 1, 2, 3].map(|shift| choices[(nibble >> shift) & 1]);
                        let join = scratch.join.get_or_insert_with(|| {
                            crate::hashlife::node::join_preflight::ReservedJoin::new(engine, leaves)
                        });
                        let value = join.poll(engine, &mut budget)?;
                        scratch.join = None;
                        if !engine.allocation_failed() {
                            scratch.nibbles[nibble] = Some(value);
                        }
                        children[*next] = value;
                        *next += 1;
                    } else {
                        let join = scratch.join.get_or_insert_with(|| {
                            crate::hashlife::node::join_preflight::ReservedJoin::new(
                                engine, *children,
                            )
                        });
                        let node = join.poll(engine, &mut budget)?;
                        scratch.join = None;
                        if !engine.allocation_failed() && *bits == 0 {
                            scratch.empty_levels[2] = Some(node);
                        }
                        self.next += 1;
                        self.phase = BuildPhase::Carry {
                            node,
                            depth: 0,
                            path: *index,
                        };
                    }
                    if engine.allocation_failed() {
                        return None;
                    }
                }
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
                }
            }
        }
        None
    }

    pub(super) fn poll(
        &mut self,
        s: &mut HashLifeSession,
    ) -> Option<Result<SessionAdvanceStats, HashLifeAdvanceError>> {
        if let Some(error) = self.pending_failure.take() {
            cleanup_failed_stream(s);
            self.started = false;
            return Some(Err(error));
        }
        let root = s.current_root.or_invariant("exclusive step retains a root");
        if !self.started {
            assert!(
                s.engine.at_gc_safepoint(),
                "reserved step must start at a safepoint"
            );
            assert_eq!(
                s.engine.retained_roots.as_slice(),
                [root],
                "reserved root must stay retained"
            );
            self.source_root = root;
            self.source_epoch = s.engine.arena_epoch;
            self.source_generation = s.engine.node_columns.slot_generation(root);
            self.started = true;
            // The owned continuation contains unpublished sibling IDs. Keep GC
            // disabled across polls until they are either published or dropped.
            s.engine.scheduler_active = true;
        } else {
            assert!(s.engine.scheduler_active, "reserved step lost GC exclusion");
            assert_eq!(
                root, self.source_root,
                "reserved root changed while in flight"
            );
            assert_eq!(
                s.engine.arena_epoch, self.source_epoch,
                "arena epoch changed while in flight"
            );
            assert_eq!(
                s.engine.node_columns.slot_generation(root),
                self.source_generation,
                "reserved root slot was reused while in flight"
            );
        }
        let start = s.current_generation;
        let saved = (
            s.current_root,
            s.current_origin_x,
            s.current_origin_y,
            start,
            s.root_is_centered,
        );
        // Each poll ends its transaction. No partial node is exposed through
        // a root and no collection can run while the cursor owns the session.
        let cap = s.allocated_bytes().min(s.limits.hard_memory_bytes);
        s.engine.begin_allocation_transaction(cap);
        let ready = self.build(&mut s.engine, root);
        let failure = s.take_reserved_segment_allocation_error(saved, start, 1);
        s.engine.allocation_hard_limit = s.limits.hard_memory_bytes;
        if let Some(err) = failure {
            self.pending_failure = Some(err);
            return None;
        }
        let result = ready?;
        s.engine.scheduler_active = false;
        self.started = false;
        s.current_root = Some(result);
        s.engine.record_retained_root(result);
        s.current_origin_x = self.origin.0;
        s.current_origin_y = self.origin.1;
        s.current_generation = start + 1;
        s.root_is_centered = false;
        s.checkpoint_epoch = s.checkpoint_epoch.wrapping_add(1);
        s.clear_cached_samples();
        Some(Ok(SessionAdvanceStats {
            requested_generations: 1,
            completed_generations: 1,
            starting_generation: start,
            reached_generation: start + 1,
        }))
    }
}

/// Invalidate weak owners without scanning their retained pages. The caller
/// holds the session exclusively and no build work is done in this poll.
pub(super) fn cleanup_failed_stream(session: &mut HashLifeSession) {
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
}

#[cfg(test)]
mod tests {
    use super::{
        super::HashLifeAdvancePoll, super::HashLifeTailPoll, Arc, AtomicBool, BitGrid,
        HashLifeAdvanceError, HashLifeEngine, HashLifeLimits, HashLifeSession, RequiredExt, Stream,
        crop_nibbles,
    };
    use crate::generators::random_soup;
    use crate::life::step_grid;
    use std::sync::atomic::Ordering;

    #[test]
    fn every_crop_preserves_each_physical_quadrant() {
        for bits in 0..=u16::MAX {
            let mut expected = [0_usize; 4];
            for y in 0..4 {
                for x in 0..4 {
                    let cell = usize::from((bits >> (4 * y + x)) & 1);
                    expected[(y / 2) * 2 + x / 2] |= cell << (2 * (y % 2) + x % 2);
                }
            }
            assert_eq!(crop_nibbles(bits), expected, "crop {bits:#06x}");
        }
    }

    #[test]
    fn zero_block_checks_diagonal_halo_and_skips_empty_region() {
        let mut engine = HashLifeEngine::default();
        let live = engine.live_leaf;
        let dead = engine.dead_leaf;
        let single = engine.join(live, dead, dead, dead);
        let empty1 = engine.empty(1);
        let tile = engine.join(single, empty1, empty1, empty1);
        let empty2 = engine.empty(2);
        let quadrant = engine.join(empty2, empty2, empty2, tile);
        let empty3 = engine.empty(3);
        let half = engine.join(quadrant, empty3, empty3, empty3);
        let empty4 = engine.empty(4);
        let root = engine.join(half, empty4, empty4, empty4);
        assert_eq!(engine.node_columns.level(root), 5);
        assert!(!Stream::zero_block(&engine, root, 5, 2, 2, 1));
        assert!(Stream::zero_block(&engine, root, 5, 4, 4, 1));
        assert!(!Stream::zero_block(&engine, root, 5, 0, 0, 3));
    }

    #[test]
    fn failed_stream_defers_cleanup_and_preserves_exact_error() {
        let mut session = HashLifeSession::new();
        let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (8, 9)]);
        session.try_load_grid(&grid).or_invariant("load");
        assert!(session.reserve_step_rows(4096));
        let mut stream = Stream::new(&session).or_invariant("stream");
        let root = session.current_root.or_invariant("root");
        session.engine.result_caches.bounds.insert(
            root,
            crate::hashlife::RelativeBounds {
                min_x: 0,
                min_y: 0,
                max_x: 1,
                max_y: 1,
            },
        );
        session.engine.scheduler_active = true;
        session
            .engine
            .begin_allocation_transaction(session.limits.hard_memory_bytes);
        session.engine.reject_allocation(19);
        let saved = (
            session.current_root,
            session.current_origin_x,
            session.current_origin_y,
            session.current_generation,
            session.root_is_centered,
        );
        let error = session
            .take_reserved_segment_allocation_error(saved, 0, 1)
            .or_invariant("failure");
        assert!(matches!(
            error,
            HashLifeAdvanceError::AllocationFailed {
                requested_bytes: 19,
                ..
            }
        ));
        assert!(session.engine.scheduler_active);
        assert!(session.engine.result_caches.bounds.get(&root).is_some());
        stream.started = true;
        stream.pending_failure = Some(error);
        assert_eq!(stream.poll(&mut session), Some(Err(error)));
        assert!(session.engine.at_gc_safepoint());
        assert!(session.engine.result_caches.bounds.get(&root).is_none());
        assert_eq!(session.generation(), 0);
        assert_eq!(session.sample_grid().or_invariant("retained board"), grid);
    }

    #[test]
    fn interrupted_stream_keeps_published_root_and_can_retry() {
        let mut session = HashLifeSession::new();
        let grid = random_soup(95, 107, 37, 0x8192);
        session.try_load_grid(&grid).or_invariant("loaded");
        session.shift_origin(-401, 257).or_invariant("shift");
        let initial = session.sample_grid().or_invariant("read source");
        let expected = step_grid(&initial);
        let mut initial_snapshot = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut initial_snapshot)
                .or_invariant("snapshot")
        );
        assert!(session.reserve_step_rows(16_384));
        #[cfg(feature = "resumable-gc")]
        assert!(!session.engine.node_columns.has_free_slots());
        let pause = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let mut op = session.into_reserved_step(pause.clone(), stop.clone());
        let mut count = 0;
        loop {
            assert_eq!(op.poll(), HashLifeAdvancePoll::Pending);
            if op.stream_progress() > 100 {
                break;
            }
            count += 1;
            assert!(count < 100_000);
        }
        assert!(op.stream_gc_guard_active());
        pause.store(true, Ordering::Relaxed);
        assert!(matches!(
            op.poll(),
            HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
                completed_generations: 0,
                ..
            }))
        ));
        let mut session = op.into_session();
        assert!(session.engine.at_gc_safepoint());
        assert_eq!(session.generation(), 0);
        assert_eq!(
            session.sample_grid().or_invariant("after cancellation"),
            initial
        );
        // The abandoned stream held unpublished node IDs. Once it is dropped,
        // mark and reclaim those nodes before retrying from the published root.
        #[cfg(feature = "resumable-gc")]
        {
            let mut mark_polls = 0;
            while session.poll_gc_dead_tail_segments().is_none() {
                mark_polls += 1;
                assert!(mark_polls < 100_000);
            }
            let mut reclaim = super::super::tail::begin_scattered_owned(session);
            let mut slices = 0;
            loop {
                let status = reclaim.poll();
                if matches!(status, HashLifeTailPoll::Complete) {
                    break;
                }
                assert!(
                    matches!(status, HashLifeTailPoll::Pending),
                    "abandoned nodes must be reclaimable"
                );
                slices += 1;
                assert!(slices < 100_000);
            }
            assert!(slices > 0);
            session = reclaim.into_session();
            assert!(session.engine.node_columns.has_free_slots());
            assert_eq!(
                session.sample_grid().or_invariant("reclaimed root"),
                initial
            );
            let mut restored = HashLifeSession::new();
            restored
                .load_binary_snapshot_reader(initial_snapshot.as_slice())
                .or_invariant("restore prior snapshot");
            assert_eq!(
                restored.sample_grid().or_invariant("snapshot cells"),
                initial
            );
        }
        pause.store(false, Ordering::Relaxed);
        for (generation, board) in [(1, expected.clone()), (2, step_grid(&expected))] {
            let mut op = session.into_reserved_step(pause.clone(), stop.clone());
            loop {
                match op.poll() {
                    HashLifeAdvancePoll::Complete(result) => {
                        assert!(result.is_ok(), "{result:?}");
                        break;
                    }
                    HashLifeAdvancePoll::Pending => {
                        count += 1;
                        assert!(count < 200_000);
                    }
                }
            }
            assert!(op.stream_progress() > 0);
            session = op.into_session();
            assert_eq!(session.generation(), generation);
            assert_eq!(session.sample_grid().or_invariant("stream result"), board);
            let mut bytes = Vec::new();
            assert!(
                session
                    .write_binary_snapshot(&mut bytes)
                    .or_invariant("write snapshot")
            );
            let mut restored = HashLifeSession::new();
            restored
                .load_binary_snapshot_reader(bytes.as_slice())
                .or_invariant("reload");
            assert_eq!(restored.generation(), generation);
            assert_eq!(restored.sample_grid().or_invariant("restored"), board);
        }
    }
    #[test]
    fn reserved_step_refuses_underfunded_rows_without_replacing_cells() {
        let grid = random_soup(64, 64, 43, 782);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&grid).or_invariant("loaded");
        let before = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: before,
            hard_memory_bytes: before,
        });
        assert!(!session.reserve_step_rows(16384));
        assert_eq!(session.allocated_bytes(), before);
        assert_eq!(session.generation(), 0);
        session.set_limits(HashLifeLimits::default());
        assert_eq!(session.sample_grid().or_invariant("still loaded"), grid);
    }

    #[test]
    fn prepared_ordinary_advance_commits_two_ticks_and_matches_scalar() {
        let initial = random_soup(32, 35, 37, 0x6a21);
        let expected = step_grid(&step_grid(&initial));
        let mut session = HashLifeSession::new();
        session.try_load_grid(&initial).or_invariant("initial load");
        assert!(session.reserve_step_rows(16_384));
        assert!(session.reserve_gc_shape_workspace(20_000));
        let mut advance = session.into_polled_advance(2);
        assert!(advance.has_prepared_stream());
        let result = loop {
            match advance.poll() {
                HashLifeAdvancePoll::Pending => {}
                HashLifeAdvancePoll::Complete(result) => break result.or_invariant("advance"),
            }
        };
        assert_eq!(
            (result.starting_generation, result.reached_generation),
            (0, 2)
        );
        assert_eq!(
            (result.requested_generations, result.completed_generations),
            (2, 2)
        );
        let mut session = advance.into_session();
        assert_eq!(session.sample_grid().or_invariant("result"), expected);
    }

    #[test]
    fn cancellation_after_one_prepared_tick_preserves_committed_state() {
        let initial = random_soup(32, 35, 37, 0x6a22);
        let expected = step_grid(&initial);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&initial).or_invariant("initial load");
        assert!(session.reserve_step_rows(16_384));
        assert!(session.reserve_gc_shape_workspace(20_000));
        let pause = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let mut advance = session.into_polled_advance_interruptible(2, pause.clone(), stop);
        assert!(advance.has_prepared_stream());
        while advance.committed_generation() == 0 {
            assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        }
        pause.store(true, Ordering::Relaxed);
        assert_eq!(
            advance.poll(),
            HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
                starting_generation: 0,
                requested_delta: 2,
                completed_generations: 1,
                reached_generation: 1,
            }))
        );
        let session = advance.into_session();
        assert_eq!(session.generation(), 1);
        let retry = session.into_polled_advance(1);
        assert!(retry.has_prepared_stream());
        let mut session = retry.into_session();
        assert_eq!(
            session.sample_grid().or_invariant("committed result"),
            expected
        );
    }

    #[test]
    fn ordinary_retry_rechecks_the_current_cap_after_each_commit() {
        let mut expected = random_soup(32, 35, 37, 0x6a23);
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&expected)
            .or_invariant("initial load");
        assert!(session.reserve_step_rows(16_384));
        assert!(session.reserve_gc_shape_workspace(20_000));
        for generation in 1..=2 {
            let mut advance = session.into_polled_advance(1);
            assert!(advance.has_prepared_stream());
            while let HashLifeAdvancePoll::Pending = advance.poll() {}
            session = advance.into_session();
            assert_eq!(session.generation(), generation);
            expected = step_grid(&expected);
        }
        let cap = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: cap,
            hard_memory_bytes: cap,
        });
        let refused = session.into_polled_advance(1);
        assert!(!refused.has_prepared_stream());
        let mut session = refused.into_session();
        session.set_limits(HashLifeLimits::default());
        assert_eq!(session.sample_grid().or_invariant("last commit"), expected);
    }

    #[test]
    fn changed_root_invalidates_prepared_admission() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0)]))
            .or_invariant("first load");
        assert!(session.reserve_step_rows(16_384));
        assert!(session.reserve_gc_shape_workspace(20_000));
        session
            .try_load_grid(&BitGrid::from_cells(&[(1, 1), (2, 2), (3, 3)]))
            .or_invariant("replacement");
        let advance = session.into_polled_advance(1);
        assert!(!advance.has_prepared_stream());
    }
}
