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

fn join_work_budget() -> Option<usize> {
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
}

fn with_join<R>(
    engine: &mut HashLifeEngine,
    operation: impl FnOnce(&mut JoinWorkspace, &mut HashLifeEngine, bool) -> R,
) -> Option<R> {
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
}

#[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
fn relocation_work_budget() -> Option<usize> {
    let overhead = std::mem::size_of::<crate::hashlife::gc::relocation_plan::RelocationPlan>()
        .div_ceil(std::mem::size_of::<u64>())
        .checked_mul(2)?
        .checked_add(64)?;
    crate::hashlife::gc::GC_SLICE_UNITS.checked_sub(overhead)
}

#[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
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

#[cfg(feature = "future-memory-audit")]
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
    // A failed transaction and a completed unpublished root are exclusive.
    deferred: Option<Result<NodeId, HashLifeAdvanceError>>,
    phase: BuildPhase,
    workspace_started: bool,
    growth_provisioned: bool,
    growth_ready: bool,
}

impl HashLifeSession {
    /// Allocation-free diagnostic of retained shape-mark workspace capacity.
    #[cfg(feature = "future-memory-audit")]
    pub fn audit_shape_workspace(&self) -> (usize, usize, usize) {
        self.engine.audit_shape_workspace()
    }

    /// Diagnostic accounting for the optional loader-backed population pool.
    #[cfg(all(feature = "pooled-loader-scratch", feature = "future-memory-audit"))]
    pub fn audit_loader_pool(&self) -> (usize, usize, usize) {
        self.engine.node_columns.audit_loader_pool()
    }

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
        // Keep the join workspace private until all other preparation succeeds.
        // Reserve its exact bytes from the same cap while the engine builds its
        // replacement stores, so neither owner can spend those bytes twice.
        let staged_join = if !self.engine.node_columns.join_ready() {
            let bytes = size_of::<JoinWorkspace>() as u128;
            if self.allocated_bytes().saturating_add(bytes) > limit {
                return false;
            }
            let mut slot = Vec::<JoinWorkspace>::new();
            if slot.try_reserve_exact(1).is_err() || slot.capacity() != 1 {
                return false;
            }
            Some(slot)
        } else {
            None
        };
        let staged_bytes = staged_join
            .as_ref()
            .map_or(0, |_| size_of::<JoinWorkspace>() as u128);
        let extra = rows.saturating_sub(self.engine.node_count());
        self.engine.begin_allocation_transaction(limit);
        if staged_bytes != 0 {
            if !self.engine.reserve_transient_bytes(staged_bytes) {
                let _ = self.engine.take_allocation_failure();
                self.engine.allocation_hard_limit = self.limits.hard_memory_bytes;
                return false;
            }
            self.engine.record_transient_replacement(0, staged_bytes);
        }
        let ready = self.engine.prepare_mandatory_node_batch_growth(extra);
        if staged_bytes != 0 {
            self.engine.release_compact_index_preparation(staged_bytes);
        }
        let failed = self.engine.take_allocation_failure().is_some();
        self.engine.allocation_hard_limit = self.limits.hard_memory_bytes;
        self.memory_budget.sync_retained(self.allocated_bytes());
        let ok = ready && !failed && self.allocated_bytes().saturating_add(staged_bytes) <= limit;
        if ok {
            if let Some(slot) = staged_join {
                self.engine.node_columns.join_workspace = slot;
                self.memory_budget.sync_retained(self.allocated_bytes());
            }
            self.capture_step_rows(rows);
        }
        ok
    }

    pub(super) fn capture_step_rows(&mut self, rows: usize) {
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
    #[cfg(feature = "future-memory-audit")]
    pub(super) fn audit_cursor(
        &self,
        engine: &HashLifeEngine,
    ) -> (u8, u32, bool, bool, bool, bool) {
        let phase = match self.phase {
            BuildPhase::Tile { .. } => 0,
            BuildPhase::Empty { .. } => 1,
            BuildPhase::Crop { .. } => 2,
            BuildPhase::Carry { .. } => 3,
        };
        (
            phase,
            self.next,
            self.needs_growth(engine),
            self.has_active_growth(engine),
            self.growth_provisioned,
            self.growth_ready,
        )
    }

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
        if !Self::supports_requested_horizon(s, generations) {
            return None;
        }
        Self::new(s)
    }

    /// Bound the worst-case Morton positions for a short continuation, and
    /// check each later root again when its stream is constructed. Larger
    /// requests retain the ordinary jump path. Join work is bounded separately.
    #[cfg(feature = "bounded-stream-continuation")]
    pub(super) fn supports_requested_horizon(s: &HashLifeSession, generations: u64) -> bool {
        const WORST_TICK_POSITIONS: u64 = 1 << (2 * (MAX_LEVEL - 1));
        const MAX_REQUEST_POSITIONS: u64 = 1 << 24;
        s.current_generation.checked_add(generations).is_some()
            && (Self::supports_horizon(s, generations)
                || (generations > 1
                    && generations
                        .checked_mul(WORST_TICK_POSITIONS)
                        .is_some_and(|positions| positions <= MAX_REQUEST_POSITIONS)
                    && Self::supports_horizon(s, 1)))
    }

    #[cfg(not(feature = "bounded-stream-continuation"))]
    pub(super) fn supports_requested_horizon(s: &HashLifeSession, generations: u64) -> bool {
        Self::supports_horizon(s, generations)
    }

    /// Check the complete bounded stream horizon before attempting reservation.
    /// The level guard bounds this loop independently of the requested horizon.
    pub(super) fn supports_horizon(s: &HashLifeSession, generations: u64) -> bool {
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
    }

    pub(super) fn new(s: &HashLifeSession) -> Option<Self> {
        let root = s.current_root?;
        let level = s.engine.node_columns.level(root);
        if !s.engine.node_columns.join_ready()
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
            deferred: None,
            phase: BuildPhase::Tile { checked: false },
            workspace_started: false,
            growth_provisioned: false,
            growth_ready: false,
        })
    }

    fn needs_growth(&self, engine: &HashLifeEngine) -> bool {
        engine
            .node_columns
            .join_first()
            .and_then(|scratch| scratch.join.as_ref())
            .is_some_and(crate::hashlife::node::join_preflight::ReservedJoin::needs_capacity)
    }

    fn has_active_growth(&self, engine: &HashLifeEngine) -> bool {
        engine
            .node_columns
            .join_first()
            .is_some_and(|scratch| scratch.growth.is_some())
    }

    fn abort_staged_growth(&mut self, engine: &mut HashLifeEngine) -> bool {
        with_join(engine, |scratch, engine, _| {
            let batch = scratch.growth.take();
            let active = batch.is_some();
            if let Some(batch) = batch {
                engine.abort_atomic_node_batch(batch);
            }
            active
        })
        .unwrap_or(false)
    }

    pub(super) fn abort_growth(&mut self, engine: &mut HashLifeEngine) {
        #[cfg(feature = "future-memory-audit")]
        self.abort_relocation_plan(engine);
        if self.abort_staged_growth(engine) {
            let _ = engine.take_allocation_failure();
        }
        self.growth_provisioned = false;
        self.growth_ready = false;
    }

    /// Grow only after the current join proves it cannot use an eligible slot.
    /// The join owns its child IDs while GC remains excluded. Every poll spends
    /// at most the shared slice budget; publication is an atomic final swap.
    fn poll_growth(&mut self, engine: &mut HashLifeEngine) -> Result<bool, ()> {
        with_join(engine, |scratch, engine, _| {
            self.poll_growth_in_workspace(engine, scratch)
        })
        .unwrap_or(Err(()))
    }

    fn poll_growth_in_workspace(
        &mut self,
        engine: &mut HashLifeEngine,
        scratch: &mut JoinWorkspace,
    ) -> Result<bool, ()> {
        const QUOTA: usize = 256;
        let mut budget = join_work_budget().ok_or(())?;
        if scratch.growth.is_none() {
            let shapes = QUOTA.saturating_sub(engine.canonical_caches.free_shape_count);
            let arena = usize::from(engine.node_count() >= engine.node_columns.capacity());
            if engine
                .node_count()
                .checked_add(arena)
                .is_none_or(|n| n > engine.id_capacity.node_count)
                || engine
                    .canonical_caches
                    .shapes
                    .len()
                    .checked_add(shapes)
                    .is_none_or(|n| n > engine.id_capacity.canonical_count)
            {
                return Err(());
            }
            scratch.growth = engine
                .begin_atomic_node_batch(QUOTA, arena, shapes)
                .map_err(|_| ())?;
            if scratch.growth.is_none() {
                return Err(());
            }
            return Ok(false);
        }
        let batch = scratch.growth.as_mut().or_invariant("growth exists");
        if !self.growth_provisioned {
            self.growth_provisioned = engine
                .poll_batch_provision(batch, &mut budget)
                .map_err(|_| ())?;
            return Ok(false);
        }
        if !self.growth_ready {
            self.growth_ready = engine
                .poll_atomic_node_batch(batch, &mut budget)
                .map_err(|_| ())?;
            return Ok(false);
        }
        if !engine.publish_atomic_node_batch(&mut scratch.growth, &mut budget) {
            return Err(());
        }
        self.growth_provisioned = false;
        self.growth_ready = false;
        let join = scratch.join.as_mut().or_invariant("pending join");
        if !join.resume_after_growth(engine) {
            #[cfg(feature = "future-memory-audit")]
            {
                engine.stats.gc.continuation_events[5] =
                    engine.stats.gc.continuation_events[5].saturating_add(1);
            }
            join.restart_after_growth();
        }
        Ok(true)
    }

    pub(super) fn is_started(&self) -> bool {
        self.started
    }

    pub(super) fn has_pending_failure(&self) -> bool {
        matches!(self.deferred, Some(Err(_)))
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
    }

    fn build_slice(
        &mut self,
        engine: &mut HashLifeEngine,
        root: NodeId,
        scratch: &mut JoinWorkspace,
    ) -> Option<NodeId> {
        let mut budget = join_work_budget()?;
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
                        let mut join = crate::hashlife::node::join_preflight::ReservedJoin::new(
                            engine, children,
                        );
                        join.enable_bounded_growth();
                        join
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
                            let mut join = crate::hashlife::node::join_preflight::ReservedJoin::new(
                                engine, leaves,
                            );
                            join.enable_bounded_growth();
                            join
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
                            let mut join = crate::hashlife::node::join_preflight::ReservedJoin::new(
                                engine, *children,
                            );
                            join.enable_bounded_growth();
                            join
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
                        let mut join = crate::hashlife::node::join_preflight::ReservedJoin::new(
                            engine, children,
                        );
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
                }
            }
        }
        None
    }

    pub(super) fn poll(
        &mut self,
        s: &mut HashLifeSession,
        cancellation: Option<&[Arc<AtomicBool>; 2]>,
    ) -> Option<Result<SessionAdvanceStats, HashLifeAdvanceError>> {
        #[cfg(feature = "future-memory-audit")]
        self.abort_relocation_plan(&mut s.engine);
        if let Some(Err(error)) = self.deferred {
            self.deferred = None;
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
        // A growth batch keeps its transaction and transient charges across
        // polls until publication or cancellation. Ordinary build polls have
        // no private allocation and finish their transaction immediately.
        let growth = self.has_active_growth(&s.engine) || self.needs_growth(&s.engine);
        if growth {
            if !self.has_active_growth(&s.engine) {
                let cap = s
                    .limits
                    .hard_memory_bytes
                    .saturating_sub(size_of::<HashLifeOwnedAdvance>() as u128);
                s.engine.begin_allocation_transaction(cap);
            }
            match self.poll_growth(&mut s.engine) {
                Ok(false) => return None,
                Ok(true) => {}
                Err(()) => {
                    self.abort_staged_growth(&mut s.engine);
                    self.growth_provisioned = false;
                    self.growth_ready = false;
                    s.engine.reject_allocation(1);
                }
            }
            let failure = s.take_reserved_segment_allocation_error(saved, start, 1);
            s.engine.allocation_hard_limit = s.limits.hard_memory_bytes;
            if let Some(err) = failure {
                self.deferred = Some(Err(err));
            }
            return None;
        }
        let cap = s.allocated_bytes().min(s.limits.hard_memory_bytes);
        s.engine.begin_allocation_transaction(cap);
        let ready = match self.deferred {
            Some(Ok(result)) => Some(result),
            _ => self.build(&mut s.engine, root),
        };
        let failure = s.take_reserved_segment_allocation_error(saved, start, 1);
        s.engine.allocation_hard_limit = s.limits.hard_memory_bytes;
        if let Some(err) = failure {
            self.deferred = Some(Err(err));
            return None;
        }
        let result = ready?;
        // The owned advance checks at poll entry as well, but the request may
        // arrive while this bounded build runs. Leave the prior root published;
        // the owner handles cancellation and drops the unpublished cursor.
        if cancellation.is_some_and(|tokens| {
            tokens
                .iter()
                .any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
        }) {
            self.deferred = Some(Ok(result));
            return None;
        }
        self.deferred = None;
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

#[cfg(feature = "future-memory-audit")]
mod relocation;
#[cfg(test)]
mod tests;
