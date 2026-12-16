//! Build a prepared grid through strict, already-reserved joins.
use super::{GridPreparationError, HashLifeGridPreparation, NodeId, Phase, SLICE_UNITS};
use crate::RequiredExt;
use crate::hashlife::HashLifeEngine;
use crate::hashlife::node::join_preflight::ReservedJoin;
use std::sync::atomic::{AtomicBool, Ordering};

const STACK: usize = 320;
const FRAME_UNITS: usize = 384;

#[derive(Clone, Copy)]
enum Op {
    Enter {
        start: usize,
        end: usize,
        level: u32,
        shift: u32,
    },
    Combine,
}

#[derive(Clone, Copy)]
enum Stage {
    Empty(u32),
    Nibble(usize),
    Middle(usize),
    Tile,
    Tree,
    Combine([NodeId; 4]),
    Complete,
}

pub(super) struct GridBuild {
    stage: Stage,
    level: u32,
    tile: usize,
    current_bits: Option<u64>,
    chunk_read: Option<crate::bitgrid::ChunkReadCursor>,
    empty: [NodeId; 64],
    nibbles: [Option<NodeId>; 16],
    tile_children: [NodeId; 16],
    middle: [NodeId; 4],
    join: Option<ReservedJoin>,
    ops: [Option<Op>; STACK],
    ops_len: usize,
    results: [NodeId; STACK],
    results_len: usize,
}

impl GridBuild {
    #[cfg(test)]
    pub(super) fn test_stage(&self) -> u8 {
        match self.stage {
            Stage::Nibble(_) | Stage::Middle(_) | Stage::Tile if self.tile != 0 => 1,
            Stage::Tree | Stage::Combine(_) => 2,
            _ => 0,
        }
    }

    fn new(level: u32, dead: NodeId) -> Self {
        Self {
            stage: Stage::Empty(1),
            level,
            tile: 0,
            current_bits: None,
            chunk_read: None,
            empty: [dead; 64],
            nibbles: [None; 16],
            tile_children: [dead; 16],
            middle: [dead; 4],
            join: None,
            ops: [None; STACK],
            ops_len: 0,
            results: [dead; STACK],
            results_len: 0,
        }
    }

    fn join(
        &mut self,
        engine: &mut HashLifeEngine,
        children: [NodeId; 4],
        budget: &mut usize,
    ) -> Option<NodeId> {
        let join = self.join.get_or_insert_with(|| {
            let mut join = ReservedJoin::new(engine, children);
            join.enable_bounded_growth();
            join
        });
        let node = join.poll(engine, budget)?;
        self.join = None;
        Some(node)
    }

    fn push_op(&mut self, op: Op) -> Result<(), GridPreparationError> {
        let Some(slot) = self.ops.get_mut(self.ops_len) else {
            return Err(GridPreparationError::AllocationFailed);
        };
        *slot = Some(op);
        self.ops_len += 1;
        Ok(())
    }
    fn push_result(&mut self, node: NodeId) -> Result<(), GridPreparationError> {
        let Some(slot) = self.results.get_mut(self.results_len) else {
            return Err(GridPreparationError::AllocationFailed);
        };
        *slot = node;
        self.results_len += 1;
        Ok(())
    }
    fn pop_result(&mut self) -> Result<NodeId, GridPreparationError> {
        self.results_len = self
            .results_len
            .checked_sub(1)
            .ok_or(GridPreparationError::AllocationFailed)?;
        Ok(self.results[self.results_len])
    }

    fn poll(
        &mut self,
        owner: &mut HashLifeGridPreparation,
        budget: &mut usize,
    ) -> Result<Option<NodeId>, GridPreparationError> {
        while *budget != 0 {
            match self.stage {
                Stage::Empty(level) => {
                    if level > self.level {
                        self.stage = Stage::Nibble(0);
                        continue;
                    }
                    let child = self.empty[(level - 1) as usize];
                    let Some(node) = self.join(&mut owner.session.engine, [child; 4], budget)
                    else {
                        return Ok(None);
                    };
                    if owner.session.engine.allocation_failed() {
                        return Err(GridPreparationError::AllocationFailed);
                    }
                    self.empty[level as usize] = node;
                    self.stage = Stage::Empty(level + 1);
                }
                Stage::Nibble(index) => {
                    if self.tile == owner.tiles.len() {
                        self.push_op(Op::Enter {
                            start: 0,
                            end: owner.tiles.len(),
                            level: self.level,
                            shift: 2 * (self.level - 1),
                        })?;
                        self.stage = Stage::Tree;
                        continue;
                    }
                    if index == 16 {
                        self.stage = Stage::Middle(0);
                        continue;
                    }
                    let x = (index % 4) * 2;
                    let y = (index / 4) * 2;
                    if self.current_bits.is_none() {
                        if self.tile < owner.converted_tiles {
                            if self.chunk_read.is_none() {
                                if *budget < super::KEY_UNITS {
                                    return Ok(None);
                                }
                                *budget -= super::KEY_UNITS;
                                let (cx, cy) = owner.tile_coordinates(self.tile);
                                self.chunk_read = owner.grid.begin_chunk_read(cx, cy);
                                if self.chunk_read.is_none() {
                                    return Err(GridPreparationError::AllocationFailed);
                                }
                            }
                            let cursor = self.chunk_read.as_mut().or_invariant("chunk read");
                            match owner.grid.poll_chunk_read(cursor, budget) {
                                None => return Ok(None),
                                Some(Ok(Some(bits))) => {
                                    self.current_bits = Some(bits);
                                    self.chunk_read = None;
                                }
                                _ => return Err(GridPreparationError::AllocationFailed),
                            }
                        } else {
                            self.current_bits = Some(owner.tiles[self.tile].payload);
                        }
                    }
                    if *budget == 0 {
                        return Ok(None);
                    }
                    let bits = self.current_bits.or_invariant("tile bits");
                    let shift = y * 8 + x;
                    let mask = ((bits >> shift) & 3) | (((bits >> (shift + 8)) & 3) << 2);
                    let mask = usize::try_from(mask)
                        .map_err(|_| GridPreparationError::CoordinateRangeExceeded)?;
                    if let Some(node) = self.nibbles[mask] {
                        *budget -= 1;
                        self.tile_children[index] = node;
                        self.stage = Stage::Nibble(index + 1);
                        continue;
                    }
                    let dead = owner.session.engine.dead_leaf;
                    let live = owner.session.engine.live_leaf;
                    let children =
                        [0, 1, 2, 3].map(|bit| if mask & (1 << bit) == 0 { dead } else { live });
                    let Some(node) = self.join(&mut owner.session.engine, children, budget) else {
                        return Ok(None);
                    };
                    if owner.session.engine.allocation_failed() {
                        return Err(GridPreparationError::AllocationFailed);
                    }
                    self.nibbles[mask] = Some(node);
                    self.tile_children[index] = node;
                    self.stage = Stage::Nibble(index + 1);
                }
                Stage::Middle(index) => {
                    if index == 4 {
                        self.stage = Stage::Tile;
                        continue;
                    }
                    let base = (index / 2) * 8 + (index % 2) * 2;
                    let children = [
                        self.tile_children[base],
                        self.tile_children[base + 1],
                        self.tile_children[base + 4],
                        self.tile_children[base + 5],
                    ];
                    let Some(node) = self.join(&mut owner.session.engine, children, budget) else {
                        return Ok(None);
                    };
                    if owner.session.engine.allocation_failed() {
                        return Err(GridPreparationError::AllocationFailed);
                    }
                    self.middle[index] = node;
                    self.stage = Stage::Middle(index + 1);
                }
                Stage::Tile => {
                    let Some(node) = self.join(&mut owner.session.engine, self.middle, budget)
                    else {
                        return Ok(None);
                    };
                    if owner.session.engine.allocation_failed() {
                        return Err(GridPreparationError::AllocationFailed);
                    }
                    owner.tiles[self.tile].payload = u64::from(node);
                    owner.converted_tiles = owner.converted_tiles.max(self.tile + 1);
                    self.tile += 1;
                    self.current_bits = None;
                    self.stage = Stage::Nibble(0);
                }
                Stage::Tree => {
                    if self.ops_len == 0 {
                        if self.results_len != 1 {
                            return Err(GridPreparationError::AllocationFailed);
                        }
                        self.stage = Stage::Complete;
                        continue;
                    }
                    if *budget < FRAME_UNITS {
                        return Ok(None);
                    }
                    *budget -= FRAME_UNITS;
                    self.ops_len -= 1;
                    let op = self.ops[self.ops_len]
                        .take()
                        .ok_or(GridPreparationError::AllocationFailed)?;
                    match op {
                        Op::Combine => {
                            let se = self.pop_result()?;
                            let sw = self.pop_result()?;
                            let ne = self.pop_result()?;
                            let nw = self.pop_result()?;
                            self.stage = Stage::Combine([nw, ne, sw, se]);
                        }
                        Op::Enter {
                            start,
                            end,
                            level,
                            shift,
                        } => {
                            if start == end {
                                self.push_result(self.empty[level as usize])?;
                                continue;
                            }
                            if level == 3 {
                                if end - start != 1 {
                                    return Err(GridPreparationError::AllocationFailed);
                                }
                                let node = NodeId::try_from(
                                    usize::try_from(owner.tiles[start].payload).map_err(|_| {
                                        GridPreparationError::CoordinateRangeExceeded
                                    })?,
                                )
                                .map_err(|_| GridPreparationError::CoordinateRangeExceeded)?;
                                self.push_result(node)?;
                                continue;
                            }
                            // At most usize::BITS probes per boundary; the three
                            // searches fit within FRAME_UNITS on supported targets.
                            let partition = |mut low: usize, threshold: u128| {
                                let mut high = end;
                                while low < high {
                                    let mid = low + (high - low) / 2;
                                    if (owner.tiles[mid].key() >> shift) & 3 < threshold {
                                        low = mid + 1;
                                    } else {
                                        high = mid;
                                    }
                                }
                                low
                            };
                            let a = partition(start, 1);
                            let b = partition(a, 2);
                            let c = partition(b, 3);
                            self.push_op(Op::Combine)?;
                            for (a, b) in [(c, end), (b, c), (a, b), (start, a)] {
                                self.push_op(Op::Enter {
                                    start: a,
                                    end: b,
                                    level: level - 1,
                                    shift: shift.saturating_sub(2),
                                })?;
                            }
                        }
                    }
                }
                Stage::Combine(children) => {
                    let Some(node) = self.join(&mut owner.session.engine, children, budget) else {
                        return Ok(None);
                    };
                    if owner.session.engine.allocation_failed() {
                        return Err(GridPreparationError::AllocationFailed);
                    }
                    self.push_result(node)?;
                    self.stage = Stage::Tree;
                }
                Stage::Complete => return Ok(Some(self.results[0])),
            }
        }
        Ok(None)
    }
}

impl HashLifeGridPreparation {
    /// Work charged to the most recent bounded build poll.
    pub fn last_build_work(&self) -> usize {
        self.build_last_work
    }
    /// Begin building only after capacity admission. No root is changed here.
    pub fn begin_bounded_build(&mut self) -> bool {
        if !matches!(self.phase, Phase::Prepared)
            || self.admitted_limit.is_none()
            || self.admission.is_some()
            || self.build.is_some()
            || self.loaded
            || !self.session.engine.at_gc_safepoint()
        {
            return false;
        }
        let Some(geometry) = self.geometry else {
            return false;
        };
        if geometry.level.get() as usize >= 64 {
            return false;
        }
        self.build = Some(GridBuild::new(
            geometry.level.get(),
            self.session.engine.dead_leaf,
        ));
        self.session.engine.scheduler_active = true;
        true
    }

    /// Poll at most one build slice. A completed `true` is the first point at
    /// which the new root is published. The flag is rechecked at publication.
    pub fn poll_bounded_build(
        &mut self,
        cancelled: &AtomicBool,
    ) -> Option<Result<bool, GridPreparationError>> {
        if cancelled.load(Ordering::Relaxed) {
            self.abort_admission();
            return Some(Err(GridPreparationError::Cancelled));
        }
        let mut build = self.build.take()?;
        let limit = self.admitted_limit?;
        if self.admission.is_some()
            || build
                .join
                .as_ref()
                .is_some_and(ReservedJoin::needs_capacity)
        {
            if self.admission.is_none() {
                #[cfg(feature = "future-memory-audit")]
                {
                    self.growth_events = self.growth_events.saturating_add(1);
                }
                self.session.engine.begin_allocation_transaction(limit);
                self.admission = Some(super::admission::GridAdmission::growth(limit));
            }
            let mut budget = SLICE_UNITS;
            let result = self
                .admission
                .as_mut()?
                .poll_growth(&mut self.session, &mut budget);
            self.build_last_work = SLICE_UNITS - budget;
            self.peak_owned = self.peak_owned.max(self.owned_bytes());
            match result {
                Ok(false) if self.peak_owned <= self.session.limits.hard_memory_bytes => {
                    self.build = Some(build);
                    return None;
                }
                Ok(true) if self.peak_owned <= self.session.limits.hard_memory_bytes => {
                    self.admission = None;
                    let failure = self.session.engine.take_allocation_failure();
                    self.session.engine.allocation_hard_limit =
                        self.session.limits.hard_memory_bytes;
                    if failure.is_none() {
                        build.join.as_mut()?.restart_after_growth();
                        self.build = Some(build);
                        return None;
                    }
                }
                _ => {
                    self.abort_admission();
                    let _ = self.session.engine.take_allocation_failure();
                    self.session.engine.allocation_hard_limit =
                        self.session.limits.hard_memory_bytes;
                }
            }
            self.session.engine.scheduler_active = false;
            return Some(Err(GridPreparationError::AllocationFailed));
        }
        self.session.engine.begin_allocation_transaction(limit);
        let mut budget = SLICE_UNITS;
        let result = build.poll(self, &mut budget);
        self.build_last_work = SLICE_UNITS - budget;
        let allocation_failure = self.session.engine.take_allocation_failure().is_some();
        self.session.engine.allocation_hard_limit = self.session.limits.hard_memory_bytes;
        self.peak_owned = self.peak_owned.max(self.owned_bytes());
        if self.peak_owned > self.session.limits.hard_memory_bytes {
            self.session.engine.scheduler_active = false;
            return Some(Err(GridPreparationError::MemoryBudgetExceeded));
        }
        if allocation_failure {
            self.session.engine.scheduler_active = false;
            return Some(Err(GridPreparationError::AllocationFailed));
        }
        match result {
            Ok(None) => {
                self.build = Some(build);
                None
            }
            Ok(Some(root)) => {
                if cancelled.load(Ordering::Relaxed) {
                    self.session.engine.scheduler_active = false;
                    return Some(Err(GridPreparationError::Cancelled));
                }
                let Some(geometry) = self.geometry else {
                    self.session.engine.scheduler_active = false;
                    return Some(Err(GridPreparationError::UnsupportedGeometry));
                };
                self.session.engine.scheduler_active = false;
                self.session.ensure_active_run();
                self.session.current_root = Some(root);
                self.session.engine.record_retained_root(root);
                self.session.current_origin_x = geometry.origin_x;
                self.session.current_origin_y = geometry.origin_y;
                self.session.current_generation = 0;
                self.session.root_is_centered = false;
                self.session.checkpoint_epoch = self.session.checkpoint_epoch.wrapping_add(1);
                self.session.checkpoint_level = None;
                self.session.sampled_bounds = Some(self.bounds);
                self.session.sampled_checkpoint = None;
                self.session
                    .memory_budget
                    .sync_retained(self.session.allocated_bytes());
                self.loaded = true;
                Some(Ok(true))
            }
            Err(error) => {
                self.session.engine.scheduler_active = false;
                Some(Err(error))
            }
        }
    }
}
