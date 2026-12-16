use super::geometry::{HashLifeGeometryError, MAX_COORD_ROOT_LEVEL, RootGeometry};
use super::memory::{
    AllocationGate, HashLifeAllocationClass, HashLifeMemoryBudget, wide_allocated_bytes,
};
#[cfg(test)]
use super::session_types::HashLifeCheckpointProfile;
use super::session_types::{
    DEFAULT_HARD_MEMORY_BYTES, HashLifeAdvanceError, HashLifeConversionError,
    HashLifeExecutionStats, HashLifeLimits, HashLifeMaterializationError, SessionAdvanceStats,
};
use super::{
    EngineAllocationFailure, GridExtractionError, GridExtractionPolicy, HashLifeEngine,
    HashLifeSnapshotError, HashLifeStateCheckpoint, HashLifeStateIdentity, NodeId, PopulationCount,
};
use crate::RequiredExt;
use crate::bitgrid::{BitGrid, Coord};
use std::io::{Cursor, Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};

mod cancellation;
pub(crate) mod capture;
mod collection;
#[cfg(feature = "parent-miss-kernel")]
mod parent_miss;
#[cfg(feature = "resumable-gc")]
pub use collection::{
    HashLifeAdvancePoll, HashLifeOwnedAdvance, HashLifeOwnedTailReclamation, HashLifeShapeMarkPoll,
    HashLifeShapeReclaimPoll, HashLifeShapeReclamation, HashLifeTailPoll, HashLifeTailReclamation,
};
mod conversion;
#[cfg(feature = "resumable-gc")]
mod grid_preparation;
#[cfg(feature = "resumable-gc")]
pub use grid_preparation::{GridPreparationError, GridPreparationPoll, HashLifeGridPreparation};
#[cfg(feature = "experimental-future")]
mod disconnected_atlas;
#[cfg(feature = "experimental-future")]
pub use disconnected_atlas::{DisconnectedAtlas, DisconnectedAtlasReadout};
mod faq_demand;
#[cfg(feature = "experimental-future")]
mod faq_six_demand;
#[cfg(feature = "experimental-future")]
mod marked_parent;
mod monge_cost;
#[cfg(all(feature = "authoritative-d4", not(feature = "pressure-short-prefix")))]
mod periodic_source;
pub use monge_cost::{CostChart, CostParent, CostSector, FourTickCost};
#[cfg(feature = "experimental-future")]
mod parent_polynomial;
#[cfg(feature = "experimental-future")]
mod planar_tick;
pub use faq_demand::MarkedFourTick;
#[cfg(test)]
pub(in crate::hashlife) use faq_demand::POISON_FAQ_SOURCE;
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) use faq_demand::{
    literal as faq_literal, sample_chart as faq_sample_chart,
};
#[cfg(feature = "experimental-future")]
pub use marked_parent::{
    MarkedGridRequest, MarkedGridResult, MarkedParent, MarkedParentHandle, MarkedParentRequest,
    MarkedParentResult,
};
#[cfg(feature = "experimental-future")]
pub use planar_tick::{PlanarTickContext, PlanarTickHandle, PlanarTickResponse};
mod inspection;
mod macrocell;
mod measurement;
#[cfg(all(feature = "pressure-jump-backoff", feature = "future-memory-audit"))]
mod pressure_progress;
#[cfg(feature = "pressure-jump-backoff")]
mod pressure_retry;
mod recurrence;
mod rle_export;
#[cfg(feature = "experimental-future")]
mod through_seam;
#[cfg(feature = "experimental-future")]
pub use through_seam::{ThroughSeamDemand, ThroughSeamResponse};
mod session_errors;

const MAX_COORD_STEP_EXP: u32 = MAX_COORD_ROOT_LEVEL - 2;

#[derive(Clone, Copy)]
struct PublishedSessionState {
    current_root: Option<NodeId>,
    current_origin_x: Coord,
    current_origin_y: Coord,
    current_generation: u64,
    root_is_centered: bool,
    sampled_bounds: Option<Option<(Coord, Coord, Coord, Coord)>>,
    sampled_checkpoint: Option<Option<HashLifeStateCheckpoint>>,
    checkpoint_epoch: u64,
    checkpoint_level: Option<u32>,
}

#[derive(Debug)]
pub struct HashLifeSession {
    engine: HashLifeEngine,
    #[cfg(feature = "resumable-gc")]
    pending_shape_reclaim: Option<collection::ShapeReclaimCursor>,
    #[cfg(feature = "resumable-gc")]
    shape_reclaim_after_node: bool,
    #[cfg(feature = "reserved-gc-step")]
    reserved_step: Option<collection::reserved_step::PreparedStep>,
    active_run: bool,
    previous_root: Option<NodeId>,
    current_root: Option<NodeId>,
    current_origin_x: Coord,
    current_origin_y: Coord,
    current_generation: u64,
    root_is_centered: bool,
    #[cfg(feature = "parent-miss-kernel")]
    parent_miss_witness: Option<parent_miss::Witness>,
    sampled_bounds: Option<Option<(Coord, Coord, Coord, Coord)>>,
    sampled_checkpoint: Option<Option<HashLifeStateCheckpoint>>,
    checkpoint_session: u64,
    checkpoint_epoch: u64,
    checkpoint_level: Option<u32>,
    limits: HashLifeLimits,
    memory_budget: HashLifeMemoryBudget,
    allocation_gate: AllocationGate,
    #[cfg(test)]
    sample_materializations: usize,
    #[cfg(test)]
    checkpoint_profile: HashLifeCheckpointProfile,
}

impl Default for HashLifeSession {
    fn default() -> Self {
        Self::with_limits(HashLifeLimits::default())
    }
}

impl HashLifeSession {
    pub fn with_limits(limits: HashLifeLimits) -> Self {
        static NEXT_CHECKPOINT_SESSION: AtomicU64 = AtomicU64::new(1);

        let engine = HashLifeEngine {
            allocation_hard_limit: DEFAULT_HARD_MEMORY_BYTES,
            ..HashLifeEngine::with_initial_budget(limits.hard_memory_bytes)
        };
        // Diagnostic opt-in used by the public headless comparison. The
        // bounded constraint solver remains unavailable in ordinary builds.
        #[cfg(feature = "future-memory-audit")]
        let mut engine = engine;
        #[cfg(feature = "future-memory-audit")]
        if std::env::var_os("ASL_AUDIT_CONSTRAINT_SEPARATOR").as_deref()
            == Some(std::ffi::OsStr::new("1"))
        {
            engine
                .future_state
                .experimental
                .constraint_separator
                .enabled = true;
        }
        let retained = wide_allocated_bytes(engine.allocated_bytes());
        let mut memory_budget = HashLifeMemoryBudget::new(DEFAULT_HARD_MEMORY_BYTES);
        memory_budget.sync_retained(retained);
        let mut session = Self {
            engine,
            #[cfg(feature = "resumable-gc")]
            pending_shape_reclaim: None,
            #[cfg(feature = "resumable-gc")]
            shape_reclaim_after_node: false,
            #[cfg(feature = "reserved-gc-step")]
            reserved_step: None,
            active_run: false,
            previous_root: None,
            current_root: None,
            current_origin_x: 0,
            current_origin_y: 0,
            current_generation: 0,
            root_is_centered: false,
            #[cfg(feature = "parent-miss-kernel")]
            parent_miss_witness: None,
            sampled_bounds: None,
            sampled_checkpoint: None,
            checkpoint_session: NEXT_CHECKPOINT_SESSION.fetch_add(1, Ordering::Relaxed),
            checkpoint_epoch: 0,
            checkpoint_level: None,
            limits: HashLifeLimits::default(),
            memory_budget,
            allocation_gate: AllocationGate::default(),
            #[cfg(test)]
            sample_materializations: 0,
            #[cfg(test)]
            checkpoint_profile: HashLifeCheckpointProfile::default(),
        };
        session.set_limits(limits);
        session
    }

    pub fn new() -> Self {
        Self::with_id_capacity_headroom(usize::MAX, usize::MAX)
    }

    pub fn limits(&self) -> HashLifeLimits {
        self.limits
    }

    pub fn set_limits(&mut self, limits: HashLifeLimits) {
        self.limits = HashLifeLimits {
            soft_memory_bytes: limits.soft_memory_bytes.min(limits.hard_memory_bytes),
            hard_memory_bytes: limits.hard_memory_bytes,
        };
        self.memory_budget
            .set_hard_limit(self.limits.hard_memory_bytes);
        self.engine.allocation_hard_limit = self.limits.hard_memory_bytes;
    }

    pub fn allocated_bytes(&self) -> u128 {
        wide_allocated_bytes(self.engine.allocated_bytes())
    }

    fn ensure_active_run(&mut self) {
        if self.active_run {
            return;
        }
        self.previous_root = self.engine.begin_persistent_run();
        self.active_run = true;
    }

    fn published_state(&self) -> PublishedSessionState {
        PublishedSessionState {
            current_root: self.current_root,
            current_origin_x: self.current_origin_x,
            current_origin_y: self.current_origin_y,
            current_generation: self.current_generation,
            root_is_centered: self.root_is_centered,
            sampled_bounds: self.sampled_bounds,
            sampled_checkpoint: self.sampled_checkpoint,
            checkpoint_epoch: self.checkpoint_epoch,
            checkpoint_level: self.checkpoint_level,
        }
    }

    fn restore_published_state(&mut self, state: PublishedSessionState) {
        self.current_root = state.current_root;
        self.current_origin_x = state.current_origin_x;
        self.current_origin_y = state.current_origin_y;
        self.current_generation = state.current_generation;
        self.root_is_centered = state.root_is_centered;
        self.sampled_bounds = state.sampled_bounds;
        self.sampled_checkpoint = state.sampled_checkpoint;
        self.checkpoint_epoch = state.checkpoint_epoch;
        self.checkpoint_level = state.checkpoint_level;
    }

    fn finish_active_run(&mut self) {
        if !self.active_run {
            return;
        }
        let arena_epoch = self.engine.arena_epoch;
        self.engine.finish_persistent_run(
            self.previous_root,
            self.current_root,
            self.limits.hard_memory_bytes,
        );
        if self.engine.arena_epoch != arena_epoch {
            self.current_root = self.engine.retained_roots.last().copied();
            self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
            self.clear_cached_samples();
        }
        self.active_run = false;
        self.previous_root = None;
    }

    pub fn generation(&self) -> u64 {
        self.current_generation
    }

    pub fn is_loaded(&self) -> bool {
        self.current_root.is_some()
    }

    pub(crate) fn unload(&mut self) {
        self.active_run = false;
        self.previous_root = None;
        self.engine.retained_roots.clear();
        self.current_root = None;
        self.current_generation = 0;
        self.current_origin_x = 0;
        self.current_origin_y = 0;
        self.root_is_centered = false;
        self.clear_cached_samples();
    }

    pub fn population_count(&self) -> Option<PopulationCount> {
        self.current_root
            .map(|root| self.engine.node_columns.population_count(root))
    }

    pub fn origin(&self) -> Option<(Coord, Coord)> {
        self.current_root
            .map(|_| (self.current_origin_x, self.current_origin_y))
    }

    pub fn bounds(&mut self) -> Option<(Coord, Coord, Coord, Coord)> {
        self.try_bounds().ok().flatten()
    }

    pub fn try_bounds(
        &mut self,
    ) -> Result<Option<(Coord, Coord, Coord, Coord)>, HashLifeGeometryError> {
        if let Some(bounds) = self.sampled_bounds {
            return Ok(bounds);
        }
        let Some(root) = self.current_root else {
            return Ok(None);
        };
        RootGeometry::new(
            self.engine.node_columns.level(root),
            self.current_origin_x,
            self.current_origin_y,
        )?;
        let bounds = self
            .engine
            .node_bounds(root, self.current_origin_x, self.current_origin_y);
        self.sampled_bounds = Some(bounds);
        Ok(bounds)
    }

    pub fn shift_origin(&mut self, dx: Coord, dy: Coord) -> Result<(), HashLifeGeometryError> {
        if self.current_root.is_none() {
            return Ok(());
        }
        let origin_x = self
            .current_origin_x
            .checked_add(dx)
            .ok_or(HashLifeGeometryError::CoordinateRangeExceeded { axis: "x" })?;
        let origin_y = self
            .current_origin_y
            .checked_add(dy)
            .ok_or(HashLifeGeometryError::CoordinateRangeExceeded { axis: "y" })?;
        let root = self.current_root.or_invariant("loaded root must exist");
        RootGeometry::new(self.engine.node_columns.level(root), origin_x, origin_y)?;
        self.current_origin_x = origin_x;
        self.current_origin_y = origin_y;
        self.clear_cached_samples();
        Ok(())
    }

    pub fn advance_root(
        &mut self,
        generations: u64,
    ) -> Result<SessionAdvanceStats, HashLifeAdvanceError> {
        self.advance_root_impl(generations, false, false)
    }

    fn advance_root_impl(
        &mut self,
        generations: u64,
        defer_collection: bool,
        stop_after_segment: bool,
    ) -> Result<SessionAdvanceStats, HashLifeAdvanceError> {
        #[cfg(feature = "parent-miss-kernel")]
        {
            self.parent_miss_witness = None;
        }
        let starting_generation = self.current_generation;
        let Some(_) = self.current_root else {
            return Err(HashLifeAdvanceError::NotLoaded {
                starting_generation,
                requested_delta: generations,
                completed_generations: 0,
                reached_generation: starting_generation,
            });
        };
        if generations == 0 {
            return Ok(SessionAdvanceStats {
                requested_generations: 0,
                completed_generations: 0,
                starting_generation,
                reached_generation: starting_generation,
            });
        }
        let requested_generation = self.current_generation.checked_add(generations).ok_or(
            HashLifeAdvanceError::GenerationOverflow {
                starting_generation,
                requested_delta: generations,
                completed_generations: 0,
                reached_generation: starting_generation,
            },
        )?;
        if !defer_collection
            || wide_allocated_bytes(self.engine.allocated_bytes()) >= self.limits.hard_memory_bytes
        {
            self.collect_before_allocation();
        }
        let allocated_bytes = wide_allocated_bytes(self.engine.allocated_bytes());
        if allocated_bytes > self.limits.hard_memory_bytes {
            return Err(HashLifeAdvanceError::MemoryBudgetExceeded {
                starting_generation,
                requested_delta: generations,
                completed_generations: 0,
                requested_generation,
                reached_generation: starting_generation,
                allocated_bytes,
                limit_bytes: self.limits.hard_memory_bytes,
            });
        }
        self.ensure_active_run();
        let mut remaining = generations;
        #[cfg(all(feature = "pressure-jump-backoff", feature = "future-memory-audit"))]
        let mut progress = pressure_progress::Progress::new(requested_generation);
        #[cfg(feature = "pressure-jump-backoff")]
        let mut retry_step_cap = MAX_COORD_STEP_EXP;
        while remaining != 0 {
            if !defer_collection
                || wide_allocated_bytes(self.engine.allocated_bytes())
                    >= self.limits.hard_memory_bytes
            {
                self.collect_before_allocation();
            }
            if self
                .allocation_gate
                .check(HashLifeAllocationClass::ArenaGrowth, 1)
                .is_err()
            {
                return Err(HashLifeAdvanceError::AllocationFailed {
                    starting_generation,
                    requested_delta: generations,
                    completed_generations: self.current_generation - starting_generation,
                    reached_generation: self.current_generation,
                    requested_bytes: 1,
                });
            }
            let segment_root = self.current_root;
            let segment_origin_x = self.current_origin_x;
            let segment_origin_y = self.current_origin_y;
            let segment_generation = self.current_generation;
            let segment_centered = self.root_is_centered;
            let saved_segment = (
                segment_root,
                segment_origin_x,
                segment_origin_y,
                segment_generation,
                segment_centered,
            );
            self.engine
                .begin_allocation_transaction(self.limits.hard_memory_bytes);
            // Apply low powers before large expanding jumps. F^a and F^b commute for
            // one deterministic transition, while this order keeps early roots compact.
            let desired_step_exp = remaining.trailing_zeros().min(MAX_COORD_STEP_EXP);
            #[cfg(feature = "pressure-jump-backoff")]
            let desired_step_exp = desired_step_exp.min(retry_step_cap);
            if let Err(required_level) = self.crop_empty_outer_quadrants() {
                if let Some(error) = self.take_segment_allocation_error(
                    saved_segment,
                    starting_generation,
                    generations,
                ) {
                    return Err(error);
                }
                self.restore_segment_state(
                    segment_root,
                    segment_origin_x,
                    segment_origin_y,
                    segment_generation,
                    segment_centered,
                );
                return Err(self.coordinate_error(
                    generations,
                    starting_generation,
                    required_level,
                ));
            }
            if let Err(required_level) = self.ensure_centered_capacity(desired_step_exp) {
                if let Some(error) = self.take_segment_allocation_error(
                    saved_segment,
                    starting_generation,
                    generations,
                ) {
                    return Err(error);
                }
                self.restore_segment_state(
                    segment_root,
                    segment_origin_x,
                    segment_origin_y,
                    segment_generation,
                    segment_centered,
                );
                return Err(self.coordinate_error(
                    generations,
                    starting_generation,
                    required_level,
                ));
            }
            if let Some(error) =
                self.take_segment_allocation_error(saved_segment, starting_generation, generations)
            {
                return Err(error);
            }
            let root = self
                .current_root
                .or_invariant("hashlife session root disappeared");
            let level = self.engine.node_columns.level(root);
            let step_exp = desired_step_exp.min(level.saturating_sub(2));
            let step = 1_u64 << step_exp;
            let Some(root_size) = 1_i64.checked_shl(level) else {
                self.restore_segment_state(
                    segment_root,
                    segment_origin_x,
                    segment_origin_y,
                    segment_generation,
                    segment_centered,
                );
                return Err(self.coordinate_error(generations, starting_generation, level));
            };
            #[cfg(feature = "parent-miss-kernel")]
            let epoch_before = self.engine.arena_epoch;
            #[cfg(feature = "parent-miss-kernel")]
            {
                self.engine.future_state.parent_miss_probe = None;
                self.engine.future_state.parent_miss_watch =
                    (generations == 1 && step_exp == 0).then_some(root);
            }
            let advanced = self.engine.advance_pow2(root, step_exp);
            #[cfg(feature = "parent-miss-kernel")]
            let observed_probe = {
                self.engine.future_state.parent_miss_watch = None;
                self.engine.future_state.parent_miss_probe.take()
            };
            if let Some(error) =
                self.take_segment_allocation_error(saved_segment, starting_generation, generations)
            {
                #[cfg(feature = "pressure-jump-backoff")]
                if !stop_after_segment
                    && step_exp > 0
                    && self.pressure_retry_is_admitted()
                    && matches!(error, HashLifeAdvanceError::AllocationFailed { .. })
                {
                    if let Some(cancelled) =
                        self.pressure_retry_cancellation(starting_generation, generations)
                    {
                        return Err(cancelled);
                    }
                    #[cfg(feature = "future-memory-audit")]
                    progress.report(self, "denied", segment_generation, step_exp);
                    self.reclaim_failed_jump();
                    #[cfg(feature = "future-memory-audit")]
                    progress.report(self, "reclaimed", segment_generation, step_exp);
                    if let Some(cancelled) =
                        self.pressure_retry_cancellation(starting_generation, generations)
                    {
                        return Err(cancelled);
                    }
                    retry_step_cap = self.pressure_retry_next_cap(step_exp);
                    continue;
                }
                return Err(error);
            }
            let staged_origin_x = self.current_origin_x.checked_add(root_size / 4);
            let staged_origin_y = self.current_origin_y.checked_add(root_size / 4);
            let staged_generation = self.current_generation.checked_add(step);
            let (Some(staged_origin_x), Some(staged_origin_y), Some(staged_generation)) =
                (staged_origin_x, staged_origin_y, staged_generation)
            else {
                self.restore_segment_state(
                    segment_root,
                    segment_origin_x,
                    segment_origin_y,
                    segment_generation,
                    segment_centered,
                );
                return Err(self.coordinate_error(generations, starting_generation, level));
            };
            let allocated_bytes = wide_allocated_bytes(self.engine.allocated_bytes());
            if allocated_bytes > self.limits.hard_memory_bytes {
                self.restore_segment_state(
                    segment_root,
                    segment_origin_x,
                    segment_origin_y,
                    segment_generation,
                    segment_centered,
                );
                return Err(HashLifeAdvanceError::MemoryBudgetExceeded {
                    starting_generation,
                    requested_delta: generations,
                    completed_generations: segment_generation - starting_generation,
                    requested_generation,
                    reached_generation: segment_generation,
                    allocated_bytes,
                    limit_bytes: self.limits.hard_memory_bytes,
                });
            }

            #[cfg(feature = "parent-miss-kernel")]
            if let (Some(source), Some(probe)) = (segment_root, observed_probe)
                && self.engine.arena_epoch == epoch_before
            {
                self.parent_miss_witness = Some(parent_miss::Witness::new(
                    &self.engine,
                    source,
                    segment_origin_x,
                    segment_origin_y,
                    segment_centered,
                    probe,
                ));
            }
            self.current_origin_x = staged_origin_x;
            self.current_origin_y = staged_origin_y;
            self.current_root = Some(advanced);
            self.current_generation = staged_generation;
            self.root_is_centered = false;
            self.clear_cached_samples();
            remaining -= step;
            let mut allocated_bytes = allocated_bytes;
            if !defer_collection && allocated_bytes > self.limits.soft_memory_bytes {
                let arena_epoch = self.engine.arena_epoch;
                self.current_root = self.engine.maybe_collect_active_run(
                    self.current_root,
                    self.limits.soft_memory_bytes,
                    self.limits.hard_memory_bytes,
                );
                if self.engine.arena_epoch != arena_epoch {
                    self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
                    self.previous_root = self.engine.retained_roots.last().copied();
                }
                allocated_bytes = wide_allocated_bytes(self.engine.allocated_bytes());
            }
            if allocated_bytes > self.limits.hard_memory_bytes {
                #[cfg(feature = "parent-miss-kernel")]
                {
                    self.parent_miss_witness = None;
                }
                return Err(HashLifeAdvanceError::MemoryBudgetExceeded {
                    starting_generation,
                    requested_delta: generations,
                    completed_generations: self.current_generation - starting_generation,
                    requested_generation,
                    reached_generation: self.current_generation,
                    allocated_bytes,
                    limit_bytes: self.limits.hard_memory_bytes,
                });
            }
            #[cfg(all(feature = "pressure-jump-backoff", feature = "future-memory-audit"))]
            progress.report(self, "committed", segment_generation, step_exp);
            if stop_after_segment && remaining != 0 {
                break;
            }
        }
        let arena_epoch = self.engine.arena_epoch;
        if !defer_collection {
            self.current_root = self.engine.maybe_collect_active_run(
                self.current_root,
                self.limits.soft_memory_bytes,
                self.limits.hard_memory_bytes,
            );
        }
        if self.engine.arena_epoch != arena_epoch {
            self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
            self.previous_root = self.engine.retained_roots.last().copied();
        }
        let allocated_bytes = wide_allocated_bytes(self.engine.allocated_bytes());
        if allocated_bytes > self.limits.hard_memory_bytes {
            #[cfg(feature = "parent-miss-kernel")]
            {
                self.parent_miss_witness = None;
            }
            return Err(HashLifeAdvanceError::MemoryBudgetExceeded {
                starting_generation,
                requested_delta: generations,
                completed_generations: self.current_generation - starting_generation,
                requested_generation,
                reached_generation: self.current_generation,
                allocated_bytes,
                limit_bytes: self.limits.hard_memory_bytes,
            });
        }
        debug_assert!(stop_after_segment || self.current_generation == requested_generation);
        Ok(SessionAdvanceStats {
            requested_generations: generations,
            completed_generations: self.current_generation - starting_generation,
            starting_generation,
            reached_generation: self.current_generation,
        })
    }

    fn restore_segment_state(
        &mut self,
        root: Option<NodeId>,
        origin_x: Coord,
        origin_y: Coord,
        generation: u64,
        centered: bool,
    ) {
        self.current_root = root;
        self.current_origin_x = origin_x;
        self.current_origin_y = origin_y;
        self.current_generation = generation;
        self.root_is_centered = centered;
        self.clear_cached_samples();
    }

    fn crop_empty_outer_quadrants(&mut self) -> Result<(), u32> {
        let Some(mut root) = self.current_root else {
            return Ok(());
        };
        let Some((min_x, min_y, max_x, max_y)) =
            self.engine
                .node_bounds(root, self.current_origin_x, self.current_origin_y)
        else {
            return Ok(());
        };

        loop {
            let level = self.engine.node_columns.level(root);
            if level == 0 {
                break;
            }
            let child_size = 1_i64.checked_shl(level - 1).ok_or(level)?;
            let split_x = self.current_origin_x.checked_add(child_size).ok_or(level)?;
            let split_y = self.current_origin_y.checked_add(child_size).ok_or(level)?;
            let column = if max_x < split_x {
                0
            } else if min_x >= split_x {
                1
            } else {
                break;
            };
            let row = if max_y < split_y {
                0
            } else if min_y >= split_y {
                1
            } else {
                break;
            };
            root = self.engine.node_columns.quadrants(root)[row * 2 + column];
            if column != 0 {
                self.current_origin_x = self
                    .current_origin_x
                    .checked_add(child_size)
                    .or_invariant("HashLife cropped origin x overflow");
            }
            if row != 0 {
                self.current_origin_y = self
                    .current_origin_y
                    .checked_add(child_size)
                    .or_invariant("HashLife cropped origin y overflow");
            }
        }

        if self.current_root != Some(root) {
            self.current_root = Some(root);
            self.root_is_centered = false;
            self.clear_cached_samples();
        }
        Ok(())
    }

    fn ensure_centered_capacity(&mut self, desired_step_exp: u32) -> Result<(), u32> {
        let Some(mut root) = self.current_root else {
            return Ok(());
        };
        let initial_level = self.engine.node_columns.level(root);
        let initial_size = 1_i64.checked_shl(initial_level).ok_or(initial_level)?;
        let growth_margin = 1_i64
            .checked_shl(desired_step_exp)
            .ok_or(desired_step_exp)?;
        let origin_x = i128::from(self.current_origin_x);
        let origin_y = i128::from(self.current_origin_y);
        let input_size = i128::from(initial_size);
        let growth_margin = i128::from(growth_margin);
        let needs_live_margin = self
            .engine
            .node_bounds(root, self.current_origin_x, self.current_origin_y)
            .is_some_and(|(min_x, min_y, max_x, max_y)| {
                i128::from(min_x) - origin_x <= growth_margin
                    || i128::from(min_y) - origin_y <= growth_margin
                    || origin_x + input_size - 1 - i128::from(max_x) <= growth_margin
                    || origin_y + input_size - 1 - i128::from(max_y) <= growth_margin
            });
        let minimum_input_level = initial_level
            .checked_add(1 + u32::from(needs_live_margin))
            .ok_or(u32::MAX)?;
        let required_level = desired_step_exp
            .checked_add(2)
            .ok_or(u32::MAX)?
            .max(minimum_input_level);
        if required_level > MAX_COORD_ROOT_LEVEL {
            return Err(required_level);
        }

        loop {
            let level = self.engine.node_columns.level(root);
            let needs_expansion = !self.root_is_centered
                || level < desired_step_exp + 2
                || level < minimum_input_level;
            if !needs_expansion {
                break;
            }
            root = self.center_expand_root(root)?;
            self.current_root = Some(root);
            self.root_is_centered = true;
            self.clear_cached_samples();
        }
        Ok(())
    }

    fn center_expand_root(&mut self, root: NodeId) -> Result<NodeId, u32> {
        let level = self.engine.node_columns.level(root);
        if level >= MAX_COORD_ROOT_LEVEL {
            return Err(level + 1);
        }
        let child_size = if level == 0 {
            1
        } else {
            1_i64.checked_shl(level - 1).ok_or(level)?
        };
        let origin_x = self
            .current_origin_x
            .checked_sub(child_size)
            .ok_or(level + 1)?;
        let origin_y = self
            .current_origin_y
            .checked_sub(child_size)
            .ok_or(level + 1)?;
        RootGeometry::new(level + if level == 0 { 2 } else { 1 }, origin_x, origin_y)
            .map_err(|_| level + 1)?;
        let expanded = self.engine.centered_shell(root);
        if self.engine.allocation_failed() {
            return Err(level + 1);
        }
        self.current_origin_x = origin_x;
        self.current_origin_y = origin_y;
        Ok(expanded)
    }

    pub fn signature_checkpoint(&mut self) -> Option<&HashLifeStateCheckpoint> {
        self.try_signature_checkpoint().ok().flatten()
    }

    pub fn try_signature_checkpoint(
        &mut self,
    ) -> Result<Option<&HashLifeStateCheckpoint>, HashLifeGeometryError> {
        if self.sampled_checkpoint.is_none() {
            let Some(current_root) = self.current_root else {
                return Ok(None);
            };
            #[cfg(test)]
            {
                self.checkpoint_profile.metadata_reads += 1;
            }
            let current_level = self.engine.node_columns.level(current_root);
            let target_level = match self.checkpoint_level {
                Some(level) if current_level <= level => level,
                Some(_) => {
                    self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
                    current_level
                }
                None => current_level
                    .checked_add(1)
                    .filter(|level| *level <= MAX_COORD_ROOT_LEVEL)
                    .unwrap_or(current_level),
            };
            self.checkpoint_level = Some(target_level);

            let saved_origin = (self.current_origin_x, self.current_origin_y);
            let mut root = current_root;
            while self.engine.node_columns.level(root) < target_level {
                let Ok(expanded) = self.center_expand_root(root) else {
                    root = current_root;
                    self.current_origin_x = saved_origin.0;
                    self.current_origin_y = saved_origin.1;
                    self.checkpoint_level = Some(current_level);
                    break;
                };
                root = expanded;
            }
            let origin = (self.current_origin_x, self.current_origin_y);
            self.current_origin_x = saved_origin.0;
            self.current_origin_y = saved_origin.1;

            let level = self.engine.node_columns.level(root);
            let geometry = RootGeometry::new(level, origin.0, origin.1)?;
            let root_span = Coord::try_from(geometry.level.span()).map_err(|_| {
                HashLifeGeometryError::CoordinateRangeExceeded { axis: "checkpoint" }
            })?;
            self.sampled_checkpoint = Some(Some(HashLifeStateCheckpoint {
                generation: self.current_generation,
                origin,
                identity: HashLifeStateIdentity {
                    session: self.checkpoint_session,
                    epoch: self.checkpoint_epoch,
                    root: u64::from(root),
                    level,
                    #[cfg(feature = "resumable-gc")]
                    slot_generation: self.engine.node_columns.slot_generation(root),
                },
                population: self.engine.node_columns.population(root),
                root_span,
            }));
        }
        Ok(self.sampled_checkpoint.as_ref().and_then(Option::as_ref))
    }

    pub fn export_snapshot_string(&mut self) -> Result<Option<String>, HashLifeSnapshotError> {
        if self.current_root.is_none() {
            return Ok(None);
        }
        Err(HashLifeSnapshotError::new(
            "text snapshot export was removed; use binary snapshot bytes",
        ))
    }

    pub fn export_snapshot_owned(
        &mut self,
    ) -> Result<Option<super::OwnedHashLifeSnapshot>, HashLifeSnapshotError> {
        let mut bytes = Vec::new();
        if !self.write_snapshot(&mut bytes)? {
            return Ok(None);
        }
        Ok(Some(super::OwnedHashLifeSnapshot { bytes }))
    }

    pub fn write_snapshot(
        &mut self,
        writer: &mut impl Write,
    ) -> Result<bool, HashLifeSnapshotError> {
        self.write_binary_snapshot(writer)
    }

    pub fn write_binary_snapshot(
        &mut self,
        writer: &mut dyn Write,
    ) -> Result<bool, HashLifeSnapshotError> {
        let Some(root) = self.current_root else {
            return Ok(false);
        };
        let estimated_bytes = (self.engine.node_count() as u128)
            .saturating_mul(128)
            .saturating_add(1024);
        self.allocation_gate
            .check(HashLifeAllocationClass::SnapshotExport, estimated_bytes)
            .map_err(|_| HashLifeSnapshotError::allocation(estimated_bytes))?;
        self.engine
            .begin_allocation_transaction(self.limits.hard_memory_bytes);
        let result = self.engine.write_binary_snapshot(
            root,
            self.current_origin_x,
            self.current_origin_y,
            self.current_generation,
            writer,
        );
        if let Some(failure) = self.engine.take_allocation_failure() {
            let requested_bytes = match failure {
                EngineAllocationFailure::Allocation { requested_bytes } => requested_bytes,
                _ => 0,
            };
            return Err(HashLifeSnapshotError::allocation(requested_bytes));
        }
        result.map(|()| true)
    }

    pub fn extract_grid(
        &mut self,
        policy: GridExtractionPolicy,
    ) -> Result<BitGrid, GridExtractionError> {
        let root = self.current_root.ok_or(GridExtractionError::NotLoaded)?;
        #[cfg(test)]
        {
            self.sample_materializations += 1;
        }
        let grid =
            self.engine
                .node_to_grid(root, self.current_origin_x, self.current_origin_y, policy)?;
        if matches!(policy, GridExtractionPolicy::FullGridIfUnder { .. }) {
            self.engine
                .stats
                .materialization
                .session_full_grid_materializations += 1;
        }
        Ok(grid)
    }

    pub fn finish(&mut self) {
        self.finish_active_run();
        self.engine.retained_roots.clear();
        self.current_root = None;
        self.current_generation = 0;
        self.checkpoint_level = None;
        self.sampled_bounds = None;
        self.sampled_checkpoint = None;
    }

    pub(crate) fn record_oracle_confirmation_materialization(&mut self) {
        self.engine
            .stats
            .materialization
            .oracle_confirmation_materializations += 1;
    }

    fn clear_cached_samples(&mut self) {
        self.sampled_bounds = None;
        self.sampled_checkpoint = None;
    }
}
