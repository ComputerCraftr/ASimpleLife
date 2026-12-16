//! Pollable admission for the optional reserved one-tick stream.
use super::{HashLifeOwnedAdvance, HashLifeSession};
use crate::hashlife::gc::shape_mark::shape_workspace_reservation_bytes;
use crate::hashlife::memory::BatchPreparation;
use crate::hashlife::node::join_preflight::JoinWorkspace;
use std::mem::size_of;

pub(super) struct Preparation {
    low: usize,
    high: usize,
    workspace: Vec<JoinWorkspace>,
    #[cfg(feature = "pooled-loader-scratch")]
    shared_claim: Option<crate::hashlife::arena::block_pool::JoinClaim>,
    #[cfg(feature = "pooled-loader-scratch")]
    shared_previous_published: bool,
    active: bool,
    existing_workspace: bool,
    row_limit: usize,
    provisioned: bool,
    ready: bool,
    #[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
    shared_audit_stage: usize,
    limit: u128,
}

fn stage_batch(
    engine: &mut crate::hashlife::HashLifeEngine,
    shape_rows: usize,
    rows: usize,
    limit: u128,
    hard_limit: u128,
    join_bytes: u128,
) -> Option<BatchPreparation> {
    let shape = {
        #[cfg(feature = "future-memory-audit")]
        let _site = crate::hashlife::memory::enter_allocation_audit_site(2);
        engine
            .stage_shape_mark_workspace(shape_rows, limit.saturating_sub(join_bytes))
            .ok()?
    };
    let workspace_bytes = join_bytes
        + shape
            .as_ref()
            .map_or(0, |value| value.allocated_bytes() as u128);
    engine.begin_allocation_transaction(limit);
    if !engine.reserve_transient_bytes(workspace_bytes) {
        if let Some(shape) = shape {
            engine.discard_shape_mark_cursor(shape);
        }
        let _ = engine.take_allocation_failure();
        engine.allocation_hard_limit = hard_limit;
        return None;
    }
    engine.record_transient_replacement(0, workspace_bytes);
    let mut batch = match engine.begin_step_node_batch(rows) {
        Ok(Some(batch)) => batch,
        Ok(None) | Err(_) => {
            if let Some(shape) = shape {
                engine.discard_shape_mark_cursor(shape);
            }
            engine.release_compact_index_preparation(workspace_bytes);
            let _ = engine.take_allocation_failure();
            engine.allocation_hard_limit = hard_limit;
            return None;
        }
    };
    batch.attach_workspaces(shape, None, workspace_bytes);
    Some(batch)
}

impl Preparation {
    pub(super) fn begin(session: &HashLifeSession, generations: u64) -> Option<Self> {
        if generations != 1
            || session.current_root.is_none()
            || !session.engine.at_gc_safepoint()
            || session.engine.retained_roots.as_slice() != [session.current_root?]
            || session.pending_shape_reclaim.is_some()
        {
            return None;
        }
        let limit = session
            .limits
            .hard_memory_bytes
            .checked_sub(size_of::<HashLifeOwnedAdvance>() as u128)?;
        let available = limit.checked_sub(session.allocated_bytes())?;
        let high = usize::try_from(available)
            .unwrap_or(usize::MAX)
            .min(session.engine.node_count().max(1))
            .min(
                session
                    .engine
                    .id_capacity
                    .node_count
                    .saturating_sub(session.engine.node_count()),
            );
        // When more than half of the cap is already retained, avoid a large
        // speculative batch. Joins can request bounded growth on actual need.
        let high = if session.allocated_bytes() > session.limits.hard_memory_bytes / 2 {
            high.min(256)
        } else {
            high
        };
        (high > 0).then_some(Self {
            low: 0,
            high,
            workspace: Vec::new(),
            #[cfg(feature = "pooled-loader-scratch")]
            shared_claim: None,
            #[cfg(feature = "pooled-loader-scratch")]
            shared_previous_published: false,
            active: false,
            existing_workspace: false,
            row_limit: 0,
            provisioned: false,
            ready: false,
            #[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
            shared_audit_stage: 0,
            limit,
        })
    }

    fn take_workspace(
        &mut self,
        engine: &mut crate::hashlife::HashLifeEngine,
    ) -> Option<JoinWorkspace> {
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let _ = engine;
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some(claim) = self.shared_claim {
            return engine.node_columns.take_pool_join(claim);
        }
        self.workspace.pop()
    }

    fn restore_workspace(
        &mut self,
        engine: &mut crate::hashlife::HashLifeEngine,
        workspace: &mut Option<JoinWorkspace>,
    ) -> bool {
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let _ = engine;
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some(claim) = self.shared_claim {
            return engine.node_columns.put_pool_join(claim, workspace);
        }
        if self.workspace.capacity() != 1 || !self.workspace.is_empty() {
            return false;
        }
        let Some(workspace) = workspace.take() else {
            return false;
        };
        self.workspace.push(workspace);
        true
    }

    fn stage_legacy_workspace(
        &mut self,
        engine: &mut crate::hashlife::HashLifeEngine,
        shape_rows: usize,
        hard_limit: u128,
    ) -> bool {
        let mut workspace = std::mem::take(&mut engine.node_columns.join_workspace);
        let existing = workspace.capacity() != 0;
        if !existing {
            #[cfg(feature = "future-memory-audit")]
            let _site = crate::hashlife::memory::enter_allocation_audit_site(1);
            if workspace.try_reserve_exact(1).is_err() || workspace.capacity() != 1 {
                return false;
            }
        }
        if workspace.capacity() != 1 || workspace.iter().any(|slot| slot.growth.is_some()) {
            engine.node_columns.join_workspace = workspace;
            return false;
        }
        workspace.clear();
        workspace.push(JoinWorkspace::default());
        let Some(batch) = stage_batch(
            engine,
            shape_rows,
            self.low,
            self.limit,
            hard_limit,
            size_of::<JoinWorkspace>() as u128,
        ) else {
            if existing {
                engine.node_columns.join_workspace = workspace;
            }
            return false;
        };
        workspace[0].growth = Some(batch);
        self.workspace = workspace;
        self.existing_workspace = existing;
        true
    }

    #[cfg(feature = "future-memory-audit")]
    pub(super) fn audit_preparation_stage(&self) -> usize {
        if !self.active {
            if self.high > self.low { 1 } else { 2 }
        } else if self.ready {
            6
        } else {
            #[cfg(feature = "pooled-loader-scratch")]
            if self.shared_claim.is_some() {
                return self.shared_audit_stage;
            }
            self.workspace
                .first()
                .and_then(|slot| slot.growth.as_ref())
                .map_or(0, BatchPreparation::audit_preparation_stage)
        }
    }

    fn fits(&self, session: &HashLifeSession, additional: usize) -> bool {
        let engine = &session.engine;
        let appended = additional.saturating_sub(engine.canonical_caches.free_shape_count);
        if engine
            .canonical_caches
            .shapes
            .len()
            .checked_add(appended)
            .is_none_or(|required| required > engine.id_capacity.canonical_count)
        {
            return false;
        }
        let Some(rows) = engine
            .canonical_caches
            .shapes
            .len()
            .max(engine.node_count())
            .checked_add(additional)
        else {
            return false;
        };
        let Some(shape_workspace) = shape_workspace_reservation_bytes(rows) else {
            return false;
        };
        let Some(row_bytes) = engine
            .canonical_caches
            .shapes
            .staged_growth_reservation_bytes(appended)
        else {
            return false;
        };
        let Ok(shape_index) = engine
            .canonical_caches
            .shape_intern
            .reservation_bytes(additional)
        else {
            return false;
        };
        let Ok(node_index) = engine.intern.reservation_bytes(additional) else {
            return false;
        };
        let join = if engine.node_columns.join_workspace.capacity() == 0 {
            #[cfg(feature = "pooled-loader-scratch")]
            if engine.node_columns.pool_join_available() {
                0
            } else {
                size_of::<JoinWorkspace>() as u128
            }
            #[cfg(not(feature = "pooled-loader-scratch"))]
            {
                size_of::<JoinWorkspace>() as u128
            }
        } else {
            0
        };
        [
            session.allocated_bytes(),
            shape_workspace,
            row_bytes,
            shape_index,
            node_index,
            engine
                .node_columns
                .staged_growth_reservation_bytes(additional)
                .unwrap_or(u128::MAX),
            engine
                .node_columns
                .provision_pool_bytes(additional)
                .unwrap_or(u128::MAX),
            join,
        ]
        .into_iter()
        .try_fold(0_u128, u128::checked_add)
        .is_some_and(|sum| sum <= self.limit)
    }

    /// Reserve raw capacity during a separately timed acquisition. No index
    /// initialization or semantic state is published by this operation.
    pub(super) fn poll_acquisition(&mut self, session: &mut HashLifeSession) -> Option<bool> {
        if !self.active && self.high > self.low {
            let mid = self.low + (self.high - self.low).div_ceil(2);
            if self.fits(session, mid) {
                self.low = mid;
            } else {
                self.high = mid - 1;
            }
            return None;
        }
        if !self.active {
            if self.low == 0 {
                return Some(false);
            }
            let engine = &mut session.engine;
            let Some(shape_rows) = engine
                .canonical_caches
                .shapes
                .len()
                .max(engine.node_count())
                .checked_add(self.low)
            else {
                return Some(false);
            };
            #[cfg(feature = "pooled-loader-scratch")]
            let shared = {
                self.shared_previous_published = engine.node_columns.pool_join_is_published();
                engine.node_columns.reserve_pool_join()
            };
            #[cfg(feature = "pooled-loader-scratch")]
            if let Some(claim) = shared {
                self.shared_claim = Some(claim);
                let Some(mut workspace) = self.take_workspace(engine) else {
                    let _ = engine
                        .node_columns
                        .release_pool_join(claim, self.shared_previous_published);
                    self.shared_claim = None;
                    return Some(false);
                };
                if workspace.growth.is_some() {
                    let mut workspace = Some(workspace);
                    let _ = self.restore_workspace(engine, &mut workspace);
                    let _ = engine
                        .node_columns
                        .release_pool_join(claim, self.shared_previous_published);
                    self.shared_claim = None;
                    return Some(false);
                }
                workspace = JoinWorkspace::default();
                let Some(batch) = stage_batch(
                    engine,
                    shape_rows,
                    self.low,
                    self.limit,
                    session.limits.hard_memory_bytes,
                    0,
                ) else {
                    let mut workspace = Some(workspace);
                    let _ = self.restore_workspace(engine, &mut workspace);
                    let _ = engine
                        .node_columns
                        .release_pool_join(claim, self.shared_previous_published);
                    self.shared_claim = None;
                    return Some(false);
                };
                workspace.growth = Some(batch);
                #[cfg(feature = "future-memory-audit")]
                {
                    self.shared_audit_stage = workspace
                        .growth
                        .as_ref()
                        .map_or(0, BatchPreparation::audit_preparation_stage);
                }
                let mut workspace = Some(workspace);
                if !self.restore_workspace(engine, &mut workspace) {
                    if let Some(batch) = workspace.as_mut().and_then(|value| value.growth.take()) {
                        engine.abort_atomic_node_batch(batch);
                    }
                    engine.allocation_hard_limit = session.limits.hard_memory_bytes;
                    self.shared_claim = None;
                    return Some(false);
                }
            } else {
                if !self.stage_legacy_workspace(
                    engine,
                    shape_rows,
                    session.limits.hard_memory_bytes,
                ) {
                    return Some(false);
                }
            }
            #[cfg(not(feature = "pooled-loader-scratch"))]
            if !self.stage_legacy_workspace(engine, shape_rows, session.limits.hard_memory_bytes) {
                return Some(false);
            }
            self.row_limit = engine.node_count().saturating_add(self.low);
            self.active = true;
            return None;
        }
        if self.provisioned {
            return Some(true);
        }
        let engine = &mut session.engine;
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        let Some(mut workspace) = self.take_workspace(engine) else {
            self.abort(session);
            return Some(false);
        };
        let outcome = workspace
            .growth
            .as_mut()
            .map(|batch| engine.poll_batch_provision(batch, &mut budget));
        #[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
        if self.shared_claim.is_some() {
            self.shared_audit_stage = workspace
                .growth
                .as_ref()
                .map_or(0, BatchPreparation::audit_preparation_stage);
        }
        let mut workspace = Some(workspace);
        if !self.restore_workspace(engine, &mut workspace) {
            if let Some(batch) = workspace.as_mut().and_then(|value| value.growth.take()) {
                engine.abort_atomic_node_batch(batch);
            }
            engine.allocation_hard_limit = session.limits.hard_memory_bytes;
            return Some(false);
        }
        match outcome {
            Some(Ok(false)) => None,
            Some(Err(_)) | None => {
                self.abort(session);
                Some(false)
            }
            Some(Ok(true)) => {
                self.provisioned = true;
                Some(true)
            }
        }
    }

    /// None means one bounded slice is complete; Some indicates admission.
    pub(super) fn poll(&mut self, session: &mut HashLifeSession) -> Option<bool> {
        if !self.provisioned {
            return match self.poll_acquisition(session) {
                Some(true) => None,
                result => result,
            };
        }
        let engine = &mut session.engine;
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        let Some(mut workspace) = self.take_workspace(engine) else {
            self.abort(session);
            return Some(false);
        };
        if !self.ready {
            let outcome = workspace
                .growth
                .as_mut()
                .map(|batch| engine.poll_atomic_node_batch(batch, &mut budget));
            #[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
            if self.shared_claim.is_some() {
                self.shared_audit_stage = workspace
                    .growth
                    .as_ref()
                    .map_or(0, BatchPreparation::audit_preparation_stage);
            }
            let mut workspace = Some(workspace);
            if !self.restore_workspace(engine, &mut workspace) {
                if let Some(batch) = workspace.as_mut().and_then(|value| value.growth.take()) {
                    engine.abort_atomic_node_batch(batch);
                }
                engine.allocation_hard_limit = session.limits.hard_memory_bytes;
                return Some(false);
            }
            match outcome {
                Some(Ok(false)) => return None,
                Some(Err(_)) | None => {
                    self.abort(session);
                    return Some(false);
                }
                Some(Ok(true)) => {
                    self.ready = true;
                    return None;
                }
            }
        }
        let published = engine.publish_atomic_node_batch(&mut workspace.growth, &mut budget);
        #[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
        if self.shared_claim.is_some() {
            self.shared_audit_stage = workspace
                .growth
                .as_ref()
                .map_or(0, BatchPreparation::audit_preparation_stage);
        }
        let mut workspace = Some(workspace);
        if !self.restore_workspace(engine, &mut workspace) {
            if let Some(batch) = workspace.as_mut().and_then(|value| value.growth.take()) {
                engine.abort_atomic_node_batch(batch);
            }
            engine.allocation_hard_limit = session.limits.hard_memory_bytes;
            return Some(false);
        }
        if !published {
            self.abort(session);
            return Some(false);
        }
        self.active = false;
        #[cfg(feature = "pooled-loader-scratch")]
        if let Some(claim) = self.shared_claim.take() {
            if !engine.node_columns.release_pool_join(claim, true) {
                let _ = engine.take_allocation_failure();
                engine.allocation_hard_limit = session.limits.hard_memory_bytes;
                session
                    .memory_budget
                    .sync_retained(session.allocated_bytes());
                return Some(false);
            }
        } else {
            engine.node_columns.join_workspace = std::mem::take(&mut self.workspace);
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            engine.node_columns.join_workspace = std::mem::take(&mut self.workspace);
        }
        let failed = engine.take_allocation_failure().is_some();
        engine.allocation_hard_limit = session.limits.hard_memory_bytes;
        session
            .memory_budget
            .sync_retained(session.allocated_bytes());
        if failed {
            return Some(false);
        }
        session.capture_step_rows(self.row_limit);
        Some(true)
    }

    #[cfg(test)]
    pub(super) fn has_active_batch(&self) -> bool {
        self.active
    }

    pub(super) fn abort(&mut self, session: &mut HashLifeSession) {
        if self.active {
            let engine = &mut session.engine;
            if let Some(mut workspace) = self.take_workspace(engine) {
                if let Some(batch) = workspace.growth.take() {
                    engine.abort_atomic_node_batch(batch);
                }
                let mut workspace = Some(workspace);
                let _ = self.restore_workspace(engine, &mut workspace);
            }
            let _ = engine.take_allocation_failure();
            engine.allocation_hard_limit = session.limits.hard_memory_bytes;
            #[cfg(feature = "pooled-loader-scratch")]
            if let Some(claim) = self.shared_claim.take() {
                let _ = engine
                    .node_columns
                    .release_pool_join(claim, self.shared_previous_published);
            } else if self.existing_workspace {
                engine.node_columns.join_workspace = std::mem::take(&mut self.workspace);
            } else {
                self.workspace = Vec::new();
            }
            #[cfg(not(feature = "pooled-loader-scratch"))]
            if self.existing_workspace {
                engine.node_columns.join_workspace = std::mem::take(&mut self.workspace);
            } else {
                self.workspace = Vec::new();
            }
            self.active = false;
            session
                .memory_budget
                .sync_retained(session.allocated_bytes());
        }
    }
}

#[cfg(feature = "future-memory-audit")]
impl HashLifeSession {
    /// Fixed-size diagnostics for the optional automatic admission, read before auditing.
    pub fn audit_auto_preparation_context(&self) -> (bool, bool, bool, bool, bool, bool) {
        let index = &self.engine.intern;
        let batch = index.len().div_ceil(16).max(1);
        let forecast = self.engine.node_count() > self.engine.last_collection.nodes
            && index.reservation_bytes(batch).is_ok_and(|bytes| bytes != 0);
        (
            self.current_root.is_some(),
            self.engine.at_gc_safepoint(),
            self.current_root
                .is_some_and(|root| self.engine.retained_roots.as_slice() == [root]),
            self.allocated_bytes() >= self.limits.soft_memory_bytes,
            forecast,
            self.pending_shape_reclaim.is_none(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::Preparation;
    use crate::RequiredExt;
    use crate::generators::random_soup;
    use crate::hashlife::{HashLifeAdvancePoll, HashLifeLimits, HashLifeSession};
    use crate::life::step_grid;

    #[test]
    fn cancellation_during_preparation_discards_all_private_storage() {
        let grid = random_soup(24, 24, 37, 0x93);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&grid).or_invariant("load");
        let before = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: before,
            hard_memory_bytes: before + 4_000_000,
        });
        let root = session.current_root;
        let mut preparation = Preparation::begin(&session, 1).or_invariant("preparation");
        for _ in 0..100 {
            assert!(preparation.poll(&mut session).is_none());
            if preparation.active {
                break;
            }
        }
        assert!(preparation.active);
        preparation.abort(&mut session);
        assert_eq!(session.engine.allocation_transient_reserved, 0);
        assert_eq!(session.current_root, root);
        assert_eq!(session.allocated_bytes(), before);
        assert_eq!(session.sample_grid().or_invariant("unchanged"), grid);
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[test]
    fn cancellation_releases_staged_pooled_shape_bitmap() {
        use crate::hashlife::GridPreparationPoll;

        let original = random_soup(24, 24, 37, 0x93);
        let source = random_soup(320, 320, 35, 31);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&original).or_invariant("load");
        let mut loading = session.into_grid_preparation(source);
        while let GridPreparationPoll::Pending { .. } = loading.poll(false).or_invariant("prepare")
        {
        }
        let (mut session, _) = loading.into_parts();
        let before = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: before,
            hard_memory_bytes: before + 4_000_000,
        });
        let root = session.current_root;
        let mut preparation = Preparation::begin(&session, 1).or_invariant("preparation");
        for _ in 0..100 {
            assert!(preparation.poll(&mut session).is_none());
            if preparation.active {
                break;
            }
        }
        assert!(preparation.active);
        assert!(!session.engine.node_columns.pool_join_available());
        assert!(session.engine.node_columns.claim_shape_pool(1).is_none());
        preparation.abort(&mut session);
        assert!(session.engine.node_columns.pool_join_available());
        let claim = session
            .engine
            .node_columns
            .claim_shape_pool(1)
            .or_invariant("released bitmap");
        assert!(session.engine.node_columns.release_shape_pool(claim));
        assert_eq!(session.engine.allocation_transient_reserved, 0);
        assert_eq!(session.current_root, root);
        assert_eq!(session.allocated_bytes(), before);
        assert_eq!(session.sample_grid().or_invariant("unchanged"), original);
    }

    #[cfg(feature = "pooled-loader-scratch")]
    #[test]
    fn shared_join_preparation_republishes_without_a_legacy_workspace() {
        use crate::hashlife::GridPreparationPoll;

        let original = random_soup(24, 24, 37, 0x93);
        let source = random_soup(320, 320, 35, 31);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&original).or_invariant("load");
        let mut loading = session.into_grid_preparation(source);
        while let GridPreparationPoll::Pending { .. } = loading.poll(false).or_invariant("prepare")
        {
        }
        let (mut session, _) = loading.into_parts();
        let before = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: before,
            hard_memory_bytes: before + 4_000_000,
        });
        for _ in 0..2 {
            let mut preparation = Preparation::begin(&session, 1).or_invariant("preparation");
            let mut result = None;
            for _ in 0..100_000 {
                if let Some(done) = preparation.poll(&mut session) {
                    result = Some(done);
                    break;
                }
            }
            assert_eq!(result, Some(true));
            assert!(session.engine.node_columns.pool_join_is_published());
            assert_eq!(session.engine.node_columns.join_workspace.capacity(), 0);
            assert!(session.engine.node_columns.join_ready());
            assert_eq!(
                session.sample_grid().or_invariant("unchanged root"),
                original
            );
        }
    }

    #[test]
    fn owned_advance_cancels_active_preparation_without_replacing_the_root() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let grid = random_soup(24, 24, 37, 0x61);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&grid).or_invariant("load");
        let before = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: before,
            hard_memory_bytes: before + 4_000_000,
        });
        let pause = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let mut advance = session.into_polled_advance_interruptible(1, Arc::clone(&pause), stop);
        for _ in 0..100 {
            assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
            if advance.active_preparation() {
                break;
            }
        }
        assert!(advance.active_preparation());
        pause.store(true, Ordering::Relaxed);
        assert!(matches!(
            advance.poll(),
            HashLifeAdvancePoll::Complete(Err(crate::hashlife::HashLifeAdvanceError::Cancelled {
                reached_generation: 0,
                ..
            }))
        ));
        let mut session = advance.into_session();
        assert_eq!(session.engine.allocation_transient_reserved, 0);
        assert_eq!(session.allocated_bytes(), before);
        assert_eq!(session.generation(), 0);
        assert_eq!(session.sample_grid().or_invariant("unchanged"), grid);
    }

    #[test]
    fn known_cap_acquisition_reports_cancellation_and_restores_session() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let grid = random_soup(24, 24, 37, 0x46);
        let mut session = HashLifeSession::with_limits(HashLifeLimits {
            soft_memory_bytes: 3_000_000,
            hard_memory_bytes: 4_000_000,
        });
        session.try_load_grid(&grid).or_invariant("load");
        let before = session.allocated_bytes();
        let pause = Arc::new(AtomicBool::new(false));
        let mut advance = session.into_polled_advance_interruptible(
            1,
            Arc::clone(&pause),
            Arc::new(AtomicBool::new(false)),
        );
        for _ in 0..100 {
            assert!(advance.poll_reserved_acquisition().is_none());
            if advance.active_preparation() {
                break;
            }
        }
        assert!(advance.active_preparation());
        pause.store(true, Ordering::Relaxed);
        assert!(matches!(
            advance.poll_reserved_acquisition(),
            Some(Err(crate::hashlife::HashLifeAdvanceError::Cancelled {
                reached_generation: 0,
                ..
            }))
        ));
        let mut session = advance.into_session();
        assert_eq!(session.allocated_bytes(), before);
        assert_eq!(session.sample_grid().or_invariant("unchanged"), grid);
    }

    #[test]
    fn known_cap_acquisition_reserves_before_exact_advance() {
        let grid = random_soup(24, 24, 37, 0x35);
        let expected = step_grid(&grid);
        let mut session = HashLifeSession::with_limits(HashLifeLimits {
            soft_memory_bytes: 3_000_000,
            hard_memory_bytes: 4_000_000,
        });
        session.try_load_grid(&grid).or_invariant("load");
        let mut advance = session.into_polled_advance(1);
        let mut provisioned = false;
        for _ in 0..10_000 {
            match advance.poll_reserved_acquisition() {
                None => {}
                Some(ready) => {
                    provisioned = ready.or_invariant("acquisition");
                    break;
                }
            }
        }
        assert!(provisioned, "known-cap acquisition must admit this fixture");
        assert!(!advance.has_prepared_stream());
        for _ in 0..100_000 {
            match advance.poll() {
                HashLifeAdvancePoll::Pending => {}
                HashLifeAdvancePoll::Complete(result) => {
                    result.or_invariant("advance");
                    let mut session = advance.into_session();
                    assert_eq!(session.generation(), 1);
                    assert_eq!(session.sample_grid().or_invariant("result"), expected);
                    return;
                }
            }
        }
        crate::invariant_failure!("advance did not finish");
    }

    #[test]
    fn automatic_admission_publishes_exact_one_tick() {
        let grid = random_soup(24, 24, 37, 0x74);
        let expected = step_grid(&grid);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&grid).or_invariant("load");
        let before = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: before,
            hard_memory_bytes: before + 4_000_000,
        });
        let mut advance = session.into_polled_advance(1);
        let mut admitted = false;
        for _ in 0..100_000 {
            admitted |= advance.has_prepared_stream();
            match advance.poll() {
                HashLifeAdvancePoll::Pending => {}
                HashLifeAdvancePoll::Complete(result) => {
                    result.or_invariant("advance");
                    assert!(admitted, "automatic stream did not dispatch");
                    let mut session = advance.into_session();
                    assert_eq!(session.generation(), 1);
                    assert_eq!(session.sample_grid().or_invariant("result"), expected);
                    let mut snapshot = Vec::new();
                    session
                        .write_binary_snapshot(&mut snapshot)
                        .or_invariant("snapshot");
                    let mut restored = HashLifeSession::new();
                    restored.set_limits(session.limits());
                    restored
                        .load_binary_snapshot_reader(snapshot.as_slice())
                        .or_invariant("reload");
                    assert_eq!(restored.generation(), 1);
                    assert_eq!(restored.sample_grid().or_invariant("restored"), expected);
                    return;
                }
            }
        }
        crate::invariant_failure!("advance did not finish");
    }
}

#[cfg(test)]
mod reclaimed_forecast_tests {
    use super::Preparation;
    use crate::RequiredExt;
    use crate::generators::random_soup;
    use crate::hashlife::{HashLifeSession, HashLifeShapeMarkPoll, HashLifeShapeReclaimPoll};

    #[test]
    fn admission_accounts_for_actually_reclaimed_shape_rows() {
        let mut session = HashLifeSession::new();
        let mut grid = random_soup(96, 96, 37, 0x2398_1827);
        session.try_load_grid(&grid).or_invariant("first root");
        grid.set(47, 47, !grid.get(47, 47));
        session.try_load_grid(&grid).or_invariant("edited root");
        while session.poll_gc_mark().is_none() {}
        loop {
            match session.poll_gc_shape_mark() {
                HashLifeShapeMarkPoll::Pending => {}
                HashLifeShapeMarkPoll::Complete { .. } => break,
                HashLifeShapeMarkPoll::Unavailable => crate::invariant_failure!("mark admitted"),
            }
        }
        let mut guard = session
            .begin_gc_shape_reclamation()
            .or_invariant("reclaim admitted");
        let free_rows = loop {
            match guard.poll() {
                HashLifeShapeReclaimPoll::Pending => {}
                HashLifeShapeReclaimPoll::Complete { free_rows } => break free_rows,
                HashLifeShapeReclaimPoll::Unavailable => crate::invariant_failure!("reclaim valid"),
            }
        };
        drop(guard);
        assert!(free_rows > 0);
        let rows = &session.engine.canonical_caches.shapes;
        let (additional, saved) = (1..100_000)
            .find_map(|additional| {
                let old = rows.staged_growth_reservation_bytes(additional)?;
                let corrected =
                    rows.staged_growth_reservation_bytes(additional.saturating_sub(free_rows))?;
                (old > corrected).then_some((additional, old - corrected))
            })
            .or_invariant("a growth boundary distinguishes reclaimed rows");
        let mut preparation = Preparation {
            low: 0,
            high: 0,
            workspace: Vec::new(),
            #[cfg(feature = "pooled-loader-scratch")]
            shared_claim: None,
            #[cfg(feature = "pooled-loader-scratch")]
            shared_previous_published: false,
            #[cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]
            shared_audit_stage: 0,
            active: false,
            existing_workspace: false,
            row_limit: 0,
            provisioned: false,
            ready: false,
            limit: u128::from(u64::MAX),
        };
        assert!(preparation.fits(&session, additional));
        let mut low = 0_u128;
        let mut high = preparation.limit;
        while low < high {
            let middle = low + (high - low) / 2;
            preparation.limit = middle;
            if preparation.fits(&session, additional) {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        preparation.limit = low;
        assert!(preparation.fits(&session, additional));
        preparation.limit = low.saturating_sub(saved);
        assert!(!preparation.fits(&session, additional));
        assert_eq!(session.sample_grid().or_invariant("root preserved"), grid);
    }
}
