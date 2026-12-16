//! Transactional capacity admission for a prepared, still-owned grid.
use super::{GridPreparationError, HashLifeGridPreparation, HashLifeSession, Phase, SLICE_UNITS};
use crate::hashlife::memory::BatchPreparation;

pub(super) struct GridAdmission {
    low: usize,
    high: usize,
    pub(super) limit: u128,
    batch: Option<BatchPreparation>,
    provisioned: bool,
    ready: bool,
}

impl GridAdmission {
    #[cfg(test)]
    pub(super) fn has_active_batch(&self) -> bool {
        self.batch.is_some()
    }

    fn fits(&self, session: &HashLifeSession, additional: usize) -> bool {
        let engine = &session.engine;
        let appended = additional.saturating_sub(engine.canonical_caches.free_shape_count);
        if engine
            .canonical_caches
            .shapes
            .len()
            .checked_add(appended)
            .is_none_or(|n| n > engine.id_capacity.canonical_count)
        {
            return false;
        }
        let Some(rows) = engine
            .canonical_caches
            .shapes
            .staged_growth_reservation_bytes(appended)
        else {
            return false;
        };
        let Some(arena) = engine
            .node_columns
            .staged_growth_reservation_bytes(additional)
        else {
            return false;
        };
        let Some(pool) = engine.node_columns.provision_pool_bytes(additional) else {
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
        [
            session.allocated_bytes(),
            rows,
            arena,
            pool,
            shape_index,
            node_index,
        ]
        .into_iter()
        .try_fold(0_u128, u128::checked_add)
        .is_some_and(|sum| sum <= self.limit)
    }

    pub(super) fn abort(&mut self, session: &mut HashLifeSession) {
        if let Some(batch) = self.batch.take() {
            session.engine.abort_atomic_node_batch(batch);
            let _ = session.engine.take_allocation_failure();
            session.engine.allocation_hard_limit = session.limits.hard_memory_bytes;
            session
                .memory_budget
                .sync_retained(session.allocated_bytes());
        }
    }

    fn poll(&mut self, session: &mut HashLifeSession) -> Option<bool> {
        if self.batch.is_none() && self.high > self.low {
            let mid = self.low + (self.high - self.low).div_ceil(2);
            if self.fits(session, mid) {
                self.low = mid;
            } else {
                self.high = mid - 1;
            }
            return None;
        }
        if self.batch.is_none() {
            if self.low == 0 {
                return Some(false);
            }
            session.engine.begin_allocation_transaction(self.limit);
            match session.engine.begin_step_node_batch(self.low) {
                Ok(Some(batch)) => {
                    self.batch = Some(batch);
                    return None;
                }
                Ok(None) | Err(_) => {
                    let _ = session.engine.take_allocation_failure();
                    session.engine.allocation_hard_limit = session.limits.hard_memory_bytes;
                    return Some(false);
                }
            }
        }
        let mut budget = SLICE_UNITS;
        if !self.provisioned {
            let batch = self.batch.as_mut()?;
            match session.engine.poll_batch_provision(batch, &mut budget) {
                Ok(false) => return None,
                Ok(true) => {
                    self.provisioned = true;
                    return None;
                }
                Err(_) => {
                    self.abort(session);
                    return Some(false);
                }
            }
        }
        if !self.ready {
            let batch = self.batch.as_mut()?;
            match session.engine.poll_atomic_node_batch(batch, &mut budget) {
                Ok(false) => return None,
                Ok(true) => {
                    self.ready = true;
                    return None;
                }
                Err(_) => {
                    self.abort(session);
                    return Some(false);
                }
            }
        }
        if !session
            .engine
            .publish_atomic_node_batch(&mut self.batch, &mut budget)
        {
            self.abort(session);
            return Some(false);
        }
        let failed = session.engine.take_allocation_failure().is_some();
        session.engine.allocation_hard_limit = session.limits.hard_memory_bytes;
        session
            .memory_budget
            .sync_retained(session.allocated_bytes());
        Some(!failed)
    }
}

impl HashLifeGridPreparation {
    /// Begin staging capacity for a prepared grid. This does not construct or
    /// publish any grid nodes. `false` retains the existing exact fallback.
    pub fn begin_reserved_admission(&mut self) -> bool {
        if !matches!(self.phase, Phase::Prepared)
            || self.admission.is_some()
            || self.admitted_limit.is_some()
            || self.loaded
            || !self.session.engine.at_gc_safepoint()
            || self.session.pending_shape_reclaim.is_some()
        {
            return false;
        }
        let external = self
            .owned_bytes()
            .saturating_sub(self.session.allocated_bytes());
        let Some(limit) = self.session.limits.hard_memory_bytes.checked_sub(external) else {
            return false;
        };
        let Some(available) = limit.checked_sub(self.session.allocated_bytes()) else {
            return false;
        };
        // Limit speculative reservations to the scale of the prepared source:
        // four quadrants per tile and tree level, plus one scheduler slice of
        // headroom. This is an acquisition heuristic, not a correctness bound;
        // an insufficient batch still takes the exact fallback.
        let Some(geometry) = self.geometry else {
            return false;
        };
        let source_ceiling = self
            .tiles
            .len()
            .saturating_mul(
                usize::try_from(geometry.level.get())
                    .unwrap_or(usize::MAX)
                    .saturating_add(1),
            )
            .saturating_mul(4)
            .saturating_add(SLICE_UNITS);
        let high = usize::try_from(available)
            .unwrap_or(usize::MAX)
            .min(source_ceiling)
            .min(
                self.session
                    .engine
                    .id_capacity
                    .node_count
                    .saturating_sub(self.session.engine.node_count()),
            );
        if high == 0 {
            return false;
        }
        self.admission = Some(GridAdmission {
            low: 0,
            high,
            limit,
            batch: None,
            provisioned: false,
            ready: false,
        });
        true
    }

    /// Poll one reservation slice. `Some(Ok(true))` means capacity was
    /// published, not that a grid was loaded. `Some(Ok(false))` declines the
    /// reservation and retains the prior session and source for exact fallback.
    pub fn poll_reserved_admission(
        &mut self,
        cancelled: bool,
    ) -> Option<Result<bool, GridPreparationError>> {
        if cancelled {
            self.abort_admission();
            return Some(Err(GridPreparationError::Cancelled));
        }
        let (result, limit) = {
            let admission = self.admission.as_mut()?;
            (admission.poll(&mut self.session), admission.limit)
        };
        self.peak_owned = self.peak_owned.max(self.owned_bytes());
        if self.peak_owned > self.session.limits.hard_memory_bytes {
            self.abort_admission();
            return Some(Err(GridPreparationError::MemoryBudgetExceeded));
        }
        if let Some(admitted) = result {
            if admitted {
                self.admitted_limit = Some(limit);
            }
            self.admission = None;
            return Some(Ok(admitted));
        }
        None
    }
}
