use super::{GC_SLICE_UNITS, HashLifeEngine, MarkSnapshot, SliceReport, WorkPhase};
use crate::probe_table::ProbeRetainCursor;

/// Exclusive, cancellable reclamation of optional result-cache entries.
/// Each poll leaves every table usable and performs at most one GC slice.
/// Dropping the guard leaves already removed entries absent and never publishes
/// arena slots or compacts nodes. Fully emptied tables release their backing storage.
pub struct HashLifeReclamation<'a> {
    engine: &'a mut HashLifeEngine,
    state: CacheReclamation,
}

#[derive(Debug)]
pub(in crate::hashlife) struct CacheReclamation {
    snapshot: MarkSnapshot,
    phase: u8,
    cursor: ProbeRetainCursor,
    table_revision: Option<u64>,
}

impl HashLifeEngine {
    pub(in crate::hashlife) fn begin_quiescent_reclamation(
        &mut self,
    ) -> Option<HashLifeReclamation<'_>> {
        if !self.at_gc_safepoint() || self.retained_roots.len() > 1 {
            return None;
        }
        let state = CacheReclamation {
            snapshot: self.mark_snapshot(),
            phase: 0,
            cursor: ProbeRetainCursor::default(),
            table_revision: None,
        };
        Some(HashLifeReclamation {
            engine: self,
            state,
        })
    }
}

impl HashLifeReclamation<'_> {
    /// Advance at most 4096 charged units. Returns true when this pass ends.
    pub fn poll(&mut self) -> bool {
        self.engine.step_cache_reclamation(&mut self.state)
    }
}

impl HashLifeEngine {
    /// Best-effort eviction: foreground cache insertions may repopulate entries.
    pub(in crate::hashlife) fn poll_incremental_cache_reclamation(&mut self) -> bool {
        if !self.at_gc_safepoint() || self.retained_roots.len() > 1 {
            self.last_collection.pending_cache_reclamation = None;
            return false;
        }
        let snapshot = self.mark_snapshot();
        let mut state = match self.last_collection.pending_cache_reclamation.take() {
            Some(state) if state.snapshot == snapshot => state,
            _ => CacheReclamation {
                snapshot,
                phase: 0,
                cursor: ProbeRetainCursor::default(),
                table_revision: None,
            },
        };
        let done = self.step_cache_reclamation(&mut state);
        if !done {
            self.last_collection.pending_cache_reclamation = Some(state);
        }
        done
    }

    fn step_cache_reclamation(&mut self, state: &mut CacheReclamation) -> bool {
        let started = std::time::Instant::now();
        let mut budget = GC_SLICE_UNITS;
        while state.phase < 9 && budget >= 16 {
            let (done, receipt, released) = match state.phase {
                0 => self.result_caches.jump.discard_gc_slice(
                    &mut state.cursor,
                    &mut budget,
                    &mut state.table_revision,
                ),
                1 => self.result_caches.root.discard_gc_slice(
                    &mut state.cursor,
                    &mut budget,
                    &mut state.table_revision,
                ),
                2 => self.result_caches.overlap.discard_gc_slice(
                    &mut state.cursor,
                    &mut budget,
                    &mut state.table_revision,
                ),
                3 => self.result_caches.oriented.discard_gc_slice(
                    &mut state.cursor,
                    &mut budget,
                    &mut state.table_revision,
                ),
                4 => self.result_caches.materialized_packed.discard_gc_slice(
                    &mut state.cursor,
                    &mut budget,
                    &mut state.table_revision,
                ),
                5 => self.result_caches.structural_fast_path.discard_gc_slice(
                    &mut state.cursor,
                    &mut budget,
                    &mut state.table_revision,
                ),
                6 => self
                    .result_caches
                    .packed_structural_fast_path
                    .discard_gc_slice(&mut state.cursor, &mut budget, &mut state.table_revision),
                7 => self.result_caches.shells.discard_gc_slice(
                    &mut state.cursor,
                    &mut budget,
                    &mut state.table_revision,
                ),
                _ => self.result_caches.bounds.discard_gc_slice(
                    &mut state.cursor,
                    &mut budget,
                    &mut state.table_revision,
                ),
            };
            self.future_state
                .admission
                .record_probe_receipt(WorkPhase::Reclamation, receipt);
            if released != 0 {
                self.stats.gc.gc_cache_bytes_released = self
                    .stats
                    .gc
                    .gc_cache_bytes_released
                    .saturating_add(released);
                self.sample_allocation_lifetime();
            }
            if !done {
                break;
            }
            state.phase += 1;
            state.cursor = ProbeRetainCursor::default();
            state.table_revision = None;
        }
        let mut report = SliceReport::default();
        report.observe(GC_SLICE_UNITS - budget, started.elapsed().as_nanos());
        self.stats.gc.record_cache_slices(report);
        state.phase == 9
    }
}
