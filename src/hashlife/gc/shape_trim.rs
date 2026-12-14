//! Release spare shape segments only after compaction has published live rows.
use super::{GC_SLICE_UNITS, HashLifeEngine};

impl HashLifeEngine {
    pub(super) fn trim_rebuilt_shape_tail(&mut self) {
        loop {
            let started = std::time::Instant::now();
            let mut budget = GC_SLICE_UNITS;
            let done = self
                .canonical_caches
                .shapes
                .release_unused_tail_slice(&mut budget);
            self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }
    }
}
