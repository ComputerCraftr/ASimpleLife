//! Conservative, allocation-free planner witness for an exact resident jump.
use super::{Coord, HashLifeEngine, HashLifeSession, NodeId};
use crate::hashlife::CanonicalJumpKey;

#[derive(Clone, Copy, Debug)]
pub(super) struct Witness {
    source: NodeId,
    x: Coord,
    y: Coord,
    centered: bool,
    arena_epoch: u64,
    shape_epoch: u64,
    slot_revision: u64,
    shape_revision: u64,
    key: CanonicalJumpKey,
    fingerprint: u64,
}
fn revisions(engine: &HashLifeEngine) -> (u64, u64) {
    #[cfg(feature = "resumable-gc")]
    {
        (
            engine.node_columns.slot_revision(),
            engine.canonical_caches.shape_reuse_revision,
        )
    }
    #[cfg(not(feature = "resumable-gc"))]
    {
        let _ = engine;
        (0, 0)
    }
}
impl Witness {
    pub(super) fn new(
        engine: &HashLifeEngine,
        source: NodeId,
        x: Coord,
        y: Coord,
        centered: bool,
        probe: (CanonicalJumpKey, u64),
    ) -> Self {
        let (slot_revision, shape_revision) = revisions(engine);
        Self {
            source,
            x,
            y,
            centered,
            arena_epoch: engine.arena_epoch,
            shape_epoch: engine.canonical_caches.shape_epoch,
            slot_revision,
            shape_revision,
            key: probe.0,
            fingerprint: probe.1,
        }
    }
}
impl HashLifeSession {
    /// No node acquisition, allocation, canonicalization, or counter updates.
    pub(crate) fn parent_miss_cached(&self) -> bool {
        let Some(w) = self.parent_miss_witness else {
            return false;
        };
        w.arena_epoch != u64::MAX
            && w.shape_epoch != u64::MAX
            && w.slot_revision != u64::MAX
            && w.shape_revision != u64::MAX
            && self.current_root == Some(w.source)
            && self.current_origin_x == w.x
            && self.current_origin_y == w.y
            && self.root_is_centered == w.centered
            && self.engine.arena_epoch == w.arena_epoch
            && self.engine.canonical_caches.shape_epoch == w.shape_epoch
            && revisions(&self.engine) == (w.slot_revision, w.shape_revision)
            && self
                .engine
                .result_caches
                .jump
                .get_with_fingerprint(&w.key, w.fingerprint)
                .is_some()
    }
}

#[cfg(all(test, not(feature = "authoritative-d4")))]
mod tests {
    use super::*;
    use crate::RequiredExt;
    use crate::bitgrid::BitGrid;
    use std::sync::{Arc, atomic::AtomicBool};

    #[test]
    fn witness_rejects_epoch_revision_and_cancel_changes() {
        let cells: Vec<_> = (0_i64..24)
            .flat_map(|y| {
                (0_i64..24)
                    .filter_map(move |x| ((x * 13 + y * 19 + x * y) % 7 < 3).then_some((x, y)))
            })
            .collect();
        let grid = BitGrid::from_cells(&cells);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&grid).or_invariant("witness fixture");
        session
            .advance_root(1)
            .or_invariant("witness source advance");
        session.try_load_grid(&grid).or_invariant("witness reload");
        let before_bytes = session.allocated_bytes();
        let before_lookups = session.engine.stats.result_cache.jump_result_cache_lookups;
        assert!(session.parent_miss_cached());
        assert_eq!(session.allocated_bytes(), before_bytes);
        assert_eq!(
            session.engine.stats.result_cache.jump_result_cache_lookups,
            before_lookups
        );
        let witness = session.parent_miss_witness.or_invariant("captured witness");
        let mut changed = witness;
        changed.arena_epoch = changed.arena_epoch.wrapping_add(1);
        session.parent_miss_witness = Some(changed);
        assert!(!session.parent_miss_cached());
        changed = witness;
        changed.shape_epoch = changed.shape_epoch.wrapping_add(1);
        session.parent_miss_witness = Some(changed);
        assert!(!session.parent_miss_cached());
        changed = witness;
        changed.slot_revision = changed.slot_revision.wrapping_add(1);
        session.parent_miss_witness = Some(changed);
        assert!(!session.parent_miss_cached());
        changed = witness;
        changed.shape_revision = changed.shape_revision.wrapping_add(1);
        session.parent_miss_witness = Some(changed);
        assert!(!session.parent_miss_cached());
        #[cfg(feature = "resumable-gc")]
        {
            let saved = session.engine.canonical_caches.shape_reuse_revision;
            session.engine.canonical_caches.shape_reuse_revision = u64::MAX;
            changed = witness;
            changed.shape_revision = u64::MAX;
            session.parent_miss_witness = Some(changed);
            assert!(
                !session.parent_miss_cached(),
                "saturated revision must fail closed"
            );
            session.engine.canonical_caches.shape_reuse_revision = saved;
        }
        session.parent_miss_witness = Some(witness);
        let cancelled = Arc::new(AtomicBool::new(true));
        assert!(session.advance_root_cancellable(1, &cancelled).is_err());
        assert!(!session.parent_miss_cached());
    }
}
