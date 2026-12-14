use super::{
    DiscoveredJumpTask, HashLifeEngine, RecursiveSchedulerState, SimdProvisionalPayload,
    SimdProvisionalRecord,
};
#[cfg(any(feature = "future-memory-audit", all(test, feature = "spatial-jump")))]
use crate::hashlife::Symmetry;
#[cfg(all(test, feature = "spatial-jump"))]
use crate::{
    RequiredExt,
    hashlife::{GridExtractionPolicy, HashLifeSession},
};

impl HashLifeEngine {
    // With side S, the four S/2 inputs start at S/8 and 3S/8 along each axis.
    // Each S/4 output has S/8 of halo. For a jump within that halo, use the
    // time-zero centers in place of the usual nine half-time successors.
    pub(super) fn schedule_spatial_batch(
        &mut self,
        projected: &[DiscoveredJumpTask],
        candidates: &mut Vec<SimdProvisionalRecord>,
        state: &mut RecursiveSchedulerState<'_>,
    ) -> bool {
        debug_assert!(candidates.is_empty());
        #[cfg(all(test, feature = "spatial-jump"))]
        PROJECTED.set(PROJECTED.get() + projected.len());
        let Some(records) = self.build_step0_provisional_records_staged(projected) else {
            return false;
        };
        for (mut record, task) in records.into_iter().zip(projected.iter()) {
            record.physical_to_owner = self.step0_physical_to_owner(*task);
            #[cfg(feature = "future-memory-audit")]
            if task.key.symmetry_admitted {
                self.stats.scheduler.frames.projected_physical_lanes += 1;
                self.stats.scheduler.frames.projected_nonidentity_lanes +=
                    usize::from(record.physical_to_owner != Symmetry::Identity);
            }
            #[cfg(all(test, feature = "spatial-jump"))]
            if task.key.symmetry_admitted && record.physical_to_owner != Symmetry::Identity {
                PROJECTED_PHYSICAL.set(PROJECTED_PHYSICAL.get() + 1);
            }
            let Some(task_id) = self.claim_recursive_task_slot(state.tasks, state.task_keys) else {
                return false;
            };
            record.payload = SimdProvisionalPayload::PhaseOne {
                source_task_id: task_id,
                next_exp: record.cache_key.step_exp,
            };
            if !self.try_push_transient(candidates, record) {
                return false;
            }
            #[cfg(any(test, feature = "experimental-future"))]
            {
                self.stats.scheduler.frames.projected_lanes += 1;
            }
            self.stats.scheduler.scheduler_tasks += 1;
        }
        self.flush_recursive_kernel_candidates(false, candidates, state);
        !self.allocation_failed()
    }
}

#[cfg(all(test, feature = "spatial-jump"))]
std::thread_local! {
    static PROJECTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PROJECTED_PHYSICAL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "spatial-jump"))]
#[test]
fn spatial_jump_preserves_seams_and_retries_in_all_frames() {
    use crate::bitgrid::BitGrid;
    use crate::life::GameOfLife;
    use std::sync::{Arc, atomic::AtomicBool};
    PROJECTED_PHYSICAL.set(0);
    for frame in 0..8 {
        let mut grid = BitGrid::empty();
        for (mut x, mut y) in [
            (-1, 0),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
            (-2, -2),
            (2, 0),
            (-40001, 0),
            (40001, 0),
        ] {
            if frame & 1 != 0 {
                x = -x;
            }
            if frame & 2 != 0 {
                y = -y;
            }
            if frame & 4 != 0 {
                (x, y) = (y, x);
            }
            grid.set(x, y, true);
        }
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&grid)
            .or_invariant("wide sparse chart");
        let cancelled = Arc::new(AtomicBool::new(true));
        assert!(session.advance_root_cancellable(8, &cancelled).is_err());
        assert_eq!(session.generation(), 0);
        let before = PROJECTED.get();
        #[cfg(feature = "packed-eight-crop")]
        let previous_crops = crate::hashlife::scheduler::packed_parent::eight_crop::CROPS.get();
        session.advance_root(8).or_invariant("retry projected jump");
        #[cfg(feature = "packed-eight-crop")]
        assert!(
            crate::hashlife::scheduler::packed_parent::eight_crop::CROPS.get() > previous_crops
        );
        assert!(PROJECTED.get() > before);
        let mut oracle = GameOfLife::new(grid);
        for _ in 0..8 {
            oracle.step();
        }
        let result = session
            .extract_grid(GridExtractionPolicy::FullGridIfUnder {
                max_population: 1024,
                max_chunks: 1024,
                max_bounds_span: 200000,
            })
            .or_invariant("projected result");
        assert_eq!(&result, oracle.grid());
    }
    #[cfg(not(feature = "authoritative-d4"))]
    assert_eq!(PROJECTED_PHYSICAL.get(), 0);
    #[cfg(feature = "authoritative-d4")]
    assert!(
        PROJECTED_PHYSICAL.get() > 0,
        "nonidentity projected frame must dispatch"
    );
}
