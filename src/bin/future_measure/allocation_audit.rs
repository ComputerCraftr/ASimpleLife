//! Upper bound on simultaneous bytes requested from this binary's Rust allocator.
//! Reports bounds on Rust-owned requests and a separate upper bound that
//! assumes the allocator's old and new blocks coexist during realloc.
//! Selected only in dedicated audit builds.

use a_simple_life::hashlife::{AllocationAuditCheckpoint, AllocationAuditPeaks};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{
    AtomicBool, AtomicUsize,
    Ordering::{Relaxed, SeqCst},
};

thread_local! {
    static SOLVER_THREAD: Cell<bool> = const { Cell::new(false) };
    static SOLVER_ATTEMPTS: Cell<[usize; 3]> = const { Cell::new([0; 3]) };
    static SOLVER_START_ATTEMPTS: Cell<[usize; 3]> = const { Cell::new([0; 3]) };
}

// The upper bit rides on the counter already updated by every attempt. While
// unarmed this adds no atomic operation or TLS lookup to the allocator path.
const ATTEMPT_ARMED: usize = 1_usize << (usize::BITS - 1);
const ATTEMPT_COUNT: usize = ATTEMPT_ARMED - 1;

struct AllocationAudit {
    // Record calls before delegating, including failed requests and in-place growth.
    attempts: [AtomicUsize; 3],
    live: AtomicUsize,
    peak: AtomicUsize,
    invalid: AtomicBool,
    logical_live: AtomicUsize,
    logical_peak: AtomicUsize,
    phase_peak: AtomicUsize,
    phase_peaks: [AtomicUsize; 9],
    phase_live: [AtomicUsize; 9],
    preexisting: AtomicUsize,
    in_solver: AtomicBool,
    foreign_allocation: AtomicBool,
}

#[global_allocator]
static AUDIT: AllocationAudit = AllocationAudit::new();

pub(super) fn checkpoint(phase: AllocationAuditCheckpoint) -> Option<AllocationAuditPeaks> {
    match phase {
        AllocationAuditCheckpoint::BeforeSolver => {
            SOLVER_THREAD.with(|owner| owner.set(true));
            SOLVER_ATTEMPTS.with(|counts| counts.set([0; 3]));
            // Arm first and disarm last: a foreign attempt at either boundary
            // may conservatively invalidate a receipt, but cannot be missed.
            let start = AUDIT.arm_attempts();
            SOLVER_START_ATTEMPTS.with(|counts| counts.set(start));
            AUDIT.in_solver.store(true, SeqCst);
            let live = AUDIT.logical_live.load(SeqCst);
            AUDIT.preexisting.store(live, SeqCst);
            AUDIT.logical_peak.store(live, SeqCst);
            AUDIT.phase_peak.store(live, SeqCst);
            None
        }
        AllocationAuditCheckpoint::Phase(index) => {
            if index >= AUDIT.phase_peaks.len() || !AUDIT.in_solver.load(SeqCst) {
                AUDIT.invalid.store(true, SeqCst);
            } else {
                let live = AUDIT.logical_live.load(SeqCst);
                AUDIT.phase_live[index].store(live, SeqCst);
                AUDIT.phase_peaks[index].store(AUDIT.phase_peak.swap(live, SeqCst), SeqCst);
            }
            None
        }
        AllocationAuditCheckpoint::AfterSolver => {
            AUDIT.in_solver.store(false, SeqCst);
            let start = SOLVER_START_ATTEMPTS.with(Cell::get);
            let owned = SOLVER_ATTEMPTS.with(Cell::get);
            if !AUDIT.disarm_attempts(start, owned) {
                AUDIT.foreign_allocation.store(true, SeqCst);
            }
            SOLVER_THREAD.with(|owner| owner.set(false));
            if AUDIT.invalid.load(Relaxed) || AUDIT.foreign_allocation.load(SeqCst) {
                return None;
            }
            let confirmed_peak = AUDIT.logical_peak.load(SeqCst);
            Some(AllocationAuditPeaks {
                process_upper_bound: AUDIT.peak.load(Relaxed),
                process_logical_upper_bound: confirmed_peak,
                // At most the bytes live at entry can belong outside this
                // synchronous solver. Their early releases only lower this bound.
                solver_lower_bound: confirmed_peak.saturating_sub(AUDIT.preexisting.load(SeqCst)),
                phase_peaks: std::array::from_fn(|i| AUDIT.phase_peaks[i].load(SeqCst)),
                phase_live: std::array::from_fn(|i| AUDIT.phase_live[i].load(SeqCst)),
            })
        }
    }
}

#[cfg(feature = "resumable-gc")]
pub(super) fn attempts() -> [usize; 3] {
    std::array::from_fn(|i| AUDIT.attempts[i].load(SeqCst) & ATTEMPT_COUNT)
}

impl AllocationAudit {
    const fn new() -> Self {
        Self {
            attempts: [const { AtomicUsize::new(0) }; 3],
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            invalid: AtomicBool::new(false),
            logical_live: AtomicUsize::new(0),
            logical_peak: AtomicUsize::new(0),
            phase_peak: AtomicUsize::new(0),
            phase_peaks: [const { AtomicUsize::new(0) }; 9],
            phase_live: [const { AtomicUsize::new(0) }; 9],
            preexisting: AtomicUsize::new(0),
            in_solver: AtomicBool::new(false),
            foreign_allocation: AtomicBool::new(false),
        }
    }

    fn reserve(&self, bytes: usize) {
        let old = self.live.fetch_add(bytes, Relaxed);
        if let Some(next) = old.checked_add(bytes) {
            self.peak.fetch_max(next, Relaxed);
        } else {
            self.invalid.store(true, Relaxed);
        }
    }

    fn arm_attempts(&self) -> [usize; 3] {
        std::array::from_fn(|i| self.attempts[i].fetch_or(ATTEMPT_ARMED, SeqCst) & ATTEMPT_COUNT)
    }

    fn disarm_attempts(&self, start: [usize; 3], owned: [usize; 3]) -> bool {
        let end: [usize; 3] = std::array::from_fn(|i| {
            self.attempts[i].fetch_and(ATTEMPT_COUNT, SeqCst) & ATTEMPT_COUNT
        });
        (0..3).all(|i| end[i].checked_sub(start[i]) == Some(owned[i]))
    }

    #[inline]
    fn record_attempt(&self, index: usize) {
        let previous = self.attempts[index].fetch_add(1, SeqCst);
        if previous & ATTEMPT_ARMED != 0 {
            if SOLVER_THREAD.try_with(Cell::get).unwrap_or(false) {
                if SOLVER_ATTEMPTS
                    .try_with(|counts| {
                        let mut values = counts.get();
                        if let Some(next) = values[index].checked_add(1) {
                            values[index] = next;
                            counts.set(values);
                        } else {
                            self.invalid.store(true, SeqCst);
                        }
                    })
                    .is_err()
                {
                    self.invalid.store(true, SeqCst);
                }
            } else {
                self.foreign_allocation.store(true, SeqCst);
            }
        }
        if previous & ATTEMPT_COUNT == ATTEMPT_COUNT {
            self.invalid.store(true, SeqCst);
        }
    }

    fn release(&self, bytes: usize) {
        if self.live.fetch_sub(bytes, Relaxed) < bytes {
            self.invalid.store(true, Relaxed);
        }
    }

    fn check_solver_thread(&self) {
        if self.in_solver.load(SeqCst) && !SOLVER_THREAD.try_with(Cell::get).unwrap_or(false) {
            self.foreign_allocation.store(true, SeqCst);
        }
    }

    fn acquired_block(&self, bytes: usize) {
        self.check_solver_thread();
        let old = self.logical_live.fetch_add(bytes, SeqCst);
        if let Some(next) = old.checked_add(bytes) {
            self.logical_peak.fetch_max(next, SeqCst);
            self.phase_peak.fetch_max(next, SeqCst);
        } else {
            self.invalid.store(true, Relaxed);
        }
    }

    fn releasing_block(&self, bytes: usize) {
        self.check_solver_thread();
        if self.logical_live.fetch_sub(bytes, SeqCst) < bytes {
            self.invalid.store(true, Relaxed);
        }
    }
}

// SAFETY: All operations delegate the same pointer and layout to System.
// Counters perform no allocation and cannot unwind.
unsafe impl GlobalAlloc for AllocationAudit {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.record_attempt(0);
        self.reserve(layout.size());
        // SAFETY: Forward the allocator caller's layout to System unchanged.
        let ptr = unsafe { System.alloc(layout) };
        if ptr.is_null() {
            self.release(layout.size());
        } else {
            self.acquired_block(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        self.record_attempt(1);
        self.reserve(layout.size());
        // SAFETY: Forward the allocator caller's layout to System unchanged.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if ptr.is_null() {
            self.release(layout.size());
        } else {
            self.acquired_block(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.releasing_block(layout.size());
        // SAFETY: The caller provides a live block and its original layout.
        unsafe { System.dealloc(ptr, layout) };
        self.release(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        self.record_attempt(2);
        // A moving realloc may allocate the new block before freeing the old
        // one. Charge both even when System can extend the block in place.
        self.reserve(new_size);
        // SAFETY: Forward the caller's block, layout, and new size unchanged.
        let next = unsafe { System.realloc(ptr, layout, new_size) };
        if next.is_null() {
            self.release(new_size);
        } else {
            self.release(layout.size());
            self.releasing_block(layout.size());
            self.acquired_block(new_size);
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use a_simple_life::RequiredExt;

    #[test]
    fn disarm_rejects_foreign_attempt_paused_before_flag_store() {
        let audit = AllocationAudit::new();
        SOLVER_THREAD.with(|owner| owner.set(true));
        SOLVER_ATTEMPTS.with(|counts| counts.set([0; 3]));
        let start = audit.arm_attempts();
        audit.record_attempt(0);
        // This is the worker's completed fetch_add, paused before its
        // foreign_allocation store. No allocator failure or OOM is needed.
        let previous = audit.attempts[2].fetch_add(1, SeqCst);
        assert_ne!(previous & ATTEMPT_ARMED, 0);
        assert!(!audit.foreign_allocation.load(SeqCst));
        let owned = SOLVER_ATTEMPTS.with(Cell::get);
        assert_eq!(owned, [1, 0, 0]);
        assert!(!audit.disarm_attempts(start, owned));

        SOLVER_ATTEMPTS.with(|counts| counts.set([0; 3]));
        let start = audit.arm_attempts();
        audit.record_attempt(1);
        assert!(audit.disarm_attempts(start, SOLVER_ATTEMPTS.with(Cell::get)));
        SOLVER_THREAD.with(|owner| owner.set(false));
    }

    #[test]
    fn armed_foreign_failed_attempts_are_seen_before_return_without_oom() {
        let audit = AllocationAudit::new();
        SOLVER_THREAD.with(|owner| owner.set(true));
        for counter in &audit.attempts {
            counter.fetch_or(ATTEMPT_ARMED, SeqCst);
        }
        audit.in_solver.store(true, SeqCst);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for kind in 0..3 {
                    audit.foreign_allocation.store(false, SeqCst);
                    // Record the same pre-System hook used by alloc,
                    // alloc_zeroed and realloc; no real OOM is requested.
                    audit.record_attempt(kind);
                    assert!(audit.foreign_allocation.load(SeqCst), "kind {kind}");
                }
            });
        });
        assert_eq!(
            audit
                .attempts
                .each_ref()
                .map(|n| n.load(SeqCst) & ATTEMPT_COUNT),
            [1, 1, 1]
        );
        // A foreign attempt has already been recorded even if its System call
        // would return only after the solver has been disarmed.
        audit.in_solver.store(false, SeqCst);
        for counter in &audit.attempts {
            counter.fetch_and(ATTEMPT_COUNT, SeqCst);
        }
        assert!(audit.foreign_allocation.load(SeqCst));
        audit.foreign_allocation.store(false, SeqCst);
        std::thread::scope(|scope| {
            scope.spawn(|| audit.record_attempt(0));
        });
        assert!(!audit.foreign_allocation.load(SeqCst));
        SOLVER_THREAD.with(|owner| owner.set(false));
    }

    #[test]
    fn allocator_receipt_bounds_reallocation_and_releases_actual_blocks() {
        let audit = AllocationAudit::new();
        let old = Layout::from_size_align(64, 8).or_invariant("valid old layout");
        let new = Layout::from_size_align(128, 8).or_invariant("valid new layout");
        // SAFETY: These layouts are valid and each successful block is released
        // exactly once with the layout corresponding to its current size.
        unsafe {
            let original = audit.alloc(old);
            assert!(!original.is_null());
            assert_eq!(audit.logical_live.load(SeqCst), 64);
            let replacement = audit.realloc(original, old, new.size());
            assert!(!replacement.is_null());
            assert_eq!(audit.logical_live.load(SeqCst), 128);
            assert_eq!(audit.logical_peak.load(SeqCst), 128);
            assert!(
                audit.peak.load(Relaxed) >= 192,
                "moving reallocation upper bound must include both blocks"
            );
            audit.dealloc(replacement, new);
            let cleared = audit.alloc_zeroed(old);
            assert!(!cleared.is_null());
            audit.dealloc(cleared, old);
            assert_eq!(audit.attempts.each_ref().map(|n| n.load(SeqCst)), [1, 1, 1]);
        }
        assert_eq!(audit.live.load(Relaxed), 0);
        assert_eq!(audit.logical_live.load(SeqCst), 0);
        assert!(!audit.invalid.load(Relaxed));
    }

    #[test]
    fn aligned_phase_heap_lower_excludes_preexisting_and_overlaps_inline_owner() {
        let audit = AllocationAudit::new();
        let old = Layout::from_size_align(64, 8).or_invariant("valid preexisting layout");
        let scoped = Layout::from_size_align(128, 8).or_invariant("valid scoped layout");
        // SAFETY: Both allocations use valid layouts and are released once.
        unsafe {
            let preexisting = audit.alloc(old);
            assert!(!preexisting.is_null());
            let before = audit.logical_live.load(SeqCst);
            audit.preexisting.store(before, SeqCst);
            audit.logical_peak.store(before, SeqCst);
            audit.phase_peak.store(before, SeqCst);
            let owner = [0_u8; 96];
            std::hint::black_box(&owner);
            let inside = audit.alloc(scoped);
            assert!(!inside.is_null());
            let phase_peak = audit.phase_peak.load(SeqCst);
            let peak = audit.logical_peak.load(SeqCst);
            let solver_lower = peak.saturating_sub(before);
            let aligned_heap = phase_peak.saturating_sub(peak - solver_lower);
            assert_eq!(aligned_heap, scoped.size());
            assert_eq!(aligned_heap + std::mem::size_of_val(&owner), 224);
            std::hint::black_box(&owner);
            audit.dealloc(inside, scoped);
            audit.dealloc(preexisting, old);
        }
        assert_eq!(audit.logical_live.load(SeqCst), 0);
        assert!(!audit.invalid.load(Relaxed));
    }
}
