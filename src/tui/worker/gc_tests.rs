use super::{Advance, Arc, AtomicBool, BitGrid, Ordering, SimulationSession};
use crate::RequiredExt;
use crate::generators::random_soup;
use crate::hashlife::{GridExtractionPolicy, HashLifeLimits};

#[test]
fn worker_pause_restores_a_pending_gc_session_and_retry_is_exact() {
    let mut simulation = SimulationSession::new();
    let small = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    let large = random_soup(512, 512, 37, 0x1f12_4312_8821_aa03);
    simulation
        .try_load_hashlife_state(&small)
        .or_invariant("small loads");
    simulation
        .try_load_hashlife_state(&large)
        .or_invariant("large loads");
    simulation
        .try_load_hashlife_state(&small)
        .or_invariant("small reloads");
    simulation.set_hashlife_limits(HashLifeLimits {
        soft_memory_bytes: 0,
        hard_memory_bytes: 100 * 1024 * 1024,
    });
    let pause = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let mut advance = Advance::new(1);
    assert!(
        !advance
            .step(&mut simulation, &pause, &stop)
            .or_invariant("pending")
    );
    assert!(simulation.has_polled_advance());
    pause.store(true, Ordering::Relaxed);
    assert!(
        advance
            .step(&mut simulation, &pause, &stop)
            .or_invariant("pause")
    );
    assert!(!simulation.has_polled_advance());
    assert_eq!(simulation.hashlife_generation(), 0);
    pause.store(false, Ordering::Relaxed);
    let mut retry = Advance::new(1);
    let mut polls = 0;
    while !retry
        .step(&mut simulation, &pause, &stop)
        .or_invariant("retry")
    {
        polls += 1;
        assert!(polls < 10_000);
    }
    assert!(polls > 1);
    assert_eq!(simulation.hashlife_generation(), 1);
    let policy = GridExtractionPolicy::FullGridIfUnder {
        max_population: 100,
        max_chunks: 100,
        max_bounds_span: 100,
    };
    assert_eq!(
        simulation
            .sample_hashlife_state_grid(policy)
            .or_invariant("exact cells"),
        small
    );
}

#[cfg(feature = "gc-between-jumps")]
#[test]
fn direct_pause_reports_committed_partial_progress() {
    let mut simulation = SimulationSession::new();
    let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
    simulation
        .try_load_hashlife_state(&grid)
        .or_invariant("root");
    let pause = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let mut advance = Advance::new(3);
    assert!(
        !advance
            .step(&mut simulation, &pause, &stop)
            .or_invariant("first segment")
    );
    assert!(simulation.has_polled_advance());
    pause.store(true, Ordering::Relaxed);
    assert!(
        advance
            .step(&mut simulation, &pause, &stop)
            .or_invariant("pause")
    );
    assert_eq!(advance.completed, 1);
    assert_eq!(simulation.hashlife_generation(), 1);
}
