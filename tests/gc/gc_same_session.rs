#![cfg(all(feature = "future-memory-audit", feature = "pooled-loader-scratch"))]

#[path = "../../src/bin/future_measure/allocation_audit.rs"]
mod allocation_audit;

use a_simple_life::{
    app::initial_grid,
    bitgrid::BitGrid,
    cli::Config,
    hashlife::{
        AllocationAuditCheckpoint, GridExtractionPolicy, GridPreparationPoll, HashLifeAdvanceError,
        HashLifeAdvancePoll, HashLifeLimits, HashLifeSession,
    },
};

fn bounded_session(config: &Config) -> Result<HashLifeSession, Box<dyn std::error::Error>> {
    let mut owner = HashLifeSession::with_limits(config.hashlife_limits)
        .into_grid_preparation(initial_grid(config)?);
    while let GridPreparationPoll::Pending { .. } =
        owner.poll(false).map_err(|e| format!("prepare: {e:?}"))?
    {}
    assert!(owner.begin_reserved_admission());
    loop {
        if let Some(result) = owner.poll_reserved_admission(false) {
            assert!(result.map_err(|e| format!("admit: {e:?}"))?);
            break;
        }
    }
    assert!(owner.begin_bounded_build());
    loop {
        if let Some(result) = owner.poll_bounded_build(&std::sync::atomic::AtomicBool::new(false)) {
            assert!(result.map_err(|e| format!("build: {e:?}"))?);
            break;
        }
    }
    let (session, grid) = owner.into_parts();
    drop(grid);
    Ok(session)
}

fn pressure_fixture() -> Result<(Config, Vec<BitGrid>), Box<dyn std::error::Error>> {
    let hard = 32 * 1024 * 1024;
    let config = Config {
        pattern: "random".to_owned(),
        width: 1728,
        height: 1024,
        seed: 17493,
        hashlife_limits: HashLifeLimits {
            soft_memory_bytes: hard * 1600 / 2048,
            hard_memory_bytes: hard,
        },
        ..Config::default()
    };
    let mut states = vec![initial_grid(&config)?];
    let (x0, y0, x1, y1) = states[0].bounds().ok_or("empty pressure fixture")?;
    for generation in 1..=3 {
        let previous = states.last().ok_or("missing scalar state")?;
        let mut next = BitGrid::empty();
        for y in y0 - generation..=y1 + generation {
            for x in x0 - generation..=x1 + generation {
                let mut neighbors = 0_u8;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx != 0 || dy != 0 {
                            neighbors += u8::from(previous.get(x + dx, y + dy));
                        }
                    }
                }
                if neighbors == 3 || (neighbors == 2 && previous.get(x, y)) {
                    next.set(x, y, true);
                }
            }
        }
        states.push(next);
    }
    Ok((config, states))
}

#[derive(Clone, Copy, Debug)]
enum PauseAt {
    Start,
    FirstStream,
    FirstCommit,
    SecondStream,
    SecondCommit,
}

// Measure the entire process, including allocations from any other threads.
// Run these benchmarks serially so discovery and other tests cannot add calls.
#[test]
#[ignore = "non-release benchmark: measure 32 MiB cancellation allocations with --test-threads=1"]
fn short_continuation_cancel_matrix() -> Result<(), Box<dyn std::error::Error>> {
    let (config, states) = pressure_fixture()?;
    measure_cancel(
        &config,
        &states,
        &[
            PauseAt::Start,
            PauseAt::FirstStream,
            PauseAt::SecondStream,
            PauseAt::SecondCommit,
        ],
    )
}

fn measure_cancel(
    config: &Config,
    states: &[BitGrid],
    boundaries: &[PauseAt],
) -> Result<(), Box<dyn std::error::Error>> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    for &boundary in boundaries {
        let session = bounded_session(config)?;
        let pause = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let before = allocation_audit::attempts();
        allocation_audit::checkpoint(AllocationAuditCheckpoint::BeforeSolver);
        let mut advance = session.into_polled_advance_interruptible(3, pause.clone(), stop);
        let mut polls = 0_u64;
        while match boundary {
            PauseAt::Start => false,
            PauseAt::FirstStream => !advance.audit_reserved_stream(),
            PauseAt::SecondStream | PauseAt::FirstCommit => {
                advance.audit_committed_generations() < 1
            }
            PauseAt::SecondCommit => advance.audit_committed_generations() < 2,
        } {
            assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
            polls += 1;
            assert!(polls < 2_000_000);
        }
        if matches!(boundary, PauseAt::FirstStream | PauseAt::SecondStream) {
            for _ in 0..20 {
                assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
            }
        }
        let committed = advance.audit_committed_generations();
        assert_eq!(
            committed,
            match boundary {
                PauseAt::Start | PauseAt::FirstStream => 0,
                PauseAt::SecondStream | PauseAt::FirstCommit => 1,
                PauseAt::SecondCommit => 2,
            }
        );
        pause.store(true, Ordering::Relaxed);
        let result = advance.poll();
        let mut session = advance.into_session();
        let valid = allocation_audit::checkpoint(AllocationAuditCheckpoint::AfterSolver).is_some();
        let after = allocation_audit::attempts();
        let calls: [usize; 3] = std::array::from_fn(|i| after[i].wrapping_sub(before[i]));
        assert!(valid);
        assert_eq!(calls, [0, 0, 0]);
        assert!(
            matches!(result, HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled { starting_generation: 0, requested_delta: 3, completed_generations, reached_generation })) if completed_generations == committed && reached_generation == committed)
        );
        let extract = GridExtractionPolicy::FullGridIfUnder {
            max_population: 3_000_000,
            max_chunks: 100_000,
            max_bounds_span: 10_000,
        };
        assert_eq!(
            session
                .extract_grid(extract)
                .map_err(|e| format!("cancel extract: {e:?}"))?,
            states[usize::try_from(committed)?]
        );
        let before = allocation_audit::attempts();
        allocation_audit::checkpoint(AllocationAuditCheckpoint::BeforeSolver);
        let mut retry = session.into_polled_advance(3 - committed);
        let result = loop {
            if let HashLifeAdvancePoll::Complete(result) = retry.poll() {
                break result;
            }
        };
        let mut session = retry.into_session();
        let valid = allocation_audit::checkpoint(AllocationAuditCheckpoint::AfterSolver).is_some();
        let after = allocation_audit::attempts();
        let retry_calls: [usize; 3] = std::array::from_fn(|i| after[i].wrapping_sub(before[i]));
        assert!(valid);
        assert_eq!(retry_calls, [0, 0, 0]);
        assert!(result.is_ok(), "retry: {result:?}");
        assert_eq!(
            session
                .extract_grid(extract)
                .map_err(|e| format!("retry extract: {e:?}"))?,
            states[3]
        );
        eprintln!(
            "cancel_matrix boundary={boundary:?} committed={committed} calls={calls:?} retry_calls={retry_calls:?} scalar=true"
        );
    }
    Ok(())
}

#[test]
#[ignore = "non-release benchmark: compare whole and split 32 MiB allocation windows with --test-threads=1"]
fn same_session_split_pressure_diagnostic() -> Result<(), Box<dyn std::error::Error>> {
    let (config, states) = pressure_fixture()?;
    let session = bounded_session(&config)?;
    let before = allocation_audit::attempts();
    allocation_audit::checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let mut advance = session.into_polled_advance(3);
    let result = loop {
        if let HashLifeAdvancePoll::Complete(result) = advance.poll() {
            break result;
        }
    };
    let mut session = advance.into_session();
    let valid = allocation_audit::checkpoint(AllocationAuditCheckpoint::AfterSolver).is_some();
    let after = allocation_audit::attempts();
    let calls: [usize; 3] = std::array::from_fn(|i| after[i].wrapping_sub(before[i]));
    assert!(valid);
    assert_eq!(calls, [0, 0, 0]);
    assert!(result.is_ok(), "advance failed: {result:?}");
    let actual = session
        .extract_grid(GridExtractionPolicy::FullGridIfUnder {
            max_population: 3_000_000,
            max_chunks: 100_000,
            max_bounds_span: 10_000,
        })
        .map_err(|error| format!("extract: {error:?}"))?;
    assert_eq!(actual, states[3]);
    eprintln!("same_session delta=3 independent_scalar_match=true attempts={calls:?}");
    // Unlike SecondStream, pause exactly at commit before the next twenty polls.
    measure_cancel(&config, &states, &[PauseAt::FirstCommit])
}
