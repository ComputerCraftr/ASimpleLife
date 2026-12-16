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

#[test]
#[ignore = "32 MiB cancellation matrix; run alone with --test-threads=1"]
fn short_continuation_cancel_matrix() -> Result<(), Box<dyn std::error::Error>> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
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
    for generation in 1..=3 {
        let previous = states.last().ok_or("missing scalar state")?;
        let mut next = BitGrid::empty();
        for y in -generation..1024 + generation {
            for x in -generation..1152 + generation {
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
    for boundary in 0..4 {
        let session = bounded_session(&config)?;
        let pause = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let before = allocation_audit::attempts();
        allocation_audit::checkpoint(AllocationAuditCheckpoint::BeforeSolver);
        let mut advance = session.into_polled_advance_interruptible(3, pause.clone(), stop);
        let mut polls = 0_u64;
        while match boundary {
            0 => false,
            1 => !advance.audit_reserved_stream(),
            2 => advance.audit_committed_generations() < 1,
            _ => advance.audit_committed_generations() < 2,
        } {
            assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
            polls += 1;
            assert!(polls < 2_000_000);
        }
        if boundary == 1 || boundary == 2 {
            for _ in 0..20 {
                assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
            }
        }
        let committed = advance.audit_committed_generations();
        assert_eq!(
            committed,
            match boundary {
                0 | 1 => 0,
                2 => 1,
                _ => 2,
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
            "cancel_matrix boundary={boundary} committed={committed} calls={calls:?} retry_calls={retry_calls:?} scalar=true"
        );
    }
    Ok(())
}

#[test]
#[ignore = "32 MiB same-session diagnostic; run alone with --test-threads=1"]
fn same_session_split_pressure_diagnostic() -> Result<(), Box<dyn std::error::Error>> {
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
    let initial = initial_grid(&config)?;
    let mut oracle = initial;
    let mut first = None;
    for generation in 1..=3 {
        let mut next = BitGrid::empty();
        for y in -generation..1024 + generation {
            for x in -generation..1152 + generation {
                let mut neighbors = 0_u8;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx != 0 || dy != 0 {
                            neighbors += u8::from(oracle.get(x + dx, y + dy));
                        }
                    }
                }
                if neighbors == 3 || (neighbors == 2 && oracle.get(x, y)) {
                    next.set(x, y, true);
                }
            }
        }
        oracle = next;
        if generation == 1 {
            first = Some(oracle.clone());
        }
    }
    {
        let sequence = [3];
        let mut preparation = HashLifeSession::with_limits(config.hashlife_limits)
            .into_grid_preparation(initial_grid(&config)?);
        while let GridPreparationPoll::Pending { .. } = preparation
            .poll(false)
            .map_err(|e| format!("prepare: {e:?}"))?
        {}
        assert!(preparation.begin_reserved_admission());
        loop {
            if let Some(result) = preparation.poll_reserved_admission(false) {
                assert!(result.map_err(|e| format!("admit: {e:?}"))?);
                break;
            }
        }
        assert!(preparation.begin_bounded_build());
        loop {
            if let Some(result) =
                preparation.poll_bounded_build(&std::sync::atomic::AtomicBool::new(false))
            {
                assert!(result.map_err(|e| format!("build: {e:?}"))?);
                break;
            }
        }
        let (mut session, grid) = preparation.into_parts();
        drop(grid);
        let mut complete = true;
        for &delta in &sequence {
            let before = allocation_audit::attempts();
            allocation_audit::checkpoint(AllocationAuditCheckpoint::BeforeSolver);
            let mut advance = session.into_polled_advance(delta);
            let result = loop {
                match advance.poll() {
                    HashLifeAdvancePoll::Pending => {}
                    HashLifeAdvancePoll::Complete(result) => break result,
                }
            };
            session = advance.into_session();
            let valid =
                allocation_audit::checkpoint(AllocationAuditCheckpoint::AfterSolver).is_some();
            let after = allocation_audit::attempts();
            let calls: [usize; 3] = std::array::from_fn(|i| after[i].wrapping_sub(before[i]));
            eprintln!(
                "same_session sequence={sequence:?} delta={delta} result={result:?} valid={valid} attempts={calls:?}",
            );
            assert!(valid, "allocation audit invalid");
            assert_eq!(calls, [0, 0, 0], "advance allocated");
            assert!(result.is_ok(), "advance failed: {result:?}");
            if result.is_err() {
                complete = false;
                break;
            }
        }
        let pause = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut preparation = HashLifeSession::with_limits(config.hashlife_limits)
            .into_grid_preparation(initial_grid(&config)?);
        while !matches!(
            preparation
                .poll(false)
                .map_err(|e| format!("prepare: {e:?}"))?,
            GridPreparationPoll::Prepared { .. }
        ) {}
        assert!(preparation.begin_reserved_admission());
        loop {
            if let Some(result) = preparation.poll_reserved_admission(false) {
                assert!(result.map_err(|e| format!("admit: {e:?}"))?);
                break;
            }
        }
        assert!(preparation.begin_bounded_build());
        loop {
            if let Some(result) = preparation.poll_bounded_build(&stop) {
                assert!(result.map_err(|e| format!("build: {e:?}"))?);
                break;
            }
        }
        let (session, grid) = preparation.into_parts();
        drop(grid);
        let before = allocation_audit::attempts();
        allocation_audit::checkpoint(AllocationAuditCheckpoint::BeforeSolver);
        let mut advance = session.into_polled_advance_interruptible(3, pause.clone(), stop);
        while advance.audit_committed_generations() == 0 {
            assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        }
        pause.store(true, std::sync::atomic::Ordering::Relaxed);
        let result = advance.poll();
        let mut session = advance.into_session();
        let valid = allocation_audit::checkpoint(AllocationAuditCheckpoint::AfterSolver).is_some();
        let after = allocation_audit::attempts();
        let calls: [usize; 3] = std::array::from_fn(|i| after[i].wrapping_sub(before[i]));
        assert!(valid);
        assert_eq!(calls, [0, 0, 0]);
        assert!(matches!(
            result,
            HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
                starting_generation: 0,
                requested_delta: 3,
                completed_generations: 1,
                reached_generation: 1
            }))
        ));
        let actual = session
            .extract_grid(GridExtractionPolicy::FullGridIfUnder {
                max_population: 3_000_000,
                max_chunks: 100_000,
                max_bounds_span: 10_000,
            })
            .map_err(|e| format!("extract: {e:?}"))?;
        assert_eq!(actual, first.clone().ok_or("missing first oracle")?);
        eprintln!("cancel_after_first_commit scalar_match=true attempts={calls:?}");
        let before = allocation_audit::attempts();
        allocation_audit::checkpoint(AllocationAuditCheckpoint::BeforeSolver);
        let mut retry = session.into_polled_advance(2);
        let result = loop {
            if let HashLifeAdvancePoll::Complete(result) = retry.poll() {
                break result;
            }
        };
        let mut session = retry.into_session();
        let valid = allocation_audit::checkpoint(AllocationAuditCheckpoint::AfterSolver).is_some();
        let after = allocation_audit::attempts();
        let calls: [usize; 3] = std::array::from_fn(|i| after[i].wrapping_sub(before[i]));
        assert!(valid);
        assert_eq!(calls, [0, 0, 0]);
        assert!(result.is_ok(), "retry failed: {result:?}");
        let actual = session
            .extract_grid(GridExtractionPolicy::FullGridIfUnder {
                max_population: 3_000_000,
                max_chunks: 100_000,
                max_bounds_span: 10_000,
            })
            .map_err(|e| format!("retry extract: {e:?}"))?;
        assert_eq!(actual, oracle);
        eprintln!("retry_after_cancel scalar_match=true attempts={calls:?}");
        if complete {
            let actual = session
                .extract_grid(GridExtractionPolicy::FullGridIfUnder {
                    max_population: 3_000_000,
                    max_chunks: 100_000,
                    max_bounds_span: 10_000,
                })
                .map_err(|error| format!("extract: {error:?}"))?;
            assert_eq!(actual, oracle, "sequence {sequence:?}");
            eprintln!("same_session sequence={sequence:?} independent_scalar_match=true");
        }
    }
    Ok(())
}
