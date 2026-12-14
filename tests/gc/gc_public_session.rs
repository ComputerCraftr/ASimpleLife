use a_simple_life::hashlife::{HashLifeAdvanceError, HashLifeLimits, HashLifeSession};
use std::collections::HashSet;

#[path = "../support/scalar_life.rs"]
mod scalar_life;

#[test]
fn pressure_reclaims_without_changing_the_resident_or_saved_board() -> Result<(), String> {
    let grid = a_simple_life::generators::random_soup(32, 32, 37, 41);
    let limits = HashLifeLimits {
        soft_memory_bytes: 2 << 20,
        hard_memory_bytes: 32 << 20,
    };
    let mut session = HashLifeSession::with_limits(limits);
    session
        .try_load_grid(&grid)
        .map_err(|error| format!("{error:?}"))?;
    let mut oracle: HashSet<_> = grid.live_cells().into_iter().collect();
    for generation in [16, 32, 48, 64] {
        let stats = session
            .advance_root(16)
            .map_err(|error| format!("{error:?}"))?;
        assert_eq!(stats.completed_generations, 16);
        assert_eq!(session.generation(), generation);
        for _ in 0..16 {
            oracle = scalar_life::scalar_tick(&oracle);
        }
        assert_eq!(
            session
                .sample_grid()
                .map_err(|error| format!("{error:?}"))?
                .live_cells()
                .into_iter()
                .collect::<HashSet<_>>(),
            oracle
        );
        assert!(session.allocated_bytes() <= limits.hard_memory_bytes);
    }
    assert!(session.execution_stats().gc_runs > 0);
    let mut snapshot = Vec::new();
    assert!(
        session
            .write_binary_snapshot(&mut snapshot)
            .map_err(|error| format!("{error:?}"))?
    );
    session.set_limits(HashLifeLimits {
        soft_memory_bytes: 1,
        hard_memory_bytes: 1,
    });
    assert!(matches!(
        session.advance_root(1),
        Err(HashLifeAdvanceError::MemoryBudgetExceeded {
            completed_generations: 0,
            ..
        })
    ));
    assert_eq!(session.generation(), 64);
    session.set_limits(limits);
    let mut restored = HashLifeSession::with_limits(limits);
    restored
        .load_binary_snapshot_reader(snapshot.as_slice())
        .map_err(|error| format!("{error:?}"))?;
    let next = scalar_life::scalar_tick(&oracle);
    for state in [&mut session, &mut restored] {
        assert_eq!(state.generation(), 64);
        assert_eq!(
            state
                .sample_grid()
                .map_err(|error| format!("{error:?}"))?
                .live_cells()
                .into_iter()
                .collect::<HashSet<_>>(),
            oracle
        );
        state
            .advance_root(1)
            .map_err(|error| format!("{error:?}"))?;
        assert_eq!(state.generation(), 65);
        assert_eq!(
            state
                .sample_grid()
                .map_err(|error| format!("{error:?}"))?
                .live_cells()
                .into_iter()
                .collect::<HashSet<_>>(),
            next
        );
    }
    Ok(())
}
