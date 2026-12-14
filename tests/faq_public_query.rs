use a_simple_life::bitgrid::BitGrid;
use a_simple_life::hashlife::{HashLifeSession, MarkedFourTickDemand};

#[test]
fn marked_query_uses_default_build_fast_path_and_exact_fallback() -> Result<(), String> {
    let grid = BitGrid::from_cells(&[
        (3, 3),
        (6, 4),
        (7, 4),
        (8, 4),
        (4, 6),
        (6, 7),
        (8, 7),
        (9, 8),
    ]);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    let demand = MarkedFourTickDemand {
        frame: 0,
        seam: [0, 1, 2, 3, 4, 5],
        marks: [(6, 7), (8, 7)],
        weights: [2, 5],
    };
    let (first, exact) = {
        let mut query = session.marked_four_tick();
        let first = query.query((0, 0), demand, 10_000).ok_or("fast query")?;
        assert!(!first.cache_hit);
        assert_eq!(first.source_reads, 93);
        let warm = query.query((0, 0), demand, 10_000).ok_or("warm query")?;
        assert!(warm.cache_hit);
        assert_eq!(
            (warm.source_reads, warm.factors, warm.work_bound),
            (0, 0, 1)
        );
        let exact = query.query((0, 0), demand, 0).ok_or("literal fallback")?;
        assert!(!exact.cache_hit);
        assert_eq!(
            (first.coefficients, first.forward, first.reverse),
            (exact.coefficients, exact.forward, exact.reverse)
        );
        let mut bad = demand;
        bad.seam.swap(0, 1);
        assert!(query.query((0, 0), bad, 10_000).is_none());
        bad = demand;
        bad.marks.swap(0, 1);
        assert!(query.query((0, 0), bad, 10_000).is_none());
        assert!(query.query((i64::MAX, 0), demand, 10_000).is_none());
        (first, exact)
    };
    assert_eq!(
        (first.coefficients, first.forward, first.reverse),
        (exact.coefficients, exact.forward, exact.reverse)
    );
    let mut bytes = Vec::new();
    assert!(
        session
            .write_binary_snapshot(&mut bytes)
            .map_err(|e| format!("save: {e:?}"))?
    );
    let mut restored = HashLifeSession::new();
    restored
        .load_binary_snapshot_reader(bytes.as_slice())
        .map_err(|e| format!("load: {e:?}"))?;
    let reread = restored
        .marked_four_tick()
        .query((0, 0), demand, 10_000)
        .ok_or("restored query")?;
    assert!(!reread.cache_hit);
    assert_eq!(
        (first.coefficients, first.forward, first.reverse),
        (reread.coefficients, reread.forward, reread.reverse)
    );
    session
        .advance_root(1)
        .map_err(|e| format!("advance: {e:?}"))?;
    assert_eq!(session.generation(), 1);
    Ok(())
}
