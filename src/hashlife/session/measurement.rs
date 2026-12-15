use super::HashLifeSession;

impl HashLifeSession {
    /// Finish the ordinary persistent run at a benchmark fixture boundary.
    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn benchmark_finish_active_run(&mut self) {
        self.finish_active_run();
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn future_profile(
        &mut self,
        profile: crate::hashlife::future::runtime::ExecutionProfile,
    ) {
        self.engine.future_state.experimental.invalidate();
        self.engine.future_state.experimental.profile = profile;
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn set_constraint_separator(&mut self, enabled: bool) {
        self.engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = enabled;
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn set_fullcrop_miter(&mut self, enabled: bool) {
        self.engine
            .future_state
            .experimental
            .constraint_separator
            .miter_fullcrop = enabled;
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn set_parent_miter(&mut self, enabled: bool) {
        self.engine
            .future_state
            .experimental
            .constraint_separator
            .miter_parent = enabled;
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn set_faq_marked(&mut self, enabled: bool) {
        self.engine
            .future_state
            .experimental
            .constraint_separator
            .faq_marked = enabled;
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn set_monge_marked(&mut self, enabled: bool) {
        self.engine
            .future_state
            .experimental
            .constraint_separator
            .monge_marked = enabled;
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn set_through_sector(&mut self, enabled: bool) {
        self.engine
            .future_state
            .experimental
            .constraint_separator
            .through_sector = enabled;
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn set_h2_empty_guard(&mut self, enabled: bool) {
        self.engine.future_state.experimental.h2_empty_guard = enabled;
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn future_cutover_controls(
        &mut self,
        warm_hit: bool,
        packed_parent: bool,
        separator: bool,
        separator_candidate: bool,
        direct_canonical: bool,
        exhaustive_orientations: bool,
    ) {
        let state = &mut self.engine.future_state.experimental;
        state.exact_warm_hit = warm_hit;
        state.direct_canonical_probe = direct_canonical;
        state.exhaustive_orientations = exhaustive_orientations;
        state.exact_parent_join_h1 = packed_parent;
        state.exact_separator_join = separator;
        state.exact_separator_candidate = separator_candidate;
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(crate) fn future_measurement(
        &self,
        profile: crate::hashlife::future::runtime::ExecutionProfile,
        fixture: &str,
        elapsed: u128,
        exact: &[u8],
    ) -> Result<crate::hashlife::future::runtime::Measurement, String> {
        crate::hashlife::future::runtime::report(
            &self.engine,
            profile,
            fixture,
            self.generation(),
            elapsed,
            exact,
        )
    }
}

#[cfg(all(
    test,
    feature = "experimental-future",
    feature = "packed-leaf",
    feature = "authoritative-d4",
    not(feature = "pressure-short-prefix")
))]
#[test]
fn parent_extinction_session_retries_and_commits_only_the_exact_crop() -> Result<(), String> {
    use crate::bitgrid::BitGrid;
    use crate::hashlife::PopulationCount;
    use std::sync::{Arc, atomic::AtomicBool};
    let mut grid = BitGrid::empty();
    for y in (0..32).step_by(8) {
        for x in (0..32).step_by(8) {
            grid.set(x, y, true);
        }
    }
    for enabled in [false, true] {
        let mut session = HashLifeSession::default();
        session.set_parent_miter(enabled);
        session.future_cutover_controls(false, true, true, false, false, false);
        session.try_load_grid(&grid).map_err(|e| format!("{e:?}"))?;
        assert!(
            session
                .advance_root_cancellable(1, &Arc::new(AtomicBool::new(true)))
                .is_err()
        );
        assert_eq!(session.generation(), 0);
        assert_eq!(session.population_count(), Some(PopulationCount::Exact(16)));
        assert_eq!(session.engine.stats.miter.parent.extinction_hits, 0);
        session.advance_root(1).map_err(|e| format!("{e:?}"))?;
        assert_eq!(session.generation(), 1);
        // Spacing eight separates every pair of Moore neighbourhoods.
        assert_eq!(session.population_count(), Some(PopulationCount::Exact(0)));
        assert_eq!(
            session.engine.stats.miter.parent.extinction_hits > 0,
            enabled
        );
        assert_eq!(session.engine.stats.miter.parent.hit_child_reads, 0);
    }
    Ok(())
}

#[cfg(all(
    test,
    feature = "experimental-future",
    feature = "packed-leaf",
    feature = "authoritative-d4",
    not(feature = "pressure-short-prefix")
))]
#[test]
fn level_five_extinction_public_session() -> Result<(), String> {
    use crate::bitgrid::BitGrid;
    use std::sync::{Arc, atomic::AtomicBool};

    let mut grid = BitGrid::empty();
    grid.set(0, 0, true);
    grid.set(63, 63, true);
    for y in 8..56 {
        for x in 8..56 {
            if [0, 15].contains(&(y % 16)) && [4, 11].contains(&(x % 16)) {
                grid.set(x, y, true);
            }
        }
    }
    let mut expected = BitGrid::empty();
    for y in -1..=64 {
        for x in -1..=64 {
            let mut neighbors = 0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if (dx, dy) != (0, 0) && grid.get(x + dx, y + dy) {
                        neighbors += 1;
                    }
                }
            }
            if neighbors == 3 || (neighbors == 2 && grid.get(x, y)) {
                expected.set(x, y, true);
            }
        }
    }
    for limit in [1, 200_000] {
        let mut session = HashLifeSession::default();
        session.future_cutover_controls(false, true, true, false, false, false);
        let mut prelude = BitGrid::empty();
        for y in (0..64).step_by(8) {
            for x in (0..64).step_by(8) {
                prelude.set(x, y, true);
            }
        }
        session
            .try_load_grid(&prelude)
            .map_err(|error| format!("{error:?}"))?;
        session
            .advance_root(1)
            .map_err(|error| format!("{error:?}"))?;
        session.set_parent_miter(true);
        session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit = limit;
        session
            .try_load_grid(&grid)
            .map_err(|error| format!("{error:?}"))?;
        assert!(
            session
                .advance_root_cancellable(1, &Arc::new(AtomicBool::new(true)))
                .is_err()
        );
        assert_eq!(session.generation(), 0);
        assert_eq!(
            session
                .sample_grid()
                .map_err(|error| format!("{error:?}"))?,
            grid
        );
        assert_eq!(session.engine.stats.miter.parent.extinction_hits, 0);
        session
            .advance_root(1)
            .map_err(|error| format!("{error:?}"))?;
        assert_eq!(
            session
                .sample_grid()
                .map_err(|error| format!("{error:?}"))?,
            expected
        );
        let stats = session.engine.stats.miter.parent;
        if limit == 1 {
            assert_eq!(stats.extinction_hits, 0);
        } else {
            assert_eq!(stats.extinction_hits, 1, "{stats:?}");
            assert_eq!(stats.source_reads, 1, "{stats:?}");
            assert_eq!(stats.extinction_level5_hits, 1, "{stats:?}");
            assert_eq!(stats.hit_child_reads, 0);
        }
        session
            .try_load_grid(&grid)
            .map_err(|error| format!("{error:?}"))?;
        session
            .advance_root(1)
            .map_err(|error| format!("{error:?}"))?;
        assert_eq!(
            session
                .sample_grid()
                .map_err(|error| format!("{error:?}"))?,
            expected
        );
        assert_eq!(
            session.engine.stats.miter.parent.extinction_hits,
            stats.extinction_hits
        );
    }
    Ok(())
}
