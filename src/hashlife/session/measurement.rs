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
