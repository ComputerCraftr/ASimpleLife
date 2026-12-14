use super::HashLifeEngine;

impl HashLifeEngine {
    pub(super) fn record_reusable_slot_search(&mut self, examined: usize) {
        use crate::hashlife::work::{PrimitiveWorkV1, WorkPhase};
        if examined != 0 {
            let words = examined as u128;
            self.future_state.admission.record_phase_work(
                WorkPhase::OrdinaryExecution,
                PrimitiveWorkV1 {
                    word_load_64: words,
                    logical_boolean: 2 * words,
                    logical_compare: 2 * words,
                    ..PrimitiveWorkV1::default()
                },
            );
        }
    }
}
