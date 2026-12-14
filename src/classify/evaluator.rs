//! Shared evidence decisions; adapters own stepping and capture resources.
use super::{
    BitGrid, Classification, ClassificationLimits, ClassificationReport, Coord,
    ExactRecurrenceTracker, Observation, ObserveOutcome, PERSISTENT_EXPANSION_WINDOW,
    bounds_dimensions, detect_persistent_expansion, effective_generation_limit,
    settling_extension_limit,
};

pub(crate) struct EvidenceEvaluator {
    pub(crate) recurrence: ExactRecurrenceTracker,
    limits: ClassificationLimits,
    generation_limit: u64,
    metrics: [(usize, Coord, Coord, Coord, Coord, Coord); PERSISTENT_EXPANSION_WINDOW * 2 + 1],
    samples: usize,
}

impl EvidenceEvaluator {
    pub(crate) fn new(
        recurrence: ExactRecurrenceTracker,
        limits: &ClassificationLimits,
        generation_limit: u64,
    ) -> Self {
        Self {
            recurrence,
            limits: limits.clone(),
            generation_limit,
            metrics: [(0, 0, 0, 0, 0, 0); PERSISTENT_EXPANSION_WINDOW * 2 + 1],
            samples: 0,
        }
    }

    pub(crate) fn observe(
        &mut self,
        generation: u64,
        observation: Result<Observation, crate::recurrence::RecurrenceUnavailable>,
        empty: bool,
        grid: Option<&BitGrid>,
    ) -> Option<ClassificationReport> {
        self.observe_exact(generation, Some(observation), empty)
            .or_else(|| self.observe_remaining(generation, grid))
    }

    /// Process decisive exact evidence before requesting optional grid data.
    pub(crate) fn observe_exact(
        &mut self,
        generation: u64,
        observation: Option<Result<Observation, crate::recurrence::RecurrenceUnavailable>>,
        empty: bool,
    ) -> Option<ClassificationReport> {
        if empty {
            return Some(ClassificationReport::from_legacy(
                &Classification::DiesOut {
                    at_generation: generation,
                },
            ));
        }
        if let Some(ObserveOutcome::Repeated(certificate)) =
            observation.map(|observation| self.recurrence.observe_result(observation))
        {
            let (dx, dy) = certificate.delta();
            if let Some(delta) = Coord::try_from(dx).ok().zip(Coord::try_from(dy).ok()) {
                let result = if delta == (0, 0) {
                    Classification::Repeats {
                        period: certificate.period(),
                        first_seen: certificate.first_seen(),
                    }
                } else {
                    Classification::Spaceship {
                        period: certificate.period(),
                        first_seen: certificate.first_seen(),
                        delta,
                        detected_at: generation,
                    }
                };
                return Some(ClassificationReport::from_legacy(&result));
            }
        }
        None
    }

    pub(crate) fn observe_remaining(
        &mut self,
        generation: u64,
        grid: Option<&BitGrid>,
    ) -> Option<ClassificationReport> {
        if let Some(grid) = grid {
            self.generation_limit = self.generation_limit.max(effective_generation_limit(
                &self.limits,
                grid.population(),
                grid.bounds(),
            ));
            if let Some((x0, y0, x1, y1)) = grid.bounds() {
                let (_, _, span) = bounds_dimensions((x0, y0, x1, y1));
                if self.samples == self.metrics.len() {
                    self.metrics.rotate_left(1);
                    self.samples -= 1;
                }
                self.metrics[self.samples] = (grid.population(), x0, x1, y0, y1, span);
                self.samples += 1;
                if let Some(result) = detect_persistent_expansion(
                    generation,
                    &self.metrics[..self.samples],
                    grid,
                    &self.limits,
                ) {
                    return Some(ClassificationReport::from_legacy(&result));
                }
            }
        } else {
            self.samples = 0;
        }
        if generation >= self.generation_limit {
            if let Some(next) = settling_extension_limit(
                &self.limits,
                self.generation_limit,
                &self.metrics[..self.samples],
            ) {
                self.generation_limit = next;
            }
            if generation >= self.generation_limit {
                return Some(ClassificationReport::from_legacy(
                    &Classification::Unknown {
                        simulated: generation,
                    },
                ));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ClassificationEvidence, ClassificationOutcome, Lineage};
    use super::{
        BitGrid, ClassificationLimits, EvidenceEvaluator, ExactRecurrenceTracker, Observation,
    };
    use crate::RequiredExt;
    #[test]
    fn split_evidence_matches_complete_evaluation_for_exact_recurrence() {
        let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let limits = ClassificationLimits {
            max_generations: 16,
        };
        let lineage = Lineage::fresh();
        let mut combined =
            EvidenceEvaluator::new(ExactRecurrenceTracker::new(lineage), &limits, 16);
        let mut split = EvidenceEvaluator::new(ExactRecurrenceTracker::new(lineage), &limits, 16);
        for generation in 0..=1 {
            let expected = combined.observe(
                generation,
                Observation::from_grid(lineage, generation, &grid),
                false,
                Some(&grid),
            );
            let actual = split
                .observe_exact(
                    generation,
                    Some(Observation::from_grid(lineage, generation, &grid)),
                    false,
                )
                .or_else(|| split.observe_remaining(generation, Some(&grid)));
            assert_eq!(actual, expected);
            if generation == 1 {
                assert!(matches!(
                    actual.map(|report| report.outcome),
                    Some(ClassificationOutcome::StillLife)
                ));
            }
        }
    }

    #[test]
    fn extinction_needs_no_recurrence_observation() {
        let limits = ClassificationLimits {
            max_generations: 16,
        };
        let mut evidence =
            EvidenceEvaluator::new(ExactRecurrenceTracker::new(Lineage::fresh()), &limits, 16);
        let report = evidence
            .observe_exact(3, None, true)
            .or_invariant("extinction report");
        assert_eq!(report.outcome, ClassificationOutcome::Extinct);
        assert_eq!(
            report.evidence,
            ClassificationEvidence::Extinction { at_generation: 3 }
        );
    }

    #[test]
    fn horizon_reports_the_last_observed_state_without_an_extra_step() {
        let limits = ClassificationLimits { max_generations: 0 };
        let mut evidence =
            EvidenceEvaluator::new(ExactRecurrenceTracker::new(Lineage::fresh()), &limits, 0);
        let report = evidence
            .observe(
                0,
                Err(crate::recurrence::RecurrenceUnavailable::WitnessLimit),
                false,
                None,
            )
            .or_invariant("horizon report");
        assert_eq!(report.observed_through, 0);
        assert_eq!(report.outcome, ClassificationOutcome::Unresolved);
    }
}
