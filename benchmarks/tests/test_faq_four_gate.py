import copy
import json
import unittest
from pathlib import Path

from benchmarks.drivers import hashlife_cutover as gate


class FaqQualificationTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.corpus = json.loads((root / 'fixtures' / 'hashlife_faq_four_v3.json').read_text())
        self.registration = json.loads((root / 'policies' / 'hashlife_faq_four_registration_v3.json').read_text())
        self.report = {'split': 'holdout', 'corpusSha256': self.registration['corpusSha256'],
            'platform': 'macOS-27.2.1-arm64-arm-64bit-Mach-O', 'machine': 'arm64',
            'warmups': 1, 'measuredPairs': 7, 'modes': ['faq-four'], 'defaultCandidateMode': None,
            'complete': True, 'unavailableCases': [], 'cases': []}
        for index, key in enumerate(('baselineBinarySha256', 'binarySha256', 'baselineMemoryBinarySha256',
                                     'candidateMemoryBinarySha256', 'controllerSha256', 'supervisorSha256')):
            value = str((0, 0, 1, 1, 4, 5)[index]) * 64
            self.registration[key] = self.report[key] = self.report[key + 'After'] = value
        def sample(case, candidate, audit=False):
            peak = 26 * 1024 * 1024
            family = case['family']
            measurement = {'exactDigest': 'same', 'elapsedNanos': 80 if candidate and family == 'faq-warm' else 100,
                'profile': 'interface8', 'memoryEvidence': {'sampledOwnedPeakBytes': peak,
                    'lifetimeCoverageComplete': False}, 'work': {}, 'pathReceipt': {
                        'h2EmptyGuardEnabled': True, 'packedParentEnabled': True, 'separatorEnabled': True}}
            if family in ('faq-cold', 'faq-warm', 'near-pressure'):
                repetitions = case['workload']['repetitions']
                measurement['work']['faqFourTick'] = {'optimized': candidate, 'repetitions': repetitions,
                    'cacheHits': repetitions - 1 if candidate else 0, 'guardedSourceReads': 93 if candidate else 0,
                    'literalChartReads': 0 if candidate else 256, 'factors': 115 if candidate else 0,
                    'workBound': 7000 if candidate else 0, 'contextLanes': 64, 'legalContexts': 50}
            value = {'requestSha256': 'e' * 64, 'allocationAuditScope': 'faq-four-v1',
                     'trackedMemoryLimitBytes': 33554432, 'observedRetainedHighWaterBytes': peak,
                     'measurement': measurement}
            if audit:
                phases = [0] * 9
                phases[7 if family == 'snapshot-round-trip' else 1] = peak - 100
                value.update({'processRustAllocationPeakUpperBoundBytes': peak - 100,
                              'processRustLogicalPeakUpperBoundBytes': peak - 100,
                              'solverLogicalAllocationPeakLowerBoundBytes': peak - 100,
                              'engineAccountedInlineUpperBoundBytes': 48192,
                              'engineAccountedInlineLowerBoundBytes': 30000,
                              'allocationPhaseRequestedPeakBytes': phases})
            return value
        for case in self.corpus['holdout']:
            pairs = [{'excluded': i == 0, 'baselineFirst': i % 2 == 0,
                      'baseline': sample(case, False), 'candidate': sample(case, True),
                      'baselineMemory': sample(case, False, True), 'candidateMemory': sample(case, True, True)}
                     for i in range(8)]
            self.report['cases'].append({'name': case['name'], 'family': case['family'],
                                         'mode': 'faq-four', 'pairs': pairs})

    def evaluate(self):
        return gate.evaluate_holdout(self.report, self.registration, self.corpus, self.registration['corpusSha256'])

    def test_frozen_corpus_and_valid_evidence(self):
        gate.validate_faq_corpus(self.corpus)
        self.assertEqual(gate.digest(Path(__file__).resolve().parents[1] / 'fixtures' / 'hashlife_faq_four_v3.json'),
                         self.registration['corpusSha256'])
        result = self.evaluate()
        self.assertTrue(result['qualified'], result)

    def test_overlay_changes_only_marked_demand(self):
        baseline = gate.control_overlay('baseline', faq_baseline=True)
        candidate = gate.control_overlay('faq-four')
        self.assertIs(baseline.pop('faqMarked'), False)
        self.assertIs(candidate.pop('faqMarked'), True)
        self.assertEqual(baseline, candidate)
        self.assertNotIn('constraintSeparator', candidate)

    def test_missing_memo_scope_pressure_and_pins_fail_closed(self):
        for defect in ('memo', 'scope', 'h2', 'warmup_pressure', 'audit_pressure', 'pin'):
            with self.subTest(defect=defect):
                original = copy.deepcopy(self.report)
                target = next(c for c in self.report['cases'] if c['family'] == 'faq-warm')['pairs'][0]
                pressure = next(c for c in self.report['cases'] if c['family'] == 'near-pressure')['pairs'][0]
                if defect == 'memo':
                    target['candidateMemory']['measurement']['work']['faqFourTick']['cacheHits'] = 0
                if defect == 'scope':
                    target['candidate']['allocationAuditScope'] = 'd4-joint-v1'
                if defect == 'h2':
                    target['candidate']['measurement']['pathReceipt']['h2EmptyGuardEnabled'] = False
                if defect == 'warmup_pressure':
                    pressure['candidate']['observedRetainedHighWaterBytes'] = 1
                    pressure['candidate']['measurement']['memoryEvidence']['sampledOwnedPeakBytes'] = 1
                if defect == 'audit_pressure':
                    pressure['baselineMemory']['observedRetainedHighWaterBytes'] = 1
                    pressure['baselineMemory']['measurement']['memoryEvidence']['sampledOwnedPeakBytes'] = 1
                if defect == 'pin':
                    self.report['binarySha256After'] = 'f' * 64
                self.assertFalse(self.evaluate()['qualified'])
                self.report = original

    def test_bad_pressure_recipe_bool_repetition_and_different_builds_fail_closed(self):
        for defect in ('cap', 'prelude', 'boolean'):
            corpus = copy.deepcopy(self.corpus)
            case = next(c for c in corpus['holdout'] if c['family'] == 'near-pressure')
            if defect == 'cap':
                case['allocationHardLimitBytes'] = 32000000
            if defect == 'prelude':
                case['workload']['prelude_generations'] = 127
            if defect == 'boolean':
                case = next(c for c in corpus['holdout'] if c['family'] == 'faq-cold')
                case['workload']['repetitions'] = True
            with self.assertRaises(ValueError):
                gate.validate_faq_corpus(corpus)
        self.registration['binarySha256'] = self.report['binarySha256'] = self.report['binarySha256After'] = 'a' * 64
        self.assertFalse(self.evaluate()['qualified'])

    def test_aligned_phase_lower_is_disjoint_and_fail_closed(self):
        for case in self.report['cases']:
            if case['family'] != 'snapshot-round-trip':
                continue
            for pair in case['pairs']:
                for arm in ('baseline', 'candidate', 'baselineMemory', 'candidateMemory'):
                    sample = pair[arm]
                    sample['observedRetainedHighWaterBytes'] = 688044
                    sample['measurement']['memoryEvidence']['sampledOwnedPeakBytes'] = 688044
                    if arm.endswith('Memory'):
                        sample['processRustAllocationPeakUpperBoundBytes'] = 679056
                        sample['processRustLogicalPeakUpperBoundBytes'] = 679056
                        sample['solverLogicalAllocationPeakLowerBoundBytes'] = 677084
                        sample['allocationPhaseRequestedPeakBytes'][7] = 679056
        snapshot = next(c for c in self.report['cases'] if c['family'] == 'snapshot-round-trip')['pairs'][0]
        aligned = gate.aligned_session_lower(snapshot['baselineMemory'],
            next(c for c in self.corpus['holdout'] if c['family'] == 'snapshot-round-trip'))
        self.assertEqual(aligned, 707084)
        self.assertTrue(self.evaluate()['qualified'])
        for defect in ('phase', 'impossible_peak', 'inline'):
            original = copy.deepcopy(self.report)
            audit = next(c for c in self.report['cases'] if c['family'] == 'snapshot-round-trip')['pairs'][0]['baselineMemory']
            if defect == 'phase':
                audit['allocationPhaseRequestedPeakBytes'][7] = 0
            if defect == 'impossible_peak':
                audit['allocationPhaseRequestedPeakBytes'][7] += 1
            if defect == 'inline':
                audit['engineAccountedInlineLowerBoundBytes'] = 50000
            self.assertFalse(self.evaluate()['qualified'])
            self.report = original


if __name__ == '__main__':
    unittest.main()
