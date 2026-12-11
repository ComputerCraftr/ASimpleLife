import copy
import json
import os
import unittest
from pathlib import Path

import hashlife_cutover as gate


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.corpus = {'warmups': 1, 'measuredPairs': 7, 'holdout': [
            {'name': 'c', 'family': 'cold', 'allocationHardLimitBytes': 1000},
            {'name': 'w', 'family': 'warm', 'allocationHardLimitBytes': 1000}]}
        self.registration = {'corpusSha256': 'frozen', 'measuredPairs': 7,
                             'excludedWarmups': 1, 'targetFamily': {'packed': 'cold'},
                             'familyRatio': 'median of the per-case median paired timing ratios',
                             'targetTimingLimit': 0.9, 'otherTimingLimit': 1.05,
                             'ownedPeakLimit': 1.05,
                             'ownedPeakBoundScope': 'interface8-rust-heap-plus-engine-inline',
                             'binarySha256': 'a' * 64,
                             'baselineBinarySha256': 'b' * 64,
                             'baselineMemoryBinarySha256': 'c' * 64,
                             'candidateMemoryBinarySha256': 'd' * 64}
        def sample(time):
            return {'requestSha256': 'e' * 64, 'trackedMemoryLimitBytes': 1000, 'observedRetainedHighWaterBytes': 800,
                    'measurement': {'exactDigest': 'same', 'elapsedNanos': time,
                                    'memoryEvidence': {'sampledOwnedPeakBytes': 800,
                                                       'lifetimeCoverageComplete': True}}}
        def audit(time):
            value = sample(time)
            value['processRustAllocationPeakUpperBoundBytes'] = 790
            value['engineAccountedInlineUpperBoundBytes'] = 10
            value['solverLogicalAllocationPeakLowerBoundBytes'] = 780
            return value
        def case(name, family, candidate):
            return {'name': name, 'family': family, 'mode': 'packed', 'pairs': [
                {'excluded': i == 0, 'baselineFirst': i % 2 == 0,
                 'baseline': sample(100), 'candidate': sample(candidate),
                 'baselineMemory': audit(100), 'candidateMemory': audit(candidate)} for i in range(8)]}
        self.report = {'binarySha256After': 'a' * 64, 'baselineBinarySha256After': 'b' * 64,
                       'baselineMemoryBinarySha256After': 'c' * 64,
                       'candidateMemoryBinarySha256After': 'd' * 64, 'platform': 'macOS-27.2.1-arm64-arm-64bit-Mach-O',
                       'machine': 'arm64', 'binarySha256': 'a' * 64,
                       'baselineBinarySha256': 'b' * 64, 'baselineMemoryBinarySha256': 'c' * 64,
                       'candidateMemoryBinarySha256': 'd' * 64, 'split': 'holdout', 'corpusSha256': 'frozen', 'warmups': 1,
                       'measuredPairs': 7, 'modes': ['packed'], 'complete': True,
                       'unavailableCases': [], 'cases': [case('c', 'cold', 80), case('w', 'warm', 105)]}
        self.registration['modes'] = ['packed']
        for key, value in (('controllerSha256', 'e' * 64), ('supervisorSha256', 'f' * 64)):
            self.registration[key] = self.report[key] = self.report[key + 'After'] = value

    def evaluate(self):
        return gate.evaluate_holdout(self.report, self.registration, self.corpus, 'frozen')

    def test_h2_frozen_v2_and_misregistered_v1(self):
        self.assertEqual(gate.h2_guard_masks(), {
            0x810240000, 0x1008240000, 0x40810040000, 0x41008040000,
            0x200810200000, 0x201008200000, 0x240810000000, 0x241008000000,
        })
        path = Path(__file__).resolve().parent
        with (path / 'hashlife_h2_guard_v1.json').open() as handle:
            with self.assertRaises(ValueError):
                gate.validate_h2_targets(json.load(handle))
        with (path / 'hashlife_h2_guard_v2.json').open() as handle:
            gate.validate_h2_targets(json.load(handle))

    def test_h2_preflight_rejects_uncertified_and_overlapping_words(self):
        corpus = {'selection': [{'family': 'h2-empty', 'name': 'a',
                  'workload': {'kind': 'h2-empty-quadrants', 'tiles': [gate.H2_BASE_MASK]}}],
                  'holdout': [{'family': 'h2-empty', 'name': 'b',
                  'workload': {'kind': 'h2-empty-quadrants',
                               'tiles': [gate.H2_BASE_MASK & (gate.H2_BASE_MASK - 1)]}}]}
        gate.validate_h2_targets(corpus)
        corpus['holdout'][0]['workload']['tiles'] = [(1 << 64) - 1]
        with self.assertRaises(ValueError):
            gate.validate_h2_targets(corpus)
        corpus['holdout'][0]['workload']['tiles'] = [gate.H2_BASE_MASK]
        with self.assertRaises(ValueError):
            gate.validate_h2_targets(corpus)

    def test_h2_guard_preserves_production_default_controls(self):
        self.assertEqual(dict(zip(gate.KEYS, gate.MODES['h2-guard'])), {
            'warmHit': False, 'packedParent': True, 'separator': True,
            'separatorCandidate': False, 'directCanonical': False,
            'exhaustiveOrientations': False,
        })

    def test_h2_guard_requires_target_activity_for_every_pair(self):
        self.registration['modes'] = self.report['modes'] = ['h2-guard']
        self.registration['targetFamily'] = {'h2-guard': 'h2-empty'}
        self.corpus['holdout'][0]['family'] = 'h2-empty'
        self.corpus['holdout'][0]['workload'] = {'kind': 'h2-empty-quadrants', 'tiles': [gate.H2_BASE_MASK]}
        self.corpus['selection'] = [{'family': 'h2-empty', 'name': 'selection',
                                     'workload': {'kind': 'h2-empty-quadrants',
                                                  'tiles': [gate.H2_BASE_MASK & (gate.H2_BASE_MASK - 1)]}}]
        for case in self.report['cases']:
            case['mode'] = 'h2-guard'
            if case['name'] == 'c':
                case['family'] = 'h2-empty'
                for pair in case['pairs']:
                    pair['candidate']['measurement'].update({
                        'h2EmptyGuardAttempts': 5, 'h2EmptyGuardHits': 2,
                        'h2EmptyGuardShapeChecks': 3, 'h2EmptyGuardWaveHits': 0,
                        'h2TableBuilds': 0,
                    })
        self.assertTrue(self.evaluate()['qualified'])
        measurement = self.report['cases'][0]['pairs'][0]['candidate']['measurement']
        measurement['h2TableBuilds'] = 1
        self.assertFalse(self.evaluate()['qualified'])
        measurement['h2TableBuilds'] = 0
        self.report['cases'][0]['pairs'][0]['candidate']['measurement']['h2EmptyGuardHits'] = 0
        self.assertFalse(self.evaluate()['qualified'])

    def test_valid_and_regression(self):
        self.assertTrue(self.evaluate()['qualified'])
        for pair in self.report['cases'][1]['pairs']:
            pair['candidate']['measurement']['elapsedNanos'] = 106
        self.assertFalse(self.evaluate()['qualified'])

    def test_missing_evidence_and_limits_fail_closed(self):
        for mutation in ('missing', 'limit', 'peak', 'threshold', 'pairs', 'audit_upper', 'audit_request', 'audit_missing'):
            with self.subTest(mutation=mutation):
                original = copy.deepcopy((self.report, self.registration))
                if mutation == 'missing': self.report['cases'].pop()
                if mutation == 'limit': self.report['cases'][0]['pairs'][1]['candidate']['trackedMemoryLimitBytes'] = 1001
                if mutation == 'peak': self.report['cases'][0]['pairs'][1]['candidate']['measurement']['memoryEvidence']['sampledOwnedPeakBytes'] = 841
                if mutation == 'threshold': self.registration['otherTimingLimit'] = 2
                if mutation == 'pairs': self.report['cases'][0]['pairs'].pop()
                if mutation == 'audit_upper': self.report['cases'][0]['pairs'][1]['candidateMemory']['processRustAllocationPeakUpperBoundBytes'] = 831
                if mutation == 'audit_request': self.report['cases'][0]['pairs'][1]['candidateMemory']['requestSha256'] = 'other'
                if mutation == 'audit_missing': del self.report['cases'][0]['pairs'][1]['candidateMemory']
                self.assertFalse(self.evaluate()['qualified'])
                self.report, self.registration = original

    def test_warmup_memory_and_attestation_fail_closed(self):
        for mutation in ('warmup_limit', 'warmup_peak_bool',
                         'warmup_peak_zero', 'timing_bool', 'platform', 'pin', 'missing_pin'):
            with self.subTest(mutation=mutation):
                original = copy.deepcopy((self.report, self.registration))
                sample = self.report['cases'][0]['pairs'][0]['candidate']
                evidence = sample['measurement']['memoryEvidence']
                if mutation == 'warmup_limit': sample['trackedMemoryLimitBytes'] = True
                if mutation == 'warmup_peak_bool': evidence['sampledOwnedPeakBytes'] = True
                if mutation == 'warmup_peak_zero': evidence['sampledOwnedPeakBytes'] = 0
                if mutation == 'timing_bool': self.report['cases'][0]['pairs'][1]['candidate']['measurement']['elapsedNanos'] = True
                if mutation == 'platform': self.report['machine'] = 'x86_64'
                if mutation == 'pin': self.report['binarySha256'] = 'c' * 64
                if mutation == 'missing_pin': del self.registration['baselineBinarySha256']
                self.assertFalse(self.evaluate()['qualified'])
                self.report, self.registration = original

    def test_audit_upper_bound_substitutes_for_incomplete_engine_coverage(self):
        for case in self.report['cases']:
            for pair in case['pairs']:
                for side in ('baseline', 'candidate'):
                    pair[side]['measurement']['memoryEvidence']['lifetimeCoverageComplete'] = False
        result = self.evaluate()
        self.assertTrue(result['qualified'], result)
        self.assertFalse(result['modes']['packed']['lifetimeCoverageComplete'])

    def test_solver_lower_bound_can_capture_peak_before_retained_sample(self):
        audit = self.report['cases'][0]['pairs'][1]['baselineMemory']
        audit['observedRetainedHighWaterBytes'] = 700
        self.assertTrue(self.evaluate()['qualified'])
        audit['solverLogicalAllocationPeakLowerBoundBytes'] = 701
        self.assertFalse(self.evaluate()['qualified'])

    def test_logical_owned_ratio_uses_separate_cap_and_pressure_evidence(self):
        self.registration['ownedPeakBoundScope'] = 'interface8-logical-rust-heap-plus-engine-inline'
        self.registration['pressurePredicate'] = 'solver-owned-lower-bound-at-least-75-percent'
        self.corpus['holdout'][1]['family'] = 'near-pressure'
        self.report['cases'][1]['family'] = 'near-pressure'
        for case in self.report['cases']:
            for pair in case['pairs']:
                for side in ('baseline', 'candidate'):
                    pair[side]['observedRetainedHighWaterBytes'] = 700
                    audit = pair[side + 'Memory']
                    audit['observedRetainedHighWaterBytes'] = 700
                    audit['processRustAllocationPeakUpperBoundBytes'] = 900
                    audit['processRustLogicalPeakUpperBoundBytes'] = 790
        self.assertTrue(self.evaluate()['qualified'])
        audit = self.report['cases'][1]['pairs'][0]['candidateMemory']
        audit['processRustAllocationPeakUpperBoundBytes'] = 991
        self.assertFalse(self.evaluate()['qualified'])

    def test_pressure_predicate_includes_audit_and_warmup(self):
        self.corpus['holdout'][1]['family'] = 'near-pressure'
        self.report['cases'][1]['family'] = 'near-pressure'
        self.registration['pressurePredicate'] = 'retained-high-water-at-least-75-percent'
        self.assertTrue(self.evaluate()['qualified'])
        self.report['cases'][1]['pairs'][0]['candidateMemory']['observedRetainedHighWaterBytes'] = 749
        self.assertFalse(self.evaluate()['qualified'])

    def test_frozen_reports_fail(self):
        path = os.environ.get('ASL_CUTOVER_RECEIPTS')
        if path is None:
            self.skipTest('ASL_CUTOVER_RECEIPTS not set')
        root = Path(path)
        corpus_path = gate.CORPUS
        corpus = json.loads(corpus_path.read_text())
        registration = json.loads((root / 'registration-post-gc.json').read_text())
        for name in ('holdout-individual-receipts.json', 'holdout-post-gc-receipts.json'):
            with self.subTest(name=name):
                result = gate.evaluate_holdout(json.loads((root / name).read_text()), registration,
                                               corpus, gate.digest(corpus_path))
                self.assertFalse(result['qualified'])
                self.assertIn('collection incomplete', result['errors'])
                self.assertTrue(any('registered binary pin' in error for error in result['errors']))
                self.assertIn('cold', result['modes']['packed']['familyMedianRatios'])
                self.assertTrue(all(not mode['lifetimeCoverageComplete'] for mode in result['modes'].values()))


if __name__ == '__main__':
    unittest.main()
