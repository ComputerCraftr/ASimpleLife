#!/usr/bin/env python3
"""Run preregistered paired cutover workloads with a fresh child per measurement."""
import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / 'benchmarks/fixtures/hashlife_cutover_v1.json'
MODES = {
    'baseline': (False, False, False, False, False, False),
    'd4-joint': (False, True, True, False, False, False),
    'h2-guard': (False, True, True, False, False, False),
    'faq-four': (False, True, True, False, False, False),
    'warm': (True, False, False, False, False, False),
    'packed': (False, True, False, False, False, False),
    'separator': (False, False, True, False, False, False),
    'seven-mask': (False, False, False, True, False, False),
    'exhaustive-orientations': (False, False, False, False, False, True),
    'direct-canonical': (False, False, False, False, True, False),
    'packed-direct': (False, True, False, False, True, False),
    'packed-separator': (False, True, True, False, False, False),
    'packed-seven-mask': (False, True, False, True, False, False),
    'warm-packed': (True, True, False, False, False, False),
    'warm-separator': (True, False, True, False, False, False),
    'warm-seven-mask': (True, False, False, True, False, False),
    'warm-packed-seven-mask': (True, True, False, True, False, False),
}
KEYS = ('warmHit', 'packedParent', 'separator', 'separatorCandidate', 'directCanonical', 'exhaustiveOrientations')


H2_BASE_MASK = 0x1008240000


def h2_guard_masks():
    """Independent row-major D4 images of the preregistered sufficient mask."""
    masks = set()
    for reflected in (False, True):
        for rotations in range(4):
            transformed = 0
            for y in range(8):
                for x in range(8):
                    if not (H2_BASE_MASK >> (y * 8 + x)) & 1:
                        continue
                    a, b = (7 - x if reflected else x), y
                    for _ in range(rotations):
                        a, b = 7 - b, a
                    transformed |= 1 << (b * 8 + a)
            masks.add(transformed)
    return masks


def validate_h2_targets(corpus):
    masks = h2_guard_masks()
    if len(masks) != 8:
        raise ValueError('invalid H2 D4 mask orbit')
    split_words = []
    for split in ('selection', 'holdout'):
        words = set()
        cases = [case for case in corpus[split] if case['family'] == 'h2-empty']
        if not cases:
            raise ValueError(f'missing H2 target cases in {split}')
        for case in cases:
            workload = case['workload']
            if workload['kind'] == 'h2-empty-quadrants':
                current = workload['tiles']
            elif workload['kind'] == 'tile-pair':
                current = [workload['bits_a'], workload['bits_b']]
                if workload['level'] < 5:
                    raise ValueError('H2 periodic target must be level at least 5')
            else:
                raise ValueError('unsupported H2 target workload')
            if not current or any(type(word) is not int or word <= 0
                                  or word >= 1 << 64
                                  or not any(word & ~mask == 0 for mask in masks)
                                  for word in current):
                raise ValueError(f'H2 target outside certificate mask: {case["name"]}')
            words.update(current)
        split_words.append(words)
    if split_words[0] & split_words[1]:
        raise ValueError('H2 target words overlap selection and holdout')


def d4_tile_orbit(bits):
    result = set()
    for reflected in (False, True):
        for rotations in range(4):
            word = 0
            for y in range(8):
                for x in range(8):
                    if (bits >> (y * 8 + x)) & 1:
                        a, b = (7 - x if reflected else x), y
                        for _ in range(rotations):
                            a, b = 7 - b, a
                        word |= 1 << (b * 8 + a)
            result.add(word)
    return result


def validate_d4_corpus(corpus, profile='legacy'):
    if profile == 'legacy':
        families = {'d4-acquire': 4, 'd4-repeat': 4, 'snapshot-open': 2,
                    'snapshot-round-trip': 2, 'near-pressure': 2, 'soup': 2}
        pressure_limit = 32_000_000
    elif profile in ('native-32mib-v1', 'native-32mib-pressure40-v2'):
        families = {'d4-acquire': 2, 'd4-repeat': 2, 'snapshot-open': 1,
                    'snapshot-round-trip': 1, 'near-pressure': 4}
        pressure_limit = 33_554_432
    else:
        raise ValueError('unknown D4 corpus profile')
    split_orbits = []
    split_seeds = []
    for split in ('selection', 'holdout'):
        cases = corpus[split]
        if len(cases) != sum(families.values()) or any(sum(c['family'] == name for c in cases) != count
                                   for name, count in families.items()):
            raise ValueError(f'invalid D4 family inventory: {split}')
        if len({c['name'] for c in cases}) != len(cases):
            raise ValueError('duplicate D4 case name')
        seeds, orbits = set(), set()
        for case in cases:
            family = case['family']
            work = case['workload']
            if type(case['seed']) is not int or not 0 <= case['seed'] < 1 << 64:
                raise ValueError('invalid D4 case seed')
            seeds.add(case['seed'])
            if family in ('d4-acquire', 'd4-repeat'):
                bits = work['bits']
                if (work['kind'] != 'd4-orbit' or type(bits) is not int or not 0 < bits < 1 << 64
                        or work['repetitions'] != (1 if family == 'd4-acquire' else 256)):
                    raise ValueError('invalid D4 orbit workload')
                orbit = d4_tile_orbit(bits)
                if ((work['shape_class'] == 'asymmetric' and len(orbit) != 8)
                        or (work['shape_class'] == 'symmetric' and not 2 <= len(orbit) <= 7)
                        or work['shape_class'] not in ('asymmetric', 'symmetric')):
                    raise ValueError('invalid D4 shape class')
                if (profile == 'legacy' and case['seed'] != bits) or min(orbit) in orbits:
                    raise ValueError('reused D4 orbit')
                orbits.add(min(orbit))
            elif family in ('snapshot-open', 'snapshot-round-trip', 'near-pressure'):
                operation = 'pressure-gc' if family == 'near-pressure' else family
                expected_side = (40 if profile == 'native-32mib-pressure40-v2'
                                 and split == 'holdout' and family == 'near-pressure' else 32)
                if (work['kind'] != 'd4-session' or work['operation'] != operation
                        or work['side'] != expected_side or work['generations'] != 128
                        or (family == 'near-pressure' and case.get('allocationHardLimitBytes') != pressure_limit)):
                    raise ValueError('invalid D4 session workload')
            elif work['kind'] != 'seeded-soup' or work['side'] != 32 or work['generations'] != 128:
                raise ValueError('invalid D4 soup workload')
        if len(seeds) != len(cases):
            raise ValueError('reused D4 case seed')
        split_orbits.append(orbits)
        split_seeds.append(seeds)
    if split_orbits[0] & split_orbits[1] or split_seeds[0] & split_seeds[1]:
        raise ValueError('D4 selection and holdout overlap')


def d4_receipt(measurement):
    value = measurement.get('pathReceipt')
    return value if isinstance(value, dict) else {}


def validate_faq_corpus(corpus):
    """Keep the independently frozen marked-demand and real-root pressure scope."""
    splits = []
    for split in ('selection', 'holdout'):
        cases = corpus[split]
        expected = {'faq-cold': 2, 'faq-warm': 2, 'near-pressure': 2,
                    'soups': 1, 'snapshot-round-trip': 1}
        if {family: sum(c['family'] == family for c in cases) for family in expected} != expected or len(cases) != 8:
            raise ValueError('invalid FAQ family inventory')
        if len({c['name'] for c in cases}) != len(cases):
            raise ValueError('duplicate FAQ case name')
        seeds, sources = set(), set()
        for case in cases:
            seed, work = case['seed'], case['workload']
            if type(seed) is not int or not 0 <= seed < 2**64 or seed in seeds:
                raise ValueError('invalid or reused FAQ seed')
            seeds.add(seed)
            if case.get('allocationHardLimitBytes') != 33_554_432:
                raise ValueError('FAQ cap must be 32 MiB')
            family = case['family']
            if family in ('faq-cold', 'faq-warm', 'near-pressure'):
                words, frame = work['words'], work['frame']
                marks = [[6, 7], [8, 7]] if frame == 0 else [[9, 7], [7, 7]]
                if (work['kind'] != 'faq-four-tick' or frame not in (0, 1)
                        or type(frame) is not int or work['marks'] != marks
                        or work['seam'] != [0, 1, 2, 3, 4, 5]
                        or work['weights'] != [2, 5] or work['work_budget'] != 20_000
                        or any(type(v) is not int for v in work['seam'] + work['weights'])
                        or any(type(v) is not int for mark in work['marks'] for v in mark)
                        or not isinstance(words, list) or len(words) != 4
                        or any(type(w) is not int or not 0 <= w < 2**64 for w in words)
                        or tuple(words) in sources):
                    raise ValueError('invalid FAQ source or marked demand')
                sources.add(tuple(words))
                repetitions = 16 if family == 'faq-warm' else (2 if family == 'near-pressure' else 1)
                if type(work.get('repetitions')) is not int or work['repetitions'] != repetitions:
                    raise ValueError('invalid FAQ repetition count')
                if family == 'near-pressure':
                    if work.get('background_side') != 32 or work.get('prelude_generations') != 128:
                        raise ValueError('FAQ pressure must evolve its actual retained root')
                elif work.get('background_side', 0) != 0 or work.get('prelude_generations', 0) != 0:
                    raise ValueError('unexpected FAQ prelude')
            elif family == 'soups':
                if work != {'kind': 'seeded-soup', 'side': 16, 'generations': 32}:
                    raise ValueError('invalid FAQ soup control')
            elif work != {'kind': 'd4-session', 'operation': 'snapshot-round-trip', 'side': 8, 'generations': 8}:
                raise ValueError('invalid FAQ snapshot control')
        splits.append((seeds, sources, {c['name'] for c in cases}))
    if any(splits[0][i] & splits[1][i] for i in range(3)):
        raise ValueError('FAQ selection and holdout overlap')


def faq_activity(sample, case, candidate):
    measurement = sample.get('measurement', {})
    receipt = measurement.get('work', {}).get('faqFourTick', {})
    repetitions = case['workload']['repetitions']
    return (sample.get('allocationAuditScope') == 'faq-four-v1'
            and measurement.get('profile') == 'interface8'
            and receipt.get('optimized') is candidate
            and type(receipt.get('repetitions')) is int and receipt['repetitions'] == repetitions
            and type(receipt.get('cacheHits')) is int
            and receipt['cacheHits'] == (repetitions - 1 if candidate else 0)
            and type(receipt.get('guardedSourceReads')) is int
            and receipt['guardedSourceReads'] == (93 if candidate else 0)
            and type(receipt.get('literalChartReads')) is int
            and receipt['literalChartReads'] == (0 if candidate else 256)
            and type(receipt.get('factors')) is int
            and receipt['factors'] == (115 if candidate else 0)
            and type(receipt.get('workBound')) is int
            and (0 < receipt['workBound'] <= repetitions * case['workload']['work_budget']
                 if candidate else receipt['workBound'] == 0)
            and receipt.get('contextLanes') == 64 and receipt.get('legalContexts') == 50)


def aligned_session_lower(audit, case):
    """Lower bound at a phase whose entire interval owns the stack session.

    BeforeSolver records preexisting requested heap P. The audited scoped
    logical peak G and solver lower L satisfy P = G - L. A phase peak Q can
    include at most P preexisting bytes; its remainder and explicitly charged
    inline fields are disjoint and coexist at that phase's peak.
    """
    work = case['workload']
    if (work['kind'] == 'faq-four-tick' or
            (work['kind'] == 'seeded-soup' and audit.get('allocationAuditScope') == 'faq-soup-v1')):
        indices = (1,)
    elif work['kind'] == 'd4-session' and work['operation'] == 'snapshot-round-trip':
        indices = (3, 4, 5, 6, 7)
    else:
        return None
    g = audit.get('processRustLogicalPeakUpperBoundBytes')
    lower = audit.get('solverLogicalAllocationPeakLowerBoundBytes')
    inline = audit.get('engineAccountedInlineLowerBoundBytes')
    inline_upper = audit.get('engineAccountedInlineUpperBoundBytes')
    phases = audit.get('allocationPhaseRequestedPeakBytes')
    if (type(g) is not int or type(lower) is not int or not 0 < lower <= g
            or type(inline) is not int or type(inline_upper) is not int
            or not 0 < inline <= inline_upper or not isinstance(phases, list)
            or len(phases) != 9 or any(type(q) is not int or not 0 <= q <= g for q in phases)):
        return None
    q = max(phases[i] for i in indices)
    if q == 0:
        return None
    return max(0, q - (g - lower)) + inline


class ProcessBenchmarkError(ValueError):
    pass


def artifact_workspace(path):
    if path is None:
        return tempfile.TemporaryDirectory(prefix='hashlife-cutover-')
    artifact_path = path.resolve()
    artifact_path.mkdir(parents=True, exist_ok=False)
    return contextlib.nullcontext(str(artifact_path))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_holdout(report, registration, corpus, corpus_sha256):
    """Evaluate collected pairs without modifying their preregistered thresholds.

    Timing is from ordinary binaries. Separate instrumented runs supply a
    process-wide Rust requested-allocation upper plus an attested inline
    bound, compared with the larger of the baseline's retained and
    solver-scoped confirmed allocation lower bounds from that audit.
    """
    result = {'qualified': False, 'modes': {}, 'errors': []}
    errors = result['errors']
    try:
        if report['split'] != 'holdout':
            raise ValueError('qualification requires holdout')
        if (report['corpusSha256'] != corpus_sha256 or
                registration['corpusSha256'] != corpus_sha256):
            raise ValueError('corpus does not match registration and report')
        if registration['familyRatio'] != 'median of the per-case median paired timing ratios':
            raise ValueError('unsupported preregistered family ratio')
        limits = {key: registration[key] for key in
                  ('targetTimingLimit', 'otherTimingLimit', 'ownedPeakLimit')}
        if limits != {'targetTimingLimit': 0.9, 'otherTimingLimit': 1.05, 'ownedPeakLimit': 1.05}:
            raise ValueError('missing or changed preregistered limits')
        warmups, measured = registration['excludedWarmups'], registration['measuredPairs']
        counts = (warmups, measured, report['warmups'], report['measuredPairs'],
                  corpus['warmups'], corpus['measuredPairs'])
        if (any(type(value) is not int for value in counts)
                or warmups != 1 or measured != 7 or
                report['warmups'] != warmups or report['measuredPairs'] != measured or
                corpus['warmups'] != warmups or corpus['measuredPairs'] != measured):
            raise ValueError('missing or changed preregistered pair counts')
        result['limits'] = limits
        memory_scope = registration.get('ownedPeakBoundScope')
        aligned_scope = memory_scope == 'faq-four-aligned-logical-heap-plus-accounted-inline'
        logical_owned = memory_scope in ('interface8-logical-rust-heap-plus-engine-inline',
                                         'd4-joint-logical-rust-heap-plus-full-inline',
                                         'faq-four-aligned-logical-heap-plus-accounted-inline')
        if not logical_owned and memory_scope != 'interface8-rust-heap-plus-engine-inline':
            errors.append('missing or unsupported owned peak bound scope')
        platform_name = report.get('platform')
        if (report.get('machine') != 'arm64' or not isinstance(platform_name, str)
                or not platform_name.startswith('macOS-') or '-arm64-' not in platform_name):
            errors.append('registered platform requires macOS arm64')
        for key in ('baselineBinarySha256', 'binarySha256',
                    'baselineMemoryBinarySha256', 'candidateMemoryBinarySha256',
                    'controllerSha256', 'supervisorSha256'):
            pin = registration.get(key)
            observed = report.get(key)
            if (not isinstance(pin, str) or not re.fullmatch(r'[0-9a-f]{64}', pin)
                    or pin != observed or report.get(key + 'After') != pin):
                errors.append(f'missing or mismatched registered binary pin: {key}')
        expected = {case['name']: case['family'] for case in corpus['holdout']}
        expected_cases = {case['name']: case for case in corpus['holdout']}
        expected_limits = {case['name']: case.get('allocationHardLimitBytes', 896 * 1024 * 1024)
                           for case in corpus['holdout']}
        if len(expected) != len(corpus['holdout']) or not expected:
            raise ValueError('empty or duplicate holdout cases')
        pressure_predicate = registration.get('pressurePredicate')
        solver_pressure = pressure_predicate == 'solver-owned-lower-bound-at-least-75-percent'
        engine_pressure = pressure_predicate == 'engine-sampled-owned-highwater-at-least-75-percent'
        d4_profile = registration.get('d4CorpusProfile', 'legacy')
        pressure_limit = 33_554_432 if d4_profile == 'native-32mib-v1' else 32_000_000
        if d4_profile == 'native-32mib-v1' and (registration.get('pressureHardLimitBytes') != pressure_limit
                or registration.get('pressureFloorBytes') != 25_165_824):
            errors.append('native D4 pressure registration changed')
        if ('d4-joint' in report['modes'] and any(
                family == 'near-pressure' and expected_limits[name] != pressure_limit
                for name, family in expected.items())):
            errors.append('D4 pressure hard cap changed')
        if ('near-pressure' in expected.values() and not solver_pressure and not engine_pressure
                and pressure_predicate != 'retained-high-water-at-least-75-percent'):
            errors.append('missing or changed registered pressure predicate')
        modes = report['modes']
        if aligned_scope and modes != ['faq-four']:
            errors.append('aligned session bound is restricted to the registered FAQ scope')
        if 'h2-guard' in modes:
            validate_h2_targets(corpus)
        if 'd4-joint' in modes:
            validate_d4_corpus(corpus, d4_profile)
        if 'faq-four' in modes:
            validate_faq_corpus(corpus)
            fixture_scope = registration.get('fixtureScope')
            scope_matches = fixture_scope == 'faq-four-v3' and aligned_scope
            if (modes != ['faq-four'] or not scope_matches
                    or pressure_predicate != 'engine-sampled-owned-highwater-at-least-75-percent'
                    or registration.get('pressureHardLimitBytes') != 33_554_432
                    or registration.get('defaultCandidateMode') is not None
                    or registration.get('baselineBinarySha256') != registration.get('binarySha256')
                    or registration.get('baselineMemoryBinarySha256') != registration.get('candidateMemoryBinarySha256')):
                errors.append('missing FAQ scope, memory bound or pressure registration')
        if not modes or len(set(modes)) != len(modes):
            raise ValueError('missing or duplicate modes')
        if 'd4-joint' in modes and (modes != ['d4-joint']
                or registration.get('fixtureScope') != 'd4-joint-v1'
                or memory_scope != 'd4-joint-logical-rust-heap-plus-full-inline'
                or pressure_predicate != 'engine-sampled-owned-highwater-at-least-75-percent'):
            errors.append('missing D4 scope, memory bound or pressure registration')
        if registration.get('modes') != modes:
            errors.append('modes differ from registration')
        default_mode = registration.get('defaultCandidateMode')
        if default_mode != report.get('defaultCandidateMode'):
            errors.append('default candidate mode differs from registration')
        dispatch_checks = registration.get('defaultDispatchCounters', {})
        if default_mode is not None and (not dispatch_checks
                or any(name not in expected for name in dispatch_checks)):
            errors.append('missing or invalid default dispatch checks')
        records = {}
        for case in report['cases']:
            key = (case['mode'], case['name'])
            if key in records or case['mode'] not in modes or case['name'] not in expected:
                raise ValueError('duplicate or unexpected case')
            if case['family'] != expected[case['name']]:
                raise ValueError('case family mismatch')
            records[key] = case
        targets = {mode: ('warm' if mode in ('warm', 'direct-canonical', 'exhaustive-orientations') else 'cold')
                   for mode in MODES if mode != 'baseline'}
        targets['h2-guard'] = 'h2-empty'
        targets['d4-joint'] = 'd4-repeat'
        targets['faq-four'] = 'faq-warm'
        for mode in modes:
            if mode not in targets or registration['targetFamily'][mode] != targets[mode]:
                raise ValueError('missing or changed preregistered target family')
            mode_result = {'qualified': False, 'targetFamily': registration['targetFamily'][mode],
                           'familyMedianRatios': {}, 'sampledOwnedPeakRatioMax': None,
                           'lifetimeCoverageComplete': True,
                           'rustPlusInlineUpperOverBaselineOwnedLowerMax': None, 'errors': []}
            result['modes'][mode] = mode_result
            problems = mode_result['errors']
            families = {}
            peaks = []
            conservative_bounds = []
            for name, family in expected.items():
                case = records.get((mode, name))
                if case is None:
                    problems.append(f'missing case: {name}')
                    continue
                pairs = case['pairs']
                if len(pairs) != warmups + measured:
                    problems.append(f'missing pairs: {name}')
                    continue
                ratios = []
                for index, pair in enumerate(pairs):
                    if (type(pair['excluded']) is not bool or type(pair['baselineFirst']) is not bool
                            or pair['excluded'] != (index < warmups)
                            or pair['baselineFirst'] != (index % 2 == 0)):
                        raise ValueError(f'bad pair order/exclusion: {name}')
                    left, right = pair['baseline'], pair['candidate']
                    lm, rm = left['measurement'], right['measurement']
                    if not lm['exactDigest'] or lm['exactDigest'] != rm['exactDigest']:
                        raise ValueError(f'digest mismatch: {name}')
                    if mode == 'faq-four' and any(
                            sample.get('allocationAuditScope') != 'faq-four-v1'
                            or sample.get('measurement', {}).get('profile') != 'interface8'
                            or any(d4_receipt(sample.get('measurement', {})).get(key) is not True
                                   for key in ('h2EmptyGuardEnabled', 'packedParentEnabled', 'separatorEnabled'))
                            for sample in (left, right)):
                        problems.append(f'FAQ timing scope not attested: {name}')
                    if mode == 'faq-four' and family in ('faq-cold', 'faq-warm', 'near-pressure'):
                        if not faq_activity(left, expected_cases[name], False) or not faq_activity(right, expected_cases[name], True):
                            problems.append(f'FAQ execution or memo activity not attested: {name}')
                    if mode == 'd4-joint':
                        for sample, enabled in ((left, False), (right, True)):
                            measurement = sample.get('measurement', {})
                            dm = d4_receipt(measurement)
                            if (sample.get('allocationAuditScope') != 'd4-joint-v1'
                                    or measurement.get('profile') != 'interface8'
                                    or any(dm.get(key) is not True for key in
                                           ('h2EmptyGuardEnabled', 'packedParentEnabled', 'separatorEnabled'))
                                    or dm.get('authoritativeD4Enabled') is not enabled):
                                problems.append(f'D4 mode or production defaults not attested: {name}')
                            if family == 'near-pressure':
                                runs = dm.get('gcRuns')
                                slices = dm.get('gcEngineSliceCount')
                                maximum = dm.get('gcEngineSliceMaxUnits')
                                if (type(runs) is not int or runs <= 0 or type(slices) is not int
                                        or slices <= 0 or type(maximum) is not int or not 0 < maximum <= 4096):
                                    problems.append(f'sliced GC not attested: {name}')
                        if family == 'd4-repeat':
                            for key in ('authoritativeD4OrbitRecords', 'authoritativeD4Transforms'):
                                if type(d4_receipt(rm).get(key)) is not int or d4_receipt(rm)[key] <= 0:
                                    problems.append(f'D4 target activity missing: {name}: {key}')
                    if mode == 'h2-guard' and family == 'h2-empty':
                        for counter in ('h2EmptyGuardAttempts', 'h2EmptyGuardHits',
                                        'h2EmptyGuardShapeChecks'):
                            value = rm.get(counter)
                            if type(value) is not int or value <= 0:
                                problems.append(f'H2 guard activity missing: {name}: {counter}')
                        for counter in ('h2EmptyGuardWaveHits', 'h2TableBuilds'):
                            value = rm.get(counter)
                            if type(value) is not int or value < 0:
                                problems.append(f'H2 guard counter missing: {name}: {counter}')
                        if rm.get('h2TableBuilds') != 0:
                            problems.append(f'H2 target built a table: {name}')
                    if mode == default_mode and name in dispatch_checks:
                        dispatches = (d4_receipt(rm).get(dispatch_checks[name]) if mode == 'd4-joint'
                                      else rm.get(dispatch_checks[name]))
                        if type(dispatches) is not int or dispatches <= 0:
                            problems.append(f'default dispatch not observed: {name}')
                    for sample in (left, right):
                        limit = sample['trackedMemoryLimitBytes']
                        retained = sample['observedRetainedHighWaterBytes']
                        if (type(limit) is not int or type(retained) is not int
                                or type(expected_limits[name]) is not int
                                or limit != expected_limits[name]
                                or retained < 0 or retained > limit):
                            problems.append(f'unproved tracked memory limit: {name}')
                    left_memory, right_memory = lm['memoryEvidence'], rm['memoryEvidence']
                    if (left_memory['lifetimeCoverageComplete'] is not True
                            or right_memory['lifetimeCoverageComplete'] is not True):
                        mode_result['lifetimeCoverageComplete'] = False
                    lp, rp = left_memory['sampledOwnedPeakBytes'], right_memory['sampledOwnedPeakBytes']
                    if type(lp) is not int or type(rp) is not int or lp <= 0 or rp <= 0:
                        problems.append(f'unproved owned peak: {name}')
                    else:
                        peaks.append(rp / lp)
                    if mode in ('d4-joint', 'faq-four'):
                        for sample in (left, right):
                            peak = sample.get('measurement', {}).get('memoryEvidence', {}).get('sampledOwnedPeakBytes')
                            limit = sample.get('trackedMemoryLimitBytes')
                            if type(peak) is not int or type(limit) is not int or not 0 < peak <= limit:
                                problems.append(f'invalid D4 engine owned sample: {name}')
                    if family == 'near-pressure' and not solver_pressure:
                        for sample in (left, right):
                            retained = sample['observedRetainedHighWaterBytes']
                            cap = expected_limits[name]
                            peak = sample['measurement']['memoryEvidence']['sampledOwnedPeakBytes']
                            lower = max(retained, peak) if engine_pressure and type(peak) is int else retained
                            if (type(lower) is not int or type(cap) is not int
                                    or cap <= 0 or lower * 4 < cap * 3):
                                problems.append(f'pressure predicate failed: {name}')
                    audit_left = pair.get('baselineMemory')
                    audit_right = pair.get('candidateMemory')
                    if not isinstance(audit_left, dict) or not isinstance(audit_right, dict):
                        problems.append(f'missing separate memory audit: {name}')
                    else:
                        for audit, timed in ((audit_left, left), (audit_right, right)):
                            sampled = audit.get('measurement', {}).get('memoryEvidence', {}).get('sampledOwnedPeakBytes')
                            if mode == 'faq-four' and (audit.get('allocationAuditScope') != 'faq-four-v1'
                                    or audit.get('measurement', {}).get('profile') != 'interface8'
                                    or any(d4_receipt(audit.get('measurement', {})).get(key) is not True
                                           for key in ('h2EmptyGuardEnabled', 'packedParentEnabled', 'separatorEnabled'))):
                                problems.append(f'FAQ audit scope not attested: {name}')
                            if mode == 'faq-four' and family in ('faq-cold', 'faq-warm', 'near-pressure'):
                                if not faq_activity(audit, expected_cases[name], timed is right):
                                    problems.append(f'FAQ audit execution or memo activity not attested: {name}')
                            if mode == 'd4-joint':
                                audit_measurement = audit.get('measurement', {})
                                am = d4_receipt(audit_measurement)
                                expected_enabled = timed is right
                                if (audit.get('allocationAuditScope') != 'd4-joint-v1'
                                        or audit_measurement.get('profile') != 'interface8'
                                        or am.get('authoritativeD4Enabled') is not expected_enabled
                                        or any(am.get(key) is not True for key in
                                               ('h2EmptyGuardEnabled', 'packedParentEnabled', 'separatorEnabled'))):
                                    problems.append(f'D4 audit mode not attested: {name}')
                                if expected_enabled and family == 'd4-repeat':
                                    for key in ('authoritativeD4OrbitRecords', 'authoritativeD4Transforms'):
                                        if type(am.get(key)) is not int or am[key] <= 0:
                                            problems.append(f'D4 audit activity missing: {name}: {key}')
                                if family == 'near-pressure':
                                    runs = am.get('gcRuns')
                                    slices = am.get('gcEngineSliceCount')
                                    maximum = am.get('gcEngineSliceMaxUnits')
                                    if (type(runs) is not int or runs <= 0 or type(slices) is not int
                                            or slices <= 0 or type(maximum) is not int or not 0 < maximum <= 4096):
                                        problems.append(f'D4 audit sliced GC missing: {name}')
                            request_hash = timed.get('requestSha256')
                            if (not isinstance(request_hash, str)
                                    or not re.fullmatch(r'[0-9a-f]{64}', request_hash)
                                    or audit.get('requestSha256') != request_hash
                                    or audit.get('measurement', {}).get('exactDigest')
                                    != timed['measurement']['exactDigest']):
                                problems.append(f'memory audit request or digest mismatch: {name}')
                            alimit = audit.get('trackedMemoryLimitBytes')
                            aretained = audit.get('observedRetainedHighWaterBytes')
                            upper = audit.get('processRustAllocationPeakUpperBoundBytes')
                            inline = audit.get('engineAccountedInlineUpperBoundBytes')
                            solver_lower = audit.get('solverLogicalAllocationPeakLowerBoundBytes')
                            logical_upper = audit.get('processRustLogicalPeakUpperBoundBytes')
                            if (type(alimit) is not int or alimit != expected_limits[name]
                                    or type(aretained) is not int or aretained <= 0
                                    or aretained > alimit or type(upper) is not int
                                    or upper <= 0 or type(inline) is not int or inline <= 0
                                    or type(solver_lower) is not int or not 0 < solver_lower <= upper
                                    or upper + inline < aretained
                                    or upper + inline > alimit):
                                problems.append(f'invalid memory audit bounds or cap: {name}')
                            if logical_owned and (type(logical_upper) is not int or type(upper) is not int
                                    or type(solver_lower) is not int or type(inline) is not int
                                    or type(aretained) is not int
                                    or not solver_lower <= logical_upper <= upper
                                    or logical_upper + inline < aretained):
                                problems.append(f'invalid logical memory audit bounds: {name}')
                            if mode in ('d4-joint', 'faq-four'):
                                sampled = audit.get('measurement', {}).get('memoryEvidence', {}).get('sampledOwnedPeakBytes')
                                timed_sampled = timed.get('measurement', {}).get('memoryEvidence', {}).get('sampledOwnedPeakBytes')
                                if (type(sampled) is not int or type(alimit) is not int or not 0 < sampled <= alimit
                                        or type(logical_upper) is not int or type(inline) is not int
                                        or sampled > logical_upper + inline or type(timed_sampled) is not int
                                        or timed_sampled > logical_upper + inline):
                                    problems.append(f'invalid D4 audit owned sample: {name}')
                            if family == 'near-pressure':
                                lower = max(aretained, sampled) if engine_pressure and type(aretained) is int and type(sampled) is int else aretained
                                if solver_pressure and type(aretained) is int and type(solver_lower) is int:
                                    lower = max(aretained, solver_lower)
                                if type(lower) is not int or type(alimit) is not int or lower * 4 < alimit * 3:
                                    problems.append(f'memory audit pressure predicate failed: {name}')
                        upper_field = ('processRustLogicalPeakUpperBoundBytes' if logical_owned
                                       else 'processRustAllocationPeakUpperBoundBytes')
                        upper = audit_right.get(upper_field)
                        inline = audit_right.get('engineAccountedInlineUpperBoundBytes')
                        retained_lower = audit_left.get('observedRetainedHighWaterBytes')
                        solver_lower = audit_left.get('solverLogicalAllocationPeakLowerBoundBytes')
                        if (type(upper) is int and upper > 0 and type(inline) is int and inline > 0
                                and type(retained_lower) is int and retained_lower > 0
                                and type(solver_lower) is int and solver_lower > 0):
                            lower = max(retained_lower, solver_lower)
                            if aligned_scope:
                                aligned = aligned_session_lower(audit_left, expected_cases[name])
                                needs_aligned = expected_cases[name]['workload']['kind'] in ('faq-four-tick', 'd4-session')
                                if needs_aligned and aligned is None:
                                    problems.append(f'missing aligned session lower bound: {name}')
                                if aligned is not None:
                                    lower = max(lower, aligned)
                            conservative_bounds.append((upper + inline) / lower)
                    if index < warmups:
                        continue
                    lt, rt = lm['elapsedNanos'], rm['elapsedNanos']
                    if (type(lt) not in (int, float) or type(rt) not in (int, float)
                            or not math.isfinite(lt) or not math.isfinite(rt)
                            or lt <= 0 or rt <= 0):
                        raise ValueError(f'invalid timing: {name}')
                    ratios.append(rt / lt)
                families.setdefault(family, []).append(statistics.median(ratios))
            for family, values in families.items():
                result_ratio = statistics.median(values)
                mode_result['familyMedianRatios'][family] = result_ratio
                limit = limits['targetTimingLimit'] if family == mode_result['targetFamily'] else limits['otherTimingLimit']
                if result_ratio > limit:
                    problems.append(f'timing limit exceeded: {family}')
            if mode_result['targetFamily'] not in families:
                problems.append('target family missing')
            if peaks:
                mode_result['sampledOwnedPeakRatioMax'] = max(peaks)
                if not logical_owned and max(peaks) > limits['ownedPeakLimit']:
                    problems.append('owned peak limit exceeded')
            else:
                problems.append('owned peak missing')
            if conservative_bounds:
                mode_result['rustPlusInlineUpperOverBaselineOwnedLowerMax'] = max(conservative_bounds)
                if max(conservative_bounds) > limits['ownedPeakLimit']:
                    problems.append('conservative owned peak bound exceeds limit')
            else:
                problems.append('conservative owned peak bound missing')
            mode_result['qualified'] = not problems
            mode_result['errors'] = list(dict.fromkeys(problems))
        if report['complete'] is not True or report['unavailableCases']:
            errors.append('collection incomplete')
        result['qualified'] = not errors and all(m['qualified'] for m in result['modes'].values())
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        errors.append(f'invalid qualification evidence: {error}')
    return result


def evaluate_d4_selection(report, registration, corpus, corpus_sha256):
    if report.get('split') != 'selection':
        return {'qualified': False, 'modes': {}, 'errors': ['selection report split mismatch']}
    selection = copy.deepcopy(report)
    selection['split'] = 'holdout'
    selected_corpus = copy.deepcopy(corpus)
    selected_corpus['selection'], selected_corpus['holdout'] = corpus['holdout'], corpus['selection']
    selected_registration = copy.deepcopy(registration)
    selected_registration['defaultDispatchCounters'] = {
        case['name']: 'authoritativeD4OrbitRecords' for case in corpus['selection']
        if case['family'] == 'd4-repeat'
    }
    return evaluate_holdout(selection, selected_registration, selected_corpus, corpus_sha256)


def evaluate_faq_selection(report, registration, corpus, corpus_sha256):
    if report.get('split') != 'selection':
        return {'qualified': False, 'modes': {}, 'errors': ['selection report split mismatch']}
    selection = copy.deepcopy(report)
    selection['split'] = 'holdout'
    selected_corpus = copy.deepcopy(corpus)
    selected_corpus['selection'], selected_corpus['holdout'] = corpus['holdout'], corpus['selection']
    return evaluate_holdout(selection, registration, selected_corpus, corpus_sha256)


def control_overlay(mode, faq_baseline=False):
    if mode == 'faq-automatic' and not faq_baseline:
        return dict(zip(KEYS, MODES['faq-four']))
    selected = 'faq-four' if faq_baseline else mode
    controls = dict(zip(KEYS, MODES[selected]))
    if selected == 'h2-guard':
        controls['h2EmptyGuard'] = True
    if selected == 'faq-four':
        controls['faqMarked'] = not faq_baseline
    return controls


def run(supervisor, binary, case, mode, directory, ordinal, omit_controls=False, audit_scope=None,
        faq_baseline=False):
    request = {'schemaVersion': 1, 'profile': 'interface8', 'case': case,
               'warmPrefix': False}
    if audit_scope is not None:
        request['allocationAuditScope'] = audit_scope
    if faq_baseline or not omit_controls:
        request['controls'] = control_overlay(mode, faq_baseline)
    workspace = directory / str(ordinal)
    workspace.mkdir()
    request_path = workspace / 'request.json'
    report_path = workspace / 'report.json'
    request_path.write_text(json.dumps(request, separators=(',', ':')))
    launch_request = workspace / 'launch-request.json'
    launch_request.write_text(json.dumps({
        'program': str(binary),
        'args': ['--request', str(request_path), '--report', str(report_path)],
        'cwd': str(ROOT),
        'outputDirectory': str(workspace),
        'timeoutMillis': 300_000,
        'stdoutLimit': 4 * 1024 * 1024,
    }))
    command = [str(supervisor), '--exact', 'supervise_requested_command',
               '--quiet', '--nocapture', '--test-threads=1']
    status = subprocess.run(command, env=os.environ | {'ASL_WATCHDOG_REQUEST': str(launch_request)},
                            stdout=subprocess.DEVNULL, check=False).returncode
    status_path = workspace / 'supervised.status.json'
    if status != 0 or not status_path.is_file() or not json.loads(status_path.read_text())['success']:
        stderr_path = workspace / 'supervised.stderr'
        stderr = stderr_path.read_bytes()[-8192:].decode(errors='replace') if stderr_path.is_file() else ''
        raise ProcessBenchmarkError(f'supervised benchmark failed for {case["name"]} ({mode}): {stderr}')
    if report_path.is_symlink() or not report_path.is_file() or report_path.stat().st_size > 1024 * 1024:
        raise ValueError('benchmark report is missing, non-regular or oversized')
    result = json.loads(report_path.read_text())
    if result['requestSha256'] != digest(request_path):
        raise ValueError('child did not attest its request')
    if not result['zeroStartState'] or result['warmPrefixComplete']:
        raise ValueError('unexpected child state')
    result['observedChildPeakRssBytes'] = json.loads(status_path.read_text()).get('observedChildPeakRssBytes')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, default=CORPUS)
    parser.add_argument('--candidate-memory-binary', type=Path)
    parser.add_argument('--baseline-memory-binary', type=Path)
    parser.add_argument('--supervisor', type=Path, required=True, help='built isabelle_watchdog test executable')
    parser.add_argument('--baseline-binary', type=Path, help='staged baseline executable without experimental controls')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--registration', type=Path, help='preregistered holdout limits for separate qualification')
    parser.add_argument('--selection-report', type=Path, help='sealed qualifying D4 selection report')
    parser.add_argument('--artifacts-dir', type=Path, help='new directory to retain per-child raw artifacts')
    parser.add_argument('--split', choices=['selection', 'holdout'], required=True)
    parser.add_argument('--modes', nargs='+', choices=[m for m in MODES if m != 'baseline'],
                        default=[m for m in MODES if m not in ('baseline', 'h2-guard', 'd4-joint', 'faq-four')])
    parser.add_argument('--default-mode', choices=[m for m in MODES if m != 'baseline'],
                        help='measure the indicated candidate using its compiled defaults')
    args = parser.parse_args()
    if args.default_mode is not None and args.default_mode not in args.modes:
        parser.error('default mode must be among the measured modes')
    if 'd4-joint' in args.modes and (args.modes != ['d4-joint'] or args.default_mode != 'd4-joint' or args.baseline_binary is None):
        parser.error('d4-joint requires a separate production baseline and candidate defaults')
    binary = args.binary.resolve(strict=True)
    supervisor = args.supervisor.resolve(strict=True)
    baseline_binary = args.baseline_binary.resolve(strict=True) if args.baseline_binary else binary
    corpus_path = args.corpus.resolve(strict=True)
    corpus = json.loads(corpus_path.read_text())
    if 'h2-guard' in args.modes:
        validate_h2_targets(corpus)
    if 'faq-four' in args.modes:
        validate_faq_corpus(corpus)
    if 'd4-joint' in args.modes:
        profile = json.loads(args.registration.read_text()).get('d4CorpusProfile', 'legacy') if args.registration else 'legacy'
        validate_d4_corpus(corpus, profile)
    if 'd4-joint' in args.modes and (args.candidate_memory_binary is None or args.baseline_memory_binary is None):
        parser.error('d4-joint requires separate timing and memory-audit binaries')
    if 'd4-joint' in args.modes and args.split == 'holdout' and args.registration is None:
        parser.error('d4-joint holdout requires preregistration')
    if 'faq-four' in args.modes and (args.modes != ['faq-four'] or args.default_mode is not None
            or args.candidate_memory_binary is None or args.baseline_memory_binary is None
            or args.registration is None):
        parser.error('faq-four requires opt-in mode, separate memory audit and preregistration')
    if (args.candidate_memory_binary is None) != (args.baseline_memory_binary is None):
        parser.error('both memory binaries are required together')
    candidate_memory_binary = (args.candidate_memory_binary.resolve(strict=True)
                               if args.candidate_memory_binary else None)
    baseline_memory_binary = (args.baseline_memory_binary.resolve(strict=True)
                              if args.baseline_memory_binary else None)
    if 'faq-four' in args.modes and (digest(binary) != digest(baseline_binary)
            or digest(candidate_memory_binary) != digest(baseline_memory_binary)):
        parser.error('faq-four baseline and candidate binaries must match within each build')
    artifacts = {
        'corpusSha256': corpus_path,
        'controllerSha256': Path(__file__).resolve(),
        'supervisorSha256': supervisor,
        'binarySha256': binary,
        'baselineBinarySha256': baseline_binary,
    }
    if baseline_memory_binary:
        artifacts['baselineMemoryBinarySha256'] = baseline_memory_binary
        artifacts['candidateMemoryBinarySha256'] = candidate_memory_binary
    pins = {key: digest(path) for key, path in artifacts.items()}
    report = {'schemaVersion': 1, **pins, 'split': args.split, 'platform': platform.platform(), 'machine': platform.machine(),
              'warmups': corpus['warmups'], 'measuredPairs': corpus['measuredPairs'],
              'modes': args.modes, 'defaultCandidateMode': args.default_mode,
              'cases': [], 'unavailableCases': []}
    registration_sha = digest(args.registration) if args.registration is not None else None
    if registration_sha is not None:
        report['registrationSha256'] = registration_sha
    if baseline_memory_binary and (args.split == 'holdout' or 'faq-four' in args.modes):
        if args.registration is None:
            parser.error('registered binary pins are required before memory holdout')
        registration = json.loads(args.registration.read_text())
        if (any(registration.get(key) != value for key, value in pins.items())
                or registration.get('modes') != args.modes
                or registration.get('defaultCandidateMode') != args.default_mode):
            parser.error('preregistration pins or modes do not match current inputs')
    if args.split == 'holdout' and 'd4-joint' in args.modes and args.selection_report is not None:
        if args.registration is None:
            parser.error('D4 selection reference requires preregistration')
        selection_path = args.selection_report.resolve(strict=True)
        registration = json.loads(args.registration.read_text())
        selection_digest = digest(selection_path)
        if registration.get('selectionReportSha256') != selection_digest:
            parser.error('D4 selection report digest differs from preregistration')
        selection = json.loads(selection_path.read_text())
        selection_result = evaluate_d4_selection(selection, registration, corpus, pins['corpusSha256'])
        if digest(selection_path) != selection_digest:
            parser.error('D4 selection report changed during validation')
        report['selectionReportSha256'] = selection_digest
        report['selectionQualification'] = selection_result
    seen_processes = set()
    with artifact_workspace(args.artifacts_dir) as temp:
        directory = Path(temp)
        ordinal = 0
        for case in corpus[args.split]:
            for mode in args.modes:
                pairs = []
                planned = corpus['warmups'] + corpus['measuredPairs']
                for iteration in range(planned):
                    order = ('baseline', mode) if iteration % 2 == 0 else (mode, 'baseline')
                    measurements = {}
                    for current in order:
                        ordinal += 1
                        executable = baseline_binary if current == 'baseline' else binary
                        try:
                            measurements[current] = run(
                                supervisor, executable, case, current, directory, ordinal,
                                (current == 'baseline' and (args.baseline_binary is not None or mode == 'faq-four'))
                                or current == args.default_mode,
                                'd4-joint-v1' if mode == 'd4-joint' else ('faq-four-v1' if mode == 'faq-four' else None),
                                faq_baseline=(mode == 'faq-four' and current == 'baseline'))
                        except ProcessBenchmarkError as error:
                            report['unavailableCases'].append({
                                'name': case['name'], 'family': case['family'], 'mode': mode,
                                'failedProcess': current, 'reason': str(error),
                            })
                            print(str(error).strip(), flush=True)
                            break
                    if len(measurements) != 2:
                        break
                    for measured in measurements.values():
                        identity = (measured['processId'], measured['processNonce'])
                        if identity in seen_processes:
                            raise ValueError('child process identity reused')
                        seen_processes.add(identity)
                    left = measurements['baseline']['measurement']
                    right = measurements[mode]['measurement']
                    if left['exactDigest'] != right['exactDigest']:
                        raise ValueError(f"digest mismatch for {case['name']} {mode}")
                    memory_measurements = {}
                    if baseline_memory_binary:
                        for current in order:
                            ordinal += 1
                            executable = baseline_memory_binary if current == 'baseline' else candidate_memory_binary
                            try:
                                memory_measurements[current] = run(
                                    supervisor, executable, case, current, directory, ordinal,
                                    (current == 'baseline' and (args.baseline_binary is not None or mode == 'faq-four'))
                                    or current == args.default_mode,
                                    'd4-joint-v1' if mode == 'd4-joint' else ('faq-four-v1' if mode == 'faq-four' else None),
                                    faq_baseline=(mode == 'faq-four' and current == 'baseline'))
                            except ProcessBenchmarkError as error:
                                report['unavailableCases'].append({
                                    'name': case['name'], 'family': case['family'], 'mode': mode,
                                    'failedProcess': f'{current}-memory', 'reason': str(error),
                                })
                                break
                        if len(memory_measurements) != 2:
                            break
                        for current, audit in memory_measurements.items():
                            identity = (audit['processId'], audit['processNonce'])
                            if identity in seen_processes:
                                raise ValueError('child process identity reused')
                            seen_processes.add(identity)
                            if (audit['requestSha256'] != measurements[current]['requestSha256']
                                    or audit['measurement']['exactDigest']
                                    != measurements[current]['measurement']['exactDigest']):
                                raise ValueError(f'memory audit mismatch for {case["name"]} {current}')
                    pairs.append({'excluded': iteration < corpus['warmups'],
                                  'baselineFirst': order[0] == 'baseline',
                                  'baseline': measurements['baseline'], 'candidate': measurements[mode],
                                  **({'baselineMemory': memory_measurements['baseline'],
                                      'candidateMemory': memory_measurements[mode]}
                                     if memory_measurements else {})})
                if len(pairs) != planned:
                    continue
                measured = [p for p in pairs if not p['excluded']]
                ratios = [p['candidate']['measurement']['elapsedNanos'] /
                          p['baseline']['measurement']['elapsedNanos'] for p in measured]
                report['cases'].append({'name': case['name'], 'family': case['family'],
                                        'mode': mode, 'medianRatio': statistics.median(ratios),
                                        'pairs': pairs})
                print(f"{case['name']} {mode} median={statistics.median(ratios):.4f}", flush=True)
    report['complete'] = not report['unavailableCases']
    for key, path in artifacts.items():
        report[key + 'After'] = digest(path)
    report['holdoutQualification'] = None
    if args.registration is not None:
        if digest(args.registration) != registration_sha:
            raise ValueError('preregistration changed during collection')
        registration = json.loads(args.registration.read_text())
        if args.split == 'selection' and args.modes == ['faq-four']:
            report['selectionQualification'] = evaluate_faq_selection(report, registration, corpus, digest(corpus_path))
        else:
            report['holdoutQualification'] = evaluate_holdout(report, registration, corpus, digest(corpus_path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')
    return int(not report['complete'])


if __name__ == '__main__':
    raise SystemExit(main())
