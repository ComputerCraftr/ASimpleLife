import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import cast

from benchmarks.drivers import hashlife_cutover as gate
from benchmarks.drivers.hashlife_cutover_pairs import HoldoutPair, HoldoutSample


def fixture_arm(pair: HoldoutPair, arm: str) -> HoldoutSample:
    # These values were constructed by this test's fixture builder.
    return cast(HoldoutSample, cast(dict[str, object], pair)[arm])


def fixture_receipt(pair: HoldoutPair, arm: str) -> dict[str, object]:
    measurement = cast(dict[str, object], fixture_arm(pair, arm)["measurement"])
    return cast(dict[str, object], measurement["pathReceipt"])


class QualificationTests(unittest.TestCase):
    def test_explicit_artifacts_are_retained_and_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifacts"
            with gate.artifact_workspace(path) as workspace:
                (Path(workspace) / "raw").write_text("receipt")
            self.assertEqual((path / "raw").read_text(), "receipt")
            with self.assertRaises(FileExistsError):
                gate.artifact_workspace(path)

    def test_native_d4_pressure_profile_preserves_legacy_and_rejects_wrong_cap(
        self,
    ) -> None:
        path = Path(__file__).resolve().parents[1]
        native = json.loads(
            (path / "fixtures" / "hashlife_d4_native_v1.json").read_text()
        )
        legacy = json.loads(
            (path / "fixtures" / "hashlife_d4_joint_v1.json").read_text()
        )
        gate.validate_d4_corpus(legacy)
        gate.validate_d4_corpus(native, "native-32mib-v1")
        with self.assertRaises(ValueError):
            gate.validate_d4_corpus(native)
        broken = copy.deepcopy(native)
        pressure = next(
            case for case in broken["holdout"] if case["family"] == "near-pressure"
        )
        pressure["allocationHardLimitBytes"] = 32_000_000
        with self.assertRaises(ValueError):
            gate.validate_d4_corpus(broken, "native-32mib-v1")

    def setUp(self) -> None:
        self.corpus = cast(
            gate.HoldoutCorpus,
            {
                "warmups": 1,
                "measuredPairs": 7,
                "holdout": [
                    {"name": "c", "family": "cold", "allocationHardLimitBytes": 1000},
                    {"name": "w", "family": "warm", "allocationHardLimitBytes": 1000},
                ],
            },
        )
        self.registration = cast(
            gate.HoldoutRegistration,
            {
                "corpusSha256": "frozen",
                "measuredPairs": 7,
                "excludedWarmups": 1,
                "targetFamily": {"packed": "cold"},
                "familyRatio": "median of the per-case median paired timing ratios",
                "targetTimingLimit": 0.9,
                "otherTimingLimit": 1.05,
                "ownedPeakLimit": 1.05,
                "ownedPeakBoundScope": "interface8-rust-heap-plus-engine-inline",
                "binarySha256": "a" * 64,
                "baselineBinarySha256": "b" * 64,
                "baselineMemoryBinarySha256": "c" * 64,
                "candidateMemoryBinarySha256": "d" * 64,
            },
        )

        def sample(time: int) -> HoldoutSample:
            return {
                "requestSha256": "e" * 64,
                "trackedMemoryLimitBytes": 1000,
                "observedRetainedHighWaterBytes": 800,
                "measurement": {
                    "exactDigest": "same",
                    "elapsedNanos": time,
                    "memoryEvidence": {
                        "sampledOwnedPeakBytes": 800,
                        "lifetimeCoverageComplete": True,
                    },
                },
            }

        def audit(time: int) -> HoldoutSample:
            value = sample(time)
            value["processRustAllocationPeakUpperBoundBytes"] = 790
            value["engineAccountedInlineUpperBoundBytes"] = 10
            value["solverLogicalAllocationPeakLowerBoundBytes"] = 780
            return value

        def case(name: str, family: str, candidate: int) -> gate.HoldoutRecord:
            return {
                "name": name,
                "family": family,
                "mode": "packed",
                "pairs": [
                    {
                        "excluded": i == 0,
                        "baselineFirst": i % 2 == 0,
                        "baseline": sample(100),
                        "candidate": sample(candidate),
                        "baselineMemory": audit(100),
                        "candidateMemory": audit(candidate),
                    }
                    for i in range(8)
                ],
            }

        self.report = cast(
            gate.HoldoutReport,
            {
                "binarySha256After": "a" * 64,
                "baselineBinarySha256After": "b" * 64,
                "baselineMemoryBinarySha256After": "c" * 64,
                "candidateMemoryBinarySha256After": "d" * 64,
                "platform": "macOS-27.2.1-arm64-arm-64bit-Mach-O",
                "machine": "arm64",
                "binarySha256": "a" * 64,
                "baselineBinarySha256": "b" * 64,
                "baselineMemoryBinarySha256": "c" * 64,
                "candidateMemoryBinarySha256": "d" * 64,
                "split": "holdout",
                "corpusSha256": "frozen",
                "warmups": 1,
                "measuredPairs": 7,
                "modes": ["packed"],
                "complete": True,
                "unavailableCases": [],
                "cases": [case("c", "cold", 80), case("w", "warm", 105)],
            },
        )
        self.registration["modes"] = ["packed"]
        for key, value in (
            ("controllerSha256", "e" * 64),
            ("supervisorSha256", "f" * 64),
        ):
            cast(dict[str, object], self.registration)[key] = value
            cast(dict[str, object], self.report)[key] = value
            cast(dict[str, object], self.report)[key + "After"] = value

    def evaluate(self) -> gate.HoldoutResult:
        return gate.evaluate_holdout(
            self.report, self.registration, self.corpus, "frozen"
        )

    def test_h2_frozen_v2_and_misregistered_v1(self) -> None:
        self.assertEqual(
            gate.h2_guard_masks(),
            {
                0x810240000,
                0x1008240000,
                0x40810040000,
                0x41008040000,
                0x200810200000,
                0x201008200000,
                0x240810000000,
                0x241008000000,
            },
        )
        path = Path(__file__).resolve().parents[1]
        with (path / "fixtures" / "hashlife_h2_guard_v1.json").open() as handle:
            with self.assertRaises(ValueError):
                gate.validate_h2_targets(json.load(handle))
        with (path / "fixtures" / "hashlife_h2_guard_v2.json").open() as handle:
            gate.validate_h2_targets(json.load(handle))

    def test_h2_preflight_rejects_uncertified_and_overlapping_words(self) -> None:
        corpus: gate.H2Corpus = {
            "selection": [
                {
                    "family": "h2-empty",
                    "name": "a",
                    "workload": {
                        "kind": "h2-empty-quadrants",
                        "tiles": [gate.H2_BASE_MASK],
                    },
                }
            ],
            "holdout": [
                {
                    "family": "h2-empty",
                    "name": "b",
                    "workload": {
                        "kind": "h2-empty-quadrants",
                        "tiles": [gate.H2_BASE_MASK & (gate.H2_BASE_MASK - 1)],
                    },
                }
            ],
        }
        gate.validate_h2_targets(corpus)
        corpus["holdout"][0]["workload"]["tiles"] = [(1 << 64) - 1]
        with self.assertRaises(ValueError):
            gate.validate_h2_targets(corpus)
        corpus["holdout"][0]["workload"]["tiles"] = [gate.H2_BASE_MASK]
        with self.assertRaises(ValueError):
            gate.validate_h2_targets(corpus)

    def test_h2_guard_preserves_production_default_controls(self) -> None:
        self.assertEqual(
            dict(zip(gate.KEYS, gate.MODES["h2-guard"])),
            {
                "warmHit": False,
                "packedParent": True,
                "separator": True,
                "separatorCandidate": False,
                "directCanonical": False,
                "exhaustiveOrientations": False,
            },
        )

    def test_h2_guard_requires_target_activity_for_every_pair(self) -> None:
        self.registration["modes"] = self.report["modes"] = ["h2-guard"]
        self.registration["targetFamily"] = {"h2-guard": "h2-empty"}
        self.corpus["holdout"][0]["family"] = "h2-empty"
        self.corpus["holdout"][0]["workload"] = {
            "kind": "h2-empty-quadrants",
            "tiles": [gate.H2_BASE_MASK],
        }
        self.corpus["selection"] = [
            {
                "family": "h2-empty",
                "name": "selection",
                "workload": {
                    "kind": "h2-empty-quadrants",
                    "tiles": [gate.H2_BASE_MASK & (gate.H2_BASE_MASK - 1)],
                },
            }
        ]
        for case in self.report["cases"]:
            case["mode"] = "h2-guard"
            if case["name"] == "c":
                case["family"] = "h2-empty"
                for pair in case["pairs"]:
                    cast(dict[str, object], pair["candidate"]["measurement"]).update(
                        {
                            "h2EmptyGuardAttempts": 5,
                            "h2EmptyGuardHits": 2,
                            "h2EmptyGuardShapeChecks": 3,
                            "h2EmptyGuardWaveHits": 0,
                            "h2TableBuilds": 0,
                        }
                    )
        self.assertTrue(self.evaluate()["qualified"])
        measurement = cast(
            dict[str, object],
            self.report["cases"][0]["pairs"][0]["candidate"]["measurement"],
        )
        measurement["h2TableBuilds"] = 1
        self.assertFalse(self.evaluate()["qualified"])
        measurement["h2TableBuilds"] = 0
        cast(
            dict[str, object],
            self.report["cases"][0]["pairs"][0]["candidate"]["measurement"],
        )["h2EmptyGuardHits"] = 0
        self.assertFalse(self.evaluate()["qualified"])

    def test_valid_and_regression(self) -> None:
        self.assertTrue(self.evaluate()["qualified"])
        for pair in self.report["cases"][1]["pairs"]:
            pair["candidate"]["measurement"]["elapsedNanos"] = 106
        self.assertFalse(self.evaluate()["qualified"])

    def test_missing_evidence_and_limits_fail_closed(self) -> None:
        for mutation in (
            "missing",
            "limit",
            "peak",
            "threshold",
            "pairs",
            "audit_upper",
            "audit_request",
            "audit_missing",
        ):
            with self.subTest(mutation=mutation):
                original = copy.deepcopy((self.report, self.registration))
                if mutation == "missing":
                    self.report["cases"].pop()
                if mutation == "limit":
                    self.report["cases"][0]["pairs"][1]["candidate"][
                        "trackedMemoryLimitBytes"
                    ] = 1001
                if mutation == "peak":
                    self.report["cases"][0]["pairs"][1]["candidate"]["measurement"][
                        "memoryEvidence"
                    ]["sampledOwnedPeakBytes"] = 841
                if mutation == "threshold":
                    self.registration["otherTimingLimit"] = 2
                if mutation == "pairs":
                    self.report["cases"][0]["pairs"].pop()
                if mutation == "audit_upper":
                    fixture_arm(self.report["cases"][0]["pairs"][1], "candidateMemory")[
                        "processRustAllocationPeakUpperBoundBytes"
                    ] = 831
                if mutation == "audit_request":
                    fixture_arm(self.report["cases"][0]["pairs"][1], "candidateMemory")[
                        "requestSha256"
                    ] = "other"
                if mutation == "audit_missing":
                    del self.report["cases"][0]["pairs"][1]["candidateMemory"]
                self.assertFalse(self.evaluate()["qualified"])
                self.report, self.registration = original

    def test_warmup_memory_and_attestation_fail_closed(self) -> None:
        for mutation in (
            "warmup_limit",
            "warmup_peak_bool",
            "warmup_peak_zero",
            "timing_bool",
            "platform",
            "pin",
            "missing_pin",
        ):
            with self.subTest(mutation=mutation):
                original = copy.deepcopy((self.report, self.registration))
                sample = self.report["cases"][0]["pairs"][0]["candidate"]
                evidence = sample["measurement"]["memoryEvidence"]
                if mutation == "warmup_limit":
                    sample["trackedMemoryLimitBytes"] = True
                if mutation == "warmup_peak_bool":
                    evidence["sampledOwnedPeakBytes"] = True
                if mutation == "warmup_peak_zero":
                    evidence["sampledOwnedPeakBytes"] = 0
                if mutation == "timing_bool":
                    self.report["cases"][0]["pairs"][1]["candidate"]["measurement"][
                        "elapsedNanos"
                    ] = True
                if mutation == "platform":
                    self.report["machine"] = "x86_64"
                if mutation == "pin":
                    cast(dict[str, object], self.report)["binarySha256"] = "c" * 64
                if mutation == "missing_pin":
                    del cast(dict[str, object], self.registration)[
                        "baselineBinarySha256"
                    ]
                self.assertFalse(self.evaluate()["qualified"])
                self.report, self.registration = original

    def test_audit_upper_bound_substitutes_for_incomplete_engine_coverage(self) -> None:
        for case in self.report["cases"]:
            for pair in case["pairs"]:
                for side in ("baseline", "candidate"):
                    fixture_arm(pair, side)["measurement"]["memoryEvidence"][
                        "lifetimeCoverageComplete"
                    ] = False
        result = self.evaluate()
        self.assertTrue(result["qualified"], result)
        self.assertFalse(result["modes"]["packed"]["lifetimeCoverageComplete"])

    def test_solver_lower_bound_can_capture_peak_before_retained_sample(self) -> None:
        audit = fixture_arm(self.report["cases"][0]["pairs"][1], "baselineMemory")
        audit["observedRetainedHighWaterBytes"] = 700
        self.assertTrue(self.evaluate()["qualified"])
        audit["solverLogicalAllocationPeakLowerBoundBytes"] = 701
        self.assertFalse(self.evaluate()["qualified"])

    def test_logical_owned_ratio_uses_separate_cap_and_pressure_evidence(self) -> None:
        self.registration["ownedPeakBoundScope"] = (
            "interface8-logical-rust-heap-plus-engine-inline"
        )
        self.registration["pressurePredicate"] = (
            "solver-owned-lower-bound-at-least-75-percent"
        )
        self.corpus["holdout"][1]["family"] = "near-pressure"
        self.report["cases"][1]["family"] = "near-pressure"
        for case in self.report["cases"]:
            for pair in case["pairs"]:
                for side in ("baseline", "candidate"):
                    fixture_arm(pair, side)["observedRetainedHighWaterBytes"] = 700
                    audit = fixture_arm(pair, side + "Memory")
                    audit["observedRetainedHighWaterBytes"] = 700
                    audit["processRustAllocationPeakUpperBoundBytes"] = 900
                    audit["processRustLogicalPeakUpperBoundBytes"] = 790
        self.assertTrue(self.evaluate()["qualified"])
        audit = fixture_arm(self.report["cases"][1]["pairs"][0], "candidateMemory")
        audit["processRustAllocationPeakUpperBoundBytes"] = 991
        self.assertFalse(self.evaluate()["qualified"])

    def test_pressure_predicate_includes_audit_and_warmup(self) -> None:
        self.corpus["holdout"][1]["family"] = "near-pressure"
        self.report["cases"][1]["family"] = "near-pressure"
        self.registration["pressurePredicate"] = (
            "retained-high-water-at-least-75-percent"
        )
        self.assertTrue(self.evaluate()["qualified"])
        fixture_arm(self.report["cases"][1]["pairs"][0], "candidateMemory")[
            "observedRetainedHighWaterBytes"
        ] = 749
        self.assertFalse(self.evaluate()["qualified"])

    def test_frozen_reports_fail(self) -> None:
        path = os.environ.get("ASL_CUTOVER_RECEIPTS")
        if path is None:
            self.skipTest("ASL_CUTOVER_RECEIPTS not set")
        root = Path(path)
        corpus_path = gate.CORPUS
        corpus = json.loads(corpus_path.read_text())
        registration = json.loads((root / "registration-post-gc.json").read_text())
        for name in (
            "holdout-individual-receipts.json",
            "holdout-post-gc-receipts.json",
        ):
            with self.subTest(name=name):
                result = gate.evaluate_holdout(
                    json.loads((root / name).read_text()),
                    registration,
                    corpus,
                    gate.digest(corpus_path),
                )
                self.assertFalse(result["qualified"])
                self.assertIn("collection incomplete", result["errors"])
                self.assertTrue(
                    any("registered binary pin" in error for error in result["errors"])
                )
                self.assertIn("cold", result["modes"]["packed"]["familyMedianRatios"])
                self.assertTrue(
                    all(
                        not mode["lifetimeCoverageComplete"]
                        for mode in result["modes"].values()
                    )
                )


class D4QualificationTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.corpus: gate.D4Corpus = json.loads(
            (root / "fixtures" / "hashlife_d4_joint_v1.json").read_text()
        )
        self.registration = json.loads(
            (root / "policies" / "hashlife_d4_joint_registration_v1.json").read_text()
        )
        self.report = cast(
            gate.HoldoutReport,
            {
                "split": "holdout",
                "corpusSha256": self.registration["corpusSha256"],
                "platform": "macOS-27.2.1-arm64-arm-64bit-Mach-O",
                "machine": "arm64",
                "warmups": 1,
                "measuredPairs": 7,
                "modes": ["d4-joint"],
                "defaultCandidateMode": "d4-joint",
                "complete": True,
                "unavailableCases": [],
                "cases": [],
            },
        )
        for index, key in enumerate(
            (
                "baselineBinarySha256",
                "binarySha256",
                "baselineMemoryBinarySha256",
                "candidateMemoryBinarySha256",
                "controllerSha256",
                "supervisorSha256",
            )
        ):
            value = str(index) * 64
            self.registration[key] = value
            cast(dict[str, object], self.report)[key] = value
            cast(dict[str, object], self.report)[key + "After"] = value

        def sample(
            limit: int, candidate: bool, family: str, audit: bool = False
        ) -> dict[str, object]:
            measurement = {
                "exactDigest": "same",
                "elapsedNanos": 80 if candidate and family == "d4-repeat" else 100,
                "profile": "interface8",
                "pathReceipt": {
                    "h2EmptyGuardEnabled": True,
                    "packedParentEnabled": True,
                    "separatorEnabled": True,
                    "authoritativeD4Enabled": candidate,
                    "authoritativeD4OrbitRecords": 1 if candidate else 0,
                    "authoritativeD4Transforms": 1 if candidate else 0,
                    "gcRuns": 1,
                    "gcEngineSliceCount": 1,
                    "gcEngineSliceMaxUnits": 4096,
                },
                "memoryEvidence": {
                    "sampledOwnedPeakBytes": 24_000_000,
                    "lifetimeCoverageComplete": False,
                },
            }
            sample: dict[str, object] = {
                "requestSha256": "e" * 64,
                "allocationAuditScope": "d4-joint-v1",
                "trackedMemoryLimitBytes": limit,
                "observedRetainedHighWaterBytes": 24_000_000,
                "measurement": measurement,
            }
            if audit:
                sample.update(
                    {
                        "processRustAllocationPeakUpperBoundBytes": 24_000_000,
                        "processRustLogicalPeakUpperBoundBytes": 24_000_000,
                        "solverLogicalAllocationPeakLowerBoundBytes": 24_000_000,
                        "engineAccountedInlineUpperBoundBytes": 1,
                    }
                )
            return sample

        for case in self.corpus["holdout"]:
            limit = case.get("allocationHardLimitBytes", 896 * 1024 * 1024)
            pairs: list[HoldoutPair] = []
            for index in range(8):
                pairs.append(
                    cast(
                        HoldoutPair,
                        {
                            "excluded": index == 0,
                            "baselineFirst": index % 2 == 0,
                            "baseline": sample(limit, False, case["family"]),
                            "candidate": sample(limit, True, case["family"]),
                            "baselineMemory": sample(
                                limit, False, case["family"], True
                            ),
                            "candidateMemory": sample(
                                limit, True, case["family"], True
                            ),
                        },
                    )
                )
            self.report["cases"].append(
                {
                    "name": case["name"],
                    "family": case["family"],
                    "mode": "d4-joint",
                    "pairs": pairs,
                }
            )

    def evaluate(self) -> gate.HoldoutResult:
        return gate.evaluate_holdout(
            self.report,
            self.registration,
            cast(gate.HoldoutCorpus, self.corpus),
            self.registration["corpusSha256"],
        )

    def test_frozen_corpus_and_valid_evidence(self) -> None:
        gate.validate_d4_corpus(self.corpus)
        result = self.evaluate()
        self.assertTrue(result["qualified"], result)
        self.assertFalse(result["modes"]["d4-joint"]["lifetimeCoverageComplete"])

    def test_native_mib_gate_checks_every_pressure_arm_and_warmup(self) -> None:
        root = Path(__file__).resolve().parents[1]
        old_report = self.report
        old_registration = self.registration
        self.corpus = json.loads(
            (root / "fixtures" / "hashlife_d4_native_v1.json").read_text()
        )
        self.registration = json.loads(
            (root / "policies" / "hashlife_d4_native_registration_v2.json").read_text()
        )
        self.report = copy.deepcopy(old_report)
        self.report["corpusSha256"] = self.registration["corpusSha256"]
        for key in (
            "baselineBinarySha256",
            "binarySha256",
            "baselineMemoryBinarySha256",
            "candidateMemoryBinarySha256",
            "controllerSha256",
            "supervisorSha256",
        ):
            self.registration[key] = old_registration[key]
        self.report["cases"] = []
        for case in self.corpus["holdout"]:
            template = next(
                row for row in old_report["cases"] if row["family"] == case["family"]
            )
            row = copy.deepcopy(template)
            row["name"] = case["name"]
            limit = case.get("allocationHardLimitBytes", 896 * 1024 * 1024)
            for pair in row["pairs"]:
                for arm in (
                    "baseline",
                    "candidate",
                    "baselineMemory",
                    "candidateMemory",
                ):
                    sample = fixture_arm(pair, arm)
                    sample["trackedMemoryLimitBytes"] = limit
                    sample["observedRetainedHighWaterBytes"] = 25_165_824
                    sample["measurement"]["memoryEvidence"]["sampledOwnedPeakBytes"] = (
                        25_165_824
                    )
                    if arm.endswith("Memory"):
                        sample["processRustAllocationPeakUpperBoundBytes"] = 25_165_825
                        sample["processRustLogicalPeakUpperBoundBytes"] = 25_165_824
                        sample["solverLogicalAllocationPeakLowerBoundBytes"] = (
                            25_165_824
                        )
            self.report["cases"].append(row)
        result = self.evaluate()
        self.assertTrue(result["qualified"], result)
        pressure = next(
            row for row in self.report["cases"] if row["family"] == "near-pressure"
        )
        for arm in ("baseline", "candidate", "baselineMemory", "candidateMemory"):
            with self.subTest(arm=arm):
                sample = fixture_arm(pressure["pairs"][0], arm)
                saved = copy.deepcopy(sample)
                sample["observedRetainedHighWaterBytes"] = 25_165_823
                sample["measurement"]["memoryEvidence"]["sampledOwnedPeakBytes"] = (
                    25_165_823
                )
                self.assertFalse(self.evaluate()["qualified"])
                cast(dict[str, object], pressure["pairs"][0])[arm] = saved

    def test_missing_dispatch_defaults_scope_and_gc_fail_closed(self) -> None:
        for defect in (
            "orbit",
            "transform",
            "baseline_mode",
            "h2",
            "scope",
            "gc",
            "slice",
            "pressure",
        ):
            with self.subTest(defect=defect):
                report = copy.deepcopy(self.report)
                target = next(
                    c for c in self.report["cases"] if c["family"] == "d4-repeat"
                )["pairs"][0]
                pressure = next(
                    c for c in self.report["cases"] if c["family"] == "near-pressure"
                )["pairs"][0]
                if defect == "orbit":
                    fixture_receipt(target, "candidate")[
                        "authoritativeD4OrbitRecords"
                    ] = 0
                if defect == "transform":
                    fixture_receipt(target, "candidateMemory")[
                        "authoritativeD4Transforms"
                    ] = 0
                if defect == "baseline_mode":
                    fixture_receipt(target, "baseline")["authoritativeD4Enabled"] = True
                if defect == "h2":
                    fixture_receipt(target, "candidate")["h2EmptyGuardEnabled"] = False
                if defect == "scope":
                    cast(dict[str, object], fixture_arm(target, "baselineMemory"))[
                        "allocationAuditScope"
                    ] = None
                if defect == "gc":
                    fixture_receipt(pressure, "candidateMemory")[
                        "gcEngineSliceCount"
                    ] = 0
                if defect == "slice":
                    fixture_receipt(pressure, "baseline")["gcEngineSliceMaxUnits"] = (
                        4097
                    )
                if defect == "pressure":
                    fixture_arm(pressure, "candidateMemory")[
                        "observedRetainedHighWaterBytes"
                    ] = 23_999_999
                    fixture_arm(pressure, "candidateMemory")["measurement"][
                        "memoryEvidence"
                    ]["sampledOwnedPeakBytes"] = 23_999_999
                self.assertFalse(self.evaluate()["qualified"])
                self.report = report

    def test_d4_orbit_overlap_and_wrong_class_are_rejected(self) -> None:
        corpus = copy.deepcopy(self.corpus)
        corpus["holdout"][0]["workload"]["bits"] = corpus["selection"][0]["workload"][
            "bits"
        ]
        with self.assertRaises(ValueError):
            gate.validate_d4_corpus(corpus)
        corpus = copy.deepcopy(self.corpus)
        corpus["holdout"][0]["workload"]["shape_class"] = "symmetric"
        with self.assertRaises(ValueError):
            gate.validate_d4_corpus(corpus)


if __name__ == "__main__":
    unittest.main()
