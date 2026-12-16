import copy
import json
from pathlib import Path
import unittest
from typing import cast

from benchmarks.drivers import hashlife_promotion as gate


class RepeatableSpeedupTests(unittest.TestCase):
    def test_orbit_lower_bound_only_uses_live_engine_phase(self) -> None:
        sample = {
            "allocationAuditScope": "d4-joint-v2",
            "processRustAllocationPeakUpperBoundBytes": 110,
            "processRustLogicalPeakUpperBoundBytes": 100,
            "engineAccountedInlineUpperBoundBytes": 30,
            "engineAccountedInlineLowerBoundBytes": 20,
            "solverLogicalAllocationPeakLowerBoundBytes": 90,
            "observedRetainedHighWaterBytes": 95,
            "trackedMemoryLimitBytes": 140,
            "allocationPhaseRequestedPeakBytes": [10, 100, 88] + [0] * 6,
            "allocationPhaseRequestedLiveBytes": [10, 40, 55] + [0] * 6,
        }
        # 88 live-engine peak minus the preexisting 10, plus 20 inline.
        self.assertEqual(gate.audit_bounds(sample, True), (130, 98))
        self.assertEqual(gate.audit_bounds(sample), (130, 95))
        old = dict(sample, allocationAuditScope="d4-joint-v1")
        self.assertEqual(gate.audit_bounds(old, True), (130, 95))
        for key, value in (
            ("allocationPhaseRequestedPeakBytes", [10, 100, 39] + [0] * 6),
            ("allocationPhaseRequestedLiveBytes", [10, 40, 0] + [0] * 6),
            ("engineAccountedInlineLowerBoundBytes", 31),
            ("solverLogicalAllocationPeakLowerBoundBytes", 91),
        ):
            with self.assertRaises(ValueError):
                gate.audit_bounds(dict(sample, **{key: value}), True)

    def test_low_footprint_performance_does_not_require_gc(self) -> None:
        cap = 33554432
        sample = {
            "measurement": {
                "exactDigest": "same",
                "profile": "interface8",
                "pathReceipt": {
                    "baseTransitionLanes": 0,
                    "nativeBaseTransitionLanes": 0,
                    "gcRuns": 0,
                },
                "memoryEvidence": {"sampledOwnedPeakBytes": 100},
                "fullGridMaterializations": 0,
            },
            "allocationAuditScope": "d4-joint-v1",
            "requestSha256": "same",
            "observedRetainedHighWaterBytes": 95,
            "trackedMemoryLimitBytes": cap,
            "observedChildPeakRssBytes": 200,
            "processRustAllocationPeakUpperBoundBytes": 110,
            "processRustLogicalPeakUpperBoundBytes": 100,
            "engineAccountedInlineUpperBoundBytes": 10,
            "solverLogicalAllocationPeakLowerBoundBytes": 90,
        }
        samples = {
            role: cast(gate.Sample, copy.deepcopy(sample))
            for role in ("baseline", "candidate", "baseline_audit", "candidate_audit")
        }
        item = cast(
            gate.Entry,
            {
                "case": {
                    "family": "near-pressure",
                    "allocationHardLimitBytes": cap,
                    "workload": {"kind": "other"},
                },
                "baseDispatch": "none",
            },
        )
        campaign = cast(
            gate.Campaign,
            {
                "schemaVersion": 3,
                "targetFamily": "d4-repeat",
                "auditScope": "d4-joint-v1",
                "baselinePath": {},
                "candidatePath": {},
            },
        )
        self.assertTrue(gate.validate_pair(samples, item, campaign, None)[2])
        for role in ("baseline", "candidate"):
            with self.subTest(role=role):
                missing = copy.deepcopy(samples)
                del missing[role]["observedChildPeakRssBytes"]
                with self.assertRaisesRegex(ValueError, "peak RSS"):
                    gate.validate_pair(missing, item, campaign, None)
                wrong_cap = copy.deepcopy(samples)
                wrong_cap[role]["trackedMemoryLimitBytes"] += 1
                with self.assertRaisesRegex(ValueError, "allocation exceeds"):
                    gate.validate_pair(wrong_cap, item, campaign, None)
        mismatched = copy.deepcopy(samples)
        mismatched["candidate"]["measurement"]["exactDigest"] = "different"
        with self.assertRaisesRegex(ValueError, "exact outputs differ"):
            gate.validate_pair(mismatched, item, campaign, None)

        # A historical D4 campaign still requires real slices and a usage floor.
        campaign["schemaVersion"] = 2
        with self.assertRaisesRegex(ValueError, "bounded GC slices"):
            gate.validate_pair(samples, item, campaign, None)
        for measured in samples.values():
            measured["measurement"]["pathReceipt"].update(
                gcRuns=1, gcEngineSliceCount=1, gcEngineSliceMaxUnits=4096
            )
        self.assertFalse(gate.validate_pair(samples, item, campaign, None)[2])

    def test_v3_gc_comparison_keeps_d4_enabled_in_both_arms(self) -> None:
        campaign = json.loads(
            Path("benchmarks/fixtures/hashlife_packed_tile_v2.json").read_text()
        )
        campaign["schemaVersion"] = 3
        campaign["qualificationKind"] = "performance"
        campaign["baselinePath"]["authoritativeD4Enabled"] = True
        campaign["candidatePath"] = dict(
            campaign["baselinePath"], segmentedTransformStorageEnabled=True
        )
        campaign["baselinePath"]["segmentedTransformStorageEnabled"] = False
        gate.validate_campaign(campaign)
        # Version 2 retains its original D4-specific acceptance rules.
        campaign["schemaVersion"] = 2
        del campaign["qualificationKind"]
        with self.assertRaises(ValueError):
            gate.validate_campaign(campaign)

    def test_joint_requires_separate_attested_backoff_control(self) -> None:
        campaign = json.loads(
            Path("benchmarks/fixtures/hashlife_d4_split_equal_v3.json").read_text()
        )
        campaign["comparisonKind"] = "d4-backoff-v1"
        campaign["baselinePath"]["pressureJumpBackoffEnabled"] = False
        campaign["candidatePath"]["pressureJumpBackoffEnabled"] = True
        campaign["backoffPath"] = dict(
            campaign["baselinePath"], pressureJumpBackoffEnabled=True
        )
        gate.validate_campaign(campaign)
        for change in ("backoffPath", "baselinePath", "candidatePath"):
            wrong = copy.deepcopy(campaign)
            wrong[change]["pressureJumpBackoffEnabled"] = not wrong[change][
                "pressureJumpBackoffEnabled"
            ]
            with self.assertRaises(ValueError):
                gate.validate_campaign(wrong)

    def setUp(self) -> None:
        self.campaign: gate.TimingCampaign = {
            "targetFamily": "cold",
            "cases": [
                {"case": {"name": name, "family": family}}
                for name, family in (
                    ("cold-a", "cold"),
                    ("cold-b", "cold"),
                    ("resident", "warm"),
                    ("seam", "warm"),
                )
            ],
        }
        self.trials = [
            {
                item["case"]["name"]: {
                    "candidate": [win if item["case"]["family"] == "cold" else 1.005]
                    * gate.PAIRS,
                    "control": [control] * gate.PAIRS,
                }
                for item in self.campaign["cases"]
            }
            for win, control in ((0.987, 1.003), (0.990, 0.998), (0.989, 1.004))
        ]

    def evaluate(self) -> gate.TimingResult:
        return gate.qualify_timing(self.campaign, self.trials)

    def test_repeatable_small_speedup_qualifies(self) -> None:
        self.assertTrue(self.evaluate()["qualified"])

    def test_win_inside_baseline_noise_does_not_qualify(self) -> None:
        for trial in self.trials:
            for name in ("cold-a", "cold-b"):
                trial[name]["control"] = [1.02] * gate.PAIRS
        self.assertFalse(self.evaluate()["repeatableTargetWin"])

    def test_noise_and_other_workloads_cannot_hide_a_regression(self) -> None:
        for trial in self.trials:
            trial["seam"] = {
                "candidate": [1.031] * gate.PAIRS,
                "control": [1.10] * gate.PAIRS,
            }
            trial["resident"]["candidate"] = [0.8] * gate.PAIRS
        report = self.evaluate()
        self.assertTrue(report["repeatableTargetWin"])
        self.assertFalse(report["qualified"])
        self.assertEqual(
            report["workloads"]["seam"]["maxAllowedRatio"], gate.MAX_REGRESSION
        )

    def test_one_trial_cannot_establish_a_win(self) -> None:
        for trial in self.trials[1:]:
            for name in ("cold-a", "cold-b"):
                trial[name]["candidate"] = [1.001] * gate.PAIRS
        self.assertFalse(self.evaluate()["qualified"])

    def test_missing_trials_and_pairs_fail_closed(self) -> None:
        self.trials.pop()
        with self.assertRaises(ValueError):
            self.evaluate()
        self.trials.append(copy.deepcopy(self.trials[0]))
        self.trials[-1]["cold-b"]["candidate"].pop()
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_spatial_registration_and_execution_evidence(self) -> None:
        campaign = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures"
                / "hashlife_spatial_jump_v2.json"
            ).read_text()
        )
        gate.validate_campaign(campaign)
        wrong = copy.deepcopy(campaign)
        wrong["candidatePath"]["packedLeafEnabled"] = False
        with self.assertRaises(ValueError):
            gate.validate_campaign(wrong)
        case = campaign["cases"][0]["case"]
        sample = {
            "measurement": {
                "pathReceipt": {
                    "spatialProjectedLanes": 1,
                    "spatialWarmHitDelta": 0,
                    "spatialWarmProjectedDelta": 0,
                }
            }
        }
        self.assertTrue(gate.check_spatial_execution(sample, case, True))
        with self.assertRaises(ValueError):
            gate.check_spatial_execution(sample, case, False)
        sample["measurement"]["pathReceipt"]["spatialProjectedLanes"] = 0
        self.assertFalse(gate.check_spatial_execution(sample, case, True))
        warm = campaign["cases"][2]["case"]
        with self.assertRaises(ValueError):
            gate.check_spatial_execution(sample, warm, True)
        sample["measurement"]["pathReceipt"]["spatialWarmHitDelta"] = 1
        self.assertTrue(gate.check_spatial_execution(sample, warm, True))
        sample["measurement"]["pathReceipt"]["spatialWarmProjectedDelta"] = 1
        with self.assertRaises(ValueError):
            gate.check_spatial_execution(sample, warm, True)

    def test_d4_owner_is_the_only_dispatch_change_and_uses_new_inputs(self) -> None:
        campaign = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures"
                / "hashlife_d4_unified_v2.json"
            ).read_text()
        )
        gate.validate_campaign(campaign)
        wrong = copy.deepcopy(campaign)
        wrong["candidatePath"]["packedLeafEnabled"] = False
        with self.assertRaises(ValueError):
            gate.validate_campaign(wrong)
        old = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures"
                / "hashlife_d4_native_v1.json"
            ).read_text()
        )
        campaign["cases"][0]["case"] = old["holdout"][0]
        with self.assertRaises(ValueError):
            gate.validate_campaign(campaign)

    def test_d4_pressure40_scope_is_explicit_and_keeps_legacy_unchanged(self) -> None:
        root = Path(__file__).resolve().parents[1]
        old = json.loads(
            (root / "fixtures" / "hashlife_d4_unified_v2.json").read_text()
        )
        fresh = json.loads(
            (root / "fixtures" / "hashlife_d4_framed_independent_v2.json").read_text()
        )
        gate.validate_campaign(old)
        gate.validate_campaign(fresh)
        self.assertEqual(gate.PRESSURE_CAP, 32 * 1024 * 1024)
        self.assertEqual(gate.PRESSURE_FLOOR, 24 * 1024 * 1024)
        broken = copy.deepcopy(fresh)
        pressure = next(
            item["case"]
            for item in broken["cases"]
            if item["case"]["family"] == "near-pressure"
        )
        pressure["workload"]["side"] = 39
        with self.assertRaises(ValueError):
            gate.validate_campaign(broken)
        pressure["workload"]["side"] = 40
        pressure["allocationHardLimitBytes"] += 1
        with self.assertRaises(ValueError):
            gate.validate_campaign(broken)
        broken = copy.deepcopy(fresh)
        snapshot = next(
            item["case"]
            for item in broken["cases"]
            if item["case"]["family"] == "snapshot-open"
        )
        snapshot["workload"]["side"] = 40
        with self.assertRaises(ValueError):
            gate.validate_campaign(broken)
        broken = copy.deepcopy(fresh)
        del broken["fixtureScope"]
        with self.assertRaises(ValueError):
            gate.validate_campaign(broken)
        broken["fixtureScope"] = "native-32mib-pressure40-v3"
        with self.assertRaises(ValueError):
            gate.validate_campaign(broken)
        broken = copy.deepcopy(old)
        broken["fixtureScope"] = "native-32mib-v1"
        gate.validate_campaign(broken)

    def test_task_reuse_campaign_requires_attested_d4_only_controls(self) -> None:
        campaign = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures"
                / "hashlife_d4_framed_independent_v2.json"
            ).read_text()
        )
        campaign["comparisonKind"] = "d4-task-reuse-v1"
        campaign["baselinePath"]["pressureReuseTasksEnabled"] = False
        campaign["baselinePath"]["pressureJumpBackoffEnabled"] = False
        campaign["candidatePath"] = dict(
            campaign["baselinePath"],
            authoritativeD4Enabled=True,
            pressureReuseTasksEnabled=True,
        )
        gate.validate_campaign(campaign)
        for key in ("pressureReuseTasksEnabled", "pressureJumpBackoffEnabled"):
            broken = copy.deepcopy(campaign)
            broken["baselinePath"][key] = True
            with self.assertRaises(ValueError):
                gate.validate_campaign(broken)
        self.assertEqual(gate.PRESSURE_FLOOR, 24 * 1024 * 1024)
        self.assertEqual(gate.PRESSURE_CAP, 32 * 1024 * 1024)

    def test_d4_only_requires_both_optional_controls_disabled(self) -> None:
        campaign = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures"
                / "hashlife_d4_framed_independent_v2.json"
            ).read_text()
        )
        campaign["comparisonKind"] = "d4-only-v1"
        campaign["baselinePath"]["pressureReuseTasksEnabled"] = False
        campaign["baselinePath"]["pressureJumpBackoffEnabled"] = False
        campaign["candidatePath"] = dict(
            campaign["baselinePath"], authoritativeD4Enabled=True
        )
        gate.validate_campaign(campaign)
        for key in ("pressureReuseTasksEnabled", "pressureJumpBackoffEnabled"):
            broken = copy.deepcopy(campaign)
            broken["candidatePath"][key] = True
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.validate_campaign(broken)

    def test_flat_profile_attests_every_transitive_feature(self) -> None:
        campaign = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures"
                / "hashlife_d4_framed_independent_v2.json"
            ).read_text()
        )
        campaign["comparisonKind"] = "d4-task-flat-v1"
        baseline = campaign["baselinePath"]
        baseline["pressureReuseTasksEnabled"] = False
        baseline["pressureJumpBackoffEnabled"] = False
        baseline.update(
            dict.fromkeys(
                (
                    *gate.FLAT_PROFILE,
                    "compactNodeIndexEnabled",
                    "compactTransformIndexEnabled",
                ),
                False,
            )
        )
        campaign["candidatePath"] = dict(
            baseline, authoritativeD4Enabled=True, pressureReuseTasksEnabled=True
        )
        campaign["candidatePath"].update(dict.fromkeys(gate.FLAT_PROFILE, True))
        gate.validate_campaign(campaign)
        for key in gate.FLAT_PROFILE:
            broken = copy.deepcopy(campaign)
            broken["candidatePath"][key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.validate_campaign(broken)
        campaign["comparisonKind"] = "d4-task-flat-node-v1"
        campaign["candidatePath"]["compactNodeIndexEnabled"] = True
        gate.validate_campaign(campaign)
        for key in ("compactNodeIndexEnabled", "compactTransformIndexEnabled"):
            broken = copy.deepcopy(campaign)
            broken["candidatePath"][key] = not broken["candidatePath"][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.validate_campaign(broken)

    def test_combined_task_and_retry_requires_three_exact_arms(self) -> None:
        campaign = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures"
                / "hashlife_d4_framed_independent_v2.json"
            ).read_text()
        )
        campaign["comparisonKind"] = "d4-task-reuse-backoff-v1"
        campaign["baselinePath"]["pressureReuseTasksEnabled"] = False
        campaign["baselinePath"]["pressureJumpBackoffEnabled"] = False
        campaign["backoffPath"] = dict(
            campaign["baselinePath"], pressureJumpBackoffEnabled=True
        )
        campaign["candidatePath"] = dict(
            campaign["baselinePath"],
            authoritativeD4Enabled=True,
            pressureReuseTasksEnabled=True,
            pressureJumpBackoffEnabled=True,
        )
        gate.validate_campaign(campaign)
        self.assertEqual(len(gate.artifact_names(campaign)), 7)
        for key in ("pressureReuseTasksEnabled", "pressureJumpBackoffEnabled"):
            broken = copy.deepcopy(campaign)
            broken["candidatePath"][key] = False
            with self.assertRaises(ValueError):
                gate.validate_campaign(broken)
        broken = copy.deepcopy(campaign)
        broken["backoffPath"]["pressureReuseTasksEnabled"] = True
        with self.assertRaises(ValueError):
            gate.validate_campaign(broken)

    def test_d4_requires_actual_shared_frames_and_bounded_collection(self) -> None:
        path = {
            "authoritativeD4OrbitRecords": 4,
            "authoritativeD4Transforms": 8,
            "authoritativeD4SharedNonidentityRoots": 2,
            "gcEngineSliceCount": 1,
            "gcEngineSliceMaxUnits": 4096,
        }
        sample = {
            "allocationAuditScope": "d4-joint-v1",
            "measurement": {"profile": "interface8", "pathReceipt": path},
        }
        gate.check_d4_execution(sample, "d4-repeat", True)
        gate.check_d4_execution(sample, "near-pressure", False)
        path["authoritativeD4SharedNonidentityRoots"] = 0
        with self.assertRaises(ValueError):
            gate.check_d4_execution(sample, "d4-repeat", True)
        path["gcEngineSliceMaxUnits"] = 4097
        with self.assertRaises(ValueError):
            gate.check_d4_execution(sample, "near-pressure", False)

    def test_version_two_campaign_keeps_absolute_pressure_cap(self) -> None:
        campaign = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures"
                / "hashlife_packed_tile_v2.json"
            ).read_text()
        )
        gate.validate_campaign(campaign)
        pressure_case = next(
            item["case"]
            for item in campaign["cases"]
            if item["case"]["family"] == "near-pressure"
        )
        pressure_case["allocationHardLimitBytes"] = gate.PRESSURE_CAP * 2
        with self.assertRaises(ValueError):
            gate.validate_campaign(campaign)


if __name__ == "__main__":
    unittest.main()
