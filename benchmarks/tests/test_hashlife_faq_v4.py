import copy
from pathlib import Path
import tempfile
import unittest

from benchmarks.drivers import hashlife_faq_v4 as gate
from benchmarks.drivers import hashlife_promotion as promotion


def sample(case: gate.Case, candidate: bool, audit: bool = False) -> gate.Sample:
    repetitions = case["workload"].get("repetitions", 1)
    admitted = candidate and case["family"] != "faq-refusal"
    receipt: gate.FaqFourTick = {
        "optimized": admitted,
        "repetitions": repetitions,
        "cacheHits": repetitions - 1 if admitted else 0,
        "guardedSourceReads": 93 if admitted else 0,
        "literalChartReads": 0 if admitted else 256,
        "factors": 115 if admitted else 0,
        "workBound": 100 if admitted else 0,
        "contextLanes": 64,
        "legalContexts": 50,
    }
    peak = gate.FLOOR if case["family"] == "near-pressure" else 100
    return {
        "requestSha256": gate.expected_request_hash(case, candidate),
        "zeroStartState": True,
        "warmPrefixComplete": False,
        "allocationAuditScope": gate.scope(case),
        "trackedMemoryLimitBytes": gate.CAP,
        "observedRetainedHighWaterBytes": peak,
        "processRustAllocationPeakUpperBoundBytes": peak,
        "processRustLogicalPeakUpperBoundBytes": peak,
        "engineAccountedInlineUpperBoundBytes": 10,
        "engineAccountedInlineLowerBoundBytes": 5,
        "solverLogicalAllocationPeakLowerBoundBytes": peak - 10,
        "allocationPhaseRequestedPeakBytes": [peak] * 9,
        "measurement": {
            "profile": "interface8",
            "exactDigest": "a" * 64,
            "fullGridMaterializations": 0,
            "pathReceipt": {
                "h2EmptyGuardEnabled": True,
                "packedParentEnabled": True,
                "separatorEnabled": True,
                "gcRuns": 1,
            },
            "memoryEvidence": {"sampledOwnedPeakBytes": peak},
            "work": {"faqFourTick": receipt},
        },
    }


def pair(case: gate.Case) -> dict[str, gate.Sample]:
    return {
        r: sample(case, r in ("candidate", "candidate_audit"), r.endswith("_audit"))
        for r in (
            "baseline",
            "candidate",
            "control_left",
            "control_right",
            "baseline_audit",
            "candidate_audit",
        )
    }


class FaqV4Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = gate.frozen_corpus()
        self.cases = self.corpus["selection"]

    def test_frozen_independent_and_mutation_rejected(self) -> None:
        gate.validate_corpus(self.corpus)
        broken = copy.deepcopy(self.corpus)
        selection_workload = broken["selection"][0]["workload"]
        assert "words" in selection_workload
        broken["holdout"][0]["workload"]["words"] = selection_workload["words"]
        with self.assertRaises(ValueError):
            gate.validate_corpus(broken)
        broken = copy.deepcopy(self.corpus)
        next(c for c in broken["selection"] if c["family"] == "near-pressure")[
            "workload"
        ]["background_side"] = 32
        with self.assertRaises(ValueError):
            gate.validate_corpus(broken)

    def test_soup_inline_accounting_requires_live_phase_and_fresh_split(self) -> None:
        fresh = gate.frozen_corpus(5)
        gate.validate_corpus(fresh, 5)
        with self.assertRaises(ValueError):
            gate.validate_corpus(fresh, 4)
        case = next(c for c in fresh["holdout"] if c["family"] == "soups")
        values = pair(case)
        gate.validate_samples(values, case)
        for role in ("candidate_audit", "baseline_audit"):
            broken = copy.deepcopy(values)
            audit_sample = broken[role]
            assert "allocationPhaseRequestedPeakBytes" in audit_sample
            audit_sample["allocationPhaseRequestedPeakBytes"][1] = 0
            with self.assertRaisesRegex(ValueError, "live soup"):
                gate.validate_samples(broken, case)

    def test_request_roles_dispatch_and_refusal(self) -> None:
        case = self.cases[0]
        values = pair(case)
        gate.validate_samples(values, case)
        for field in ("requestSha256", "zeroStartState"):
            altered = copy.deepcopy(values)
            if field == "requestSha256":
                altered["candidate"]["requestSha256"] = "b" * 64
            else:
                altered["candidate"]["zeroStartState"] = False
            with self.assertRaises(ValueError):
                gate.validate_samples(altered, case)
        altered = copy.deepcopy(values)
        altered["candidate"]["measurement"]["work"]["faqFourTick"][
            "guardedSourceReads"
        ] = 0
        with self.assertRaises(ValueError):
            gate.validate_samples(altered, case)
        refusal = next(c for c in self.cases if c["family"] == "faq-refusal")
        fallback = pair(refusal)
        gate.validate_samples(fallback, refusal)
        fallback["candidate"]["measurement"]["work"]["faqFourTick"]["optimized"] = True
        with self.assertRaises(ValueError):
            gate.validate_samples(fallback, refusal)

    def test_pressure_digest_and_memory_fail_closed(self) -> None:
        case = next(c for c in self.cases if c["family"] == "near-pressure")
        values = pair(case)
        gate.validate_samples(values, case)
        altered = copy.deepcopy(values)
        altered["candidate"]["measurement"]["memoryEvidence"][
            "sampledOwnedPeakBytes"
        ] = gate.FLOOR - 1
        altered["candidate"]["observedRetainedHighWaterBytes"] = gate.FLOOR - 1
        with self.assertRaises(ValueError):
            gate.validate_samples(altered, case)
        altered = copy.deepcopy(values)
        altered["candidate"]["measurement"]["pathReceipt"]["gcRuns"] = 0
        with self.assertRaises(ValueError):
            gate.validate_samples(altered, case)
        altered = copy.deepcopy(values)
        altered["candidate_audit"]["measurement"]["exactDigest"] = "b" * 64
        with self.assertRaises(ValueError):
            gate.validate_samples(altered, case)
        altered = copy.deepcopy(values)
        altered["candidate_audit"]["processRustLogicalPeakUpperBoundBytes"] = (
            gate.CAP * 2
        )
        with self.assertRaises(ValueError):
            gate.validate_samples(altered, case)

    def test_binary_role_matching(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {role: root / role for role in gate.ROLES}
            for role, path in paths.items():
                path.write_bytes(b"audit" if role.endswith("_audit") else b"release")
            gate.verify_artifacts(paths)
            for key in ("baseline_audit", "candidate_audit"):
                paths[key].write_bytes(b"release")
            with self.assertRaises(ValueError):
                gate.verify_artifacts(paths)
            for key in ("baseline_audit", "candidate_audit"):
                paths[key].write_bytes(b"audit")
            paths["candidate"].write_bytes(b"different")
            with self.assertRaises(ValueError):
                gate.verify_artifacts(paths)
            paths["candidate"].write_bytes(b"release")
            paths["candidate_audit"].write_bytes(b"different")
            with self.assertRaises(ValueError):
                gate.verify_artifacts(paths)

    def test_repeatable_gain_noise_and_regression_controls(self) -> None:
        campaign: promotion.TimingCampaign = {
            "targetFamily": "faq-warm",
            "cases": [
                {"case": {"name": c["name"], "family": c["family"]}} for c in self.cases
            ],
        }

        def trials(
            win: float, noise: float, other: float
        ) -> list[dict[str, dict[str, list[float]]]]:
            return [
                {
                    c["name"]: {
                        "candidate": [win if c["family"] == "faq-warm" else other]
                        * promotion.PAIRS,
                        "control": [noise] * promotion.PAIRS,
                    }
                    for c in self.cases
                }
                for _ in range(promotion.TRIALS)
            ]

        self.assertTrue(
            promotion.qualify_timing(campaign, trials(0.99, 1.001, 1.001))["qualified"]
        )
        self.assertFalse(
            promotion.qualify_timing(campaign, trials(0.999, 1.001, 1.001))["qualified"]
        )
        self.assertFalse(
            promotion.qualify_timing(campaign, trials(0.99, 1.001, 1.04))["qualified"]
        )


if __name__ == "__main__":
    unittest.main()
