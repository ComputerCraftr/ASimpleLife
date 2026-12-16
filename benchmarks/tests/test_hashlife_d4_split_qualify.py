import json
import unittest
from pathlib import Path
from typing import NotRequired

from benchmarks.drivers import hashlife_d4_split_qualify as split
from benchmarks.drivers import hashlife_promotion as promotion


class Campaign(promotion.TimingCampaign):
    comparisonKind: NotRequired[str]


class PairedTimingTests(unittest.TestCase):
    def test_registered_projection_keeps_comparison_guard(self) -> None:
        path = Path("benchmarks/fixtures/hashlife_d4_split_equal_v3.json")
        campaign: promotion.Campaign = json.loads(path.read_text())
        campaign["comparisonKind"] = "d4-backoff-v1"
        timing = promotion.timing_campaign(campaign)
        self.assertEqual(timing.get("comparisonKind"), "d4-backoff-v1")
        self.assertEqual(timing["targetFamily"], campaign["targetFamily"])
        self.assertEqual(
            timing["cases"], [{"case": item["case"]} for item in campaign["cases"]]
        )
        del campaign["comparisonKind"]
        self.assertNotIn("comparisonKind", promotion.timing_campaign(campaign))

    def test_timing_comes_from_each_measured_pair(self) -> None:
        campaign: Campaign = {
            "targetFamily": "d4-repeat",
            "cases": [{"case": {"name": n, "family": "d4-repeat"}} for n in ("a", "b")],
        }
        pairs: list[split.TimingPair] = []
        for trial in range(3):
            for name in ("a", "b"):
                for pair_index in range(8):

                    def sample(elapsed: int) -> promotion.TimingSample:
                        return {"measurement": {"elapsedNanos": elapsed}}

                    pairs.append(
                        {
                            "trial": trial,
                            "case": name,
                            "excluded": pair_index == 0,
                            "samples": {
                                "baseline": sample(100),
                                "candidate": sample(90),
                                "control_left": sample(100),
                                "control_right": sample(100),
                            },
                        }
                    )
        self.assertTrue(split.timing_from_pairs(campaign, pairs)["qualified"])
        self.assertTrue(split.verify_backoff(campaign, pairs, {}))
        campaign["comparisonKind"] = "d4-backoff-v1"
        for pair in pairs:
            pair["samples"]["backoff_only"] = pair["samples"]["baseline"].copy()
        report = {
            "backoffControlTiming": split.timing_from_pairs(
                campaign, pairs, "backoff_only"
            )
        }
        self.assertTrue(split.verify_backoff(campaign, pairs, report))
        for pair in pairs:
            pair["samples"]["backoff_only"] = {"measurement": {"elapsedNanos": 120}}
        with self.assertRaisesRegex(ValueError, "backoff control"):
            split.verify_backoff(campaign, pairs, report)
        report["backoffControlTiming"] = split.timing_from_pairs(
            campaign, pairs, "backoff_only"
        )
        self.assertFalse(split.verify_backoff(campaign, pairs, report))
        for pair in pairs:
            pair["samples"]["candidate"]["measurement"]["elapsedNanos"] = 110
        self.assertFalse(split.timing_from_pairs(campaign, pairs)["qualified"])


if __name__ == "__main__":
    unittest.main()
