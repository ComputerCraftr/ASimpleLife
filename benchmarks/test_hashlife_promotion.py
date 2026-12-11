import copy
import json
from pathlib import Path
import unittest

import hashlife_promotion as gate


class RepeatableSpeedupTests(unittest.TestCase):
    def setUp(self):
        self.campaign = {
            "targetFamily": "cold",
            "cases": [{"case": {"name": name, "family": family}}
                      for name, family in (("cold-a", "cold"), ("cold-b", "cold"),
                                           ("resident", "warm"), ("seam", "warm"))],
        }
        self.trials = [
            {item["case"]["name"]: {
                "candidate": [win if item["case"]["family"] == "cold" else 1.005] * gate.PAIRS,
                "control": [control] * gate.PAIRS,
            } for item in self.campaign["cases"]}
            for win, control in ((0.987, 1.003), (0.990, 0.998), (0.989, 1.004))
        ]

    def evaluate(self):
        return gate.qualify_timing(self.campaign, self.trials)

    def test_repeatable_small_speedup_qualifies(self):
        self.assertTrue(self.evaluate()["qualified"])

    def test_win_inside_baseline_noise_does_not_qualify(self):
        for trial in self.trials:
            for name in ("cold-a", "cold-b"):
                trial[name]["control"] = [1.02] * gate.PAIRS
        self.assertFalse(self.evaluate()["repeatableTargetWin"])

    def test_noise_and_other_workloads_cannot_hide_a_regression(self):
        for trial in self.trials:
            trial["seam"] = {"candidate": [1.031] * gate.PAIRS, "control": [1.10] * gate.PAIRS}
            trial["resident"]["candidate"] = [0.8] * gate.PAIRS
        report = self.evaluate()
        self.assertTrue(report["repeatableTargetWin"])
        self.assertFalse(report["qualified"])
        self.assertEqual(report["workloads"]["seam"]["maxAllowedRatio"], gate.MAX_REGRESSION)

    def test_one_trial_cannot_establish_a_win(self):
        for trial in self.trials[1:]:
            for name in ("cold-a", "cold-b"):
                trial[name]["candidate"] = [1.001] * gate.PAIRS
        self.assertFalse(self.evaluate()["qualified"])

    def test_missing_trials_and_pairs_fail_closed(self):
        self.trials.pop()
        with self.assertRaises(ValueError):
            self.evaluate()
        self.trials.append(copy.deepcopy(self.trials[0]))
        self.trials[-1]["cold-b"]["candidate"].pop()
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_version_two_campaign_keeps_absolute_pressure_cap(self):
        campaign = json.loads(Path(__file__).with_name("hashlife_packed_tile_v2.json").read_text())
        gate.validate_campaign(campaign)
        pressure_case = next(item["case"] for item in campaign["cases"] if item["case"]["family"] == "near-pressure")
        pressure_case["allocationHardLimitBytes"] = gate.PRESSURE_CAP * 2
        with self.assertRaises(ValueError):
            gate.validate_campaign(campaign)


if __name__ == "__main__":
    unittest.main()
