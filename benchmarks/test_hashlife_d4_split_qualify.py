import unittest

import hashlife_d4_split_qualify as split


class PairedTimingTests(unittest.TestCase):
    def test_timing_comes_from_each_measured_pair(self):
        campaign = {
            "targetFamily": "d4-repeat",
            "cases": [{"case": {"name": n, "family": "d4-repeat"}} for n in ("a", "b")],
        }
        pairs = []
        for trial in range(3):
            for name in ("a", "b"):
                for pair in range(8):
                    def sample(elapsed):
                        return {"measurement": {"elapsedNanos": elapsed}}
                    pairs.append({"trial": trial, "case": name, "excluded": pair == 0,
                                  "samples": {"baseline": sample(100), "candidate": sample(90),
                                              "control_left": sample(100), "control_right": sample(100)}})
        self.assertTrue(split.timing_from_pairs(campaign, pairs)["qualified"])
        for pair in pairs:
            pair["samples"]["candidate"]["measurement"]["elapsedNanos"] = 110
        self.assertFalse(split.timing_from_pairs(campaign, pairs)["qualified"])


if __name__ == "__main__":
    unittest.main()
