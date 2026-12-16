"""Portable checks for the benchmark layout and legacy CLI input paths."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from benchmarks import compat
from benchmarks.drivers import hashlife_cutover


class BenchmarkLayoutTests(unittest.TestCase):
    def test_driver_root_and_frozen_fixture_exist(self) -> None:
        self.assertTrue((hashlife_cutover.ROOT / "Cargo.toml").is_file())
        self.assertTrue(hashlife_cutover.CORPUS.is_file())
        self.assertEqual(hashlife_cutover.CORPUS.parent.name, "fixtures")

    def test_legacy_inputs_resolve_without_rewriting_output(self) -> None:
        args = [
            "driver",
            "--corpus",
            "benchmarks/hashlife_cutover_v1.json",
            "--policy",
            "benchmarks/hashlife_h2_guard_policy_v1.json",
            "--output",
            "benchmarks/hashlife_cutover_v1.json",
        ]
        with patch.object(sys, "argv", args):
            compat.rewrite_legacy_inputs()
            self.assertEqual(Path(sys.argv[2]).parent.name, "fixtures")
            self.assertEqual(Path(sys.argv[4]).parent.name, "policies")
            self.assertEqual(sys.argv[6], "benchmarks/hashlife_cutover_v1.json")

    def test_no_duplicate_fixture_names(self) -> None:
        root = Path(hashlife_cutover.__file__).resolve().parents[1]
        fixtures = {p.name for p in (root / "fixtures").glob("*.json")}
        policies = {p.name for p in (root / "policies").glob("*.json")}
        self.assertTrue(fixtures)
        self.assertTrue(policies)
        self.assertFalse(fixtures & policies)


if __name__ == "__main__":
    unittest.main()
