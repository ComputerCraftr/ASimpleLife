"""Fail-closed controls for the independently executed GC pressure gate."""
import copy
import json
import argparse
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

from benchmarks.drivers import hashlife_gc_qualification as gate


def receipt():
    return {"schema": "asl-gc-pressure-v2", "fixture": "wide-soup", "mode": "repeat",
            "capBytes": 33554432, "retryCapBytes": 33554432, "initialBytes": 25165824,
            "peakBytes": 33554432, "firstGeneration": 1, "generation": 2,
            "snapshotGeneration": 2, "snapshotExact": True, "boardExact": True,
            "firstReuses": 1, "secondReuses": 2, "gcSlices": 2, "maxSliceUnits": 4096,
            "allocations": [0, 0, 0], "reservedStream": True}


class PressureGateTests(unittest.TestCase):
    def test_wide_pressure_receipt(self):
        gate.validate_receipt(receipt())

    def test_invalid_evidence(self):
        for key, value in (("fixture", "compact"), ("capBytes", 33554433),
                           ("retryCapBytes", 33554431), ("initialBytes", 25165823),
                           ("peakBytes", 33554433), ("firstGeneration", 0),
                           ("generation", 1), ("snapshotGeneration", 1),
                           ("snapshotExact", False), ("boardExact", False),
                           ("firstReuses", 0), ("secondReuses", 0), ("gcSlices", 0),
                           ("maxSliceUnits", 4097), ("allocations", [0, 1, 0]),
                           ("allocations", [False, 0, 0]), ("reservedStream", False)):
            with self.subTest(key=key, value=value):
                bad = copy.deepcopy(receipt())
                bad[key] = value
                with self.assertRaises(ValueError):
                    gate.validate_receipt(bad)
        bad = receipt()
        del bad["boardExact"]
        with self.assertRaises(ValueError):
            gate.validate_receipt(bad)

    def test_run_launches_registered_binary_and_requires_fresh_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate, supervisor = root / "future_measure", root / "supervisor"
            candidate.write_text("candidate")
            supervisor.write_text("supervisor")
            registration = root / "registration.json"
            registration.write_text(json.dumps({"candidate": {"path": str(candidate)},
                                                "binarySourceRevision": "revision"}))

            def supervise(argv, **kwargs):
                request_path = Path(kwargs["env"]["ASL_WATCHDOG_REQUEST"])
                request = json.loads(request_path.read_text())
                self.assertEqual(argv[0], str(supervisor))
                self.assertEqual(request["program"], str(candidate))
                self.assertEqual(request["args"], ["--gc-pressure-audit", "repeat", "--wide-soup"])
                self.assertEqual(request["programSha256"], gate.cutover.digest(candidate))
                workspace = Path(request["outputDirectory"])
                (workspace / "supervised.status.json").write_text('{"success":true,"status":0}')
                (workspace / "supervised.stdout").write_text(json.dumps(receipt()) + "\n")
                return SimpleNamespace(returncode=0)

            args = argparse.Namespace(registration=registration)
            with patch.object(gate, "validate_registration", return_value=(candidate, supervisor)), \
                    patch.object(gate.subprocess, "run", side_effect=supervise):
                gate.run(args)
                with self.assertRaises(FileExistsError):
                    gate.run(args)
            report = json.loads((root / "gc-pressure-run" / "gc-report.json").read_text())
            self.assertTrue(report["gcGatePassed"])
            self.assertEqual(report["qualificationKind"], "gc-pressure")

    def test_duplicate_and_nonfinal_json_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stdout"
            path.write_text(json.dumps(receipt()) + '\ntrailing output\n')
            with self.assertRaises(ValueError):
                gate.read_receipt(path)
            path.write_text('{"schema":"x","schema":"y"}\n')
            with self.assertRaises(ValueError):
                gate.read_receipt(path)


if __name__ == "__main__":
    unittest.main()
