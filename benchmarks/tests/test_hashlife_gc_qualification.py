"""Fail-closed controls for the independently executed GC pressure gate."""

import copy
import json
import argparse
import subprocess
from types import SimpleNamespace
from unittest.mock import patch
from typing import cast
import tempfile
import unittest
from pathlib import Path

from benchmarks.drivers import hashlife_cutover as cutover
from benchmarks.drivers import hashlife_gc_qualification as gate


def receipt() -> dict[str, object]:
    return {
        "schema": "asl-gc-pressure-v2",
        "fixture": "wide-soup",
        "mode": "repeat",
        "capBytes": 33554432,
        "retryCapBytes": 33554432,
        "initialBytes": 25165824,
        "peakBytes": 33554432,
        "firstGeneration": 1,
        "generation": 2,
        "snapshotGeneration": 2,
        "snapshotExact": True,
        "boardExact": True,
        "firstReuses": 1,
        "secondReuses": 2,
        "gcSlices": 2,
        "maxSliceUnits": 4096,
        "allocations": [0, 0, 0],
        "reservedStream": True,
    }


class PressureGateTests(unittest.TestCase):
    def test_wide_pressure_receipt(self) -> None:
        gate.validate_receipt(receipt())

    def test_invalid_evidence(self) -> None:
        for key, value in (
            ("fixture", "compact"),
            ("capBytes", 33554433),
            ("retryCapBytes", 33554431),
            ("initialBytes", 25165823),
            ("peakBytes", 33554433),
            ("firstGeneration", 0),
            ("generation", 1),
            ("snapshotGeneration", 1),
            ("snapshotExact", False),
            ("boardExact", False),
            ("firstReuses", 0),
            ("secondReuses", 0),
            ("gcSlices", 0),
            ("maxSliceUnits", 4097),
            ("allocations", [0, 1, 0]),
            ("allocations", [False, 0, 0]),
            ("reservedStream", False),
        ):
            with self.subTest(key=key, value=value):
                bad = copy.deepcopy(receipt())
                bad[key] = value
                with self.assertRaises(ValueError):
                    gate.validate_receipt(bad)
        bad = receipt()
        del bad["boardExact"]
        with self.assertRaises(ValueError):
            gate.validate_receipt(bad)

    def test_run_launches_registered_binary_and_requires_fresh_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate, supervisor = root / "future_measure", root / "supervisor"
            candidate.write_text("candidate")
            supervisor.write_text("supervisor")
            registration = root / "registration.json"
            registration.write_text(
                json.dumps(
                    {
                        "candidate": {"path": str(candidate)},
                        "binarySourceRevision": "revision",
                    }
                )
            )

            def supervise(argv: list[str], **kwargs: object) -> SimpleNamespace:
                env = cast(dict[str, str], kwargs["env"])
                request_path = Path(env["ASL_WATCHDOG_REQUEST"])
                request = json.loads(request_path.read_text())
                self.assertEqual(argv[0], str(supervisor))
                self.assertEqual(request["program"], str(candidate))
                self.assertEqual(
                    request["args"], ["--gc-pressure-audit", "repeat", "--wide-soup"]
                )
                self.assertEqual(request["programSha256"], cutover.digest(candidate))
                workspace = Path(request["outputDirectory"])
                (workspace / "supervised.status.json").write_text(
                    '{"success":true,"status":0}'
                )
                (workspace / "supervised.stdout").write_text(
                    json.dumps(receipt()) + "\n"
                )
                return SimpleNamespace(returncode=0)

            args = argparse.Namespace(registration=registration)
            with (
                patch.object(
                    gate, "validate_registration", return_value=(candidate, supervisor)
                ),
                patch.object(subprocess, "run", side_effect=supervise),
            ):
                gate.run(args)
                with self.assertRaises(FileExistsError):
                    gate.run(args)
            report = json.loads(
                (root / "gc-pressure-run" / "gc-report.json").read_text()
            )
            self.assertTrue(report["gcGatePassed"])
            self.assertEqual(report["qualificationKind"], "gc-pressure")

    def test_rejects_non_object_registration_and_forged_status(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            registration = root / "registration.json"
            registration.write_text("[]")
            args = argparse.Namespace(registration=registration)
            with self.assertRaisesRegex(ValueError, "registration"):
                gate.run(args)
            candidate, supervisor = root / "future_measure", root / "supervisor"
            candidate.write_text("candidate")
            supervisor.write_text("supervisor")
            registration.write_text(
                json.dumps({"candidate": {}, "binarySourceRevision": "revision"})
            )

            def supervise(argv: list[str], **kwargs: object) -> SimpleNamespace:
                del argv
                env = cast(dict[str, str], kwargs["env"])
                request = json.loads(Path(env["ASL_WATCHDOG_REQUEST"]).read_text())
                workspace = Path(request["outputDirectory"])
                (workspace / "supervised.status.json").write_text(
                    '{"success":true,"status":false}'
                )
                (workspace / "supervised.stdout").write_text(
                    json.dumps(receipt()) + "\n"
                )
                return SimpleNamespace(returncode=0)

            with (
                patch.object(
                    gate, "validate_registration", return_value=(candidate, supervisor)
                ),
                patch.object(subprocess, "run", side_effect=supervise),
            ):
                with self.assertRaisesRegex(ValueError, "supervised GC run failed"):
                    gate.run(args)
                # A stale status cannot be reused: the exclusive run directory already exists.
                with self.assertRaises(FileExistsError):
                    gate.run(args)

    def test_duplicate_and_nonfinal_json_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stdout"
            path.write_text(json.dumps(receipt()) + "\ntrailing output\n")
            with self.assertRaises(ValueError):
                gate.read_receipt(path)
            path.write_text(json.dumps(receipt()) + "\n" + json.dumps(receipt()) + "\n")
            with self.assertRaises(ValueError):
                gate.read_receipt(path)
            path.write_text('{"schema":"x","schema":"y"}\n')
            with self.assertRaises(ValueError):
                gate.read_receipt(path)


if __name__ == "__main__":
    unittest.main()
