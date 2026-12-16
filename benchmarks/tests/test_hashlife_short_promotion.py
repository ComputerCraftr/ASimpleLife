"""Fail-closed controls for the supervised short-continuation registration."""

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
import tempfile
from typing import Any, cast
import unittest
from unittest import mock

from benchmarks.drivers import hashlife_short_promotion as short
from benchmarks.drivers import hashlife_cutover as cutover
from benchmarks.drivers import hashlife_promotion as promotion


def plan() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for seed, (name, (width, height, ticks, cap, _family)) in enumerate(
        short.SHAPES.items(), 1
    ):
        cases.append(
            {
                "name": name,
                "width": width,
                "height": height,
                "ticks": ticks,
                "cap": cap,
                "seed": seed,
            }
        )
    return {"schemaVersion": 1, "cases": cases}


class ShortPromotionTests(unittest.TestCase):
    def test_default_and_stock_feature_closures_are_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Cargo.toml").write_text(
                '[features]\ndefault = ["base", "bounded-stream-continuation"]\n'
            )

            def metadata(*args: Any, **kwargs: Any) -> str:
                command = cast(list[str], args[0])
                enabled = {"base"}
                if "--no-default-features" not in command:
                    enabled.add("bounded-stream-continuation")
                if "future-memory-audit" in ",".join(command):
                    enabled.add("future-memory-audit")
                return json.dumps(
                    {
                        "resolve": {
                            "root": "id",
                            "nodes": [{"id": "id", "features": sorted(enabled)}],
                        }
                    }
                )

            with mock.patch.object(
                subprocess, "check_output", side_effect=metadata
            ):
                specs = short.build_specs(root)
                self.assertIn("--no-default-features", specs["stock"])
                self.assertEqual(specs["candidate"], [])

            def mislabeled(*args: Any, **kwargs: Any) -> str:
                del args, kwargs
                return json.dumps(
                    {
                        "resolve": {
                            "root": "id",
                            "nodes": [
                                {
                                    "id": "id",
                                    "features": ["base", "bounded-stream-continuation"],
                                }
                            ],
                        }
                    }
                )

            with mock.patch.object(
                subprocess, "check_output", side_effect=mislabeled
            ):
                with self.assertRaises(ValueError):
                    short.build_specs(root)

    def test_finish_rejects_missing_case_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw").mkdir()
            registration = root / "registration.json"
            with mock.patch.object(short, "verify", return_value=({}, plan(), root)):
                with self.assertRaisesRegex(
                    ValueError, "missing or invalid case evidence"
                ):
                    short.finish(registration)
            self.assertFalse((root / "report.json").exists())

    def test_registration_rejects_changed_plan_and_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = "a" * 40
            artifacts = root / "target" / "short-continuation-v2" / revision
            for role in short.ROLES:
                path = artifacts / role / "a_simple_life"
                path.parent.mkdir(parents=True)
                path.write_bytes(role.encode())
            supervisor = artifacts / "supervisor" / "isabelle_watchdog"
            supervisor.parent.mkdir()
            supervisor.write_bytes(b"supervisor")
            (artifacts / "build.json").write_text(
                json.dumps(
                    {
                        "schemaVersion": 1,
                        "revision": revision,
                        "driverSha256": cutover.digest(Path(short.__file__)),
                        "features": {"stock": ["stock"]},
                        "artifacts": {
                            role: cutover.digest(artifacts / role / "a_simple_life")
                            for role in short.ROLES
                        },
                        "supervisorSha256": cutover.digest(supervisor),
                    }
                )
            )
            plan_path = root / "plan.json"
            original = json.dumps(plan())
            plan_path.write_text(original)
            output = artifacts / "run"
            with (
                mock.patch.object(cutover, "ROOT", root),
                mock.patch.object(
                    short, "build_specs", return_value={"stock": ["stock"]}
                ),
                mock.patch.object(promotion, "source_revision", return_value=revision),
            ):
                short.register(plan_path, supervisor, output)
                registration = output / "registration.json"
                short.verify(registration)
                plan_path.write_text(original + " ")
                with self.assertRaises(ValueError):
                    short.verify(registration)
                plan_path.write_text(original)
                (artifacts / "candidate" / "a_simple_life").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    short.verify(registration)

    def test_plan_requires_exact_shapes_distinct_seeds_and_version(self) -> None:
        good = plan()
        short.validate_plan(good)
        bad_values: list[dict[str, Any]] = [
            {"schemaVersion": True, "cases": good["cases"]},
            {"schemaVersion": 1, "cases": []},
            {"schemaVersion": 1, "cases": [*good["cases"], {}]},
        ]
        for bad in bad_values:
            with self.assertRaises(ValueError):
                short.validate_plan(bad)
        cases = [dict(case) for case in good["cases"]]
        cases[1]["seed"] = cases[0]["seed"]
        with self.assertRaises(ValueError):
            short.validate_plan({"schemaVersion": 1, "cases": cases})
        cases = [dict(case) for case in good["cases"]]
        cases[0]["width"] = 1729
        with self.assertRaises(ValueError):
            short.validate_plan({"schemaVersion": 1, "cases": cases})

    def test_supervisor_status_rejects_false_and_missing_measurements(self) -> None:
        self.assertEqual(
            short.checked_status(
                {
                    "success": True,
                    "status": 0,
                    "elapsedNanos": 4,
                    "observedChildPeakRssBytes": 7,
                }
            ),
            (4, 7),
        )
        bad_statuses: list[dict[str, Any]] = [
            {
                "success": 1,
                "status": 0,
                "elapsedNanos": 4,
                "observedChildPeakRssBytes": 7,
            },
            {
                "success": True,
                "status": False,
                "elapsedNanos": 4,
                "observedChildPeakRssBytes": 7,
            },
            {
                "success": True,
                "status": 0,
                "elapsedNanos": 0,
                "observedChildPeakRssBytes": 7,
            },
            {
                "success": True,
                "status": 0,
                "elapsedNanos": 4,
                "observedChildPeakRssBytes": None,
            },
        ]
        for bad in bad_statuses:
            with self.assertRaises(ValueError):
                short.checked_status(bad)

    def test_sample_requires_registered_launch_and_fresh_regular_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "sample"
            directory.mkdir()
            case = dict(plan()["cases"][0])
            binary = root / "a_simple_life"
            record = {"artifacts": {"stock": {"path": str(binary), "sha256": "digest"}}}
            request = {
                "program": str(binary),
                "args": short.sample_arguments(case, directory / "result.rle"),
                "cwd": str(root),
                "outputDirectory": str(directory),
                "timeoutMillis": 300_000,
                "stdoutLimit": 4 * 1024 * 1024,
                "programSha256": "digest",
            }
            (directory / "launch.json").write_text(json.dumps(request))
            (directory / "supervised.status.json").write_text(
                json.dumps(
                    {
                        "success": True,
                        "status": 0,
                        "elapsedNanos": 4,
                        "observedChildPeakRssBytes": 7,
                    }
                )
            )
            (directory / "supervised.stderr").write_text("")
            (directory / "result.rle").write_text("result")
            with mock.patch.object(cutover, "ROOT", root):
                self.assertEqual(
                    short.checked_sample(directory, "stock", case, record)["elapsed"], 4
                )
                (directory / "launch.json").write_text(
                    json.dumps(dict(request, programSha256="wrong"))
                )
                with self.assertRaises(ValueError):
                    short.checked_sample(directory, "stock", case, record)
                (directory / "launch.json").write_text(json.dumps(request))
                (directory / "supervised.status.json").write_text(
                    json.dumps(
                        {
                            "success": True,
                            "status": False,
                            "elapsedNanos": 4,
                            "observedChildPeakRssBytes": 7,
                        }
                    )
                )
                with self.assertRaises(ValueError):
                    short.checked_sample(directory, "stock", case, record)

    def test_xrle_reference_parser_checks_origin_bounds_and_termination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.rle"
            path.write_text(
                "#CXRLE Pos=-2,4 Gen=3\nx = 3, y = 2, rule = B3/S23\n2o$bo!\n"
            )
            self.assertEqual(
                short.read_bounded_xrle(path, 3), {(-2, 4), (-1, 4), (-1, 5)}
            )
            for body in ["4o!", "2o", "2o!o", "0o!", "2o$2$bo!"]:
                path.write_text(
                    f"#CXRLE Pos=-2,4 Gen=3\nx = 3, y = 2, rule = B3/S23\n{body}\n"
                )
                with self.assertRaises(ValueError):
                    short.read_bounded_xrle(path, 3)
            path.write_text(
                "#CXRLE Pos=0,0 Gen=3\nx = 4096, y = 4096, rule = B3/S23\n!"
            )
            with self.assertRaises(ValueError):
                short.read_bounded_xrle(path, 3)

    def test_receipts_require_real_dispatch_and_allocation_free_candidate(self) -> None:
        case = {"ticks": 3, "cap": 32}
        audit = {
            "version": 1,
            "kind": "advance_allocator",
            "valid": True,
            "alloc": 0,
            "alloc_zeroed": 0,
            "realloc": 0,
        }
        window = {
            "version": 1,
            "kind": "advance_window",
            "stream_polls": 1,
            "ordinary_polls": 0,
            "engine_scoped_peak": 2,
            "staging_peak": 3,
            "gc_max_units": 4,
            "sync_fallbacks": 0,
            "join_restarts": 0,
            "mark_restarts": 0,
        }
        target = {
            "version": 1,
            "kind": "snapshot",
            "phase": "target",
            "generation": 3,
            "hard_bytes": 32 * 1024 * 1024,
        }

        def trace(*records: Mapping[str, object]) -> str:
            return "\n".join(
                "hashlife_receipt " + json.dumps(record) for record in records
            )

        self.assertEqual(
            short.audit_receipts(trace(audit, window, target), case, True, True), window
        )
        for bad_trace in [
            trace(audit, window),
            trace(audit, audit, window, target),
            trace(dict(audit, alloc=1), window, target),
            trace(audit, dict(window, stream_polls=0), target),
            trace(audit, window, dict(target, hard_bytes=1)),
            trace(audit, window, {k: v for k, v in target.items() if k != "version"}),
            trace(audit, window, dict(target, version=True)),
            trace(audit, window, dict(target, generation=3.0)),
            trace(audit, window, dict(target, hard_bytes=float(32 * 1024 * 1024))),
            trace(audit, dict(window, engine_scoped_peak=32 * 1024 * 1024 + 1), target),
            trace(audit, dict(window, staging_peak=32 * 1024 * 1024 + 1), target),
            trace(audit, dict(window, gc_max_units=0), target),
        ]:
            with self.assertRaises(ValueError):
                short.audit_receipts(bad_trace, case, True, True)


if __name__ == "__main__":
    unittest.main()
