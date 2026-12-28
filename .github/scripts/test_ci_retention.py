"""Exercise terminal publication and abandoned-run holds."""

import json
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import ci_retention as owner


class RetentionTest(unittest.TestCase):
    def test_exit_and_publication_order(self) -> None:
        for outcome in ("pass", "fail", "terminated"):
            with (
                self.subTest(outcome=outcome),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                scratch = root
                with patch.object(owner, "capture", return_value="fixture"):
                    try:
                        with owner.plan_scope("test", root) as plan:
                            plan.observe(["test"])
                            scratch = Path(os.environ["ASL_CONTROL_ROOT"])
                            (scratch / "temporary").write_text("scratch")
                            if outcome == "fail":
                                raise ValueError("negative")
                            if outcome == "terminated":
                                if os.name == "posix":
                                    signal.raise_signal(signal.SIGTERM)
                                else:
                                    plan.stop()
                                self.assertTrue(scratch.is_dir())
                    except ValueError:
                        self.assertEqual(outcome, "fail")
                    except SystemExit as error:
                        self.assertEqual(error.code, 128 + signal.SIGTERM)
                (receipt,) = root.iterdir()
                self.assertEqual(json.loads(receipt.read_bytes())["outcome"], outcome)
                self.assertFalse(scratch.exists())

    def test_pre_teardown_bytecode_check(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(owner, "capture", return_value="fixture"),
        ):
            root = Path(directory)
            with (
                self.assertRaisesRegex(RuntimeError, "Unexpected bytecode"),
                owner.plan_scope("test", root),
            ):
                with owner.control_directory("negative-") as scratch:
                    Path(scratch, "unexpected.pyc").touch()
            self.assertFalse(any(p.is_dir() for p in root.iterdir()))

    def test_recovery_requires_matching_terminal_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run-fixture"
            run.mkdir()
            lock: dict[str, object] = {
                "run": run.name,
                "pid": os.getpid(),
                "process_start": "fixture",
            }
            owner.publish(run / "owner.json", lock)
            owner.retire(run)
            self.assertTrue(run.exists())
            owner.publish(
                run.with_suffix(".json"),
                {"owner": lock, "closed": True, "outcome": "pass"},
            )
            owner.retire(run)
            self.assertTrue(run.exists())
            held = run / "release"
            held.touch()
            owner.retire(run, publishing=True)
            self.assertTrue(held.exists())
            held.unlink()
            if os.name == "posix":
                with patch("os.kill", side_effect=ProcessLookupError):
                    owner.retire(run)
            else:
                owner.retire(run, publishing=True)
            self.assertFalse(run.exists())
