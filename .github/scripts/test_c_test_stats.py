"""Controls for the scoped generated-C statistics relay."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import c_test_stats

WORK: dict[str, object] = {
    "outcome": "ok",
    "compiler_invocations": 1,
    "compiler_outcome": None,
    "execution_attempts": 1,
    "milliseconds": {"compile": 4},
    "notes": [],
}


class StatsTests(unittest.TestCase):
    def test_scoped_relay_and_restore(self) -> None:
        output = io.StringIO()
        with (
            mock.patch.dict(
                os.environ,
                {"ASIMPLELIFE_C_TEST_STATS": "1", c_test_stats.FILE_ENV: "/untrusted"},
            ),
            redirect_stdout(output),
        ):
            with c_test_stats.cross_stats():
                path = Path(os.environ[c_test_stats.FILE_ENV])
                self.assertNotEqual(str(path), "/untrusted")
                with path.open("ab") as stream:
                    stream.write(("C_TEST_WORK " + json.dumps(WORK) + "\n").encode())
                    stream.write(b'C_TEST_CACHE_BYPASS "unknown\\nreason"\n')
            self.assertFalse(path.exists())
            self.assertEqual(os.environ[c_test_stats.FILE_ENV], "/untrusted")
        self.assertIn("C_TEST_WORK ", output.getvalue())
        self.assertIn(r"unknown\nreason", output.getvalue())

    def test_failure_still_relays_and_cleans(self) -> None:
        with (
            mock.patch.dict(os.environ, {"ASIMPLELIFE_C_TEST_STATS": "1"}),
            redirect_stdout(io.StringIO()),
        ):
            path: Path | None = None
            with self.assertRaisesRegex(RuntimeError, "cargo failed"):
                with c_test_stats.cross_stats():
                    path = Path(os.environ[c_test_stats.FILE_ENV])
                    path.write_text("C_TEST_WORK " + json.dumps(WORK) + "\n")
                    raise RuntimeError("cargo failed")
            assert path is not None
            self.assertFalse(path.exists())

    def test_disabled_removes_inherited_override(self) -> None:
        with mock.patch.dict(
            os.environ, {c_test_stats.FILE_ENV: "/untrusted"}, clear=True
        ):
            with c_test_stats.cross_stats():
                self.assertNotIn(c_test_stats.FILE_ENV, os.environ)
            self.assertEqual(os.environ[c_test_stats.FILE_ENV], "/untrusted")

    def test_cross_entry_relays_from_actual_plan_runner(self) -> None:
        import ci

        def run(_command: list[str]) -> None:
            path = Path(os.environ[c_test_stats.FILE_ENV])
            path.write_text("C_TEST_WORK " + json.dumps(WORK) + "\n")

        output = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"ASIMPLELIFE_C_TEST_STATS": "1"}),
            mock.patch.object(ci, "commands", return_value=[["cargo", "test"]]),
            mock.patch.object(ci, "run", side_effect=run),
            mock.patch.object(ci.verify_ci_binaries, "main"),
            redirect_stdout(output),
        ):
            ci.main(["cross"])
        self.assertIn("C_TEST_WORK ", output.getvalue())

    def test_invalid_events_fail_closed(self) -> None:
        cases = [
            b"C_TEST_WORK {}\n",
            b"C_TEST_WORK {}",
            b"OTHER {}\n",
            b'C_TEST_CACHE_BYPASS "a"\nC_TEST_WORK {"x":1,"x":2}\n',
            b"C_TEST_CACHE_BYPASS NaN\n",
            b"C_TEST_WORK " + b"x" * 65536 + b"\n",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events"
            for case in cases:
                with self.subTest(case=case[:80]), redirect_stdout(io.StringIO()):
                    path.write_bytes(case)
                    with self.assertRaises(ValueError):
                        c_test_stats.relay(path)


if __name__ == "__main__":
    unittest.main()
