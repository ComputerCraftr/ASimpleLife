"""Exercise the same public CLI that prepares each hosted job."""

import os
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import tempfile
import unittest


class HostSetupTests(unittest.TestCase):
    def test_rust_setup_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = subprocess.python_argv(
                "source", str(Path(__file__).with_name("ci.py"))
            )
            env = os.environ | {
                "GITHUB_OUTPUT": str(root / "out"),
                "GITHUB_ENV": str(root / "env"),
                "GITHUB_STEP_SUMMARY": str(root / "summary"),
                "RUNNER_TEMP": directory,
                "GITHUB_RUN_ID": "11",
                "GITHUB_RUN_ATTEMPT": "2",
                "GITHUB_JOB": "quality",
                "TARGETS": "",
                "COMPONENTS": "clippy, rustfmt",
                "REQUESTED_TOOLCHAIN": "1.101.0",
            }
            subprocess.run([*command, "rust-setup"], env=env, check=True)
            self.assertEqual(
                (root / "out").read_text(encoding="utf-8"),
                "targets=\ncomponents=clippy+rustfmt\n",
            )
            self.assertEqual(
                (root / "env").read_text(encoding="utf-8"),
                f"ASIMPLELIFE_C_TEST_CACHE_DIR={root / 'asimplelife-c-tests-11-2-quality'}\n",
            )
            for hit in ("", "true"):
                subprocess.run(
                    [*command, "cache-report"], env=env | {"CACHE_HIT": hit}, check=True
                )
            self.assertEqual(
                (root / "summary").read_text(encoding="utf-8").splitlines(),
                [
                    "Rust dependency cache exact hit: false",
                    "Rust dependency cache exact hit: true",
                ],
            )
            for bad in (
                {"REQUESTED_TOOLCHAIN": "other"},
                {"GITHUB_JOB": "bad\nINJECT=1"},
            ):
                result = subprocess.run(
                    [*command, "rust-setup"], env=env | bad, capture_output=True
                )
                self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("INJECT", (root / "env").read_text(encoding="utf-8"))
