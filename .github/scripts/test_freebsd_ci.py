"""Fail-closed checks for the FreeBSD CI staging and guest plan."""

from contextlib import redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import call, patch

import freebsd_ci


class FreeBsdPlanTests(unittest.TestCase):
    def test_identify_checks_guest_and_captures_toolchain(self) -> None:
        outputs = [b"FreeBSD\n", b"amd64\n", b"15.1-RELEASE-p1\n"]
        identity = [f"tool-{i}\n".encode() for i in range(7)]
        with patch("freebsd_ci.subprocess.check_output", side_effect=outputs + identity + [b""]) as check:
            self.assertEqual(freebsd_ci.identify(), b"".join(identity))
        self.assertEqual(check.call_args_list[0], call(["ssh", "freebsd", "uname", "-s"]))
        self.assertIn(call(["ssh", "freebsd", "cargo", "clippy", "--version"]), check.call_args_list)
        self.assertEqual(check.call_args_list[-1], call(["ssh", "freebsd", "python3", "-c", "'import tomllib'"]))
        with patch("freebsd_ci.subprocess.check_output", side_effect=[b"Linux\n", b"amd64\n", b"15.1-RELEASE\n"]):
            with self.assertRaisesRegex(RuntimeError, "unexpected guest"):
                freebsd_ci.identify()

    def test_stage_identifies_before_transfer_and_keys_exact_bytes(self) -> None:
        identity = b"FreeBSD 15.1\nrustc version\n"
        with patch("freebsd_ci.identify", return_value=identity) as identify, \
                patch("freebsd_ci.ci.run") as run, \
                patch("freebsd_ci.Path.write_bytes") as write, \
                patch("freebsd_ci.ci.append_action_file") as append, \
                patch("freebsd_ci.sys.stdout"):
            freebsd_ci.stage()
        identify.assert_called_once_with()
        self.assertEqual(run.call_args_list, [
            call(["ssh", "freebsd", "mkdir", "-m", "700", freebsd_ci.GUEST]),
            call(["rsync", freebsd_ci.RSYNC, "-rtp", "source/", f"freebsd:{freebsd_ci.SOURCE}/"]),
        ])
        write.assert_called_once_with(identity)
        append.assert_called_once_with("GITHUB_OUTPUT", "abi=" + hashlib.sha256(identity).hexdigest())
        with patch("freebsd_ci.identify", side_effect=RuntimeError("bad guest")), \
                patch("freebsd_ci.ci.run") as run:
            with self.assertRaisesRegex(RuntimeError, "bad guest"):
                freebsd_ci.stage()
        run.assert_not_called()

    def test_guest_plan_reuses_shared_profiles_and_exact_cache(self) -> None:
        for hit in ("true", "false"):
            with self.subTest(hit=hit), patch("freebsd_ci.os.chdir") as chdir, \
                    patch("freebsd_ci.Path.is_dir", return_value=hit == "true"), \
                    patch("freebsd_ci.ci.run") as run, \
                    patch("freebsd_ci.ci.main") as main, \
                    patch("freebsd_ci.guest_cache.main") as cache, \
                    patch.dict(os.environ, {}, clear=False):
                freebsd_ci.guest_run(hit)
            chdir.assert_called_once_with(freebsd_ci.SOURCE)
            run.assert_called_once_with(["git", "ls-files", "--error-unmatch", "Cargo.lock"])
            self.assertEqual(main.call_args_list, [call(["lint"]), call(["cross"]), call(["portable-smoke"])])
            self.assertEqual(cache.call_args_list, [call("restore")] if hit == "true" else [])

    def test_guest_rejects_inconsistent_cache_and_preserves_phase(self) -> None:
        for hit, exists in (("true", False), ("false", True)):
            with self.subTest(hit=hit), patch("freebsd_ci.os.chdir"), \
                    patch("freebsd_ci.Path.is_dir", return_value=exists), \
                    patch("freebsd_ci.ci.run"), patch("freebsd_ci.ci.main") as main, \
                    patch.dict(os.environ), redirect_stdout(io.StringIO()) as output:
                with self.assertRaisesRegex(RuntimeError, "cache hit and incoming directory disagree"):
                    freebsd_ci.guest_run(hit)
                self.assertIn("restore failed", output.getvalue())
                main.assert_not_called()
        with self.assertRaises(ValueError):
            freebsd_ci.guest_run("unknown")

    def test_lint_failure_is_reported_and_stops_later_phases(self) -> None:
        error = RuntimeError("Clippy (default): src/foo.rs:19:7: error: example")
        with patch("freebsd_ci.os.chdir"), patch("freebsd_ci.Path.is_dir", return_value=False), \
                patch("freebsd_ci.ci.run"), patch("freebsd_ci.ci.main", side_effect=error) as main, \
                patch.dict(os.environ), redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(RuntimeError):
                freebsd_ci.guest_run("false")
        self.assertIn("lint failed: Clippy (default): src/foo.rs:19:7", output.getvalue())
        main.assert_called_once_with(["lint"])

    def test_transfer_commands_are_fixed_and_checked(self) -> None:
        with patch("freebsd_ci.ci.run") as run:
            freebsd_ci.send_cache()
            freebsd_ci.collect()
        self.assertEqual(run.call_args_list, [
            call(["rsync", freebsd_ci.RSYNC, "-rtp", "guest-deps/", "freebsd:/tmp/asl-ci/incoming/"]),
            call(["ssh", "freebsd", "python3", "-B", freebsd_ci.HELPER, "stage-cache"]),
            call(["rsync", freebsd_ci.RSYNC, "-rtp", "freebsd:/tmp/asl-ci/outgoing/", "guest-deps/"]),
        ])
        with patch("freebsd_ci.ci.run", side_effect=subprocess.CalledProcessError(1, "rsync")):
            with self.assertRaises(subprocess.CalledProcessError):
                freebsd_ci.send_cache()

    def test_report_requires_real_executable_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"PREPARED_HIT": "true", "GITHUB_PATH": str(root / "path"),
                   "GITHUB_STEP_SUMMARY": str(root / "summary")}
            with patch("freebsd_ci.Path.home", return_value=root), patch.dict(os.environ, env):
                with self.assertRaisesRegex(RuntimeError, "wrapper"):
                    freebsd_ci.report()
                wrapper = root / ".local/bin/freebsd"
                wrapper.parent.mkdir(parents=True)
                wrapper.write_text("#!/bin/sh\n")
                wrapper.chmod(0o700)
                freebsd_ci.report()
            self.assertEqual((root / "path").read_text(), str(wrapper.parent) + "\n")
            self.assertIn("exact hit: true", (root / "summary").read_text())


if __name__ == "__main__":
    unittest.main()
