"""Fail-closed checks for the FreeBSD CI staging and guest plan."""

from contextlib import redirect_stdout
import hashlib
import io
from contextlib import nullcontext
import os
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import tempfile
import unittest
from unittest.mock import call, patch

import freebsd_ci


class FreeBsdPlanTests(unittest.TestCase):
    def test_identify_checks_guest_and_captures_toolchain(self) -> None:
        outputs = [b"FreeBSD\n", b"amd64\n", b"15.1-RELEASE-p1\n"]
        identity = [f"tool-{i}\n".encode() for i in range(7)]
        with patch(
            "freebsd_ci.subprocess.check_output", side_effect=outputs + identity + [b""]
        ) as check:
            self.assertEqual(freebsd_ci.identify(), b"".join(identity))
        self.assertEqual(
            check.call_args_list[0], call(["ssh", "freebsd", "uname", "-s"])
        )
        self.assertIn(
            call(["ssh", "freebsd", "cargo", "clippy", "--version"]),
            check.call_args_list,
        )
        self.assertEqual(
            check.call_args_list[-1],
            call(["ssh", "freebsd", "python3", "-B", "-c", "'import tomllib'"]),
        )
        with patch(
            "freebsd_ci.subprocess.check_output",
            side_effect=[b"Linux\n", b"amd64\n", b"15.1-RELEASE\n"],
        ):
            with self.assertRaisesRegex(RuntimeError, "unexpected guest"):
                freebsd_ci.identify()

    def test_stage_identifies_before_transfer_and_keys_exact_bytes(self) -> None:
        identity = b"FreeBSD 15.1\nrustc version\n"
        with (
            patch("freebsd_ci.identify", return_value=identity) as identify,
            patch("freebsd_ci.cache_key", return_value="validated-key") as key,
            patch("freebsd_ci.ci.run") as run,
            patch("freebsd_ci.Path.write_bytes") as write,
            patch("freebsd_ci.ci.append_action_file") as append,
            patch.dict(os.environ, {"ASL_CACHE_SCOPE": "main"}),
            patch("freebsd_ci.sys.stdout"),
        ):
            freebsd_ci.stage()
        identify.assert_called_once_with()
        self.assertEqual(
            key.call_args_list, [call(Path("source"), identity, "main")] * 2
        )
        self.assertEqual(
            run.call_args_list,
            [
                call(["ssh", "freebsd", "mkdir", "-m", "700", freebsd_ci.GUEST]),
                call(
                    [
                        "rsync",
                        freebsd_ci.RSYNC,
                        "-rtp",
                        "source/",
                        f"freebsd:{freebsd_ci.SOURCE}/",
                    ]
                ),
            ],
        )
        write.assert_called_once_with(identity)
        self.assertEqual(
            append.call_args_list,
            [
                call("GITHUB_OUTPUT", "abi=" + hashlib.sha256(identity).hexdigest()),
                call("GITHUB_OUTPUT", "cache-key=validated-key"),
            ],
        )
        with (
            patch("freebsd_ci.identify", side_effect=RuntimeError("bad guest")),
            patch("freebsd_ci.ci.run") as run,
        ):
            with self.assertRaisesRegex(RuntimeError, "bad guest"):
                freebsd_ci.stage()
        run.assert_not_called()
        with (
            patch("freebsd_ci.identify", return_value=identity),
            patch("freebsd_ci.cache_key", side_effect=["before", "after"]),
            patch("freebsd_ci.ci.run"),
            patch("freebsd_ci.ci.append_action_file") as append,
            patch.dict(os.environ, {"ASL_CACHE_SCOPE": "main"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "changed during staging"):
                freebsd_ci.stage()
        append.assert_not_called()
        with (
            patch("freebsd_ci.identify", return_value=identity),
            patch("freebsd_ci.cache_key", side_effect=ValueError("bad input")),
            patch("freebsd_ci.ci.run") as run,
            patch.dict(os.environ, {"ASL_CACHE_SCOPE": "main"}),
        ):
            with self.assertRaisesRegex(ValueError, "bad input"):
                freebsd_ci.stage()
        run.assert_not_called()

    def test_cache_key_tracks_real_git_inputs_scope_and_abi(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            inputs = {
                "Cargo.lock": b"locked",
                "python_process.py": b"handler",
                "Cargo.toml": b"workspace",
                "member/Cargo.toml": b"member",
                ".cargo/config.toml": b"config",
                ".github/scripts/ci.py": b"ci",
                ".github/scripts/freebsd_ci.py": b"freebsd",
                ".github/scripts/guest_cache.py": b"cache",
                ".github/workflows/ci.yml": b"workflow",
            }
            for name, value in inputs.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(value)
            subprocess.run(["git", "-C", str(root), "add", "--all"], check=True)

            def pin(digit: str) -> None:
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(root),
                        "update-index",
                        "--add",
                        "--cacheinfo",
                        "160000",
                        digit * 40,
                        "verified_tooling",
                    ],
                    check=True,
                )

            with self.assertRaisesRegex(ValueError, "gitlink"):
                freebsd_ci.cache_key(root, b"FreeBSD ABI", "main")
            pin("1")
            key = freebsd_ci.cache_key(root, b"FreeBSD ABI", "main")
            pin("2")
            self.assertNotEqual(key, freebsd_ci.cache_key(root, b"FreeBSD ABI", "main"))
            pin("1")
            self.assertTrue(
                key.startswith("main-freebsd-15.1-amd64-cross-release-all-v2-")
            )
            self.assertNotEqual(
                key, freebsd_ci.cache_key(root, b"different ABI", "main")
            )
            self.assertNotEqual(
                key, freebsd_ci.cache_key(root, b"FreeBSD ABI", "validation")
            )
            for name, value in inputs.items():
                with self.subTest(name=name):
                    (root / name).write_bytes(value + b" changed")
                    self.assertNotEqual(
                        key, freebsd_ci.cache_key(root, b"FreeBSD ABI", "main")
                    )
                    (root / name).write_bytes(value)
            extra = root / ".github/scripts/extra.py"
            extra.write_bytes(b"new")
            self.assertEqual(key, freebsd_ci.cache_key(root, b"FreeBSD ABI", "main"))
            subprocess.run(["git", "-C", str(root), "add", str(extra)], check=True)
            pin("1")
            with_script = freebsd_ci.cache_key(root, b"FreeBSD ABI", "main")
            self.assertNotEqual(key, with_script)
            new_manifest = root / "another/crate/Cargo.toml"
            new_manifest.parent.mkdir(parents=True)
            new_manifest.write_bytes(b"new crate")
            subprocess.run(
                ["git", "-C", str(root), "add", str(new_manifest)], check=True
            )
            self.assertNotEqual(
                with_script, freebsd_ci.cache_key(root, b"FreeBSD ABI", "main")
            )
            for scope, identity in (("other", b"ABI"), ("main", b"")):
                with self.assertRaises(ValueError):
                    freebsd_ci.cache_key(root, identity, scope)
            (root / "Cargo.lock").unlink()
            with self.assertRaises(ValueError):
                freebsd_ci.cache_key(root, b"ABI", "main")

    @unittest.skipIf(os.name == "nt", "symlink creation may require privileges")
    def test_cache_key_refuses_symlinked_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for name in freebsd_ci.REQUIRED_KEY_INPUTS:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("x")
            subprocess.run(["git", "-C", str(root), "add", "--all"], check=True)
            (root / "Cargo.lock").unlink()
            (root / "Cargo.lock").symlink_to(root / "Cargo.toml")
            with self.assertRaises(ValueError):
                freebsd_ci.cache_key(root, b"ABI", "main")

    def test_guest_plan_reuses_shared_profiles_and_exact_cache(self) -> None:
        for hit in ("true", "false"):
            with (
                self.subTest(hit=hit),
                patch("freebsd_ci.os.chdir") as chdir,
                patch("freebsd_ci.Path.is_dir", return_value=hit == "true"),
                patch("freebsd_ci.ci.run") as run,
                patch("freebsd_ci.ci.main") as main,
                patch(
                    "freebsd_ci.ci_retention.plan_scope",
                    return_value=nullcontext(),
                ),
                patch("freebsd_ci.guest_cache.main") as cache,
                patch.dict(os.environ, {}, clear=False),
            ):
                freebsd_ci.guest_run(hit)
            chdir.assert_called_once_with(freebsd_ci.SOURCE)
            run.assert_called_once_with(
                ["git", "ls-files", "--error-unmatch", "Cargo.lock"]
            )
            self.assertEqual(
                main.call_args_list,
                [call(["lint"]), call(["cross"]), call(["portable-smoke"])],
            )
            self.assertEqual(
                cache.call_args_list, [call("restore")] if hit == "true" else []
            )

    def test_guest_rejects_inconsistent_cache_and_preserves_phase(self) -> None:
        for hit, exists in (("true", False), ("false", True)):
            with (
                self.subTest(hit=hit),
                patch("freebsd_ci.os.chdir"),
                patch("freebsd_ci.Path.is_dir", return_value=exists),
                patch("freebsd_ci.ci.run"),
                patch("freebsd_ci.ci.main") as main,
                patch.dict(os.environ),
                redirect_stdout(io.StringIO()) as output,
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "cache hit and incoming directory disagree"
                ):
                    freebsd_ci.guest_run(hit)
                self.assertIn("restore failed", output.getvalue())
                main.assert_not_called()
        with self.assertRaises(ValueError):
            freebsd_ci.guest_run("unknown")

    def test_lint_failure_is_reported_and_stops_later_phases(self) -> None:
        error = RuntimeError("Clippy (default): src/foo.rs:19:7: error: example")
        with (
            patch("freebsd_ci.os.chdir"),
            patch("freebsd_ci.Path.is_dir", return_value=False),
            patch("freebsd_ci.ci.run"),
            patch("freebsd_ci.ci.main", side_effect=error) as main,
            patch(
                "freebsd_ci.ci_retention.plan_scope",
                return_value=nullcontext(),
            ),
            patch.dict(os.environ),
            redirect_stdout(io.StringIO()) as output,
        ):
            with self.assertRaises(RuntimeError):
                freebsd_ci.guest_run("false")
        self.assertIn(
            "lint failed: Clippy (default): src/foo.rs:19:7", output.getvalue()
        )
        main.assert_called_once_with(["lint"])

    def test_transfer_commands_are_fixed_and_checked(self) -> None:
        with patch("freebsd_ci.ci.run") as run:
            freebsd_ci.send_cache()
            freebsd_ci.collect()
        self.assertEqual(
            run.call_args_list,
            [
                call(
                    [
                        "rsync",
                        freebsd_ci.RSYNC,
                        "-rtp",
                        "guest-deps/",
                        "freebsd:/tmp/asl-ci/incoming/",
                    ]
                ),
                call(
                    [
                        "ssh",
                        "freebsd",
                        "python3",
                        "-B",
                        freebsd_ci.HELPER,
                        "stage-cache",
                    ]
                ),
                call(
                    [
                        "rsync",
                        freebsd_ci.RSYNC,
                        "-rtp",
                        "freebsd:/tmp/asl-ci/outgoing/",
                        "guest-deps/",
                    ]
                ),
            ],
        )
        with patch(
            "freebsd_ci.ci.run", side_effect=subprocess.CalledProcessError(1, "rsync")
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                freebsd_ci.send_cache()

    def test_report_requires_real_executable_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {
                "PREPARED_HIT": "true",
                "GITHUB_PATH": str(root / "path"),
                "GITHUB_STEP_SUMMARY": str(root / "summary"),
            }
            with (
                patch("freebsd_ci.Path.home", return_value=root),
                patch.dict(os.environ, env),
            ):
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
