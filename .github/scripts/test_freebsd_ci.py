"""Fail-closed checks for the FreeBSD CI staging and guest plan."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import freebsd_ci
import guest_cache
from verified_tooling.ci_plan import guest, plan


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
        source_pin = SimpleNamespace(revision="a" * 40, tree="b" * 40, links=())

        def fake_stage(*_args: object, **kwargs: object) -> None:
            validate = kwargs["validate_inputs"]
            assert callable(validate)
            validate(Path("/checked/source"))
            validate(Path("/checked/source"))

        with (
            patch("freebsd_ci.identify", return_value=identity) as identify,
            patch("freebsd_ci.Path.resolve", return_value=Path("/checked/source")),
            patch(
                "freebsd_ci.guest.source_identity", return_value=source_pin
            ) as authority,
            patch("freebsd_ci.guest_transport.stage", side_effect=fake_stage) as stage,
            patch(
                "freebsd_ci.guest_transport.archive_key",
                return_value="vt-archives-v1-" + "c" * 64,
            ),
            patch("freebsd_ci.cache_key", return_value="validated-key") as key,
            patch("freebsd_ci.Path.write_bytes") as write,
            patch("freebsd_ci.ci.append_action_file") as append,
            patch.dict(os.environ, {"ASL_CACHE_SCOPE": "main", "GITHUB_SHA": "a" * 40}),
            patch("freebsd_ci.sys.stdout"),
        ):
            freebsd_ci.stage()
        identify.assert_called_once_with()
        authority.assert_called_once_with(
            Path("/checked/source"), "a" * 40, frozenset({"verified_tooling"})
        )
        stage.assert_called_once()
        self.assertEqual(key.call_count, 3)
        write.assert_called_once_with(identity)
        self.assertEqual(
            append.call_args_list,
            [
                call("GITHUB_OUTPUT", "abi=" + hashlib.sha256(identity).hexdigest()),
                call("GITHUB_OUTPUT", "cache-key=vt-archives-v1-" + "c" * 64),
                call(
                    "GITHUB_OUTPUT",
                    "dependency-digest=" + hashlib.sha256(b"validated-key").hexdigest(),
                ),
            ],
        )
        with (
            patch("freebsd_ci.identify", side_effect=RuntimeError("bad guest")),
            patch("freebsd_ci.guest_transport.stage") as stage,
        ):
            with self.assertRaisesRegex(RuntimeError, "bad guest"):
                freebsd_ci.stage()
            stage.assert_not_called()
        with (
            patch("freebsd_ci.identify", return_value=identity),
            patch("freebsd_ci.Path.resolve", return_value=Path("/checked/source")),
            patch("freebsd_ci.guest.source_identity", return_value=source_pin),
            patch("freebsd_ci.guest_transport.stage", side_effect=fake_stage),
            patch("freebsd_ci.cache_key", side_effect=["before", "after"]),
            patch("freebsd_ci.ci.append_action_file") as append,
            patch.dict(os.environ, {"ASL_CACHE_SCOPE": "main", "GITHUB_SHA": "a" * 40}),
        ):
            with self.assertRaisesRegex(RuntimeError, "changed during staging"):
                freebsd_ci.stage()
            append.assert_not_called()

    def test_guest_source_pin_checks_real_checkout_and_hidden_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(
                ["git", "-C", str(root), "config", "user.name", "fixture"], check=True
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "config",
                    "user.email",
                    "fixture@example.test",
                ],
                check=True,
            )
            (root / "Cargo.lock").write_text("version=3\n")
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(root), "commit", "-qm", "fixture"], check=True
            )
            # Pin the fixture's first commit as an independent nested checkout.
            subprocess.run(
                [
                    "git",
                    "clone",
                    "-q",
                    "--no-local",
                    str(root),
                    str(root / "verified_tooling"),
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(root), "add", "verified_tooling"], check=True
            )
            subprocess.run(
                ["git", "-C", str(root), "commit", "-qm", "pin fixture"], check=True
            )
            revision = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip()
            source = guest.source_identity(
                root, revision, frozenset({"verified_tooling"})
            )
            pin = root / ".git/asl-source-pin.json"
            pin.write_text(
                json.dumps(
                    {
                        "revision": source.revision,
                        "tree": source.tree,
                        "links": source.links,
                    }
                )
            )
            freebsd_ci.verify_staged_source(root)
            (root / "Cargo.lock").write_text("changed")
            with self.assertRaises(ValueError):
                freebsd_ci.verify_staged_source(root)

    def _committed_cache_fixture(
        self, root: Path
    ) -> tuple[dict[str, bytes], plan.Identity]:
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        for name, value in (
            ("user.name", "fixture"),
            ("user.email", "fixture@example.test"),
        ):
            subprocess.run(["git", "-C", str(root), "config", name, value], check=True)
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
        for name, content in inputs.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        child = root / "verified_tooling"
        subprocess.run(["git", "init", "-q", str(child)], check=True)
        for name, value in (
            ("user.name", "fixture"),
            ("user.email", "fixture@example.test"),
        ):
            subprocess.run(["git", "-C", str(child), "config", name, value], check=True)
        (child / "file").write_bytes(b"first")
        subprocess.run(["git", "-C", str(child), "add", "file"], check=True)
        subprocess.run(["git", "-C", str(child), "commit", "-qm", "child"], check=True)
        subprocess.run(["git", "-C", str(root), "add", "--all"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-qm", "fixture"], check=True)
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        return inputs, guest.source_identity(
            root, revision, frozenset({"verified_tooling"})
        )

    def test_cache_key_tracks_real_git_inputs_scope_and_abi(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inputs, authority = self._committed_cache_fixture(root)
            key = freebsd_ci.cache_key(root, b"FreeBSD ABI", "main", authority)
            # Independent legacy key oracle: tracked names, bytes and exact gitlink.
            legacy = hashlib.sha256()
            for name, content in sorted(
                inputs.items(), key=lambda pair: os.fsencode(pair[0])
            ):
                raw = os.fsencode(name)
                legacy.update(len(raw).to_bytes(8, "big"))
                legacy.update(raw)
                legacy.update(hashlib.sha256(content).digest())
            child_oid = subprocess.check_output(
                ["git", "-C", str(root / "verified_tooling"), "rev-parse", "HEAD"]
            ).strip()
            legacy.update(b"160000 " + child_oid + b" 0\tverified_tooling\0")
            expected = (
                "main-freebsd-15.1-amd64-cross-release-all-v3-"
                + hashlib.sha256(b"FreeBSD ABI").hexdigest()
                + "-"
                + legacy.hexdigest()
            )
            self.assertEqual(key, expected)
            self.assertTrue(
                key.startswith("main-freebsd-15.1-amd64-cross-release-all-v3-")
            )
            self.assertNotEqual(
                key, freebsd_ci.cache_key(root, b"different ABI", "main", authority)
            )
            self.assertNotEqual(
                key, freebsd_ci.cache_key(root, b"FreeBSD ABI", "validation", authority)
            )
            for name, value in inputs.items():
                with self.subTest(name=name):
                    (root / name).write_bytes(value + b" changed")
                    with self.assertRaises(ValueError):
                        freebsd_ci.cache_key(root, b"FreeBSD ABI", "main", authority)
                    (root / name).write_bytes(value)
            extra = root / ".github/scripts/extra.py"
            extra.write_bytes(b"new")
            with self.assertRaises(ValueError):
                freebsd_ci.cache_key(root, b"FreeBSD ABI", "main", authority)
            subprocess.run(["git", "-C", str(root), "add", str(extra)], check=True)
            subprocess.run(
                ["git", "-C", str(root), "commit", "-qm", "new script"], check=True
            )
            revision = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip()
            updated = guest.source_identity(
                root, revision, frozenset({"verified_tooling"})
            )
            self.assertNotEqual(
                key, freebsd_ci.cache_key(root, b"FreeBSD ABI", "main", updated)
            )
            with self.assertRaises(ValueError):
                freebsd_ci.cache_key(root, b"FreeBSD ABI", "main", authority)
            new_key = freebsd_ci.cache_key(root, b"FreeBSD ABI", "main", updated)
            manifest = root / "another/crate/Cargo.toml"
            manifest.parent.mkdir(parents=True)
            manifest.write_bytes(b"new crate")
            subprocess.run(["git", "-C", str(root), "add", str(manifest)], check=True)
            subprocess.run(
                ["git", "-C", str(root), "commit", "-qm", "new manifest"], check=True
            )
            revision = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip()
            updated = guest.source_identity(
                root, revision, frozenset({"verified_tooling"})
            )
            self.assertNotEqual(
                new_key, freebsd_ci.cache_key(root, b"FreeBSD ABI", "main", updated)
            )
            child = root / "verified_tooling"
            (child / "file").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                freebsd_ci.cache_key(root, b"FreeBSD ABI", "main", updated)
            subprocess.run(["git", "-C", str(child), "add", "file"], check=True)
            subprocess.run(
                ["git", "-C", str(child), "commit", "-qm", "new child"], check=True
            )
            subprocess.run(
                ["git", "-C", str(root), "add", "verified_tooling"], check=True
            )
            subprocess.run(
                ["git", "-C", str(root), "commit", "-qm", "new gitlink"], check=True
            )
            revision = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip()
            linked = guest.source_identity(
                root, revision, frozenset({"verified_tooling"})
            )
            self.assertNotEqual(
                freebsd_ci.cache_key(root, b"FreeBSD ABI", "main", linked), key
            )
            updated = linked
            for scope, tool in (("other", b"ABI"), ("main", b"")):
                with self.assertRaises(ValueError):
                    freebsd_ci.cache_key(root, tool, scope, updated)
            (root / "Cargo.lock").unlink()
            with self.assertRaises(ValueError):
                freebsd_ci.cache_key(root, b"ABI", "main", updated)

    @unittest.skipIf(os.name == "nt", "symlink creation may require privileges")
    def test_cache_key_refuses_symlinked_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, authority = self._committed_cache_fixture(root)
            (root / "Cargo.lock").unlink()
            (root / "Cargo.lock").symlink_to(root / "Cargo.toml")
            with self.assertRaises(ValueError):
                freebsd_ci.cache_key(root, b"ABI", "main", authority)

    def test_guest_plan_reuses_shared_profiles_and_exact_cache(self) -> None:
        for hit in ("true", "false"):
            with (
                self.subTest(hit=hit),
                patch("freebsd_ci.os.chdir") as chdir,
                patch("freebsd_ci.verify_staged_source"),
                patch("freebsd_ci.guest.authenticate_checkout"),
                patch("freebsd_ci.guest_cache_session.verify_incoming") as incoming,
                patch("freebsd_ci.ci.run") as run,
                patch("freebsd_ci.guest_cache.main") as cache,
                patch("freebsd_ci.cache_key", return_value="key"),
                patch("freebsd_ci.Path.mkdir"),
                patch.dict(os.environ, {}, clear=False),
            ):
                freebsd_ci.guest_run(hit)
            chdir.assert_called_once_with(freebsd_ci.SOURCE)
            incoming.assert_called_once_with(
                Path(f"{freebsd_ci.GUEST}/incoming"), cache_hit=hit == "true"
            )
            helper = str(Path(freebsd_ci.__file__).with_name("ci.py"))
            self.assertEqual(
                run.call_args_list,
                [call(["git", "ls-files", "--error-unmatch", "Cargo.lock"])]
                + [
                    call(subprocess.python_argv("source", helper, profile))
                    for profile in ("lint", "cross", "portable-smoke")
                ],
            )
            self.assertEqual(
                cache.call_args_list,
                [call("restore")] if hit == "true" else [],
            )

    def test_guest_rejects_inconsistent_cache_and_preserves_phase(self) -> None:
        for hit in ("true", "false"):
            with (
                self.subTest(hit=hit),
                patch("freebsd_ci.os.chdir"),
                patch("freebsd_ci.verify_staged_source"),
                patch(
                    "freebsd_ci.guest_cache_session.verify_incoming",
                    side_effect=ValueError("cache hit and incoming directory disagree"),
                ),
                patch("freebsd_ci.ci.run"),
                patch("freebsd_ci.ci.main") as main,
                patch.dict(os.environ),
                redirect_stdout(io.StringIO()) as output,
            ):
                with self.assertRaisesRegex(
                    ValueError, "cache hit and incoming directory disagree"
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
            patch("freebsd_ci.verify_staged_source"),
            patch("freebsd_ci.guest_cache_session.verify_incoming"),
            patch("freebsd_ci.Path.mkdir"),
            patch("freebsd_ci.ci.run", side_effect=[None, error]) as run,
            patch.dict(os.environ),
            redirect_stdout(io.StringIO()) as output,
        ):
            with self.assertRaises(RuntimeError):
                freebsd_ci.guest_run("false")
        self.assertIn(
            "lint failed: Clippy (default): src/foo.rs:19:7", output.getvalue()
        )
        self.assertEqual(run.call_count, 2)

    def test_transfer_commands_are_fixed_and_checked(self) -> None:
        env = {
            "ASL_CACHE_SCOPE": "main",
            "ASL_ARCHIVE_KEY": "vt-archives-v1-" + "b" * 64,
            "ASL_DEPENDENCY_DIGEST": "d" * 64,
        }
        with (
            patch("freebsd_ci.ci.run") as run,
            patch.dict(os.environ, env),
            patch("freebsd_ci.guest_cache_session.verify_copyback") as verify,
        ):
            freebsd_ci.send_cache()
            freebsd_ci.collect()
        verify.assert_called_once_with(
            guest_cache.FREEBSD,
            Path.cwd() / "source/Cargo.lock",
            Path.cwd() / "guest-deps",
            scope="main",
            dependency_sha256="d" * 64,
            build_flags_sha256="d" * 64,
            expected_key=env["ASL_ARCHIVE_KEY"],
        )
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
                        "/usr/local/bin/python3.12",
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
