"""Exercise terminal publication and abandoned-run holds."""

import hashlib
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest
import time
import python_process as process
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
                result = json.loads(receipt.read_bytes())
                self.assertEqual(result["outcome"], outcome)
                manifest = owner.ROOT / "verified_tooling/requirements-quality.txt"
                self.assertEqual(
                    result["dependencies"]["verified_tooling/requirements-quality.txt"],
                    hashlib.sha256(manifest.read_bytes()).hexdigest(),
                )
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

    @unittest.skipUnless(os.name == "posix", "inherited advisory locks require POSIX")
    def test_unsupervised_completed_child_is_retained(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(owner, "capture", return_value="fixture"),
        ):
            root = Path(directory)
            with owner.plan_scope("test", root):
                result = process.run(
                    process.python_argv("source", "-c", "pass"), check=True, text=True
                )
                self.assertEqual(result.returncode, 0)
                control = Path(os.environ["ASL_CONTROL_ROOT"])
            self.assertTrue(control.exists())

    def test_incompatible_launch_is_conservatively_held(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(owner, "capture", return_value="fixture"),
        ):
            root = Path(directory)
            with owner.plan_scope("test", root):
                process.run(
                    process.python_argv("source", "-c", "pass"),
                    close_fds=False,
                    check=True,
                    text=True,
                )
                control = Path(os.environ["ASL_CONTROL_ROOT"])
            self.assertTrue(control.is_dir())
            if os.name == "posix":
                with patch("os.kill", side_effect=ProcessLookupError):
                    owner.retire(control.parent)
                self.assertTrue(control.is_dir())

    @unittest.skipUnless(os.name == "posix", "pass_fds requires POSIX")
    def test_user_pass_fds_and_environment_are_preserved(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(owner, "capture", return_value="fixture"),
        ):
            root = Path(directory)
            read_fd, write_fd = os.pipe()
            try:
                with owner.plan_scope("test", root):
                    command = process.python_argv(
                        "source",
                        "-c",
                        "import os,sys; os.write(int(sys.argv[1]), os.environ['VALUE'].encode())",
                        str(write_fd),
                    )
                    process.run(
                        command,
                        pass_fds=(write_fd,),
                        env={**os.environ, "VALUE": "ok"},
                        check=True,
                        text=True,
                    )
                    control = Path(os.environ["ASL_CONTROL_ROOT"])
                self.assertEqual(os.read(read_fd, 2), b"ok")
                self.assertTrue(control.exists())
            finally:
                os.close(read_fd)
                os.close(write_fd)

    def test_live_child_holds_scope_after_exit(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(owner, "capture", return_value="fixture"),
        ):
            root = Path(directory)
            child = None
            control: Path | None = None
            try:
                with owner.plan_scope("test", root):
                    child = process.Popen(
                        process.python_argv(
                            "source", "-c", "import time; time.sleep(10)"
                        ),
                        text=True,
                        encoding="utf-8",
                    )
                    control = Path(os.environ["ASL_CONTROL_ROOT"])
                self.assertIsNone(child.poll())
                self.assertTrue(control.is_dir())
                self.assertFalse(
                    json.loads(next(root.glob("*.json")).read_bytes())[
                        "process_tree_verified"
                    ]
                )
                owner.retire(control.parent, publishing=True)
                self.assertTrue(control.is_dir())
            finally:
                if child is not None:
                    child.terminate()
                    child.wait(timeout=5)
                if os.name == "posix" and control is not None:
                    with patch("os.kill", side_effect=ProcessLookupError):
                        owner.retire(control.parent)
                    self.assertTrue(control.is_dir())

    @unittest.skipUnless(os.name == "posix", "inherited advisory locks require POSIX")
    def test_finished_parent_with_live_grandchild_still_holds(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(owner, "capture", return_value="fixture"),
        ):
            root = Path(directory)
            marker = root / "done"
            # The grandchild exits on its own, allowing deterministic cleanup.
            source = "import subprocess,sys; subprocess.Popen([sys.executable, '-c', sys.argv[1]], close_fds=False)"
            descendant = (
                "import time,pathlib; time.sleep(.5); pathlib.Path("
                + repr(str(marker))
                + ").touch()"
            )
            with owner.plan_scope("test", root):
                process.run(
                    process.python_argv("source", "-c", source, descendant),
                    check=True,
                    text=True,
                )
                control = Path(os.environ["ASL_CONTROL_ROOT"])
            self.assertTrue(control.is_dir())
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(marker.exists())
            self.assertTrue(control.is_dir())

    @unittest.skipUnless(os.name == "posix", "inherited advisory locks require POSIX")
    def test_unverified_dead_owner_remains_held_after_lease_released(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release, ready, done = (
                root / name for name in ("release", "ready", "done")
            )
            descendant = "\n".join(
                (
                    "import pathlib,time",
                    f"ready=pathlib.Path({str(ready)!r})",
                    f"release=pathlib.Path({str(release)!r})",
                    f"done=pathlib.Path({str(done)!r})",
                    "ready.touch()",
                    "while not release.exists(): time.sleep(.02)",
                    "done.touch()",
                )
            )
            intermediate = "import subprocess,sys; subprocess.Popen([sys.executable, '-c', sys.argv[1]], close_fds=False)"
            worker = "\n".join(
                (
                    "import ci_retention as o, python_process as p, pathlib,sys,time",
                    "root=pathlib.Path(sys.argv[1]); ready=pathlib.Path(sys.argv[2])",
                    "o.capture=lambda *a:'fixture'",
                    "with o.plan_scope('test',root):",
                    " p.run(p.python_argv('source','-c',sys.argv[3],sys.argv[4]),check=True,text=True)",
                    " while not ready.exists(): time.sleep(.02)",
                )
            )
            parent = process.Popen(
                process.python_argv(
                    "source",
                    "-c",
                    worker,
                    str(root),
                    str(ready),
                    intermediate,
                    descendant,
                ),
                env={**os.environ, "PYTHONPATH": str(Path(owner.__file__).parent)},
                text=True,
                encoding="utf-8",
            )
            try:
                self.assertEqual(parent.wait(timeout=5), 0)
                runs = [p for p in root.glob("run-*") if p.is_dir()]
                self.assertEqual(len(runs), 1)
                run = runs[0]
                record = json.loads(run.with_suffix(".json").read_bytes())
                self.assertFalse(record["process_tree_verified"])
                self.assertFalse(record["lease_recoverable"])
                owner.retire(run)
                self.assertTrue(run.is_dir())
                release.touch()
                deadline = time.monotonic() + 5
                while not done.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(done.exists())
                owner.retire(run)
                self.assertTrue(run.exists())
            finally:
                release.touch()
                if parent.poll() is None:
                    parent.terminate()
                    parent.wait(timeout=5)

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
                {
                    "owner": lock,
                    "closed": True,
                    "outcome": "pass",
                    "process_tree_verified": True,
                },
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
