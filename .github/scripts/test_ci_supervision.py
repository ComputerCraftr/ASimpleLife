"""Real-process controls for CI scratch lifetime supervision."""

import json
import os
from pathlib import Path
import signal
import tempfile
import time
import unittest

import _python_bootstrap as _python_bootstrap
import ci_retention
import python_process as process
from verified_tooling.process import process_group


@unittest.skipUnless(
    os.name == "posix" and hasattr(os, "waitid") and hasattr(os, "WNOWAIT"),
    "POSIX waitid(WNOWAIT) required",
)
class CiSupervisionTests(unittest.TestCase):
    def source(
        self,
        root: Path,
        ready: Path,
        finished: Path,
        signal_mode: bool,
        *,
        armed: Path | None = None,
        dirty: bool = False,
    ) -> str:
        contamination = (
            "Path(os.environ['ASL_CONTROL_ROOT'],'late.pyc').touch(); " if dirty else ""
        )
        grandchild = "\n".join(
            (
                "from pathlib import Path",
                "import os,signal,sys,time",
                "assert os.getpgrp() == os.getpgid(os.getppid())",
                f"def stop(*_): {contamination}time.sleep(.3); Path(sys.argv[2]).touch(); raise SystemExit(0)",
                "signal.signal(signal.SIGTERM,stop)",
                "Path(sys.argv[1]).touch()",
                "while True: time.sleep(.02)",
            )
        )
        launcher = "\n".join(
            (
                "from pathlib import Path",
                "import subprocess,sys,time",
                "subprocess.Popen([sys.executable,'-B','-c',sys.argv[1],*sys.argv[2:]], close_fds=True,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)",
                "deadline=time.monotonic()+4",
                "while not Path(sys.argv[2]).exists() and time.monotonic()<deadline: time.sleep(.01)",
                "if not Path(sys.argv[2]).exists(): raise RuntimeError('grandchild not ready')",
            )
        )
        script_dir = str(Path(ci_retention.__file__).parent)
        lines = [
            "import sys,os,time",
            f"sys.path.insert(0,{script_dir!r})",
            "from pathlib import Path",
            "import ci_retention as c, python_process as p",
            "c.capture=lambda *args: 'fixture'",
            f"with c.plan_scope('fixture',Path({str(root)!r})) as plan:",
            f" p.run(p.python_argv('source','-c',{launcher!r},{grandchild!r},{str(ready)!r},{str(finished)!r}),check=True,text=True)",
            f" assert Path({str(ready)!r}).exists()",
        ]
        if armed is not None:
            lines.append(f" Path({str(armed)!r}).touch()")
        if signal_mode:
            lines.append(" while not plan.terminated: time.sleep(.01)")
        return "\n".join(lines)

    def test_closed_descriptor_descendant_cannot_outlive_retirement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "receipts"
            ready, finished = Path(temporary) / "ready", Path(temporary) / "finished"
            command = process.python_argv(
                "source", "-c", self.source(root, ready, finished, False)
            )
            self.assertEqual(ci_retention.supervise(command, root=root), 0)
            self.assertTrue(finished.exists())
            self.assertFalse(any(path.is_dir() for path in root.iterdir()))
            receipts = list(root.glob("run-*.json"))
            self.assertEqual(len(receipts), 1)
            record = json.loads(receipts[0].read_bytes())
            self.assertTrue(record["same_group_verified"])
            self.assertFalse(record["process_tree_verified"])

    def test_detached_descendant_with_inherited_lease_keeps_scratch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "receipts"
            ready, release, done = (
                Path(temporary) / name for name in ("ready", "release", "done")
            )
            grandchild = "\n".join(
                (
                    "from pathlib import Path",
                    "import os,sys,time",
                    "Path(sys.argv[1]).write_text(str(os.getpid()))",
                    "while not Path(sys.argv[2]).exists(): time.sleep(.01)",
                    "Path(sys.argv[3]).touch()",
                )
            )
            launcher = "\n".join(
                (
                    "from pathlib import Path",
                    "import subprocess,sys,time",
                    "subprocess.Popen([sys.executable,'-B','-c',sys.argv[1],*sys.argv[2:]],close_fds=False,start_new_session=True,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)",
                    "deadline=time.monotonic()+4",
                    "while not Path(sys.argv[2]).exists() and time.monotonic()<deadline: time.sleep(.01)",
                    "if not Path(sys.argv[2]).exists(): raise RuntimeError('not ready')",
                )
            )
            script_dir = str(Path(ci_retention.__file__).parent)
            code = "\n".join(
                (
                    "import sys",
                    f"sys.path.insert(0,{script_dir!r})",
                    "from pathlib import Path",
                    "import ci_retention as c, python_process as p",
                    "c.capture=lambda *args: 'fixture'",
                    f"with c.plan_scope('fixture',Path({str(root)!r})):",
                    f" p.run(p.python_argv('source','-c',{launcher!r},{grandchild!r},{str(ready)!r},{str(release)!r},{str(done)!r}),check=True,text=True)",
                )
            )
            adopted = False
            try:
                with self.assertRaises(RuntimeError) as held:
                    ci_retention.supervise(
                        process.python_argv("source", "-c", code), root=root
                    )
                adopted = isinstance(held.exception, process_group.GroupUnverified)
                if adopted:
                    self.assertEqual(
                        str(held.exception),
                        "unverified child outside the retired group",
                    )
                else:
                    self.assertIn("scratch could not be retired", str(held.exception))
                self.assertTrue(ready.exists())
                self.assertFalse(done.exists())
                runs = [path for path in root.iterdir() if path.is_dir()]
                self.assertEqual(len(runs), 1)
                self.assertFalse(ci_retention.leases_are_free(runs[0] / "leases"))
            finally:
                release.touch()
                deadline = time.monotonic() + 5
                while (
                    ready.exists() and not done.exists() and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                if ready.exists():
                    self.assertTrue(done.exists())
                    if adopted:
                        # The detached fixture is now our direct child. Reap only
                        # that exact PID and leave other children untouched.
                        pid = int(ready.read_text())
                        self.assertGreater(pid, 1)
                        while time.monotonic() < deadline:
                            child, status = os.waitpid(pid, os.WNOHANG)
                            if child == pid:
                                self.assertEqual(os.waitstatus_to_exitcode(status), 0)
                                break
                            time.sleep(0.01)
                        else:
                            self.fail("adopted fixture did not exit")

    def test_post_group_bytecode_is_refused_and_scratch_held(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "receipts"
            ready, finished = Path(temporary) / "ready", Path(temporary) / "finished"
            command = process.python_argv(
                "source", "-c", self.source(root, ready, finished, False, dirty=True)
            )
            with self.assertRaisesRegex(RuntimeError, "Unexpected bytecode"):
                ci_retention.supervise(command, root=root)
            self.assertTrue(finished.exists())
            runs = [path for path in root.iterdir() if path.is_dir()]
            self.assertEqual(len(runs), 1)
            self.assertTrue((runs[0] / "controls" / "late.pyc").exists())
            record = json.loads(runs[0].with_suffix(".json").read_bytes())
            self.assertFalse(record["process_tree_verified"])

    def test_sigterm_waits_for_descendant_and_finalizes_terminated_scope(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "receipts"
            ready, finished = Path(temporary) / "ready", Path(temporary) / "finished"
            armed = Path(temporary) / "armed"
            inner = self.source(root, ready, finished, True, armed=armed)
            script_dir = str(Path(ci_retention.__file__).parent)
            outer = "\n".join(
                (
                    "import sys",
                    f"sys.path.insert(0,{script_dir!r})",
                    "from pathlib import Path",
                    "import ci_retention as c, python_process as p",
                    f"status=c.supervise(p.python_argv('source','-c',{inner!r}),root=Path({str(root)!r}))",
                    "raise SystemExit(status)",
                )
            )
            child = process.Popen(
                process.python_argv("source", "-c", outer), text=True, encoding="utf-8"
            )
            try:
                deadline = time.monotonic() + 5
                while not armed.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(armed.exists())
                os.kill(child.pid, signal.SIGTERM)
                self.assertEqual(child.wait(timeout=8), 128 + signal.SIGTERM)
                self.assertTrue(finished.exists())
                self.assertFalse(any(path.is_dir() for path in root.iterdir()))
                receipt = next(root.glob("run-*.json"))
                record = json.loads(receipt.read_bytes())
                self.assertEqual(record["outcome"], "terminated")
                self.assertTrue(record["same_group_verified"])
                self.assertFalse(record["process_tree_verified"])
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)
