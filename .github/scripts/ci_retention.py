"""Temporary control builds belong to one CI invocation."""

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import sys
import time
from typing import cast
from uuid import uuid4
import _python_bootstrap as _python_bootstrap
import python_process as process

ROOT = Path(__file__).resolve().parents[2]


def capture(*args: str) -> str:
    if not shutil.which(args[0]):
        return "unavailable"
    result = process.run(
        list(args), stdout=process.PIPE, stderr=process.DEVNULL, text=True, timeout=20
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def publish(path: Path, data: dict[str, object]) -> None:
    temp = path.with_suffix(".pending")
    with temp.open("x", encoding="utf8") as stream:
        json.dump(data, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def retire(run: Path, *, publishing: bool = False) -> None:
    receipt = run.with_suffix(".json")
    lock = run / "owner.json"
    if (
        run.is_symlink()
        or not run.is_dir()
        or any(p.is_symlink() or not p.is_file() for p in (receipt, lock))
    ):
        return
    outcome = cast(dict[str, object], json.loads(receipt.read_bytes()))
    owner = cast(dict[str, object], json.loads(lock.read_bytes()))
    if (
        outcome.get("owner") != owner
        or owner.get("run") != run.name
        or outcome.get("closed") is not True
        or outcome.get("outcome") not in ("pass", "fail", "terminated")
    ):
        return
    if not publishing:
        # A published receipt proves all subprocesses returned. Only reclaim
        # another invocation's directory after its owner is known to be gone.
        pid = owner.get("pid")
        if type(pid) is not int or pid <= 0 or os.name != "posix":
            return
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        except (PermissionError, OverflowError):
            return
        else:
            return
    if run.with_suffix(".pending").exists():
        return
    if any(
        p.name not in {"owner.json", "controls", "compiled-c"} or p.is_symlink()
        for p in run.iterdir()
    ):
        return
    claimed = run.with_suffix(".retiring")
    try:
        run.rename(claimed)
    except FileNotFoundError:
        return
    shutil.rmtree(claimed)


@contextmanager
def control_directory(prefix: str) -> Iterator[str]:
    parent = os.environ.get("ASL_CONTROL_ROOT")
    if parent is None or active is None:
        with tempfile.TemporaryDirectory(prefix=prefix) as directory:
            yield directory
        return
    directory = tempfile.mkdtemp(dir=parent, prefix=prefix)
    yield directory


def assert_clean(root: Path) -> None:
    for path in root.rglob("*"):
        if path.name == "__pycache__" or path.suffix in (".pyc", ".pyo"):
            raise RuntimeError(f"Unexpected bytecode in owned scratch: {path}")


class Plan:
    def __init__(self) -> None:
        self.checks = 0
        self.digest = hashlib.sha256()
        self.terminated = False

    def stop(self, *_: object) -> None:
        self.terminated = True

    def observe(self, command: list[str]) -> None:
        if self.terminated:
            raise SystemExit(128 + signal.SIGTERM)
        self.checks += 1
        self.digest.update(json.dumps(command).encode() + b"\n")


active: Plan | None = None


@contextmanager
def plan_scope(name: str, root: Path = ROOT / "evidence" / "ci-runs") -> Iterator[Plan]:
    global active
    if root.is_symlink() or root.parent.is_symlink():
        raise RuntimeError("unsafe CI receipt root")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for previous in root.glob("run-*"):
        if previous.suffix == "":
            try:
                retire(previous)
            except (FileNotFoundError, json.JSONDecodeError):
                continue
    run = root / ("run-" + uuid4().hex)
    owner: dict[str, object] = {
        "pid": os.getpid(),
        "run": run.name,
        "start": time.time_ns(),
        "process_start": capture("ps", "-p", str(os.getpid()), "-o", "lstart=")
        if os.name == "posix"
        else capture(
            "powershell",
            "-NoProfile",
            "-Command",
            f"(Get-Process -Id {os.getpid()}).StartTime.Ticks",
        ),
    }
    record: dict[str, object] = {
        "owner": owner,
        "plan": name,
        "git": capture("git", "rev-parse", "HEAD", "HEAD^{tree}").splitlines(),
        "dependencies": {
            n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
            for n in (
                "Cargo.lock",
                "requirements-python-ci.txt",
                "requirements-c-format-ci.txt",
            )
        },
        "python": sys.version,
        "rust": capture("rustc", "-vV"),
    }
    run.mkdir(mode=0o700)
    publish(run / "owner.json", owner)
    (run / "controls").mkdir()
    changes = {
        "ASL_CONTROL_ROOT": str(run / "controls"),
        "ASIMPLELIFE_C_TEST_CACHE_DIR": str(run / "compiled-c"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    old = {k: os.environ.get(k) for k in changes}
    os.environ.update(changes)
    prior = active
    active = current = Plan()
    handler = signal.signal(signal.SIGTERM, current.stop)
    try:
        try:
            try:
                yield current
            finally:
                assert_clean(run)
            if current.terminated:
                raise SystemExit(128 + signal.SIGTERM)
            record["outcome"] = "pass"
        except BaseException as error:
            record.update(
                outcome="terminated" if current.terminated else "fail",
                failure=type(error).__name__,
                error_digest=hashlib.sha256(str(error).encode()).hexdigest(),
            )
            raise
        finally:
            record.update(
                closed=True,
                checks=current.checks,
                commands_sha256=current.digest.hexdigest(),
            )
            publish(run.with_suffix(".json"), record)
            retire(run, publishing=True)
    finally:
        signal.signal(signal.SIGTERM, handler)
        active = prior
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
