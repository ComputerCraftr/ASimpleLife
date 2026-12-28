"""Temporary control builds belong to one CI invocation."""

from collections.abc import Generator
from contextlib import contextmanager
import hashlib
import importlib
import json
import re
import os
from pathlib import Path
import shutil
import signal
import tempfile
import sys
import time
import threading
from typing import cast
from uuid import uuid4
import _python_bootstrap as _python_bootstrap
import python_process as process
from verified_tooling.process import process_group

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


def leases_are_free(directory: Path) -> bool:
    """Conservatively check the exact private lease files on a POSIX host."""
    if os.name != "posix" or directory.is_symlink() or not directory.is_dir():
        return False
    fcntl = importlib.import_module("fcntl")
    try:
        for path in directory.iterdir():
            if path.is_symlink() or not path.is_file():
                return False
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
            finally:
                os.close(fd)
        return True
    except OSError:
        return False


def _owner_exited(pid: object) -> bool:
    """A live, reused or unverifiable PID holds its directory."""
    if type(pid) is not int or pid <= 0 or os.name != "posix":
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except (PermissionError, OverflowError):
        return False
    return False


def retire(
    run: Path, *, publishing: bool = False, same_group_verified: bool = False
) -> None:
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
    if not publishing and not _owner_exited(owner.get("pid")):
        return
    if outcome.get("process_tree_verified") is not True:
        supervised = (
            publishing
            and same_group_verified
            and outcome.get("same_group_verified") is True
            and leases_are_free(run / "leases")
        )
        recoverable = (
            not publishing
            and outcome.get("lease_recoverable") is True
            and leases_are_free(run / "leases")
        )
        if not (supervised or recoverable):
            return
    if run.with_suffix(".pending").exists():
        return
    if any(
        p.name not in {"owner.json", "controls", "compiled-c", "leases"}
        or p.is_symlink()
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
def control_directory(prefix: str) -> Generator[str, None, None]:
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
    def __init__(self, run: Path) -> None:
        self.checks = 0
        self.digest = hashlib.sha256()
        self.terminated = False
        self.process_tree_verified = True
        self.lease_recoverable = True
        self.children: list[object] = []
        self.leases = run / "leases"
        self.leases.mkdir()
        self.lock = threading.Lock()
        self.inflight = 0
        self.closed = False

    def begin_process(self, compatible: bool) -> int | None:
        with self.lock:
            if self.closed:
                raise RuntimeError("CI scope is closing")
            self.inflight += 1
            # An inherited descriptor cannot establish that a synchronous
            # process did not create a same-group descendant that closed it.
            self.process_tree_verified = False
            self.lease_recoverable = False
            if not compatible:
                return None
            fcntl = importlib.import_module("fcntl")
            fd = os.open(
                self.leases / uuid4().hex, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
            )
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                os.close(fd)
                self.inflight -= 1
                raise
            return fd

    def finish_process(self, fd: int | None, child: object | None) -> None:
        with self.lock:
            if child is not None:
                self.children.append(child)
            if fd is not None:
                os.close(fd)
            self.inflight -= 1

    def verify_children(self) -> None:
        with self.lock:
            self.closed = True
            if self.inflight:
                self.process_tree_verified = False
                self.lease_recoverable = False
            for child in self.children:
                poll = getattr(child, "poll", None)
                if not callable(poll) or poll() is None:
                    self.process_tree_verified = False
                    self.lease_recoverable = False
            if os.name == "posix" and not leases_are_free(self.leases):
                self.process_tree_verified = False

    def stop(self, *_: object) -> None:
        self.terminated = True

    def observe(self, command: list[str]) -> None:
        if self.terminated:
            raise SystemExit(128 + signal.SIGTERM)
        self.checks += 1
        self.digest.update(json.dumps(command).encode() + b"\n")


def supervisor_manifest() -> Path | None:
    """Only the direct child of the supervisor may enroll its scope."""
    if os.environ.get("ASL_CI_GROUP_PARENT") != str(os.getppid()):
        return None
    raw = os.environ.get("ASL_CI_GROUP_MANIFEST")
    return Path(raw) if raw else None


def _scope_paths(manifest: Path, root: Path, pid: int) -> list[Path]:
    if (
        manifest.is_symlink()
        or not manifest.is_file()
        or manifest.stat().st_size > 1024 * 1024
    ):
        raise RuntimeError("invalid CI supervision manifest")
    rows = manifest.read_text(encoding="utf-8").splitlines()
    if not rows:
        raise RuntimeError("empty CI supervision manifest")
    seen: dict[Path, None] = {}
    for raw in rows:
        item: object = json.loads(raw)
        if not isinstance(item, dict):
            raise RuntimeError("invalid CI supervision scope")
        data = cast(dict[str, object], item)
        path = data.get("run")
        if not isinstance(path, str) or data.get("pid") != pid:
            raise RuntimeError("CI supervision owner mismatch")
        run = Path(path)
        if (
            run.parent != root
            or not re.fullmatch(r"run-[0-9a-f]{32}", run.name)
            or run in seen
        ):
            raise RuntimeError("invalid CI supervision scope path")
        seen[run] = None
    return list(seen)


def _retire_supervised(run: Path, pid: int) -> None:
    receipt = run.with_suffix(".json")
    if (
        run.is_symlink()
        or receipt.is_symlink()
        or not run.is_dir()
        or not receipt.is_file()
    ):
        raise RuntimeError("supervised CI scope is incomplete")
    record: object = json.loads(receipt.read_bytes())
    owner: object = json.loads((run / "owner.json").read_bytes())
    if not isinstance(record, dict) or not isinstance(owner, dict):
        raise RuntimeError("invalid supervised CI receipt")
    fields = cast(dict[str, object], record)
    identity = cast(dict[str, object], owner)
    if (
        fields.get("owner") != identity
        or identity.get("pid") != pid
        or identity.get("run") != run.name
        or fields.get("closed") is not True
    ):
        raise RuntimeError("supervised CI receipt does not match child")
    assert_clean(run)
    fields["same_group_verified"] = True
    publish(receipt, fields)
    retire(run, publishing=True, same_group_verified=True)
    if run.exists():
        raise RuntimeError("supervised CI scratch could not be retired")


def supervise(command: list[str], *, root: Path) -> int:
    """Run one CI entry in its own group; retire only after quiescence."""
    if os.name != "posix" or not hasattr(os, "waitid") or not hasattr(os, "WNOWAIT"):
        raise RuntimeError("process-group supervision unavailable")
    root = root.resolve(strict=False)
    pids: list[int] = []
    with tempfile.TemporaryDirectory(prefix="asl-ci-supervisor-") as directory:
        manifest = Path(directory) / "scopes.jsonl"
        env = os.environ | {
            "ASL_CI_GROUP_PARENT": str(os.getpid()),
            "ASL_CI_GROUP_MANIFEST": str(manifest),
        }
        try:
            status = process_group.run_group(command, env=env, on_spawn=pids.append)
        except process_group.GroupInterrupted as error:
            status = 128 + error.signum
        if len(pids) != 1:
            raise RuntimeError("supervised CI child identity missing")
        if not manifest.exists():
            if status == 0:
                raise RuntimeError("successful CI child produced no lifecycle scope")
            return status
        for run in _scope_paths(manifest, root, pids[0]):
            _retire_supervised(run, pids[0])
        return status


active: Plan | None = None


@contextmanager
def plan_scope(
    name: str, root: Path = ROOT / "evidence" / "ci-runs"
) -> Generator[Plan, None, None]:
    global active
    if root.is_symlink() or root.parent.is_symlink():
        raise RuntimeError("unsafe CI receipt root")
    root = root.resolve(strict=False)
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
                "verified_tooling/process/python_process.py",
                "verified_tooling/process/process_group.py",
                "verified_tooling/quality/python_quality.py",
                "verified_tooling/source_ast/python_source.py",
                "verified_tooling/source_ast/shared_provenance.py",
                "verified_tooling/requirements-quality.txt",
                "requirements-python-ci.txt",
                "verified_tooling/process/quality_bootstrap.py",
                "verified_tooling/process/pip_bootstrap.py",
                "verified_tooling/build_policy/clang_format.py",
            )
        },
        "python": sys.version,
        "rust": capture("rustc", "-vV"),
    }
    run.mkdir(mode=0o700)
    publish(run / "owner.json", owner)
    manifest = supervisor_manifest()
    if manifest is not None:
        with manifest.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"run": str(run), "pid": os.getpid()}) + "\n")
            out.flush()
            os.fsync(out.fileno())
    (run / "controls").mkdir()
    changes = {
        "ASL_CONTROL_ROOT": str(run / "controls"),
        "ASIMPLELIFE_C_TEST_CACHE_DIR": str(run / "compiled-c"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    old = {k: os.environ.get(k) for k in changes}
    os.environ.update(changes)
    prior = active
    active = current = Plan(run)
    previous_observer = process.set_process_observer(current)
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
            current.verify_children()
            record.update(
                closed=True,
                process_tree_verified=current.process_tree_verified
                if manifest is None
                else False,
                lease_recoverable=current.lease_recoverable
                if manifest is None
                else False,
                checks=current.checks,
                commands_sha256=current.digest.hexdigest(),
            )
            publish(run.with_suffix(".json"), record)
            if manifest is None:
                retire(run, publishing=True)
    finally:
        signal.signal(signal.SIGTERM, handler)
        active = prior
        process.set_process_observer(previous_observer)
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
