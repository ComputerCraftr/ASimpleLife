"""Check AFP report coverage against Isabelle's native per-session import closure.

The caller must separately require each lint process to succeed and supervise
Isabelle descendants under the shared host scheduler. This checks coverage and
empty findings, not the validity of the proof or linter implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from typing import cast

import _python_bootstrap as _python_bootstrap
import python_process as process
from verified_tooling.process import process_group
from verified_tooling.source_ast import git_inventory

MAX_FILES = 4096
MAX_BYTES = 256 * 1024 * 1024
MAX_REPORT = 16 * 1024 * 1024


def _load(data: bytes) -> object:
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        item = dict(pairs)
        if len(item) != len(pairs):
            raise ValueError("duplicate JSON field")
        return item

    if len(data) > MAX_REPORT:
        raise ValueError("JSON input too large")
    return json.loads(data, object_pairs_hook=unique)


def _object(value: object, keys: set[str]) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    result = cast(dict[str, object], value)
    if set(result) != keys:
        raise ValueError("unexpected JSON fields")
    return result


def _read(path: Path, limit: int) -> bytes:
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
        raise ValueError(f"unsafe or oversized file: {path}")
    data = path.read_bytes()
    after = path.lstat()
    if (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    ) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ) or len(data) != before.st_size:
        raise ValueError(f"file changed while reading: {path}")
    return data


def snapshot(dirs: tuple[Path, ...]) -> dict[str, str]:
    """Bind every regular input in each session directory, not just its ROOT."""
    records: dict[str, str] = {}
    total = 0
    for index, root in enumerate(dirs):

        def fail(error: OSError) -> None:
            raise error

        for current, subdirs, files in os.walk(root, followlinks=False, onerror=fail):
            current_path = Path(current)
            if any((current_path / name).is_symlink() for name in subdirs):
                raise ValueError("symlinked session directory")
            subdirs.sort()
            for name in sorted(files):
                path = current_path / name
                data = _read(path, MAX_BYTES)
                total += len(data)
                key = f"{index}/{path.relative_to(root).as_posix()}"
                if key in records or len(records) >= MAX_FILES or total > MAX_BYTES:
                    raise ValueError("session input inventory exceeds limits")
                records[key] = hashlib.sha256(data).hexdigest()
    if not records:
        raise ValueError("empty session input inventory")
    return records


def _theory_names(
    values: list[object], name: str, root: Path, all_names: set[str]
) -> set[str]:
    expected: set[str] = set()
    paths: set[Path] = set()
    for theory in values:
        entry = _object(theory, {"name", "path"})
        theory_name, source = entry["name"], entry["path"]
        if (
            not isinstance(theory_name, str)
            or not theory_name.startswith(name + ".")
            or not isinstance(source, str)
            or theory_name in expected
            or theory_name in all_names
        ):
            raise ValueError("invalid or duplicate native theory")
        raw_path = Path(source)
        resolved = raw_path.resolve(strict=True)
        if (
            raw_path.is_symlink()
            or not resolved.is_relative_to(root)
            or resolved in paths
            or not resolved.is_file()
        ):
            raise ValueError("invalid native theory path")
        paths.add(resolved)
        expected.add(theory_name)
        all_names.add(theory_name)
    if not expected:
        raise ValueError("empty native session closure")
    return expected


def _native_loads(values: object, root: Path, typed: bool) -> list[str]:
    if not isinstance(values, list):
        raise ValueError("invalid native load declarations")
    load_paths: set[Path] = set()
    hashes: list[str] = []
    for load in cast(list[object], values):
        entry = _object(load, {"path", "sha256"})
        path_value, digest = entry["path"], entry["sha256"]
        if (
            not isinstance(path_value, str)
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("invalid native load declaration")
        path = Path(path_value)
        resolved = path.resolve(strict=True)
        if (
            path.is_symlink()
            or not resolved.is_relative_to(root / "sources")
            or resolved in load_paths
        ):
            raise ValueError("invalid or duplicate native load path")
        if hashlib.sha256(_read(resolved, MAX_BYTES)).hexdigest() != digest:
            raise ValueError("staged donor differs from native declaration")
        load_paths.add(resolved)
        hashes.append(digest)
    if typed:
        _check_source_inventory(root / "sources", load_paths)
    return hashes


def _check_source_inventory(sources: Path, load_paths: set[Path]) -> None:
    actual = {
        path.resolve(strict=True)
        for path in sources.iterdir()
        if path.is_file() and not path.is_symlink()
    }
    if actual != load_paths or any(
        not path.is_file() or path.is_symlink() for path in sources.iterdir()
    ):
        raise ValueError("typed source inventory differs from native load declarations")


def _native_session(
    row: object,
    sessions: dict[str, Path],
    seen: set[str],
    all_names: set[str],
    typed_session: str,
) -> tuple[str, int, list[str]]:
    item = _object(row, {"session", "root", "theories", "loads"})
    name, root, theories = item["session"], item["root"], item["theories"]
    if (
        not isinstance(name, str)
        or name not in sessions
        or name in seen
        or not isinstance(root, str)
        or Path(root).resolve(strict=True) != sessions[name]
        or not isinstance(theories, list)
    ):
        raise ValueError("unknown, duplicate or mismatched native session")
    seen.add(name)
    expected = _theory_names(
        cast(list[object], theories), name, sessions[name], all_names
    )
    loads = _native_loads(item["loads"], sessions[name], name == typed_session)
    return name, len(expected), loads if name == typed_session else []


def _reported_theories(reports: tuple[bytes, ...]) -> set[str]:
    actual: set[str] = set()
    for data in reports:
        report = _object(_load(data), {"reports"})
        if not isinstance(report["reports"], list):
            raise ValueError("invalid AFP reports")
        rows = cast(list[object], report["reports"])
        if not rows:
            raise ValueError("empty AFP report")
        for report_row in rows:
            entry = _object(report_row, {"theory", "results"})
            theory_name = entry["theory"]
            if (
                not isinstance(theory_name, str)
                or theory_name in actual
                or entry["results"] != []
            ):
                raise ValueError("invalid, repeated or nonempty AFP result")
            actual.add(theory_name)
    return actual


def validate(
    closure_data: bytes,
    reports: tuple[bytes, ...],
    sessions: dict[str, Path],
    typed_session: str,
    donor_hashes: tuple[str, ...],
) -> dict[str, int]:
    """Require exactly one clean AFP row per natively resolved theory."""
    closure = _object(_load(closure_data), {"schema", "sessions"})
    if closure["schema"] != "afp-native-closure-v1" or not isinstance(
        closure["sessions"], list
    ):
        raise ValueError("invalid native closure")
    if not reports:
        raise ValueError("no AFP reports")
    seen: set[str] = set()
    all_names: set[str] = set()
    typed_loads: list[str] = []
    result: dict[str, int] = {}
    for row in cast(list[object], closure["sessions"]):
        name, count, loads = _native_session(
            row, sessions, seen, all_names, typed_session
        )
        result[name] = count
        typed_loads.extend(loads)
    if seen != set(sessions):
        raise ValueError("native session set mismatch")
    if (
        typed_session not in seen
        or not typed_loads
        or sorted(typed_loads) != sorted(donor_hashes)
    ):
        raise ValueError("typed donor declarations differ from proof receipt")
    actual = _reported_theories(reports)
    if actual != all_names:
        raise ValueError(
            f"AFP coverage mismatch: missing={sorted(all_names - actual)}, unexpected={sorted(actual - all_names)}"
        )
    return result


def _pairs(values: list[str], *, paths_exist: bool) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        name, sep, path = value.partition("=")
        if (
            not sep
            or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is None
            or name in result
            or not path
        ):
            raise ValueError("invalid or duplicate named path")
        selected = Path(path)
        if selected.is_symlink():
            raise ValueError("named path cannot be a symlink")
        result[name] = selected.resolve(strict=paths_exist)
    return result


def _successful_proof_receipt(data: bytes) -> dict[str, object]:
    raw = _load(data)
    if not isinstance(raw, dict):
        raise ValueError("invalid proof receipt")
    receipt = cast(dict[str, object], raw)
    if (
        receipt.get("version") != 2
        or receipt.get("mode") != "typed"
        or receipt.get("watchdogOutcome") != "status=exit status: 0\n"
        or receipt.get("sourceIdentityStable") is not True
        or receipt.get("donorsVerified") is not True
        or receipt.get("retirementConfirmed") is not True
    ):
        raise ValueError("proof receipt does not attest a successful typed build")
    return receipt


def _proof_checkout(proof_root: Path, receipt: dict[str, object]) -> None:
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env["GIT_NO_REPLACE_OBJECTS"] = "1"

    def git(*args: str) -> str:
        return (
            process.check_output(
                ["git", "--no-replace-objects", *args],
                cwd=proof_root,
                env=env,
                timeout=20,
            )
            .decode()
            .strip()
        )

    if (
        Path(git("rev-parse", "--show-toplevel")).resolve() != proof_root
        or git("rev-parse", "HEAD") != receipt.get("sourceCommit")
        or git("rev-parse", "HEAD^{tree}") != receipt.get("sourceTree")
        or git(
            "status",
            "--porcelain=v1",
            "--untracked-files=normal",
            "--ignore-submodules=none",
        )
    ):
        raise ValueError("proof source checkout does not match the receipt")
    for entry in git("ls-files", "-v", "-z").split("\0"):
        if entry and (
            len(entry) < 3 or entry[1] != " " or entry[0] == "S" or entry[0].islower()
        ):
            raise ValueError("proof checkout hides tracked changes")


def _proof_digest_maps(
    receipt: dict[str, object],
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    staged, donors, logs = (
        receipt.get("stagedFileSha256"),
        receipt.get("donorSha256"),
        receipt.get("logSha256"),
    )
    if (
        not isinstance(staged, dict)
        or not isinstance(donors, dict)
        or not isinstance(logs, dict)
    ):
        raise ValueError("proof receipt lacks source digests")
    staged_map = cast(dict[str, object], staged)
    donor_map = cast(dict[str, object], donors)
    log_map = cast(dict[str, object], logs)
    if (
        not staged_map
        or not donor_map
        or type(receipt.get("donorCount")) is not int
        or receipt.get("donorCount") != len(donor_map)
    ):
        raise ValueError("proof receipt has incomplete source digests")
    return staged_map, donor_map, log_map


def _check_staged_files(typed_root: Path, staged_map: dict[str, object]) -> None:
    actual: dict[str, str] = {}
    for path in typed_root.iterdir():
        if path.is_symlink():
            raise ValueError("symlink in typed stage")
        if path.is_file():
            actual[path.name] = hashlib.sha256(_read(path, MAX_BYTES)).hexdigest()
    if actual != staged_map:
        raise ValueError("typed stage differs from proof receipt")


def _check_proof_logs(receipt_dir: Path, log_map: dict[str, object]) -> None:
    for name in ("typed-build.status", "typed-build.stdout"):
        digest = log_map.get(name)
        if (
            not isinstance(digest, str)
            or hashlib.sha256(_read(receipt_dir / name, MAX_REPORT)).hexdigest()
            != digest
        ):
            raise ValueError("proof build log differs from receipt")


def _donor_hashes(
    proof_root: Path, revision: str, donor_map: dict[str, object]
) -> tuple[str, ...]:
    """Require each named donor to match both the authenticated tree and disk."""
    for name, digest in donor_map.items():
        relative = PurePosixPath(name)
        if (
            not name
            or relative.is_absolute()
            or str(relative) != name
            or ".." in relative.parts
            or "\\" in name
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("invalid donor path or digest")
    inventory = git_inventory.snapshot_git(
        proof_root,
        revision,
        targets=frozenset(donor_map),
        excluded_gitlinks=frozenset({"verified_tooling"}),
    )
    actual = {entry.entry.path: entry.sha256 for entry in inventory.files}
    if inventory.revision != revision or actual != donor_map:
        raise ValueError("proof donor differs from authenticated Git tree")
    for name, digest in donor_map.items():
        path = proof_root / name
        if (
            path.resolve(strict=True) != path
            or hashlib.sha256(_read(path, MAX_BYTES)).hexdigest() != digest
        ):
            raise ValueError("proof donor differs from checkout")
    return tuple(cast(str, digest) for digest in donor_map.values())


def proof_binding(
    proof_root: Path, typed_root: Path, receipt_data: bytes, receipt_dir: Path
) -> tuple[str, ...]:
    """Bind the retained typed stage to its successful proof-driver receipt."""
    receipt = _successful_proof_receipt(receipt_data)
    _proof_checkout(proof_root, receipt)
    staged, donors, logs = _proof_digest_maps(receipt)
    _check_staged_files(typed_root, staged)
    _check_proof_logs(receipt_dir, logs)
    revision = receipt.get("sourceCommit")
    if not isinstance(revision, str):
        raise ValueError("proof receipt lacks source commit")
    return _donor_hashes(proof_root, revision, donors)


def _check_inputs(
    isabelle: str,
    dirs: tuple[Path, ...],
    sessions: dict[str, Path],
    reports: tuple[Path, ...],
    proof_root: Path,
    typed_session: str,
) -> None:
    if (
        not isabelle
        or not dirs
        or not sessions
        or not reports
        or len(dirs) > 32
        or len(sessions) > 32
        or len(reports) > 32
    ):
        raise ValueError("invalid AFP coverage inputs")
    if len(set(dirs)) != len(dirs) or any(
        a != b and a.is_relative_to(b) for a in dirs for b in dirs
    ):
        raise ValueError("session directories must be distinct and disjoint")
    if len(set(reports)) != len(reports):
        raise ValueError("duplicate report path")
    if any(
        not any(root.is_relative_to(directory) for directory in dirs)
        for root in sessions.values()
    ):
        raise ValueError("session root is outside the supplied directories")
    if (
        typed_session not in sessions
        or (proof_root / "proofs").resolve(strict=True) not in dirs
    ):
        raise ValueError("typed session or proof-root directory is missing")


def _native_closure(
    isabelle: str, dirs: tuple[Path, ...], sessions: dict[str, Path], script: Path
) -> bytes:
    with tempfile.TemporaryDirectory(prefix="asl-afp-closure-") as temporary:
        closure_path = Path(temporary) / "closure.json"
        args = [
            isabelle,
            "scala",
            str(script),
            str(closure_path),
            str(len(dirs)),
            str(len(sessions)),
            *(str(path) for path in dirs),
        ]
        for name, root in sorted(sessions.items()):
            args.extend((name, str(root)))
        status = process_group.run_group(args, timeout=180)
        if status != 0:
            raise ValueError(f"native closure extractor failed: {status}")
        return _read(closure_path, MAX_REPORT)


def _stable_reports(reports: tuple[Path, ...], report_bytes: tuple[bytes, ...]) -> bool:
    return all(
        _read(path, MAX_REPORT) == data
        for path, data in zip(reports, report_bytes, strict=True)
    )


def check(
    isabelle: str,
    dirs: tuple[Path, ...],
    sessions: dict[str, Path],
    reports: tuple[Path, ...],
    proof_root: Path,
    proof_receipt: Path,
    typed_session: str,
) -> dict[str, object]:
    """Run the native closure extractor and bind exact input/report bytes."""
    _check_inputs(isabelle, dirs, sessions, reports, proof_root, typed_session)
    receipt_data = _read(proof_receipt, MAX_REPORT)
    donor_hashes = proof_binding(
        proof_root, sessions[typed_session], receipt_data, proof_receipt.parent
    )
    before = snapshot(dirs)
    report_bytes = tuple(_read(path, MAX_REPORT) for path in reports)
    script = Path(__file__).resolve().parents[2] / "proofs/afp/Closure.scala"
    extractor = _read(script, MAX_REPORT)
    closure = _native_closure(isabelle, dirs, sessions, script)
    counts = validate(closure, report_bytes, sessions, typed_session, donor_hashes)
    if (
        snapshot(dirs) != before
        or _read(script, MAX_REPORT) != extractor
        or _read(proof_receipt, MAX_REPORT) != receipt_data
        or proof_binding(
            proof_root, sessions[typed_session], receipt_data, proof_receipt.parent
        )
        != donor_hashes
        or not _stable_reports(reports, report_bytes)
    ):
        raise ValueError("inputs or reports changed during coverage check")
    return {
        "schema": "afp-coverage-v1",
        "proofRoot": str(proof_root),
        "proofReceipt": str(proof_receipt),
        "typedSession": typed_session,
        "sessionDirectories": [str(path) for path in dirs],
        "sessions": counts,
        "nativeClosureSha256": hashlib.sha256(closure).hexdigest(),
        "extractorSha256": hashlib.sha256(extractor).hexdigest(),
        "proofReceiptSha256": hashlib.sha256(receipt_data).hexdigest(),
        "reportsSha256": [
            {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}
            for path, data in zip(reports, report_bytes, strict=True)
        ],
        "inputsSha256": before,
    }


def publish(output: Path, receipt: dict[str, object]) -> None:
    """Publish complete receipt bytes without replacing an existing result."""
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=".afp-coverage-",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(receipt, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
        if os.name == "posix":
            directory = os.open(output.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isabelle", default="isabelle")
    parser.add_argument("--proof-root", required=True, type=Path)
    parser.add_argument("--proof-receipt", required=True, type=Path)
    parser.add_argument("--typed-session", required=True)
    parser.add_argument("--session-dir", action="append", required=True, type=Path)
    parser.add_argument(
        "--session", action="append", required=True, metavar="NAME=ROOT"
    )
    parser.add_argument(
        "--report", action="append", required=True, type=Path, metavar="FILE"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dirs = tuple(path.resolve(strict=True) for path in args.session_dir)
    if any(path.is_symlink() for path in args.report):
        raise ValueError("report cannot be a symlink")
    reports = tuple(path.resolve(strict=True) for path in args.report)
    output = args.output
    if (
        not output.is_absolute()
        or output.exists()
        or output.is_symlink()
        or any(output.resolve().is_relative_to(root) for root in dirs)
        or output.resolve() in reports
    ):
        raise ValueError("output must be an absolute path outside inputs")
    if args.proof_receipt.is_symlink():
        raise ValueError("proof receipt cannot be a symlink")
    receipt = check(
        args.isabelle,
        dirs,
        _pairs(args.session, paths_exist=True),
        reports,
        args.proof_root.resolve(strict=True),
        args.proof_receipt.resolve(strict=True),
        args.typed_session,
    )
    publish(output, receipt)


if __name__ == "__main__":
    main()
