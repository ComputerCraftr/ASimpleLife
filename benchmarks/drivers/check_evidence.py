#!/usr/bin/env python3
"""Keep workstation execution evidence out of tracked benchmarks and docs."""

import json
from pathlib import Path
import re
from python_process import check_output
import sys
from collections.abc import Callable
from typing import cast

ROOT = Path(__file__).resolve().parents[2]
LOCAL_JSON_KEYS = {
    "baselineBinarySha256",
    "binarySha256",
    "candidateBinarySha256",
    "baselineMemoryBinarySha256",
    "candidateMemoryBinarySha256",
    "baselineMeasurementRevision",
    "baselineRevision",
    "baselineGitTree",
    "candidateGitTree",
    "supervisorSha256",
    "controllerSha256",
    "sourceRevision",
    "registrationSha256",
    "preregisteredPlatform",
    "processNonce",
    "processId",
    "observedRetainedHighWaterBytes",
    "installedIsabellePath",
    "checkedTheorems",
    "elapsedNanos",
    "holdoutQualification",
    "heapSamples",
}
LOCAL_KEYS = {key.casefold().replace("_", "") for key in LOCAL_JSON_KEYS}
LOCAL_DOC_PATH = re.compile(
    r"/(?:Users|home)/[^/\s]+/|/private/var/folders/|"
    r"target/(?:future-measurements|archived-worktree-evidence|leased-\d)"
)
ARTIFACT_SUFFIXES = {".log", ".jsonl", ".db", ".sqlite", ".zip", ".whl", ".exe", ".bin"}


def execution_key(value: object) -> str | None:
    pending: list[tuple[str | None, object]] = [(None, value)]
    while pending:
        key, current = pending.pop()
        if key is not None and key.casefold().replace("_", "") in LOCAL_KEYS:
            return key
        if isinstance(current, dict):
            pending.extend(reversed(cast(dict[str, object], current).items()))
        elif isinstance(current, list):
            pending.extend(
                (None, item) for item in reversed(cast(list[object], current))
            )
    return None


def leak(path: Path, read_text: Callable[[], str]) -> str | None:
    under_checks = path.parts[0] in {"benchmarks", "proofs"}
    if (
        path.parts[0] in {"target", "evidence"}
        or under_checks
        and "evidence" in path.parts[1:]
        or under_checks
        and path.suffix in ARTIFACT_SUFFIXES
        or under_checks
        and path.name.endswith((".local.json", ".receipt.json"))
    ):
        return "generated evidence belongs under an ignored output directory"
    if under_checks and path.suffix == ".json":
        contents = read_text()
        field = execution_key(json.loads(contents))
        if field is not None:
            return f"local execution field {field}"
        if LOCAL_DOC_PATH.search(contents):
            return "machine-local path in benchmark or proof definition"
    if path.suffix == ".md" and LOCAL_DOC_PATH.search(read_text()):
        return "machine-local evidence path in public documentation"
    return None


def main() -> int:
    tracked = check_output(["git", "ls-files", "-z"], cwd=ROOT)
    failures: list[str] = []
    for raw in tracked.split(b"\0"):
        if raw:
            path = Path(raw.decode())
            finding = leak(path, (ROOT / path).read_text)
            if finding:
                failures.append(f"{path}: {finding}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
